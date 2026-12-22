"""Run a role request through the real Codex CLI and a Responses provider.

This is a new adapter, not the paper's recovered Codex implementation. Native
CLI sampling is recorded as unspecified: --temperature governs host LLM nodes.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
from urllib.parse import urlsplit
from uuid import uuid4
from src.baselines.common import agent_prompt


class CodexBridgeError(RuntimeError):
    pass


OUTPUT_SCHEMA = {
    'type': 'object',
    'properties': {'payload_json': {'type': 'string'}},
    'required': ['payload_json'],
    'additionalProperties': False,
}


def _run(argv, *, timeout, input_text=None, env=None, cwd=None):
    """Kill the whole CLI process group on timeout (npm launches a Rust child)."""
    with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, encoding='utf-8',
                          env=env, cwd=cwd, start_new_session=os.name == 'posix') as process:
        try:
            stdout, stderr = process.communicate(input_text, timeout=timeout)
        except BaseException:
            if os.name == 'posix':
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
            process.communicate()
            raise
        return subprocess.CompletedProcess(argv, process.returncode, stdout, stderr)


def inspect_cli(binary='codex'):
    executable = shutil.which(binary)
    if not executable:
        raise CodexBridgeError('Codex CLI not found; install it or set --codex-bin.')
    version = _run([executable, '--version'], timeout=15)
    help_result = _run([executable, 'exec', '--help'], timeout=15)
    required = ['--ignore-user-config', '--ephemeral', '--output-schema', '--output-last-message']
    if version.returncode or help_result.returncode or any(flag not in help_result.stdout for flag in required):
        raise CodexBridgeError('Codex CLI lacks required non-interactive flags; upgrade the CLI.')
    return {'executable': executable, 'version': version.stdout.strip()}


def resolve_connection(model):
    from config.settings import model_connection, resolve_model
    resolved = resolve_model(model)
    return resolved, model_connection(resolved)


def _validate_connection(connection):
    parsed = urlsplit(connection['base_url'])
    if parsed.scheme not in ('http', 'https') or not parsed.hostname:
        raise CodexBridgeError('The configured base_url must be an HTTP(S) API base URL.')
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise CodexBridgeError('Do not put credentials or query parameters in base_url; use api_key.')
    if not connection.get('api_key') or connection['api_key'] == 'your_api_key_here':
        raise CodexBridgeError('Configure an API key for the selected model in config.yaml or OPENAI_API_KEY.')


def build_command(cli, directory, model, base_url):
    directory = Path(directory)
    config = {
        'model_provider': 'flowscout',
        'model_providers.flowscout.name': 'FlowScout Responses',
        'model_providers.flowscout.base_url': base_url.rstrip('/'),
        'model_providers.flowscout.env_key': 'FLOWSCOUT_CODEX_API_KEY',
        'model_providers.flowscout.wire_api': 'responses',
        'model_providers.flowscout.requires_openai_auth': False,
        'model_providers.flowscout.supports_websockets': False,
        'model_providers.flowscout.request_max_retries': 0,
        'model_providers.flowscout.stream_max_retries': 0,
        'model_instructions_file': str(directory/'instructions.txt'),
        'model_reasoning_summary': 'none',
        'web_search': 'disabled',
        'approval_policy': 'never',
        'features.shell_tool': False,
        'features.shell_snapshot': False,
        'features.multi_agent': False,
        'features.apps': False,
        'features.remote_plugin': False,
        'features.hooks': False,
        'features.memories': False,
        'features.goals': False,
        'features.view_image': False,
        'features.enable_request_compression': False,
        'analytics.enabled': False,
        'feedback.enabled': False,
        'history.persistence': 'none',
        'log_dir': str(directory/'logs'),
        'sqlite_home': str(directory/'state'),
    }
    argv = [cli['executable'], 'exec', '--ignore-user-config', '--ephemeral',
            '--skip-git-repo-check', '--sandbox', 'read-only', '--cd', str(directory),
            '--model', model, '--json', '--color', 'never',
            '--output-schema', str(directory/'schema.json'),
            '--output-last-message', str(directory/'reply.json')]
    for key, value in config.items():
        argv.extend(['-c', key+'='+json.dumps(value, ensure_ascii=False)])
    return argv+['-']


def run_request(request, *, model='gpt-4o', binary='codex', artifact_dir=None, timeout=900,
                connection=None):
    if not isinstance(request, dict) or request.get('role') not in (
            'miner', 'miner_summary', 'executor', 'optimizer', 'smoke_test'):
        raise ValueError('Expected a supported role in the bridge request')
    if not isinstance(request.get('instructions'), str) or not isinstance(request.get('input'), dict):
        raise ValueError('Bridge requests require instructions (string) and input (object)')
    if not 0 < timeout < 1750:
        raise ValueError('Codex timeout must be greater than 0 and less than 1750 seconds')
    # An injected connection is used by the offline protocol fixture only.
    if connection is None:
        actual_model, connection = resolve_connection(model)
    else:
        actual_model = model
    _validate_connection(connection)
    cli = inspect_cli(binary)
    request_text = json.dumps(request, ensure_ascii=False, allow_nan=False)
    metadata = {
        'transport': 'codex-cli', 'cli': cli, 'role': request['role'],
        'host_requested_model': request.get('model'), 'configured_model': model,
        'resolved_model': actual_model, 'wire_api': 'responses',
        'base_url': connection['base_url'], 'temperature': None,
        'sampling_policy': 'Codex CLI native; temperature is not configurable by this adapter',
        'request_sha256': hashlib.sha256(request_text.encode()).hexdigest(),
        'status': 'started', 'server_model_verified': False,
    }
    prefix = None
    if artifact_dir:
        path = Path(artifact_dir).resolve()
        path.mkdir(parents=True, exist_ok=True)
        prefix = path/(request['role']+'_'+uuid4().hex)
    secret = connection['api_key']
    redact = lambda text: text.replace(secret, '[REDACTED]')
    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix='flowscout-codex-') as directory:
            path = Path(directory)
            instructions = request['instructions']+'\n'+agent_prompt('codex.output')
            (path/'instructions.txt').write_text(instructions, encoding='utf-8')
            (path/'schema.json').write_text(json.dumps(OUTPUT_SCHEMA), encoding='utf-8')
            argv = build_command(cli, path, actual_model, connection['base_url'])
            environment = {**os.environ, 'FLOWSCOUT_CODEX_API_KEY': secret}
            # Prevent a parent Codex process's internal authentication override
            # from superseding the explicitly configured provider credential.
            environment.pop('CODEX_API_KEY', None)
            completed = _run(argv, input_text=json.dumps({'role': request['role'],
                'input': request['input']}, ensure_ascii=False), timeout=timeout,
                env=environment, cwd=directory)
            events = []
            for line in completed.stdout.splitlines():
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict):
                    events.append(event)
            metadata['returncode'] = completed.returncode
            metadata['usage'] = [e.get('usage') for e in events if e.get('type') == 'turn.completed']
            metadata['warnings'] = [e['item'].get('message') for e in events
                if isinstance(e.get('item'), dict) and e['item'].get('type') == 'error']
            if prefix:
                prefix.with_suffix('.events.jsonl').write_text(redact(completed.stdout), encoding='utf-8')
                prefix.with_suffix('.stderr.log').write_text(redact(completed.stderr), encoding='utf-8')
            failed = any(e.get('type') in ('turn.failed', 'error') for e in events)
            if completed.returncode or failed or not metadata['usage']:
                diagnostics = redact(completed.stderr[-2000:]+'\n'+completed.stdout[-2000:])
                raise CodexBridgeError('Codex failed. The endpoint must support GPT-4o, streaming '
                    'Responses and structured output. No Chat Completions fallback was used.\n'+diagnostics)
            reply_file = path/'reply.json'
            if not reply_file.is_file():
                raise CodexBridgeError('Codex completed without a final response file')
            envelope = json.loads(reply_file.read_text(encoding='utf-8'))
            if not isinstance(envelope, dict) or set(envelope) != {'payload_json'}:
                raise ValueError('Invalid Codex structured-output envelope')
            reply = json.loads(envelope['payload_json'])
            if not isinstance(reply, dict):
                raise ValueError('Codex role output must be a JSON object')
            metadata['status'] = 'completed'
            if prefix:
                prefix.with_suffix('.response.json').write_text(redact(json.dumps(reply, ensure_ascii=False)), encoding='utf-8')
            return reply
    except subprocess.TimeoutExpired as exc:
        metadata['status'] = 'timeout'
        raise CodexBridgeError('Codex request timed out; its process group was terminated') from exc
    except Exception as exc:
        metadata['status'] = 'failed'
        metadata['error'] = redact(str(exc))
        raise
    finally:
        metadata['elapsed_seconds'] = time.monotonic()-started
        if prefix:
            prefix.with_suffix('.metadata.json').write_text(redact(json.dumps(metadata, ensure_ascii=False, indent=2)), encoding='utf-8')
