#!/usr/bin/env python3
"""JSON stdin/stdout bridge to actual Codex CLI, using GPT-4o by default."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.baselines.codex_bridge import inspect_cli, resolve_connection, run_request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='gpt-4o', help='Model for every Codex role; never silently substituted')
    parser.add_argument('--codex-bin', default='codex')
    parser.add_argument('--artifact-dir', type=Path)
    parser.add_argument('--timeout', type=float, default=900)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='Check CLI/config only; does not contact the provider')
    mode.add_argument('--smoke-test', action='store_true', help='Make one small real Codex/model request (uses API credits)')
    args = parser.parse_args()
    if args.check:
        model, connection = resolve_connection(args.model)
        report = {'cli': inspect_cli(args.codex_bin), 'configured_model': args.model,
                  'resolved_model': model, 'api_key_present': bool(connection.get('api_key')),
                  'wire_api': 'responses', 'endpoint_compatibility': 'not tested',
                  'paid_request_made': False}
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    request = {'role': 'smoke_test', 'model': args.model,
        'instructions': 'Return the object {"ok":true}.', 'input': {}} if args.smoke_test else json.load(sys.stdin)
    reply = run_request(request, model=args.model, binary=args.codex_bin,
                        artifact_dir=args.artifact_dir, timeout=args.timeout)
    if args.smoke_test and reply != {'ok': True}:
        raise ValueError('Codex smoke test did not return the required object')
    print(json.dumps(reply, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'Codex bridge failed: {exc}', file=sys.stderr)
        sys.exit(1)
