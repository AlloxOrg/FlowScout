"""Conservative extraction of recorded ToolBench trajectories, never predictions.

Function-name aliases are accepted only when they identify one documented API.
Training conversations with a Finish are candidates, not proof of upstream win.
"""
import hashlib
import json
import re
from collections import defaultdict

from src.evaluation.records import validate_records, reference_trace, reference_answer
from src.evaluation.split_integrity import validate_splits


def normalize_function_name(value):
    value = re.sub(r'[^a-zA-Z0-9_]', '_', value).lower()
    value = re.sub('_+', '_', value).strip('_')
    if value and value[0].isdigit(): value = 'get_' + value
    return value


def function_aliases(tool, api):
    normalize = normalize_function_name
    names = {api + '_for_' + tool, normalize(api) + '_for_' + normalize(tool)}
    if normalize(api) in ('from', 'class', 'return', 'false', 'true', 'id', 'and'):
        names.add('is_' + normalize(api) + '_for_' + normalize(tool))
    return names | {name[-64:] for name in names}


def function_map(apis, recorded_functions=()):
    index = defaultdict(set)
    for api in apis:
        pair = (api['tool_name'], api['api_name'])
        for name in function_aliases(*pair): index[name].add(pair)
    # Some saved calls use only the tool name. Resolve it only if the recorded
    # function list exposes exactly one endpoint for that tool, never by order
    # or by guessing from the arguments.
    short_names = {name for api in apis for name in
                   (api['tool_name'], normalize_function_name(api['tool_name']))}
    for short in short_names:
        names = {function.get('name', '') for function in recorded_functions
                 if function.get('name', '').endswith('_for_' + short)}
        if len(names) == 1:
            index[short].update(index.get(next(iter(names)), set()))
    return index


def extract_messages(messages, apis, recorded_functions=()):
    index = function_map(apis, recorded_functions)
    trace, observations, pending, final = [], [], None, None
    for message in messages:
        role = message.get('role', message.get('from'))
        text = message.get('content', message.get('value', ''))
        if role in ('function', 'tool'):
            if pending is None: raise ValueError('Observation without a preceding call')
            if message.get('name') and message['name'] != pending:
                raise ValueError('Observation function name disagrees with call')
            try: result = json.loads(text) if isinstance(text, str) else text
            except (ValueError, TypeError): result = {'error': '', 'response': text}
            if pending == 'Finish':
                # A failed control call can precede a later successful Finish.
                # Keep tool calls intact, but do not turn this error into an API.
                if not ((isinstance(result, dict) and result.get('error')) or
                        text == '{error:"must have "final_answer""}'):
                    raise ValueError('Failed Finish lacks an explicit error observation')
                pending = None
                continue
            observations.append(result); pending = None
            continue
        if role != 'assistant': continue
        call = message.get('function_call')
        if call is None:
            match = re.search(r'(?:^|\n)Action:\s*([^\n]+)\nAction Input:\s*(.*)\Z', text, re.S)
            if not match: continue
            call = {'name': match[1].strip(), 'arguments': match[2]}
        if pending is not None: raise ValueError('Call missing its observation')
        name = call['name']
        params = call['arguments']
        if isinstance(params, str):
            # Historical Finish strings sometimes contain literal newlines.
            # strict=False preserves them; truncated JSON still fails parsing.
            params = json.loads(params, strict=name != 'Finish')
        if not isinstance(params, dict): raise ValueError('Arguments are not an object')
        if name == 'Finish':
            if params.get('return_type') != 'give_answer':
                raise ValueError('Trajectory does not finish with an answer')
            if not params.get('final_answer'):
                pending = name
                continue
            final = params['final_answer']; break
        pairs = index.get(name, set())
        if len(pairs) != 1: raise ValueError('Unknown or ambiguous function: ' + name)
        tool, api = next(iter(pairs))
        trace.append({'tool_name': tool, 'api_name': api, 'params': params})
        pending = name
    if final is None or not trace or pending is not None or len(observations) != len(trace):
        raise ValueError('Incomplete recorded trajectory')
    return {'reference_answer': final, 'reference_trace': trace, 'reference_observations': observations}


def extract_answer_artifact(payload, apis):
    generated = payload.get('answer_generation') or {}
    if payload.get('win') is not True or generated.get('valid_data') is not True:
        raise ValueError('No upstream successful/valid execution marker')
    if generated.get('finish_type') != 'give_answer': raise ValueError('No successful Finish')
    expected = generated.get('final_answer')
    if isinstance(expected, str):
        try: expected = json.loads(expected, strict=False)
        except ValueError: pass
    if isinstance(expected, dict): expected = expected.get('final_answer')
    trajectories = generated.get('train_messages') or []
    if trajectories and isinstance(trajectories[0], dict): trajectories = [trajectories]
    reasons = []
    for messages in reversed(trajectories):
        try:
            result = extract_messages(messages, apis, generated.get('function') or ())
            if result['reference_answer'] != expected: raise ValueError('Finish differs from saved final answer')
            return result
        except (ValueError, KeyError, TypeError) as exc: reasons.append(str(exc))
    raise ValueError('No complete matching successful trajectory: ' + '; '.join(reasons[:2]))


def iter_json_array(path, status):
    """Stream complete objects; report a truncated tail without treating it as valid."""
    decoder = json.JSONDecoder(); buffer = ''; started = False; count = 0
    with path.open(encoding='utf-8') as stream:
        eof = False
        while True:
            if not eof:
                chunk = stream.read(1024 * 1024)
                eof = not chunk; buffer += chunk
            buffer = buffer.lstrip()
            if not started:
                if not buffer.startswith('['): raise ValueError('Expected JSON array')
                buffer = buffer[1:]; started = True
            while True:
                buffer = buffer.lstrip()
                if buffer.startswith(','): buffer = buffer[1:].lstrip()
                if buffer.startswith(']'):
                    status.update(complete=True, records=count); return
                if not buffer: break
                try: row, end = decoder.raw_decode(buffer)
                except json.JSONDecodeError: break
                count += 1; yield count, row; buffer = buffer[end:]
            if eof:
                status.update(complete=False, records=count, error='Truncated or invalid JSON tail', tail_chars=len(buffer)); return
            if len(buffer) > 32 * 1024 * 1024: raise ValueError('Invalid or oversized JSON record')


def assemble_reference_records(records_path,split_dir,out):
    """Join supplied references to exact split IDs/queries after validating all inputs."""
    rows=[json.loads(x) for x in records_path.read_text().split('\n') if x.strip()]
    validate_records(rows)
    indexed={str(r['query_id']):r for r in rows}
    gt_path=split_dir/'gt_index.jsonl'
    gt={str(r['query_id']):r for r in (json.loads(x) for x in gt_path.read_text().split('\n') if x.strip())} if gt_path.exists() else {}
    outputs={}; used=set()
    for name in ('opt','dev','test_seen_query','test_unseen_tool'):
        original=[json.loads(x) for x in (split_dir/(name+'.jsonl')).read_text().split('\n') if x.strip()]
        full=[]
        for query in original:
            qid=str(query['query_id'])
            if qid in used: raise ValueError(f'Overlapping split ID: {qid}')
            used.add(qid)
            if qid not in indexed: raise ValueError(f'Missing author reference for query_id={qid}')
            ref=indexed[qid]
            if ' '.join(query['query'].split())!=' '.join(ref['query'].split()):
                raise ValueError(f'Query text mismatch for query_id={qid}')
            row={**gt.get(qid,{}),**query,'reference_trace':reference_trace(ref),'reference_answer':reference_answer(ref)}
            full.append(row)
        validate_records(full);outputs[name]=full
    validate_splits(outputs)
    if out.exists() and any(out.iterdir()): raise FileExistsError('Choose an empty output directory')
    for filename in ('available_apis.json','tool_split.json'):
        if not (split_dir/filename).is_file(): raise FileNotFoundError(split_dir/filename)
    catalog=json.loads((split_dir/'available_apis.json').read_text())
    split=json.loads((split_dir/'tool_split.json').read_text())
    seen,unseen=set(split['seen_tools']),set(split['unseen_tools'])
    if seen & unseen: raise ValueError('Seen/unseen tool sets overlap')
    allowed={(a['tool_name'],a['api_name']) for a in catalog}
    for name,records in outputs.items():
        side=unseen if name=='test_unseen_tool' else seen
        for row in records:
            for call in reference_trace(row):
                if call['tool_name'] not in side or (call['tool_name'],call['api_name']) not in allowed:
                    raise ValueError(f"Reference tool/API outside the split catalog: query_id={row['query_id']}")
    out.mkdir(parents=True,exist_ok=True)
    for name,records in outputs.items():
        (out/(name+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    for filename in ('available_apis.json','tool_split.json'):
        (out/filename).write_bytes((split_dir/filename).read_bytes())
    provenance={'reference_source':str(records_path.resolve()),
        'reference_sha256':hashlib.sha256(records_path.read_bytes()).hexdigest(),
        'split_source':str(split_dir.resolve()),'counts':{k:len(v) for k,v in outputs.items()},
        'warning':'Historical split membership preserved; functional pairing/Table I consistency still require review'}
    (out/'reference_import_manifest.json').write_text(json.dumps(provenance,indent=2))
    return outputs
