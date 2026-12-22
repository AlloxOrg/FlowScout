"""Provider-aware replay of attributable historical observations.

The bundled snapshot is the default; STABLETOOLBENCH_REPLAY_FILE overrides it. It never
falls back to ambiguous flat caches or manufactures responses on a miss.
"""
from functools import lru_cache
import json
from pathlib import Path
import hashlib


@lru_cache(maxsize=4)
def load_snapshot(path, size, modified):
    index = {}; keys = set()
    for line in Path(path).read_text().split('\n'):
        if not line.strip(): continue
        row = json.loads(line)
        if not row.get('source') or not isinstance(row.get('params'), dict) or 'result' not in row:
            raise ValueError('Recorded replay entry lacks provenance, arguments or response')
        pair = (row['tool_name'], row['api_name'])
        key = (*pair, json.dumps(row['params'], sort_keys=True, allow_nan=False))
        if key in keys: raise ValueError('Duplicate invocation in recorded replay snapshot')
        keys.add(key); index.setdefault(pair, []).append((row['params'], row['result']))
    return index


def entries(path, spec):
    path = Path(path).resolve(); stat = path.stat()
    return iter(load_snapshot(str(path), stat.st_size, stat.st_mtime_ns).get((spec['tool_name'], spec['api_name']), []))


def coverage(path, splits):
    """Check exact reference-call coverage, without invoking tools or claiming answer quality."""
    from src.evaluation.records import reference_trace
    path = Path(path).resolve()
    stat = path.stat()
    index = load_snapshot(str(path), stat.st_size, stat.st_mtime_ns)
    keys = {(tool, api, json.dumps(params, sort_keys=True, allow_nan=False))
            for (tool, api), rows in index.items() for params, _ in rows}
    result = {}
    for name, rows in splits.items():
        total_calls = missing_calls = 0
        missing_ids = []
        for row in rows:
            calls = reference_trace(row)
            missing = sum((c['tool_name'], c['api_name'], json.dumps(c['params'], sort_keys=True, allow_nan=False))
                          not in keys for c in calls)
            total_calls += len(calls)
            missing_calls += missing
            if missing: missing_ids.append(row['query_id'])
        result[name] = {'records': len(rows), 'reference_calls': total_calls,
            'missing_calls': missing_calls, 'fully_covered_records': len(rows) - len(missing_ids),
            'incomplete_query_ids': missing_ids}
    return {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'splits': result,
            'all_reference_calls_present': all(r['missing_calls'] == 0 for r in result.values()),
            'scope': 'Reference-call coverage only; generated workflows may invoke different arguments'}
