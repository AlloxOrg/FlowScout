"""Query isolation adapted from WorkflowGeneration's split_integrity.py.

Different IDs cannot make the same normalized question independent.
"""
import json
import copy
import unicodedata
from pathlib import Path

SPLITS = ('opt', 'dev', 'test_seen_query', 'test_unseen_tool')


def normalize_query(query):
    return ' '.join(unicodedata.normalize('NFKC', query).casefold().split())


def load_splits(directory):
    return {name: [json.loads(line) for line in (Path(directory)/(name+'.jsonl')).read_text().split('\n')
                   if line.strip()] for name in SPLITS}


def with_split_counts(metadata, splits, catalog):
    """Describe the current files while retaining the source's historical statistics."""
    result = copy.deepcopy(metadata)
    if result.get('stats') and 'historical_stats' not in result:
        result['historical_stats'] = copy.deepcopy(result['stats'])
    if 'seen_split_ratio' in result:
        result.setdefault('historical_seen_split_ratio', result.pop('seen_split_ratio'))
    counts = {name: len(rows) for name, rows in splits.items()}
    seen, unseen = set(result['seen_tools']), set(result['unseen_tools'])
    if seen & unseen:
        raise ValueError('Seen/unseen tool whitelists overlap')
    apis = {(a['tool_name'], a['api_name']) for a in catalog}
    if len(apis) != len(catalog):
        raise ValueError('Duplicate tool/API in catalog')
    seen_apis = sum(tool in seen for tool, _ in apis)
    unseen_apis = sum(tool in unseen for tool, _ in apis)
    result['split_sizes'] = counts
    result['stats'] = {'split_sizes': counts, 'total_queries': sum(counts.values()),
        'total_tools': len(seen | unseen), 'n_seen_tools': len(seen), 'n_unseen_tools': len(unseen),
        'seen_api': seen_apis, 'unseen_api': unseen_apis, 'total_usable_api': seen_apis + unseen_apis}
    result['test_seen_equals_unseen'] = counts.get('test_seen_query') == counts.get('test_unseen_tool')
    return result


def validate_splits(splits):
    ids, texts = {}, {}
    for name, rows in splits.items():
        if not rows:
            raise ValueError(f'Empty split: {name}')
        for row in rows:
            qid, key = str(row['query_id']), normalize_query(row['query'])
            if qid in ids:
                raise ValueError(f'Duplicate query ID across splits: {qid} ({ids[qid]}, {name})')
            if not key:
                raise ValueError(f'Empty query: {qid}')
            if key in texts and (texts[key] != name or name in ('opt', 'dev')):
                raise ValueError(f'Duplicate normalized query text: {qid} ({texts[key]}, {name})')
            ids[qid], texts[key] = name, name
    return {name: len(rows) for name, rows in splits.items()}
