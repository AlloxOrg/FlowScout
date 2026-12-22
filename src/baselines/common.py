"""Shared fixed tool environment and evaluation, with no test-reference leakage."""
from __future__ import annotations
import json
import re
import time
from pathlib import Path
from src.evaluation.records import validate_records, invocation_key
from src.tools.ToolBench.stable_cache import _iter_cache_entries, _wrap_cached_value

AGENT_PROMPTS = Path(__file__).resolve().parents[2]/'prompts/all_agent_prompts.md'
AGENT_PROMPT_TITLES = {
    'workflowgeneration.miner': 'Workflow Miner',
    'workflowgeneration.executor': 'Workflow Executor',
    'workflowgeneration.optimizer': 'Workflow Optimizer',
    'workflowgeneration.miner_summary': 'Miner Evidence Summary',
    'simple.miner': 'Simple Backend: Miner',
    'simple.executor': 'Simple Backend: Executor',
    'simple.optimizer': 'Simple Backend: Optimizer',
    'codex.output': 'Codex Output Contract',
}


def read_agent_prompts(path=None):
    """Read literal fenced prompts from the single Markdown source."""
    text=Path(path or AGENT_PROMPTS).read_text(encoding='utf-8')
    markers=re.findall(r'^<!-- prompt: ([a-z_.]+) -->$',text,re.M)
    blocks=re.findall(r'^<!-- prompt: ([a-z_.]+) -->\n(`{4,})text\n(.*?)^\2$',text,re.M|re.S)
    if not markers or len(markers)!=len(set(markers)) or [key for key,_,_ in blocks]!=markers:
        raise ValueError('Missing, duplicate or malformed All-Agent prompt sections')
    if any(key not in AGENT_PROMPT_TITLES or not body.strip() for key,_,body in blocks):
        raise ValueError('Unknown or empty All-Agent prompt section')
    return {key:body for key,_,body in blocks}


def agent_prompt(key):
    prompts=read_agent_prompts()
    if key not in prompts:raise ValueError('Missing All-Agent prompt: '+key)
    return prompts[key]


def read_records(path):
    rows=[json.loads(x) for x in Path(path).read_text().split('\n') if x.strip()]
    validate_records(rows)
    return rows


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))


def json_reply(client, messages, model, temperature=0, max_tokens=4096):
    text=client.chat(messages,model=model,temperature=temperature,max_tokens=max_tokens).strip()
    if text.startswith('```'):
        text=text.split('\n',1)[1].rsplit('```',1)[0]
    value=json.loads(text)
    if not isinstance(value,dict): raise ValueError('Expected a JSON object')
    return value


class ToolEnvironment:
    """Local response replay, exact arguments only. Cache misses are errors, not mocks."""
    def __init__(self,catalog):
        self.catalog=list(catalog)
        self.index={(a['tool_name'],a['api_name']):a for a in catalog}
        if len(self.index)!=len(self.catalog): raise ValueError('Duplicate tool/API in catalog')
    def invoke(self,action):
        tool,api=action.get('tool_name'),action.get('api_name')
        params=action.get('params')
        trace={'tool_name':tool,'api_name':api,'params':params}
        spec=self.index.get((tool,api))
        if spec is None or not isinstance(params,dict):
            return dict(trace,result={'status':'error','error':'unknown_tool_or_invalid_arguments'})
        wanted=invocation_key(trace)
        for cached_params,value in _iter_cache_entries(spec):
            if invocation_key(dict(trace,params=cached_params))==wanted:
                cached=_wrap_cached_value(value)
                return dict(trace,result={'status':'error' if cached.get('error') else 'stable_cache_ok',
                                          'match_tier':'exact','response':cached.get('response'),'error':cached.get('error')})
        return dict(trace,result={'status':'error','error':'exact_cache_miss'})
    def documentation(self):
        return [{k:a.get(k) for k in ('tool_name','api_name','api_description','required_parameters','optional_parameters')}
                for a in self.catalog]


def load_environment(domain_dir,side):
    catalog=json.loads((domain_dir/'available_apis.json').read_text())
    split=json.loads((domain_dir/'tool_split.json').read_text())
    names=set(split['seen_tools' if side=='seen' else 'unseen_tools'])
    return ToolEnvironment([a for a in catalog if a['tool_name'] in names])


def selected_test_records(domain_dir, side, selection=None):
    rows=read_records(domain_dir/('test_seen_query.jsonl' if side=='seen' else 'test_unseen_tool.jsonl'))
    if selection is None: return rows
    selected=read_records(selection); indexed={str(r['query_id']):r for r in rows}
    if any(indexed.get(str(r['query_id']))!=r for r in selected):
        raise ValueError('Selected test records must match the original split exactly')
    return selected


def evaluate_predictions(records,predictions,out,judge='gpt-5.4',report_tc=True):
    from src.evaluation.toolbench_adapter import run_evaluation
    write_jsonl(out/'samples.jsonl',records)
    write_jsonl(out/'predictions.jsonl',predictions)
    run_evaluation(out/'samples.jsonl',out/'predictions.jsonl',out,judge_llm=judge)
    scored=[json.loads(x) for x in (out/'eval_results.jsonl').read_text().split('\n') if x.strip()]
    if any(r.get('answer_score') is None for r in scored):
        raise RuntimeError('Judge unavailable; refusing partial-set scores')
    if not report_tc:
        for r in scored:
            r['tool_score']=None; r['tool_correctness']={'applicable':False,'reason':'LLM-only workflow'}
        write_jsonl(out/'eval_results.jsonl',scored)
    summary={'n':len(scored),'TC':sum(r['tool_score'] for r in scored)/len(scored) if report_tc else None,
             'ES':sum(r['answer_score'] for r in scored)/len(scored),
             'mean_execution_seconds':sum(r.get('elapsed_seconds',0) for r in predictions)/len(predictions)}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    return summary


def execute_dataset(runner,records,environment):
    results=[]
    for row in records:
        start=time.monotonic()
        # Only query and tool documentation are supplied to the runtime agent.
        payload=runner.run(row['query'],environment)
        results.append({'query_id':row['query_id'],**payload,'elapsed_seconds':time.monotonic()-start})
    return results
