"""Concrete PM4Py process-tree baseline with deterministic query argument binding.

This is a documented reconstruction, not the missing original experiment runner.
"""
import json
import re
from collections import Counter
from src.miner.process_mining import build_event_log, ACT_SEP
from src.miner.pm4py_tree import discover_process_tree, SEQ, AND, XOR, LOOP


class PM4PyBaseline:
    def __init__(self,history,noise_threshold=0.0,max_loop=3):
        self.tree=discover_process_tree(build_event_log(history),noise_threshold=noise_threshold)
        self.max_loop=max_loop
    def run(self,query,environment):
        trace=[]
        def relevance(node):
            if node.is_leaf:
                return len(set(re.findall(r'\w+',str(node.label).lower())) & set(re.findall(r'\w+',query.lower())))
            return max((relevance(c) for c in node.children),default=0)
        def walk(node):
            if node.is_leaf:
                if not node.label: return
                tool,api=node.label.split(ACT_SEP,1)
                spec=environment.index.get((tool,api),{})
                params={}
                for p in spec.get('required_parameters') or []:
                    name=p['name']
                    match=re.search(r'\b'+re.escape(name)+r'\s*(?:=|:|is)\s*["\']?([^,;\n"\']+)',query,re.I)
                    if match:
                        value=match.group(1).strip()
                        if str(p.get('type','')).upper() in ('NUMBER','INTEGER'):
                            try: value=float(value) if '.' in value else int(value)
                            except ValueError: pass
                        params[name]=value
                    elif p.get('default') not in (None,''):
                        params[name]=p['default']
                trace.append(environment.invoke({'tool_name':tool,'api_name':api,'params':params}))
            elif node.op in (SEQ,AND):
                for child in node.children: walk(child)
            elif node.op==XOR:
                if node.children: walk(max(node.children,key=relevance))
            elif node.op==LOOP and node.children:
                walk(node.children[0])
                for _ in range(self.max_loop-1):
                    if not trace or trace[-1]['result'].get('status')!='error': break
                    if len(node.children)>1: walk(node.children[1])
                    walk(node.children[0])
                if len(node.children)>2: walk(node.children[2])
        walk(self.tree)
        return {'final_answer':json.dumps([c['result'] for c in trace],ensure_ascii=False),'tool_call_trace':trace}


class AlphaVariantBaseline:
    """Historical WorkflowGeneration alpha/frequent-variant policy, Opt-only.

    Explicit alternate baseline: the frequent variant, not Petri-net enabling,
    drives execution. Kept separate from the process-tree execution policy.
    """
    def __init__(self,history,artifact_dir):
        import pm4py
        from pathlib import Path
        import pandas as pd
        log=build_event_log(history)
        counts=Counter(tuple(sequence) for sequence in log.sequences())
        if not counts: raise ValueError('Alpha baseline needs nonempty validated traces')
        self.variant=sorted(counts,key=lambda v:(-counts[v],-len(v),v))[0]
        frame=pm4py.format_dataframe(pd.DataFrame([
            {'case:concept:name':str(qid),'concept:name':activity,
             'time:timestamp':pd.Timestamp('2020-01-01')+pd.Timedelta(seconds=i)}
            for qid,sequence in log.traces for i,activity in enumerate(sequence)]),
            case_id='case:concept:name',activity_key='concept:name',timestamp_key='time:timestamp')
        net,initial,final=pm4py.discover_petri_net_alpha(frame)
        out=Path(artifact_dir);out.mkdir(parents=True,exist_ok=True)
        pm4py.write_pnml(net,initial,final,str(out/'alpha_petrinet.pnml'))
        (out/'variant.json').write_text(json.dumps({'variant':self.variant,'count':counts[self.variant],
             'training':'Opt-only validated traces','execution_policy':'most frequent variant with API defaults'}))
    def run(self,query,environment):
        trace=[]
        for activity in self.variant:
            tool,api=activity.split(ACT_SEP,1);spec=environment.index.get((tool,api),{})
            params={p['name']:p['default'] for p in spec.get('required_parameters',[])
                    if p.get('name') and p.get('default') is not None
                    and str(p['default']).strip().lower() not in ('','string','number','none','null','dd-mm-yyyy','yyyy-mm-dd')}
            trace.append(environment.invoke({'tool_name':tool,'api_name':api,'params':params}))
        return {'final_answer':json.dumps([c['result'] for c in trace],ensure_ascii=False),'tool_call_trace':trace}
