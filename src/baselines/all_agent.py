"""Three-agent reconstruction; optionally delegates to an external Codex bridge.

The bridge reads one JSON request on stdin and writes one JSON result on stdout.
No original Codex prompts/source were available; manifests record this distinction.
"""
import json
import os
import subprocess
import networkx as nx
from src.baselines.common import json_reply, agent_prompt


def structure_key(payload):
    nodes={nid:{'executor_kind':n['executor_kind'],'node_role':n['node_role'],
                'capability_hint':(n.get('config',{}).get('tool_params') or {}).get('capability_hint')}
           for nid,n in payload['nodes'].items()}
    return json.dumps({'nodes':nodes,'edges':sorted(payload['edges'],key=lambda e:(e['source'],e['target'])),
                       'control_blocks':payload.get('control_blocks',{})},sort_keys=True)


def validate_plan(plan):
    steps=plan.get('steps')
    if not isinstance(steps,list) or not steps: raise ValueError('Agent workflow needs steps')
    ids=[s.get('id') for s in steps]
    if not all(isinstance(i,str) and i for i in ids) or len(set(ids))!=len(ids):
        raise ValueError('Step IDs must be nonempty and unique')
    graph=nx.DiGraph(); graph.add_nodes_from(ids)
    for step in steps:
        if step.get('kind') not in ('tool','llm') or not step.get('instruction'):
            raise ValueError('Each step requires kind and instruction')
        for parent in step.get('depends_on',[]):
            if parent not in graph: raise ValueError('Unknown dependency')
            graph.add_edge(parent,step['id'])
    if not nx.is_directed_acyclic_graph(graph): raise ValueError('Agent workflow contains a cycle')
    sinks=[i for i in graph if graph.out_degree(i)==0]
    if len(sinks)!=1 or next(s for s in steps if s['id']==sinks[0])['kind']!='llm':
        raise ValueError('Require a single terminal LLM synthesis step')
    return graph


class AgentTransport:
    def __init__(self,client=None,command=None):
        self.client,self.command=client,command
    def request_external(self,request):
        result=subprocess.run(self.command,input=json.dumps(request,ensure_ascii=False),text=True,
                              capture_output=True,timeout=1800)
        if result.returncode:
            raise RuntimeError(f'Agent bridge failed (exit {result.returncode}): {result.stderr[-4000:]}')
        reply=json.loads(result.stdout)
        if not isinstance(reply,dict): raise ValueError('Agent bridge must return a JSON object')
        return reply
    def request(self,role,data,model):
        prompt=agent_prompt('simple.'+role)
        if self.command:
            return self.request_external({'role':role,'model':model,'instructions':prompt,'input':data})
        return json_reply(self.client,[{'role':'system','content':prompt},
                          {'role':'user','content':json.dumps(data,ensure_ascii=False)}],model,
                          temperature=float(os.environ.get('FLOWSCOUT_EXECUTION_TEMPERATURE','0')) if role=='executor' else 0)


class AllAgent:
    def __init__(self,transport,plan,model='gpt-4o-mini'):
        self.transport,self.plan,self.model=transport,plan,model
        self.graph=validate_plan(plan)
    @classmethod
    def mine(cls,transport,history,environment,model='gpt-4o'):
        plan=transport.request('miner',{'historical_records':history,'tools':environment.documentation()},model)
        validate_plan(plan); return plan
    @classmethod
    def refine(cls,transport,plan,feedback,model='gpt-4o'):
        revised=transport.request('optimizer',{'workflow':plan,'optimization_feedback':feedback},model)
        validate_plan(revised); return revised
    def run(self,query,environment):
        done={}; trace=[]
        for _ in range(len(self.plan['steps'])):
            ready=[s for s in self.plan['steps'] if s['id'] not in done and all(p in done for p in s.get('depends_on',[]))]
            reply=self.transport.request('executor',{'query':query,'ready_steps':ready,'prior_outputs':done,
                'tools':environment.documentation()},self.model)
            step=next((s for s in ready if s['id']==reply.get('step_id')),None)
            if step is None: raise ValueError('Executor agent selected a non-ready step')
            if step['kind']=='tool':
                result=environment.invoke(reply.get('action') or {});trace.append(result)
                done[step['id']]=result
            else:
                if not isinstance(reply.get('output'),str): raise ValueError('LLM step needs output text')
                done[step['id']]=reply['output']
        sink=next(n for n in self.graph if self.graph.out_degree(n)==0)
        return {'final_answer':done[sink],'tool_call_trace':trace,'node_observations':done}
