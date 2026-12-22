"""WFGraph role-agent adapter based on recovered WorkflowGeneration prompts.

The source is GPT-backed, not evidence of an original Codex run. Changes: verified
histories, Opt-only feedback, paper metrics and current compiled runtime.
"""
import json
import os
from pathlib import Path
from src.baselines.all_agent import AgentTransport
from src.baselines.common import json_reply, agent_prompt
from src.executor.compiler import compile_workflow
from src.optimizer.refinement_plan import validate_executable
from src.workflow.wf_graph import WFGraph
from src.evaluation.records import reference_trace,reference_answer
from src.evaluation.feedback import compact_prediction

class WorkflowAgentTransport(AgentTransport):
    def __init__(self, client=None, command=None, artifact_dir=None):
        super().__init__(client, command)
        self.artifact_dir=Path(artifact_dir) if artifact_dir else None
        self.counter=0

    def request(self, role, data, model):
        prompt=agent_prompt('workflowgeneration.'+role)
        request={'role':role,'model':model,'instructions':prompt,'input':data}
        self.counter+=1
        path=None
        if self.artifact_dir:
            self.artifact_dir.mkdir(parents=True,exist_ok=True)
            path=self.artifact_dir/f'{self.counter:06d}_{role}'
            path.with_suffix('.request.json').write_text(json.dumps(request,ensure_ascii=False,indent=2))
        if self.command:
            reply=self.request_external(request)
        else:
            reply=json_reply(self.client,[{'role':'system','content':prompt},
                              {'role':'user','content':json.dumps(data,ensure_ascii=False)}],model,
                             temperature=float(os.environ.get('FLOWSCOUT_EXECUTION_TEMPERATURE','0')) if role=='executor' else 0,
                             max_tokens=256 if role=='executor' else 1600 if role=='miner_summary' else 12000)
        if path: path.with_suffix('.response.json').write_text(json.dumps(reply,ensure_ascii=False,indent=2))
        return reply


def validate_agent_graph(payload):
    graph=WFGraph.from_dict(payload.get('workflow',payload))
    validate_executable(graph)
    if not 3<=len(graph.nodes)<=64: raise ValueError('Agent graph must contain 3..64 nodes')
    for node in graph.nodes.values():
        if node.executor_kind not in ('llm','tool','control','boundary'):
            raise ValueError('Unsupported agent executor kind')
        for key in node.config.get('input_vars') or []:
            if key.startswith('_gt_') or key in ('reference_answer','reference_trace','relevant_apis','required_call_order'):
                raise ValueError('Agent graph requests ground-truth runtime input')
    if 'Synthesizer' not in graph.nodes: raise ValueError('Agent graph needs a final Synthesizer')
    return graph.to_dict()


class WorkflowAgents:
    def __init__(self,transport,plan,model='gpt-4o-mini',artifact_dir=None):
        self.transport,self.model=transport,model
        self.plan=validate_agent_graph(plan)
        self.program=compile_workflow(WFGraph.from_dict(self.plan),artifact_dir)

    @staticmethod
    def request_graph(transport,role,payload,model,validator=None):
        for attempt in range(2):
            try:
                reply=transport.request(role,payload,model)
                graph=validate_agent_graph(reply)
                if validator:validator(graph,reply)
                return graph
            except (ValueError,KeyError,TypeError) as exc:
                if attempt:raise
                payload={**payload,'validation_error':str(exc),
                         'repair_instruction':'Return a complete valid workflow satisfying the original evidence policy.'}

    @classmethod
    def mine(cls,transport,history,environment,model='gpt-4o'):
        batches=[];current=[];size=0
        for row in history:
            item={k:row.get(k) for k in ('query_id','query','reference_provenance')}
            item.update(reference_trace=reference_trace(row),reference_answer=reference_answer(row))
            length=len(json.dumps(item,ensure_ascii=False))
            if current and size+length>24000: batches.append(current);current=[];size=0
            current.append(item);size+=length
        if current: batches.append(current)
        summaries=[transport.request('miner_summary',{'records':batch},model) for batch in batches]
        return cls.request_graph(transport,'miner',{'mined_pattern_summaries':summaries,
            'total_record_count':len(history),'available_api_count':len(environment.catalog),
            'tool_scope':'Generic capability slots; full tool documentation is available during runtime retrieval.'},model)

    @classmethod
    def refine(cls,transport,plan,feedback,model='gpt-4o'):
        examples=[{'query_id':r['query_id'],'query':r['query'],
                   'reference_trace':reference_trace(r),'reference_answer':reference_answer(r),
                   'produced':compact_prediction(p)} for r,p in zip(feedback['records'],feedback['executions'])]
        payload={'candidate_workflow':plan,'optimization_feedback':{'scores':feedback['scores'],
                                                                  'execution_feedback':examples[:8]}}
        from src.baselines.all_agent import structure_key
        available={str(e['query_id']) for e in examples[:8]}
        def check(revised,reply):
            cited={str(x) for x in reply.get('evidence_query_ids',[])}
            if structure_key(plan)!=structure_key(revised) and (len(cited)<2 or not cited<=available):
                raise ValueError('Structural refinement requires two actual Opt evidence IDs')
        return cls.request_graph(transport,'optimizer',payload,model,check)

    def run(self,query,environment):
        from src.nodes.definitions.tool_specs import set_domain_api_catalog, register_toolbench_api_specs
        set_domain_api_catalog(environment.catalog);register_toolbench_api_specs(environment.catalog)
        def select(ready,nodes,context):
            visible={k:v for k,v in context.items() if k=='query' or k in ('subtasks','sub_task_results') or k.endswith('_result')}
            descriptions={nid:{'executor_kind':nodes[nid].executor_kind,'node_role':nodes[nid].node_role,
                               'config':nodes[nid].config} for nid in ready}
            reply=self.transport.request('executor',{'ready_nodes':ready,'node_descriptions':descriptions,
                'query_context':visible},self.model)
            selected=reply.get('next_node')
            if selected not in ready: raise ValueError('Executor agent selected a non-ready node')
            context.setdefault('_execution_agent_trace',[]).append({'ready':list(ready),'selected':selected})
            return selected
        result=self.program.execute({'query':query,'available_apis':environment.catalog},
            strategy_params={'workflow_llm_model':self.model},node_selector=select)
        return {'final_answer':result.context.get('synthesized',''),
                'tool_call_trace':result.context.get('_tool_call_trace',[]),
                'node_observations':result.context.get('_node_observations',[]),
                'execution_agent_trace':result.context.get('_execution_agent_trace',[]),
                'compiled_workflow_sha256':self.program.fingerprint}
