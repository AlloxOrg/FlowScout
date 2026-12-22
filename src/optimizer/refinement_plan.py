"""Atomic multi-edit refinement plans proposed from optimization feedback only."""
from __future__ import annotations
import copy
import hashlib
import json
from collections import Counter, defaultdict
import networkx as nx
from src.nodes.base_node import control_block_from_dict
from src.workflow.graph_validation import validate_workflow_format
from src.workflow.topology_templates import _get_node_spec, _node_type_info

SCHEMA = '''Return ONLY JSON {"reason":"...","edits":[...]} with 1–8 focused edits.
Never return the entire workflow, template table, or unchanged configurations.
Keep the reason short and include only changed config fields. Supported edits:
{"op":"add_node","id":"new_id","template":"reasoner|extractor|verifier|llm|tool_retrieval|if_else|variable_aggregator","config":{...}}
{"op":"replace_node","id":"existing_id","template":"...","config":{...}}
{"op":"update_node","id":"existing_id","config":{"system_prompt":"...","prompt_template":"..."}}
{"op":"remove_node","id":"..."}
{"op":"add_edge","source":"...","target":"...","kind":"normal|branch|parallel|loop","route":"..."}
{"op":"remove_edge","source":"...","target":"..."}
{"op":"set_control_block","id":"...","block":{"kind":"retry|parallel|conditional|multi_branch", ...}}
{"op":"remove_control_block","id":"..."}
Apply edits in order as ONE candidate. Keep boundary nodes, a query-to-answer path,
and valid control blocks. Tool nodes use tool_retrieval, never fixed provider IDs.
Prompts must generalize, not copy historical answers. Preserve input_vars/output_vars contracts.
Existing nodes must keep their input_vars and output_vars exactly, including tool_result.
For tool_retrieval nodes refine capability_hint; system_prompt/prompt_template are LLM-only fields.
Retry loops require a retry control block with positive max_retries; all other edges are acyclic.
The workflow may use shared_node_configs_v1: nodes[id] references node_templates.
Copy that template, shallow-merge the node's config overrides, remove any listed
remove_config_keys, and apply other node overrides. The node name defaults to id.
Edges are [source,target,kind?,route?,meta?], with defaults normal, empty route, {}.
All nodes, control blocks, configurations and edges are present. Edit the original
node IDs using the schema above; never edit the shared template table itself.
Shared keys such as n0 or n7 are serialization references, NOT edit template names.
For add_node/replace_node use a named edit template from the list above.
'''


def validate_executable(graph):
    issues=validate_workflow_format(graph)
    ids=set(graph.nodes)
    for block in graph.control_blocks.values():
        body=block.to_dict()
        refs=set(body.get('members') or [])|{body.get('entry')}
        for key in ('body','success_exit','fail_exit','join'):
            if body.get(key): refs.add(body[key])
        branches=body.get('branches') or []
        refs.update(branches.values() if isinstance(branches,dict) else branches)
        if not refs<=ids: issues.append(f'Control block {block.id} has missing node references')
        if body['kind']=='retry' and (not isinstance(body.get('max_retries'),int) or body['max_retries']<1):
            issues.append('Retry limits must be positive integers')
    normal=nx.DiGraph();normal.add_nodes_from(ids)
    for edge in graph.edges:
        if edge.kind!='loop': normal.add_edge(edge.source,edge.target)
        elif not any(b.kind=='retry' and edge.source in b.members and edge.target in b.members for b in graph.control_blocks.values()):
            issues.append('Loop edge must belong to a retry block')
    if not nx.is_directed_acyclic_graph(normal): issues.append('Cycle outside explicit retry edges')
    for node in graph.nodes.values():
        if node.executor_kind=='tool' and node.config.get('tool_name')!='tool_retrieval':
            issues.append('Paper workflow tools must be generic runtime-retrieval positions')
    if issues: raise ValueError('; '.join(issues))


def node_template(name):
    from src.nodes.definitions.llm_specs import LLM_PROMPT_PRESETS
    if not isinstance(name, str) or not name:
        raise ValueError("Node template name is required")
    if name in LLM_PROMPT_PRESETS:
        return "llm", name, {**_get_node_spec("llm"), **copy.deepcopy(LLM_PROMPT_PRESETS[name])}
    if name == "verifier":
        return "llm", "verifier", {**_get_node_spec("llm"), "system_prompt": "Verify whether the task is complete from the observed results."}
    if name not in ('llm','tool_retrieval','if_else','variable_aggregator'):
        raise ValueError(f"Unknown edit template {name!r}; shared node references are not edit templates")
    cfg = _get_node_spec(name)
    if not cfg:
        raise ValueError(f"Unknown prompt/node template {name!r}")
    kind, role = _node_type_info(name)
    if kind not in ("llm", "tool", "control"):
        raise ValueError("Paper plan nodes must be LLM, tool, or control nodes")
    return kind, role, cfg


def apply_plan(parent,plan):
    edits=plan.get('edits')
    if not isinstance(edits,list) or not edits or len(edits)>32:
        raise ValueError('A refinement plan needs 1–32 edits')
    graph=parent.copy()
    for edit in edits:
        op=edit.get('op');nid=edit.get('id')
        if op in ('remove_node','replace_node','update_node'):
            if nid not in graph.nodes: raise ValueError(f'Unknown node {nid!r}')
            if graph.nodes[nid].executor_kind=='boundary': raise ValueError('Boundary nodes cannot be edited')
        if op in ('add_node','replace_node'):
            if op=='add_node' and nid in graph.nodes: raise ValueError('Node ID already exists')
            if not isinstance(nid,str) or not nid: raise ValueError('Node ID is required')
            kind,role,cfg=node_template(edit.get('template'))
            cfg={**copy.deepcopy(cfg),**copy.deepcopy(edit.get('config') or {})}
            graph.add_node(nid,kind,role,config=cfg,meta={'prompt_refined_count':1})
        elif op=='update_node':
            if graph.nodes[nid].executor_kind=='tool' and {'system_prompt','prompt_template'}&set(edit.get('config') or {}):
                raise ValueError('Tool-retrieval nodes use capability_hint, not LLM prompt fields; preserve their input/output contracts')
            graph.nodes[nid].config.update(copy.deepcopy(edit.get('config') or {}))
            graph.nodes[nid].meta['prompt_refined_count']=graph.nodes[nid].meta.get('prompt_refined_count',0)+1
        elif op=='remove_node': graph.remove_node(nid)
        elif op in ('add_edge','remove_edge'):
            source,target=edit.get('source'),edit.get('target')
            if source not in graph.nodes or target not in graph.nodes: raise ValueError('Edge endpoints must exist')
            if op=='add_edge':
                kind=edit.get('kind','normal')
                if kind not in ('normal','branch','parallel','loop'): raise ValueError('Invalid edge kind')
                graph.add_edge(source,target,kind=kind,route=edit.get('route',''))
            else:
                if not graph._g.has_edge(source,target): raise ValueError('Cannot remove missing edge')
                graph.remove_edge(source,target)
        elif op=='set_control_block':
            if not nid: raise ValueError('Control block ID required')
            graph.control_blocks[nid]=control_block_from_dict({**edit['block'],'id':nid})
        elif op=='remove_control_block':
            if nid not in graph.control_blocks: raise ValueError('Unknown control block')
            del graph.control_blocks[nid]
        else: raise ValueError(f'Unsupported edit {op!r}')
    for nid in parent.nodes.keys()&graph.nodes.keys():
        for field in ('input_vars','output_vars'):
            if graph.nodes[nid].config.get(field)!=parent.nodes[nid].config.get(field):
                raise ValueError(f'Cannot change {field} contract for {nid}; keep {parent.nodes[nid].config.get(field)!r}')
    graph.metadata['has_feedback_semantics']=any(e.kind=='loop' for e in graph.edges)
    validate_executable(graph)
    if graph.to_dict()==parent.to_dict(): raise ValueError('Refinement made no change')
    graph.metadata['refinement_plan']=copy.deepcopy(plan)
    return graph


def compact_workflow(graph):
    """Lossless prompt representation: share repeated configs and edge defaults."""
    full=graph.to_dict();templates={};groups=defaultdict(list);nodes={}
    for nid,node in full['nodes'].items():
        groups[(node['executor_kind'],node['node_role'],node['executor_type'])].append((nid,node))
    for group,members in groups.items():
        ref=f'n{len(templates)}';fields=defaultdict(Counter)
        for _,node in members:
            for key,value in node['config'].items():
                fields[key][json.dumps(value,sort_keys=True,ensure_ascii=False)]+=1
        shared={}
        for key,counts in fields.items():
            value,count=counts.most_common(1)[0]
            if count>1:shared[key]=json.loads(value)
        templates[ref]={'executor_kind':group[0],'node_role':group[1],
                        'executor_type':group[2],'meta':{},'config':shared}
        for nid,node in members:
            entry={'template':ref}
            if node.get('name')!=nid:entry['name']=node.get('name')
            if node['meta']:entry['meta']=copy.deepcopy(node['meta'])
            # JSON types matter: Python considers True == 1 == 1.0.
            overrides={k:copy.deepcopy(v) for k,v in node['config'].items() if k not in shared or
                json.dumps(shared[k],sort_keys=True,ensure_ascii=False)!=json.dumps(v,sort_keys=True,ensure_ascii=False)}
            removed=[k for k in shared if k not in node['config']]
            if overrides:entry['config']=overrides
            if removed:entry['remove_config_keys']=removed
            nodes[nid]=entry
    edges=[]
    for edge in full['edges']:
        values=[edge['source'],edge['target'],edge['kind'],edge['route'],copy.deepcopy(edge['meta'])]
        defaults={4:{},3:'',2:'normal'}
        while len(values)>2 and values[-1]==defaults[len(values)-1]:values.pop()
        edges.append(values)
    return {**{k:copy.deepcopy(v) for k,v in full.items() if k not in ('nodes','edges')},
        'format':'shared_node_configs_v1','node_templates':templates,'nodes':nodes,'edges':edges}


def propose_plan(parent,feedback,model,errors=None):
    from src.llm.client import get_llm_client
    from src.baselines.common import json_reply
    evidence={k:feedback.get(k) for k in ('metrics','optimization_examples','failure_summary','sample_fail_reasons')}
    return json_reply(get_llm_client(),[
        {'role':'system','content':'You refine tool-integrated workflow graphs from execution feedback. '+SCHEMA},
        {'role':'user','content':json.dumps({'workflow':compact_workflow(parent),'optimization_feedback':evidence,
                                            'previous_invalid_plans':errors or []},ensure_ascii=False,default=str,separators=(',',':'))}],model)


def plan_key(plan):
    return 'plan_'+hashlib.sha256(json.dumps(plan['edits'],sort_keys=True).encode()).hexdigest()[:20]
