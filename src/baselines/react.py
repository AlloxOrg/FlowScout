"""Reconstructed ReAct and historical-demonstration ReAct ToolBench adapters."""
import json
import math
import re
from collections import Counter
from src.baselines.common import json_reply
from src.evaluation.records import reference_trace, reference_answer, validate_records
from src.evaluation.split_integrity import normalize_query


def retrieve(query,history,k=3):
    """Opt-only BM25 (k1=1.5, b=.75), adapted from WorkflowGeneration.

    Excludes identical normalized query text; ties keep source record order.
    """
    def terms(s): return Counter(re.findall(r'[a-z0-9]+',normalize_query(s)))
    docs=[terms(r['query']) for r in history]; q=terms(query)
    df=Counter(w for doc in docs for w in doc)
    average=sum(sum(d.values()) for d in docs)/max(len(docs),1)
    scored=[]
    for i,doc in enumerate(docs):
        if normalize_query(history[i]['query'])==normalize_query(query): continue
        score=sum(math.log(1+(len(docs)-df[w]+.5)/(df[w]+.5))*doc[w]*2.5/
                  (doc[w]+1.5*(.25+.75*sum(doc.values())/max(average,1))) for w in q if doc[w])
        scored.append((-score,i))
    return [history[i] for _,i in sorted(scored)[:k]]


class ReAct:
    def __init__(self,client,model='gpt-4o-mini',history=None,max_steps=6,demonstrations=3,
                 temperature=0,shortlist_k=20):
        self.client,self.model=client,model
        self.history=history or []
        if self.history: validate_records(self.history)
        self.max_steps,self.demonstrations=max_steps,demonstrations
        self.temperature,self.shortlist_k=temperature,shortlist_k
    def run(self,query,environment):
        system=('Solve the query by alternating tool actions and observations. Return JSON only: '
                '{"action":{"tool_name":"...","api_name":"...","params":{...}}} '
                'or {"final_answer":"..."}. Choose only documented APIs; never invent observations.')
        messages=[{'role':'system','content':system}]
        if self.history:
            demos=[{'query':r['query'],'validated_calls':reference_trace(r),'reference_answer':reference_answer(r)}
                   for r in retrieve(query,self.history,self.demonstrations)]
            messages.append({'role':'user','content':'Historical demonstrations (not the current task):\n'+json.dumps(demos,ensure_ascii=False)})
        docs=environment.documentation()
        tokens=set(re.findall(r'\w+',query.lower()))
        docs=sorted(docs,key=lambda d:-len(tokens & set(re.findall(r'\w+',json.dumps(d,ensure_ascii=False).lower()))))[:self.shortlist_k]
        allowed={(d['tool_name'],d['api_name']) for d in docs}
        messages.append({'role':'user','content':json.dumps({'query':query,'available_tools':docs},ensure_ascii=False)})
        trace=[]
        for _ in range(self.max_steps):
            reply=json_reply(self.client,messages,self.model,self.temperature,max_tokens=700)
            messages.append({'role':'assistant','content':json.dumps(reply,ensure_ascii=False)})
            if isinstance(reply.get('final_answer'),str):
                return {'final_answer':reply['final_answer'],'tool_call_trace':trace}
            action=reply.get('action') or {}
            if (action.get('tool_name'),action.get('api_name')) not in allowed:
                messages.append({'role':'user','content':'Action rejected: choose a tool/API from the allowed shortlist.'})
                continue
            result=environment.invoke(action)
            trace.append(result)
            messages.append({'role':'user','content':'Tool observation: '+json.dumps(result,ensure_ascii=False)})
        messages.append({'role':'user','content':'Action budget exhausted. Return JSON final_answer using only the observed results.'})
        reply=json_reply(self.client,messages,self.model,self.temperature,max_tokens=700)
        return {'final_answer':reply.get('final_answer',''),'tool_call_trace':trace,
                'exec_error':not isinstance(reply.get('final_answer'),str)}
