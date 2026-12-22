#!/usr/bin/env python3
"""Run reconstructed ReAct/history-ReAct/PM4Py/All-Agent on the common protocol.

AFlow uses baselines/AFlow/run_toolbench.py to preserve its upstream search.
"""
import argparse
import json
from pathlib import Path
import shlex
import sys
import time
import os

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.baselines.common import read_records, load_environment, execute_dataset, evaluate_predictions, selected_test_records
from src.evaluation.split_integrity import load_splits, validate_splits
from src.baselines.react import ReAct
from src.baselines.pm4py_baseline import PM4PyBaseline
from src.baselines.all_agent import AgentTransport, AllAgent


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('baseline',choices=['react','history-react','pm4py','all-agent'])
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--side',choices=['seen','unseen'],default='seen')
    ap.add_argument('--workflow-llm',default='gpt-4o-mini')
    ap.add_argument('--optimizer-llm',default='gpt-4o')
    ap.add_argument('--judge-llm',default='gpt-5.4')
    ap.add_argument('--rounds',type=int,default=30)
    ap.add_argument('--max-steps',type=int,default=6)
    ap.add_argument('--temperature',type=float,default=0)
    ap.add_argument('--test-file',type=Path,help='Exact held-out subset for a frozen stability selection')
    ap.add_argument('--all-agent-backend',choices=['workflowgeneration','simple'],default='workflowgeneration')
    ap.add_argument('--pm4py-policy',choices=['inductive','source-alpha'],default='inductive')
    ap.add_argument('--workflow',type=Path,help='Frozen All-Agent workflow for transfer/stability')
    agent=ap.add_mutually_exclusive_group()
    agent.add_argument('--agent-command',help='External bridge argv, JSON stdin/stdout; shell is not used')
    agent.add_argument('--agent-transport',choices=['direct','codex'],default='direct')
    ap.add_argument('--codex-model',default='gpt-4o',help='Model for all Codex roles; host workflow LLM remains separate')
    ap.add_argument('--codex-bin',default='codex')
    args=ap.parse_args()
    if args.baseline!='all-agent' and (args.agent_command or args.agent_transport!='direct'):
        raise ValueError('Agent transports are available only for All-Agent')
    codex_info=None
    if args.agent_transport=='codex':
        from src.baselines.codex_bridge import inspect_cli, resolve_connection, _validate_connection
        codex_info=inspect_cli(args.codex_bin)
        resolved,connection=resolve_connection(args.codex_model)
        _validate_connection(connection)
        codex_info.update(configured_model=args.codex_model,resolved_model=resolved,
                          wire_api='responses',temperature=None,endpoint_compatibility='not tested')
        args.agent_command=shlex.join([sys.executable,str(ROOT/'scripts/codex_agent_bridge.py'),
            '--model',args.codex_model,'--codex-bin',args.codex_bin,
            '--artifact-dir',str((args.out/'codex').resolve())])
    if not 0<=args.temperature<=2: raise ValueError('Temperature must be in [0,2]')
    os.environ['FLOWSCOUT_EXECUTION_TEMPERATURE']=str(args.temperature)
    if args.rounds < 0 or args.max_steps < 1: raise ValueError("Invalid search/step budget")
    if args.out.exists() and any(args.out.iterdir()): raise ValueError('Choose an empty output directory')
    validate_splits(load_splits(args.data))
    opt=read_records(args.data/'opt.jsonl');dev=read_records(args.data/'dev.jsonl')
    test=selected_test_records(args.data,args.side,args.test_file)
    pools=[{str(r['query_id']) for r in rows} for rows in [opt,dev,test]]
    if any(pools[i]&pools[j] for i in range(3) for j in range(i)): raise ValueError('Splits overlap')
    train_env=load_environment(args.data,'seen');test_env=load_environment(args.data,args.side)
    args.out.mkdir(parents=True,exist_ok=True)
    manifest={'baseline':args.baseline,'implementation':'FlowScout ToolBench baseline runner',
              'workflow_llm':args.workflow_llm,'optimizer_llm':args.optimizer_llm,'judge_llm':args.judge_llm,
              'side':args.side,'rounds':args.rounds,'max_steps':args.max_steps,
              'temperature':args.temperature,'history_retrieval':'BM25 opt-only, exact query exclusion',
              'pm4py_policy':args.pm4py_policy,'all_agent_backend':args.all_agent_backend,
              'agent_backend':'codex-cli' if codex_info else 'external JSON bridge' if args.agent_command else 'LLM role agents',
              'codex':codex_info}
    (args.out/'run_manifest.json').write_text(json.dumps(manifest,indent=2))
    from src.llm.client import get_llm_client
    client=get_llm_client() if args.baseline!='pm4py' else None
    if args.baseline in ('react','history-react'):
        runner=ReAct(client,args.workflow_llm,history=opt if args.baseline=='history-react' else None,
                     max_steps=args.max_steps,temperature=args.temperature)
    elif args.baseline=='pm4py':
        if args.pm4py_policy=='source-alpha':
            from src.baselines.pm4py_baseline import AlphaVariantBaseline
            runner=AlphaVariantBaseline(opt,args.out/'model')
        else: runner=PM4PyBaseline(opt)
    else:
        if args.all_agent_backend=='workflowgeneration':
            from src.baselines.workflow_agents import WorkflowAgents, WorkflowAgentTransport
            implementation=WorkflowAgents
            transport=WorkflowAgentTransport(client,shlex.split(args.agent_command) if args.agent_command else None,args.out/'agents')
        else:
            implementation=AllAgent
            transport=AgentTransport(client,shlex.split(args.agent_command) if args.agent_command else None)
        if args.workflow:
            plan=json.loads(args.workflow.read_text())
        else:
            generation_started=time.monotonic()
            plan=implementation.mine(transport,opt,train_env,args.optimizer_llm)
            best_plan,best_val=None,-1
            for iteration in range(args.rounds+1):
                directory=args.out/f'round_{iteration}';directory.mkdir()
                current=implementation(transport,plan,args.workflow_llm)
                predictions=execute_dataset(current,opt,train_env)
                opt_scores=evaluate_predictions(opt,predictions,directory/'opt',args.judge_llm)
                val_scores=evaluate_predictions(dev,execute_dataset(current,dev,train_env),directory/'dev',args.judge_llm)
                val=(val_scores['TC']+val_scores['ES'])/2
                (directory/'workflow.json').write_text(json.dumps(plan,indent=2))
                if val>best_val:
                    best_plan,best_val=plan,val
                    (args.out/'optimized_workflow.json').write_text(json.dumps(best_plan,indent=2))
                if iteration<args.rounds:
                    plan=implementation.refine(transport,plan,{'scores':opt_scores,'records':opt,'executions':predictions},args.optimizer_llm)
            plan=best_plan
            (args.out/'selection.json').write_text(json.dumps({'dev_reward':best_val,
                'actual_candidates':args.rounds+1,'offline_generation_seconds':time.monotonic()-generation_started},indent=2))
        runner=implementation(transport,plan,args.workflow_llm)
    summary=evaluate_predictions(test,execute_dataset(runner,test,test_env),args.out/'test',args.judge_llm)
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
