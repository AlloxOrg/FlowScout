#!/usr/bin/env python3
"""Run one missing-history replicate with unchanged scoring references."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True);ap.add_argument('--mask',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--rounds',type=int,default=30);ap.add_argument('--judge',default='gpt-5.4')
    args=ap.parse_args()
    from src.baselines.common import read_records
    from src.evaluation.split_integrity import load_splits,validate_splits
    from src.miner.process_mining import build_event_log
    from src.miner.pm4py_tree import build_initial_workflow_from_tree
    from src.optimizer.runtime import save_workflow_artifacts
    validate_splits(load_splits(args.data))
    records=read_records(args.data/'opt.jsonl');mask=json.loads(args.mask.read_text())
    from src.experiments.missing_history import build_masks
    expected=build_masks(records,args.seed,rates=sorted({0.,mask['rate']}))[mask['rate']]
    if mask!=expected: raise ValueError('Mask differs from the declared seeded trace-deletion protocol')
    views={str(r['query_id']):r for r in mask['records']}
    if set(views)!={str(r['query_id']) for r in records}: raise ValueError('Mask does not match Opt IDs')
    for record in records:
        view=views[str(record['query_id'])]
        if view['query']!=record['query']: raise ValueError('Mask query mismatch')
    # Treat the mask as mining input only. The original records are never edited.
    mining=[{**r,'reference_trace':views[str(r['query_id'])]['mining_trace']} for r in records]
    graph=build_initial_workflow_from_tree(build_event_log(mining))
    args.out.mkdir(parents=True,exist_ok=True)
    initial=args.out/'initial_workflow.json'
    save_workflow_artifacts(graph,initial,args.out/'initial_workflow.md',title='Missing-history initialization')
    command=[sys.executable,str(ROOT/'main.py'),str(args.data/'opt.jsonl'),'-m','optimize','-d','toolbench',
        '-w',str(initial),'-o',str(args.out/'search'),'-r',str(args.rounds),'-B','0','--seed',str(args.seed),
        '--dev-file',str(args.data/'dev.jsonl'),'--tool-whitelist',str(args.data/'tool_split.json')+':train',
        '--workflow-llm','gpt-4o-mini','--mcts-llm','gpt-4o','--judge-llm',args.judge]
    subprocess.run(command,cwd=ROOT,check=True)
    workflows=list((args.out/'search').rglob('optimized_workflow.json'))
    if len(workflows)!=1: raise ValueError('Expected one selected workflow')
    subprocess.run([sys.executable,str(ROOT/'main.py'),str(args.data/'test_seen_query.jsonl'),'-m','run','-d','toolbench',
        '-w',str(workflows[0]),'-o',str(args.out/'test'),'--tool-whitelist',str(args.data/'tool_split.json')+':train',
        '--workflow-llm','gpt-4o-mini','--judge-llm',args.judge],cwd=ROOT,check=True)


if __name__=='__main__': main()
