#!/usr/bin/env python3
"""Adapt upstream AFlow to full ToolBench records, then select on Dev and test.

Generated workflows remain LLM-only. TC is not applicable. No scores are prefilled.
"""
import argparse
import asyncio
import json
import os
import random
import time
import csv
from pathlib import Path
import sys

VENDOR=Path(__file__).resolve().parent
ROOT=VENDOR.parents[1]
sys.path.insert(0,str(VENDOR))
sys.path.append(str(ROOT))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--rounds',type=int,default=30,help='Optimization iterations after the initial workflow')
    ap.add_argument('--seed',type=int,default=20260518)
    ap.add_argument('--test-file',type=Path)
    ap.add_argument('--temperature',type=float,default=0)
    ap.add_argument('--optimizer-llm',default='gpt-4o')
    ap.add_argument('--workflow-llm',default='gpt-4o-mini')
    ap.add_argument('--judge-llm',default='gpt-5.4')
    ap.add_argument('--side',choices=['seen','unseen'],default='seen')
    ap.add_argument('--frozen-run',type=Path,help='Existing AFlow output root; reuse its Dev-selected workflow')
    args=ap.parse_args(); data=args.data.resolve();out=args.out.resolve()
    if args.rounds<0: raise ValueError('rounds must be nonnegative')
    if out.exists() and any(out.iterdir()): raise ValueError('Choose an empty output directory')
    from src.baselines.common import read_records, selected_test_records
    from src.evaluation.split_integrity import validate_splits
    records={s:read_records(data/(s+'.jsonl')) for s in ['opt','dev','test_seen_query','test_unseen_tool']}
    validate_splits(records)
    selected_records=selected_test_records(data,args.side,args.test_file)
    if not 0<=args.temperature<=2: raise ValueError('Temperature must be in [0,2]')
    ids=[{str(r['query_id']) for r in rows} for rows in records.values()]
    if any(ids[i]&ids[j] for i in range(4) for j in range(i)): raise ValueError('Splits overlap')
    from config.settings import model_connection,resolve_model
    from scripts.async_llm import LLMConfig
    def llm(name,temperature=0):
        connection=model_connection(resolve_model(name))
        return LLMConfig({'model':resolve_model(name),'key':connection['api_key'],
                          'base_url':connection['base_url'],'temperature':temperature})
    from scripts.optimizer import Optimizer
    from scripts.evaluator import Evaluator
    out.mkdir(parents=True)
    selection_file=out/'test_selection.jsonl'
    selection_file.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected_records))
    os.environ['FLOWSCOUT_TEST_FILE']=str(selection_file)
    import numpy as np
    random.seed(args.seed);np.random.seed(args.seed)
    (out/'run_manifest.json').write_text(json.dumps({
        'implementation':'vendored AFlow search with reconstructed ToolBench adapter and initial workflow',
        'data':str(data),'rounds':args.rounds,'seed':args.seed,'side':args.side,'temperature':args.temperature,
        'optimizer_llm':args.optimizer_llm,'workflow_llm':args.workflow_llm,'judge_llm':args.judge_llm,
        'frozen_run':str(args.frozen_run.resolve()) if args.frozen_run else None},indent=2))
    os.environ.update(FLOWSCOUT_DOMAIN_DIR=str(data),FLOWSCOUT_JUDGE=args.judge_llm,FLOWSCOUT_TOOL_SIDE='seen')
    work=(args.frozen_run.resolve() if args.frozen_run else out)
    os.chdir(work);sys.path.insert(0,str(work))
    root=work/'workspace/ToolBench/workflows'
    generation_started=time.monotonic()
    if not args.frozen_run:
        template=root/'template';template.mkdir(parents=True)
        (template/'operator.py').write_text('from scripts.operators import Custom, AnswerGenerate, ScEnsemble\n')
        descriptions={name:{'description':description,'interface':interface} for name,description,interface in [
            ('Custom','LLM operation with an instruction','custom(input: str, instruction: str) -> response dict'),
            ('AnswerGenerate','Generate an answer','answer_generate(input: str) -> answer dict'),
            ('ScEnsemble','Select a consistent answer','sc_ensemble(solutions: List[str]) -> response dict')]}
        (template/'operator.json').write_text(json.dumps(descriptions))
        initial=root/'round_1';initial.mkdir()
        (initial/'prompt.py').write_text('')
        (initial/'graph.py').write_text('''from scripts.async_llm import create_llm_instance
from scripts.operators import Custom
class Workflow:
    def __init__(self, name, llm_config, dataset):
        self.llm = create_llm_instance(llm_config)
        self.custom = Custom(self.llm)
    async def __call__(self, problem):
        result = await self.custom(input=problem, instruction="Answer the user query using the supplied tool documentation.")
        return result['response'], self.llm.get_usage_summary()['total_cost']
''')
        os.environ['FLOWSCOUT_EVAL_SPLIT']='opt'
        optimizer=Optimizer(dataset='ToolBench',question_type='qa',opt_llm_config=llm(args.optimizer_llm),
            exec_llm_config=llm(args.workflow_llm,args.temperature),operators=list(descriptions),sample=4,check_convergence=False,
            optimized_path='workspace',initial_round=1,max_rounds=args.rounds,validation_rounds=1)
        if args.rounds: optimizer.optimize('Graph')
        candidates=sorted(root.glob('round_*/graph.py'),key=lambda p:int(p.parent.name.split('_')[-1]))
        os.environ['FLOWSCOUT_EVAL_SPLIT']='dev'
        best,best_score=None,-1
        scores=[]
        for path in candidates:
            number=int(path.parent.name.split('_')[-1])
            graph=optimizer.graph_utils.load_graph(number,'workspace/ToolBench/workflows')
            log=out/'validation'/f'round_{number}';log.mkdir(parents=True)
            score,_,_=asyncio.run(Evaluator(str(log)).graph_evaluate('ToolBench',graph,
                {'dataset':'ToolBench','llm_config':llm(args.workflow_llm,args.temperature)},str(log)))
            scores.append({'round':number,'ES':score})
            if score>best_score: best,best_score=number,score
        (out/'selection.json').write_text(json.dumps({'round':best,'dev_ES':best_score,'candidates':scores,
            'actual_candidates':len(scores),'offline_generation_seconds':time.monotonic()-generation_started},indent=2))
    selected=json.loads((work/'selection.json').read_text())['round']
    from scripts.optimizer_utils.graph_utils import GraphUtils
    graph=GraphUtils('workspace/ToolBench').load_graph(selected,'workspace/ToolBench/workflows')
    os.environ['FLOWSCOUT_TOOL_SIDE']=args.side
    os.environ['FLOWSCOUT_EVAL_SPLIT']='test_seen_query' if args.side=='seen' else 'test_unseen_tool'
    log=out/'test';log.mkdir(parents=True)
    score,_,_=asyncio.run(Evaluator(str(log)).graph_evaluate('ToolBench',graph,
        {'dataset':'ToolBench','llm_config':llm(args.workflow_llm,args.temperature)},str(log),is_test=True))
    result_files=list(log.glob('*.csv'))
    if len(result_files)!=1: raise ValueError('Expected one held-out result file')
    with result_files[0].open() as stream: results=list(csv.DictReader(stream))
    (out/'summary.json').write_text(json.dumps({'baseline':'AFlow','implementation':'upstream optimizer with ToolBench I/O adapter',
        'selected_round':selected,'TC':None,'ES':score,'side':args.side,
        'mean_execution_seconds':sum(float(r['execution_seconds']) for r in results)/len(results),
        'workflow_llm':args.workflow_llm,'judge_llm':args.judge_llm},indent=2))


if __name__=='__main__': main()
