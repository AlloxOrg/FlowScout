"""ToolBench I/O + paper ES adapter for upstream AFlow (no runtime tool calls)."""
import asyncio
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path: sys.path.append(str(ROOT))
from benchmarks.benchmark import BaseBenchmark
from src.baselines.common import load_environment
from src.evaluation.records import validate_records
from src.evaluation.toolbench_adapter import _judge_answer_effectiveness


class ToolBenchBenchmark(BaseBenchmark):
    async def run_evaluation(self,agent,va_list,max_concurrent_tasks=1):
        # Match the other runners' per-query latency measurement. A synchronous
        # judge must not delay another query's in-flight async execution timer.
        return await super().run_evaluation(agent,va_list,max_concurrent_tasks=1)
    async def load_data(self,specific_indices=None):
        rows=[json.loads(line) for line in Path(self.file_path).read_text().splitlines() if line.strip()]
        if specific_indices is not None:
            rows=[rows[i] for i in specific_indices if i < len(rows)]
        validate_records(rows)
        return rows
    def calculate_score(self,expected_output,prediction):
        if not isinstance(expected_output,dict): raise ValueError('ToolBench judge needs the full reference record')
        score,details=_judge_answer_effectiveness(expected_output,prediction,
            model=os.environ.get('FLOWSCOUT_JUDGE','gpt-5.4'))
        if score is None: raise RuntimeError('ToolBench judge unavailable')
        return score,details
    async def evaluate_problem(self,problem,graph):
        domain=Path(os.environ['FLOWSCOUT_DOMAIN_DIR'])
        env=load_environment(domain,os.environ.get('FLOWSCOUT_TOOL_SIDE','seen'))
        inputs=json.dumps({'query':problem['query'],'tool_documentation':env.documentation()},ensure_ascii=False)
        started=time.monotonic()
        output,cost=await graph(inputs)
        elapsed=time.monotonic()-started
        score,details=self.calculate_score(problem,str(output))
        if score<.8: self.log_mismatch(problem['query'],problem.get('reference_answer'),str(output),details)
        return problem['query_id'],problem['query'],str(output),score,cost,elapsed
    def get_result_columns(self): return ['query_id','query','prediction','score','cost','execution_seconds']
