"""Run FlowScout with GPT-4o Miner, Executor, and Optimizer agents."""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

from baselines.all_agent.evaluation import DomainEvaluator
from baselines.all_agent.run_baseline import (
    DOMAINS, _write_json, dataset_fingerprint, export_history,
)
from src.experiments.flowscout_agents.agents import (
    WorkflowExecutorAgent, WorkflowMinerAgent, WorkflowOptimizerAgent,
)
from src.workflow.executor import use_execution_agent


def run(args: argparse.Namespace) -> dict:
    os.environ["TOOL_RERANK_MODEL"] = args.model
    os.environ["TOOLBENCH_FAULT_INJECT"] = "off"
    random.seed(args.seed)

    out = Path(args.out_dir).resolve()
    fingerprint = dataset_fingerprint(args.domain)
    config = {
        "method": "FlowScout-Three-Agent",
        "domain": args.domain,
        "model": args.model,
        "judge_model": args.model,
        "rounds": args.rounds,
        "miner_record_limit": args.miner_record_limit,
        "dev_limit": args.dev_limit,
        "test_limit": args.test_limit,
        "seed": args.seed,
        "dataset_fingerprint": fingerprint,
        "history_source": "opt-only GT proxy tool/API sequences",
        "agent_roles": ["workflow_miner", "workflow_executor", "workflow_optimizer"],
        "optimizer": "GPT agent feedback revisions",
        "executor_policy": "GPT agent chooses one currently-ready graph node per step",
        "score_weights": {"answer": 0.5, "tool": 0.5},
    }
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Output directory is nonempty; choose a fresh directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "config.json", config)

    records = export_history(args.domain)
    if args.miner_record_limit:
        records = random.sample(records, min(args.miner_record_limit, len(records)))
    _write_json(out / "training_history.json", records)
    miner = WorkflowMinerAgent("workflow_miner", out / "agents" / "miner", args.model)
    executor = WorkflowExecutorAgent("workflow_executor", out / "agents" / "executor", args.model)
    optimizer = WorkflowOptimizerAgent("workflow_optimizer", out / "agents" / "optimizer", args.model)
    evaluator = DomainEvaluator(args.domain, workflow_model=args.model, judge_model=args.model)

    started = time.time()
    graph, miner_rationale = miner.mine(records)
    _write_json(out / "initial_workflow.json", graph.to_dict())
    history: list[dict] = []
    best = None
    best_score = float("-inf")
    feedback: dict = {}

    for round_index in range(args.rounds + 1):
        if round_index:
            graph, rationale = optimizer.revise(graph, feedback, round_index)
            _write_json(out / f"round_{round_index:02d}_workflow.json", graph.to_dict())
        else:
            rationale = miner_rationale

        with use_execution_agent(executor):
            evaluation = evaluator.evaluate(
                graph, "dev", out / f"round_{round_index:02d}" / "dev", limit=args.dev_limit,
            )
        score = evaluation.get("composite_score")
        if score is None:
            raise RuntimeError("No valid development score; stopping without selecting a workflow")
        accepted = float(score) > best_score
        if accepted:
            best = graph.copy()
            best_score = float(score)
            _write_json(out / "best_workflow.json", best.to_dict())
        feedback = {
            "round": round_index,
            "candidate_score": score,
            "best_dev_score": best_score,
            "accepted_as_best": accepted,
            "answer_score": evaluation.get("answer_score"),
            "tool_score": evaluation.get("tool_score"),
            "execution_feedback": evaluation.get("feedback", []),
            "recent_rounds": history[-5:],
        }
        history.append({
            "round": round_index, "dev_score": score,
            "best_dev_score": best_score, "accepted": accepted,
            "n_nodes": len(graph.nodes), "n_edges": len(graph.edges),
            "rationale": rationale, "evaluation": evaluation,
        })
        _write_json(out / "optimization_history.json", history)
        _write_json(out / "optimizer_feedback.json", feedback)

    if best is None:
        raise RuntimeError("Miner/Optimizer did not produce a candidate")
    tests = {}
    if not args.skip_tests:
        for split in ("test_seen_query", "test_unseen_tool"):
            with use_execution_agent(executor):
                tests[split] = evaluator.evaluate(
                    best, split, out / split, limit=args.test_limit,
                )
    report = {
        **config,
        "best_dev_score": best_score,
        "completed_optimizer_revisions": args.rounds,
        "tests": tests,
        "elapsed_seconds": time.time() - started,
    }
    _write_json(out / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", required=True, choices=DOMAINS)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--miner-record-limit", type=int, default=0,
                        help="randomly sample this many opt histories for mining; 0 uses all")
    parser.add_argument("--dev-limit", type=int, default=10)
    parser.add_argument("--test-limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()
    if args.rounds < 0 or args.dev_limit < 0 or args.test_limit < 0 or args.miner_record_limit < 0:
        parser.error("rounds and sample limits must be nonnegative")
    report = run(args)
    print(json.dumps({"domain": report["domain"], "best_dev_score": report["best_dev_score"],
                      "out_dir": str(Path(args.out_dir).resolve())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
