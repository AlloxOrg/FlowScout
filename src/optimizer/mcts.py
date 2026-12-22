"""Workflow MCTS with execution feedback, plus NoMiner, NoMCTS and beam ablations."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Optional

from src.evaluation.records import validate_records
from src.evaluation.split_integrity import validate_splits
from src.evaluation.feedback import compact_prediction
from src.optimizer import runtime
from src.miner.process_mining import prepare_event_log
from src.miner.pm4py_tree import build_initial_workflow_from_tree
from src.workflow.wf_graph import WFGraph


CHECKPOINT_FILENAME = "mcts_checkpoint.json"
CHECKPOINT_PROTOCOL = "mcts-v2-compiled-multiedit"


def find_checkpoint(directory):
    """Locate compatible stored artifacts; all new writes use one filename."""
    directory = Path(directory)
    for name in (CHECKPOINT_FILENAME, "paper_checkpoint.json"):
        path = directory / name
        if path.is_file():
            return path
    return None


@dataclass
class MCTSNode:
    """One workflow candidate and the Opt rewards accumulated through this node."""
    graph: WFGraph
    parent: Optional["MCTSNode"] = None
    action_from_parent: Optional[str] = None
    children: dict[str, "MCTSNode"] = field(default_factory=dict)
    visit_count: int = 0
    total_score: float = 0.0
    last_feedback: Optional[dict[str, Any]] = None
    opt_score: float = 0.0

    @property
    def average_score(self):
        return self.total_score / self.visit_count if self.visit_count else 0.0


def selection_score(node, parent_visits, exploration):
    if node.visit_count == 0:
        return math.inf
    return node.average_score + exploration * math.sqrt(
        math.log(parent_visits + 1) / (node.visit_count + 1))


def cosine_exploration(start, end, iteration, horizon):
    t = min(1.0, max(0.0, iteration / max(1, horizon - 1)))
    return end + (start - end) * (1 + math.cos(math.pi * t)) / 2


def empty_skeleton():
    from src.workflow.topology_templates import _make_workflow, _add_nodes, _add_serial_chain, TOPOLOGY_SERIAL
    from src.nodes.definitions.dataset_config import get_active_dataset_config
    graph = _make_workflow(TOPOLOGY_SERIAL, "")
    synth = get_active_dataset_config().synthesizer_node_id
    chain = ["llm_plan"] + ([synth] if synth else []) + ["answer"]
    _add_nodes(graph, chain)
    _add_serial_chain(graph, ["start"] + chain + ["finish"])
    graph.metadata["generator"] = "no_miner_empty_skeleton"
    return graph


def _json_default(value):
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(type(value).__name__)


def _atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=_json_default))
    tmp.replace(path)


def _execution_environment(adapter):
    from config.settings import settings
    from config.defaults import TOOL_MAX_CALLS
    from src.nodes.definitions.tool_specs import get_tool_whitelist
    from src.tools.ToolBench.stable_cache import _cache_root, _ALLOW_APPROX_CACHE
    whitelist = get_tool_whitelist()
    variables = ('TOOLBENCH_FAULT_INJECT', 'TOOLBENCH_FAULT_P_ERR', 'TOOLBENCH_FAULT_SEED',
        'TOOLBENCH_FAULT_RECOVER_AFTER', 'TOOLBENCH_LEGACY_SUBSET_CACHE', 'TOOLBENCH_STRICT_GROUNDING',
        'TOOL_SEMANTIC_RETRIEVAL', 'TOOL_SEM_TOPK', 'TOOL_SEM_CHUNK', 'TOOL_SEM_TEXTLEN',
        'TOOL_EMBED_CACHE', 'TOOL_RRF_C', 'TOOL_RERANK_MENU_K', 'TOOL_RERANK_MAX_TOKENS', 'TOOL_RERANK_MODEL')
    return {'adapter': adapter if isinstance(adapter, str) else 'custom',
        'mock_mode': settings.mock_mode, 'cache_root': str(_cache_root().resolve()),
        'approximate_cache': _ALLOW_APPROX_CACHE, 'tool_max_calls': TOOL_MAX_CALLS,
        'tool_whitelist': sorted(whitelist) if whitelist is not None else None,
        'options': {key: os.environ.get(key) for key in variables}}


class MCTS:
    """Optimize one workflow search tree; Dev selects the result, Opt updates rewards."""

    def __init__(self, exploration_weight=1.4, exploration_min=None,
                 random_seed=None, mcts_llm="gpt-4o"):
        self.exploration_weight = exploration_weight
        self.exploration_min = exploration_min
        self.mcts_llm = mcts_llm
        if random_seed is not None:
            random.seed(random_seed)

    def _expand_one(self, node):
        from src.optimizer.refinement_plan import propose_plan, apply_plan, plan_key
        errors = []
        for _ in range(3):
            try:
                plan = propose_plan(node.graph, node.last_feedback or {}, self.mcts_llm, errors)
                action = plan_key(plan)
                if action in node.children:
                    raise ValueError("This plan was already expanded at this parent")
                graph = apply_plan(node.graph, plan)
                return "refinement_plan", action, graph, str(plan.get("reason", ""))
            except (ValueError, KeyError, TypeError) as exc:
                errors.append(str(exc))
        self.last_refinement_errors = errors
        return None

    def evaluate(self, samples, graph, directory, adapter, workflow_llm, judge_llm, verbose):
        directory.mkdir(parents=True, exist_ok=True)
        before = time.monotonic()
        metrics, records, answer_failed, tool_failed = runtime.run_workflow_and_eval(
            samples, graph, directory, verbose=verbose, workflow_llm=workflow_llm,
            dataset_adapter=adapter, judge_llm=judge_llm)
        breakdown = metrics.get("score_breakdown", {})
        if breakdown.get("n_judge_unavailable"):
            raise RuntimeError(f"Incomplete judge results in {directory}; refusing to compare partial-set scores")
        feedback = {
            "metrics": metrics, "records": records,
            "answer_failed": list(answer_failed), "tool_failed": list(tool_failed),
            "failure_summary": runtime._abstract_failures(answer_failed, tool_failed),
            "domain_examples": [s["query"] for s in samples[:3]],
            "failing_examples": records[:5],
            "records_count": len(samples),
            "elapsed_seconds": time.monotonic() - before,
        }
        predictions = directory / "predictions.jsonl"
        observed = {str(r.get("query_id")): r for r in
                    (json.loads(line) for line in predictions.read_text().split('\n') if line.strip())} if predictions.exists() else {}
        feedback["optimization_examples"] = [
            {"query": s["query"], "reference_trace": s.get("reference_trace", s.get("validated_trace", s.get("tool_orchestration_log"))),
             "reference_answer": s.get("reference_answer", s.get("reference_result")),
             "produced": compact_prediction(observed.get(str(s["query_id"]), {}))} for s in samples[:3]]
        feedback["sample_fail_reasons"] = [
            str(r.get("answer_effectiveness", {}).get("reason", "")) for r in records[:3]]
        return float(metrics["composite_score"]), feedback

    def search(self, samples, dev_samples, out_dir, *, initial_graph=None, rounds=30,
               patience=5, algorithm="mcts", no_miner=False, adapter="toolbench",
               workflow_llm="gpt-4o-mini", judge_llm="gpt-5.4", resume=False,
               verbose=True):
        validate_records(samples)
        validate_records(dev_samples)
        opt_ids = {str(s["query_id"]) for s in samples}
        if opt_ids & {str(s["query_id"]) for s in dev_samples}:
            raise ValueError("Optimization and validation query IDs must be disjoint")
        validate_splits({'opt':samples,'dev':dev_samples})
        if algorithm not in {"mcts", "beam", "none"}:
            raise ValueError(f"Unknown search algorithm {algorithm!r}")
        if rounds < 0 or patience < 0:
            raise ValueError("rounds and patience must be nonnegative")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = out_dir / CHECKPOINT_FILENAME
        signature = {"protocol": CHECKPOINT_PROTOCOL, "algorithm": algorithm, "no_miner": no_miner,
                     "rounds": rounds, "patience": patience, "workflow_llm": workflow_llm,
                     "judge_llm": judge_llm, "mcts_llm": self.mcts_llm,
                     "exploration": self.exploration_weight, "exploration_min": self.exploration_min}
        signature['execution_temperature_override'] = os.environ.get('FLOWSCOUT_EXECUTION_TEMPERATURE')
        signature['execution_environment'] = _execution_environment(adapter)
        from src.tools.ToolBench.stable_cache import replay_path
        replay = replay_path()
        signature['recorded_replay_sha256'] = hashlib.sha256(Path(replay).read_bytes()).hexdigest() if replay else None
        for name, rows in [("opt", samples), ("dev", dev_samples)]:
            signature[name] = hashlib.sha256(json.dumps(rows, sort_keys=True, default=_json_default).encode()).hexdigest()
        history = []
        nodes = []
        exhausted = set()
        frontier = [0]
        pending = []
        next_frontier = []
        stale = 0
        started = time.monotonic()
        elapsed = 0.0
        if resume:
            stored = find_checkpoint(out_dir)
            if stored is None:
                raise ValueError("Resume requires a complete MCTS checkpoint")
            state = json.loads(stored.read_text())
            saved_signature = dict(state.get("signature") or {})
            if saved_signature and 'execution_environment' not in saved_signature:
                raise ValueError('Checkpoint lacks execution environment provenance; start a new run from its workflow with -w')
            if saved_signature.get("protocol") == "paper-v2-compiled-multiedit":
                saved_signature["protocol"] = CHECKPOINT_PROTOCOL
            if saved_signature != signature:
                raise ValueError("MCTS checkpoint configuration/data or schema differs from this run")
            for row in state["nodes"]:
                node = MCTSNode(graph=WFGraph.from_dict(row["graph"]),
                    visit_count=row["visits"], total_score=row["reward"], last_feedback=row["feedback"])
                node.opt_score = row["opt_score"]
                nodes.append(node)
            for i, row in enumerate(state["nodes"]):
                if row["parent"] is not None:
                    nodes[i].parent = nodes[row["parent"]]
                    nodes[i].action_from_parent = row["action"]
                    nodes[i].parent.children[row["action"]] = nodes[i]
            best = state["best"]
            best_val = state["best_val"]
            history = state["history"]
            stale = state["stale"]
            exhausted = set(state["exhausted"])
            frontier, pending, next_frontier = state["frontier"], state["pending"], state["next_frontier"]
            elapsed = state["elapsed_seconds"]
            def tuples(v):
                return tuple(tuples(x) for x in v) if isinstance(v, list) else v
            random.setstate(tuples(state["rng"]))
        else:
            if find_checkpoint(out_dir):
                raise ValueError("Output already contains an MCTS checkpoint; use --resume or a new directory")
            if no_miner:
                graph = empty_skeleton()
            elif initial_graph is not None:
                graph = initial_graph.copy()
            else:
                log, _ = prepare_event_log(samples, out_dir=out_dir / "process_mining")
                graph = build_initial_workflow_from_tree(log)
            dataset = runtime.get_dataset_adapter(adapter) if isinstance(adapter, str) else adapter
            graph = runtime._prepare_workflow_for_adapter(graph, dataset)
            opt, feedback = self.evaluate(samples, graph, out_dir / "round_0", adapter, workflow_llm, judge_llm, verbose)
            val, _ = self.evaluate(dev_samples, graph, out_dir / "round_0" / "dev", adapter, workflow_llm, judge_llm, verbose)
            root = MCTSNode(graph=graph, visit_count=1, total_score=opt, last_feedback=feedback)
            root.opt_score = opt
            nodes = [root]
            best, best_val = 0, val
            history = [{"iter": 0, "score": opt, "dev_score": val, "phase": "root"}]

        def persist():
            ids = {id(n): i for i, n in enumerate(nodes)}
            rows = [{"graph": n.graph.to_dict(), "parent": ids.get(id(n.parent)),
                     "action": n.action_from_parent, "visits": n.visit_count, "reward": n.total_score,
                     "feedback": n.last_feedback, "opt_score": n.opt_score} for n in nodes]
            _atomic_json(checkpoint, {"signature": signature, "nodes": rows, "best": best,
                "best_val": best_val, "history": history, "stale": stale, "rng": random.getstate(),
                "exhausted": sorted(exhausted), "frontier": frontier, "pending": pending,
                "next_frontier": next_frontier, "elapsed_seconds": elapsed + time.monotonic() - started})
            _atomic_json(out_dir / "optimization_history.json", history)
            runtime.save_workflow_artifacts(nodes[best].graph, out_dir / "optimized_workflow.json",
                                       out_dir / "optimized_workflow.md", title="Validation-selected workflow")

        persist()
        # The root is initialization; rounds counts newly executed candidates (Algorithm 1).
        while algorithm != "none" and len(nodes) - 1 < rounds and not (patience and stale >= patience):
            iteration = len(nodes) - 1
            if algorithm == "beam":
                if not pending:
                    if next_frontier:
                        frontier = sorted(next_frontier, key=lambda i: nodes[i].opt_score, reverse=True)[:3]
                        next_frontier = []
                    pending = [i for i in frontier if i not in exhausted and len(nodes[i].children) < 3]
                    if not pending:
                        break
                parent_id = pending[0]
                parent = nodes[parent_id]
            else:
                c = cosine_exploration(self.exploration_weight,
                    self.exploration_min if self.exploration_min is not None else self.exploration_weight,
                    iteration, rounds)
                ids = {id(n): i for i, n in enumerate(nodes)}
                # Exhaustion is local: full ancestors may still have expandable descendants.
                def has_room(n):
                    return ((ids[id(n)] not in exhausted and len(n.children) < 3)
                            or any(has_room(child) for child in n.children.values()))
                parent = nodes[0]
                if not has_room(parent):
                    break
                while ids[id(parent)] in exhausted or len(parent.children) >= 3:
                    parent = max((n for n in parent.children.values() if has_room(n)),
                                 key=lambda n: selection_score(n, parent.visit_count, c))
                parent_id = ids[id(parent)]
            result = self._expand_one(parent)
            if result is None:
                exhausted.add(parent_id)
                if algorithm == "beam":
                    pending.pop(0)
                persist()
                continue
            category, action, graph, reason = result
            round_dir = out_dir / f"round_{len(nodes)}"
            opt, feedback = self.evaluate(samples, graph, round_dir, adapter, workflow_llm, judge_llm, verbose)
            val, _ = self.evaluate(dev_samples, graph, round_dir / "dev", adapter, workflow_llm, judge_llm, verbose)
            child = MCTSNode(graph=graph, parent=parent, action_from_parent=action,
                                        last_feedback=feedback)
            child.opt_score = opt
            parent.children[action] = child
            nodes.append(child)
            current = child
            while current is not None:
                current.visit_count += 1
                current.total_score += opt  # Eq. 8: validation NEVER enters the tree statistics.
                current = current.parent
            if val > best_val:
                best, best_val, stale = len(nodes) - 1, val, 0
            else:
                stale += 1
            history.append({"iter": len(nodes) - 1, "parent": parent_id, "score": opt,
                            "dev_score": val, "best_dev_score": best_val,
                            "category": category, "reason": reason,
                            "elapsed_seconds": elapsed + time.monotonic() - started})
            if algorithm == "beam":
                next_frontier.append(len(nodes) - 1)
                if len(parent.children) >= 3:
                    pending.pop(0)
            persist()
            if verbose:
                print(f"[search {algorithm}] {len(nodes)-1}/{rounds}: opt={opt:.4f} dev={val:.4f} best={best_val:.4f}")
        return nodes[best].graph, history


def optimization_loop(
    csv_path, limit=0, rounds=30, out_dir=Path("outputs/optimized"), *,
    initial_graph=None, verbose=True, resume=False, exploration=1.4,
    random_seed=None, workflow_llm="gpt-4o-mini", mcts_llm="gpt-4o",
    judge_llm="gpt-5.4", dataset_adapter="toolbench", batch_size=0,
    early_stop_patience=5, dev_path=None, dev_limit=0, exploration_min=None,
    search_algorithm="mcts", no_miner=False,
):
    """Load Opt/Dev once and run the shared workflow optimizer."""
    from src.evaluation.split_integrity import SPLITS, load_splits

    if batch_size != 0:
        raise ValueError("MCTS evaluates the full optimization set each round; use -B 0")
    if min(limit, dev_limit, rounds, early_stop_patience) < 0:
        raise ValueError("Sample limits, rounds and patience must be nonnegative")
    source_path = Path(csv_path).resolve()
    directory = source_path.parent
    if not (directory / "available_apis.json").is_file():
        raise ValueError("Optimization requires available_apis.json beside the splits")
    if all((directory / (name + '.jsonl')).is_file() for name in SPLITS):
        validate_splits(load_splits(directory))
    dev_path = Path(dev_path).resolve() if dev_path else directory / "dev.jsonl"
    if not dev_path.is_file():
        raise ValueError("Optimization requires an independent Dev set (--dev-file)")

    adapter = runtime.get_dataset_adapter(dataset_adapter)
    samples = runtime.load_samples(source_path, limit=limit)
    dev_samples = runtime.load_samples(dev_path, limit=dev_limit)
    validate_records(samples)
    validate_records(dev_samples)
    validate_splits({'opt': samples, 'dev': dev_samples})
    if callable(adapter.get("prepare_samples")):
        samples = adapter["prepare_samples"](samples, source_path)
        dev_samples = adapter["prepare_samples"](dev_samples, dev_path)
    engine = MCTS(exploration_weight=exploration, exploration_min=exploration_min,
                  random_seed=random_seed, mcts_llm=mcts_llm or "gpt-4o")
    return engine.search(samples, dev_samples, out_dir, initial_graph=initial_graph,
        rounds=rounds, patience=early_stop_patience, algorithm=search_algorithm,
        no_miner=no_miner, adapter=dataset_adapter,
        workflow_llm=workflow_llm or "gpt-4o-mini", judge_llm=judge_llm or "gpt-5.4",
        resume=resume, verbose=verbose)
