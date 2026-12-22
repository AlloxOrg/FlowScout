"""Dataset adapters, workflow execution, scoring and artifact output for optimization."""
from __future__ import annotations

import ast
import csv
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from src.workflow.wf_graph import WFGraph

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ADAPTER_REGISTRY: Dict[str, Callable[[], Dict[str, Any]]] = {}
DEFAULT_SCORE_WEIGHTS = {"answer": 0.5, "tool": 0.5}
_EXEC_FAILURE_INVALID_RATE = 0.5
ScoreSampleFn = Any


def register_dataset_adapter(name: str, factory: Callable[[], Dict[str, Any]]) -> None:
    """Register a dataset adapter factory function."""
    _ADAPTER_REGISTRY[name] = factory


def _toolbench_adapter_factory() -> Dict[str, Any]:
    from src.evaluation.toolbench_adapter import build_adapter
    return build_adapter()


def get_dataset_adapter(name: str) -> Dict[str, Any]:
    """Return dataset adapter dict. Keys: get_llm_specs / sample_to_input /
    extract_validation_payload[_from_end_output] / run_evaluation / sample_display /
    extract_failures / score_sample."""
    from src.nodes.definitions.dataset_config import set_active_dataset
    set_active_dataset(name)
    factory = _ADAPTER_REGISTRY.get(name)
    if factory is None:
        raise ValueError(
            f"Unknown dataset: {name!r}. Available: {list(_ADAPTER_REGISTRY)}"
        )
    return factory()


def _abstract_failures(answer_failed: set, tool_failed: set) -> str:
    """Generalize constraint names into a generic description (avoids dataset names leaking into the prompt)."""
    parts = []
    if answer_failed:
        parts.append(f"{len(answer_failed)} answer-quality issue(s)")
    if tool_failed:
        parts.append(f"{len(tool_failed)} tool-call issue(s)")
    return "; ".join(parts) if parts else "no failures recorded"


def _prepare_workflow_for_adapter(graph: "WFGraph", adapter: Dict[str, Any]) -> "WFGraph":
    prepare = adapter.get("prepare_workflow") if isinstance(adapter, dict) else None
    if callable(prepare):
        return prepare(graph)
    return graph


def load_validation_jsonl(jsonl_path: Union[str, Path], limit: int = 0) -> List[Dict[str, Any]]:
    """Load a JSONL sample file (one JSON object per line). Each line becomes a sample dict."""
    jsonl_path = Path(jsonl_path)
    if not jsonl_path.is_absolute():
        jsonl_path = _PROJECT_ROOT / jsonl_path
    rows: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and len(rows) >= limit:
                break
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{jsonl_path}:{i + 1}: invalid JSONL record") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{jsonl_path}:{i + 1}: expected a JSON object")
            rows.append(row)
    return rows


def load_validation_json_array(json_path: Union[str, Path], limit: int = 0) -> List[Dict[str, Any]]:
    """Load a JSON-array sample file (ToolBench's G{1,2,3}_query.json format)."""
    json_path = Path(json_path)
    if not json_path.is_absolute():
        json_path = _PROJECT_ROOT / json_path
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{json_path}: expected top-level JSON array, got {type(data).__name__}")
    return data[:limit] if limit else data


def load_samples(
    path: Union[str, Path],
    limit: int = 0,
    sample_format: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Load samples, dispatching by sample_format (inferred from extension when None:
    *.jsonl → JSONL, *.json → JSON array, else CSV)."""
    if sample_format is None:
        suffix = str(path).lower()
        if suffix.endswith(".jsonl"):
            sample_format = "jsonl"
        elif suffix.endswith(".json"):
            sample_format = "json"
        else:
            sample_format = "csv"
    if sample_format == "jsonl":
        return load_validation_jsonl(path, limit)
    if sample_format == "json":
        return load_validation_json_array(path, limit)
    return load_validation_csv(path, limit)


def load_validation_csv(csv_path: Union[str, Path], limit: int = 0) -> List[Dict[str, Any]]:
    """Load validation CSV (must have query column; optional org/dest, days, people_number, budget, local_constraint, reference_information)."""
    csv_path = Path(csv_path)
    if not csv_path.is_absolute():
        csv_path = _PROJECT_ROOT / csv_path
    rows: List[Dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if limit and i >= limit:
                break
            lc = row.get("local_constraint", "{}")
            try:
                lc = ast.literal_eval(lc) if isinstance(lc, str) else lc
            except Exception:
                lc = {}
            lc = lc if isinstance(lc, dict) else {}
            ref = row.get("reference_information", "")
            try:
                ref = ast.literal_eval(ref) if isinstance(ref, str) and ref.strip() else ref
            except Exception:
                pass
            org = (row.get("org") or row.get("org_city") or "").strip()
            dest = (row.get("dest") or row.get("dest_city") or "").strip()
            rows.append({
                "org": org,
                "dest": dest,
                "days": int(row.get("days", 3) or 3),
                "visiting_city_number": int(row.get("visiting_city_number", 1) or 1),
                "date": row.get("date", ""),
                "people_number": int(row.get("people_number", 1) or 1),
                "budget": float(row.get("budget", 0) or 0),
                "level": (row.get("level") or "easy").strip(),
                "local_constraint": lc,
                "query": (row.get("query") or "").strip(),
                "reference_information": ref if isinstance(ref, list) else [],
            })
    return rows


def run_workflow_on_validation(
    samples: List[Dict[str, Any]],
    graph: Optional["WFGraph"] = None,
    predictions_path: Optional[Path] = None,
    samples_path: Optional[Path] = None,
    verbose: bool = True,
    workflow_llm: Optional[str] = None,
    dataset_adapter: Union[str, Dict[str, Any], None] = "toolbench",
    workflow_file: Optional[str] = None,
    exec_config: Optional[Dict[str, Any]] = None,
    rollout_id: Optional[str] = None,
    working_memory: Optional[Any] = None,
) -> Tuple[Path, Path]:
    """Run the workflow over all samples and write predictions.jsonl + samples.jsonl. Returns (predictions_path, samples_path)."""
    adapter = get_dataset_adapter(dataset_adapter) if isinstance(dataset_adapter, str) else (dataset_adapter or get_dataset_adapter("toolbench"))
    adapter_llm_specs = adapter["get_llm_specs"]()
    sample_to_input = adapter["sample_to_input"]
    extract_validation_payload = adapter["extract_validation_payload"]
    sample_display = adapter.get("sample_display") or (lambda s: (s.get("query") or "")[:40])

    compiled_cache = {}

    # workflow_file present → load a fixed workflow from JSON, ignoring the graph arg.
    if workflow_file:
        with open(workflow_file, "r", encoding="utf-8") as _f:
            _wf_dict = json.load(_f)
        _template = WFGraph.from_dict(_wf_dict)
        if verbose:
            print(f"[workflow] loaded workflow from file: {workflow_file}  ({len(_template.nodes)} nodes, {len(_template.edges)} edges)")

        def build_wf(query: str = "", info=None):
            g = _template.copy()
            g.meta["query"] = query
            g = _prepare_workflow_for_adapter(g, adapter)
            return g
    elif graph is not None:
        _tmpl = graph

        def build_wf(query: str = "", info=None):
            g = _tmpl.copy()
            g.meta["query"] = query
            # Preserve candidate-specific prompts; adapter specs only fill missing fields.
            for nid, defaults in (adapter_llm_specs or {}).items():
                if nid in g.nodes:
                    for key, value in defaults.items():
                        g.nodes[nid].config.setdefault(key, value)
            g = _prepare_workflow_for_adapter(g, adapter)
            return g
    else:
        raise ValueError(
            "run_workflow_on_validation: either workflow_file or graph must be provided"
        )

    exec_params = dict(exec_config or {})
    if "meals_per_day" not in exec_params:
        exec_params["meals_per_day"] = 3
    if workflow_llm is not None:
        exec_params["workflow_llm_model"] = workflow_llm

    predictions_path = Path(predictions_path or "predictions.jsonl")
    samples_path = Path(samples_path or "samples.jsonl")
    task_decomposition_path = predictions_path.parent / "task_decomposition.jsonl"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)

    it = enumerate(samples)
    if verbose:
        try:
            from tqdm import tqdm
            it = tqdm(it, total=len(samples), desc="Run workflow", unit="samples")
        except ImportError:
            pass

    def _end_node_output_from_context(workflow, context: Dict[str, Any]) -> Dict[str, Any]:
        """End-node output from context: finish output_vars → predecessor keys → common keys."""
        from src.nodes.definitions.dataset_config import get_active_dataset_config

        out = {}
        node_map = workflow.nodes if hasattr(workflow, "nodes") else {}
        finish_node = node_map.get("finish")
        if finish_node and getattr(finish_node, "config", None):
            output_vars = finish_node.config.get("output_vars") or ["output"]
        else:
            output_vars = ["output", "synthesized"]
        for k in output_vars:
            if k in context:
                out[k] = context[k]
        if not out and "output" in context:
            out["output"] = context["output"]
        # Else keys written by nodes that point to finish
        if not out and hasattr(workflow, "_g"):
            cfg = get_active_dataset_config()
            tool_output_keys = cfg.tool_output_keys
            merge_map = cfg.all_tool_output_keys_for_merge
            preds = list(workflow._g.predecessors("finish"))
            for nid in preds:
                node = node_map.get(nid)
                if not node:
                    continue
                keys_to_try = []
                ek = getattr(node, "executor_kind", "")
                if ek == "tool":
                    if nid in merge_map:
                        keys_to_try = merge_map[nid]
                    else:
                        k = tool_output_keys.get(nid)
                        if k:
                            keys_to_try = [k]
                elif ek in ("llm", "code"):
                    keys_to_try = (getattr(node, "config", None) or {}).get("output_vars") or ["output"]
                for k in keys_to_try:
                    if k and k in context:
                        out[k] = context[k]
                if out:
                    break
        # Fallback: common final-output keys (generic names)
        if not out:
            for key in ("output", "synthesized", "formatted", "refined", "summary"):
                if key in context and context[key] is not None:
                    out[key] = context[key]
                    break
        if "_tool_call_trace" in context:
            out["tool_call_trace"] = context.get("_tool_call_trace", [])
        if "_tool_selection_trace" in context:
            out["tool_selection_trace"] = context.get("_tool_selection_trace", [])
        return out

    def _predictions_line(
        idx_1based: int,
        query: str,
        validation_payload: Dict[str, Any],
    ) -> str:
        """Prediction record: {idx, query, ...validation_payload}."""
        record: Dict[str, Any] = {"idx": idx_1based, "query": query}
        if "plan" in validation_payload:
            plan_list = validation_payload.get("plan") or []
            out_plan = []
            for i, day_item in enumerate(plan_list):
                if isinstance(day_item, dict):
                    row = dict(day_item)
                    if "days" in row and "day" not in row:
                        row["day"] = row.pop("days")
                    if "day" not in row:
                        row["day"] = i + 1
                    out_plan.append(row)
            record["plan"] = out_plan
        for key, value in validation_payload.items():
            if key != "plan":
                record[key] = value
        return json.dumps(record, ensure_ascii=False)

    task_decomp_lines: list = []
    with open(predictions_path, "w", encoding="utf-8") as pf, open(samples_path, "w", encoding="utf-8") as sf:
        for idx, s in it:
            if verbose and hasattr(it, "set_postfix_str"):
                it.set_postfix_str(sample_display(s))
            info = {"origin": s.get("org") or s.get("org_city", ""), "destination": s.get("dest") or s.get("dest_city", ""), "days": s.get("days", 3)}
            inp = sample_to_input(s)
            # GT-derived init-only fields; must not leak into the runtime executor context.
            inp.pop("require_tools", None)
            inp.pop("require_tool_specs", None)
            try:
                wf = build_wf(query=s.get("query", ""), info=info)
                if wf.metadata.get("tool_set"):
                    inp["tool_set"] = wf.metadata["tool_set"]
                # Keep available_apis as the full domain pool (don't prune to the graph's nodes):
                # ToolBench picks APIs at execution time per query, so pruning would block W* from
                # transferring to a new query / unseen tool set.
                from src.executor.compiler import compile_workflow, generate_source
                _, compiled_key = generate_source(wf)
                if compiled_key not in compiled_cache:
                    compiled_cache[compiled_key] = compile_workflow(wf, predictions_path.parent)
                program = compiled_cache[compiled_key]
                result = program.execute(
                    inp, strategy_params=exec_params, rollout_id=rollout_id,
                    working_memory=working_memory,
                )
                end_node_output = _end_node_output_from_context(wf, result.context)
                if callable(adapter.get("extract_validation_payload_from_end_output")):
                    validation_payload = adapter["extract_validation_payload_from_end_output"](
                        end_node_output or {}, s
                    )
                else:
                    validation_payload = extract_validation_payload(result.context, s)
                validation_payload["node_observations"] = result.context.get("_node_observations", [])
                validation_payload["elapsed_seconds"] = result.elapsed_seconds
                validation_payload["compiled_workflow_sha256"] = program.fingerprint
                if "sub_tasks" in result.context:
                    task_decomp_lines.append(json.dumps({"idx": idx + 1, "query": s.get("query", ""), "sub_tasks": result.context["sub_tasks"]}, ensure_ascii=False))
            except Exception as e:
                try:
                    validation_payload = extract_validation_payload({}, s)
                except Exception:
                    validation_payload = {}
                # Flag an exec error so the evaluator distinguishes "crashed" from "ran but poor".
                if isinstance(validation_payload, dict):
                    validation_payload["exec_error"] = True
                    validation_payload["node_observations"] = getattr(e, "node_observations", [])
                if verbose:
                    extra = ""
                    try:
                        if "node" in str(e).lower():
                            _g = graph
                            extra = f" | chain={_g.mutable_chain() if _g else []} llm_specs_keys={list(_g.get_llm_specs().keys()) if _g else []}"
                    except Exception:
                        extra = ""
                    print(f"  [{idx+1}] Failed: {e}{extra}", file=sys.stderr)
            clean_s = {k: v for k, v in s.items() if not k.startswith("_domain_")}
            sf.write(json.dumps(clean_s, ensure_ascii=False) + "\n")
            pf.write(_predictions_line(idx + 1, s.get("query", ""), validation_payload) + "\n")
    # Only write when there is sub_task content, to avoid empty files.
    if task_decomp_lines:
        with open(task_decomposition_path, "w", encoding="utf-8") as tdf:
            tdf.write("\n".join(task_decomp_lines) + "\n")
    # Pretty-printed JSON array for humans (jsonl remains the machine-read format).
    write_jsonl_pretty_sibling(samples_path)
    write_jsonl_pretty_sibling(predictions_path)
    return predictions_path, samples_path


def write_jsonl_pretty_sibling(jsonl_path: Union[str, Path]) -> Optional[Path]:
    """Write the jsonl's records as a pretty-printed JSON array to a same-named ``.json`` file
    (for humans). Returns None on error or empty input."""
    p = Path(jsonl_path)
    if not p.exists():
        return None
    try:
        records: List[Dict[str, Any]] = []
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))
        if not records:
            return None
        out_path = p.with_suffix(".json")
        out_path.write_text(
            json.dumps(records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return out_path
    except Exception:
        return None


def save_workflow_artifacts(
    graph: "WFGraph",
    json_path: Union[str, Path],
    md_path: Optional[Union[str, Path]] = None,
    title: str = "Workflow",
) -> Tuple[Path, Path]:
    """Save a workflow JSON file together with its Mermaid Markdown companion."""
    from src.mermaid.renderer import MermaidRenderer

    json_path = Path(json_path)
    md_path = Path(md_path) if md_path is not None else json_path.with_suffix(".md")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)

    json_path.write_text(json.dumps(graph.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    from src.executor.compiler import compile_workflow
    compile_workflow(graph, json_path.parent)

    mermaid_code = MermaidRenderer().render_with_metadata(graph)
    md_content = (
        f"# {title}\n\n"
        f"**JSON**: `{json_path.name}`\n\n"
        f"```mermaid\n{mermaid_code}\n```\n"
    )
    md_path.write_text(md_content, encoding="utf-8")
    return json_path, md_path


def compute_composite_score(
    out_dir: Path,
    total_samples: int,
    weights: Optional[Dict[str, float]] = None,
    score_sample_fn: Optional[ScoreSampleFn] = None,
) -> Tuple[float, Dict[str, Any], List[float]]:
    """Weighted composite from per-sample eval results.

    composite = (w_answer*answer_score + w_tool*tool_score) / max_weight, over the two unified
    [0,1] dimensions (answer effectiveness, tool-call correctness). Returns
    (composite_score, breakdown, per_sample_composite), the last aligned to eval_results.jsonl order.
    """
    if weights is None:
        weights = dict(DEFAULT_SCORE_WEIGHTS)
    if score_sample_fn is None:
        raise ValueError("compute_composite_score requires score_sample_fn (adapter['score_sample'])")
    w_answer = weights.get("answer", 0.6)
    w_tool = weights.get("tool", 0.4)

    results_path = Path(out_dir) / "eval_results.jsonl"

    max_score = w_answer + w_tool

    # Per-sample normalize then average; equivalent to the old global formula in the full-GT
    # case and naturally handles answer-only samples (tool GT missing).
    sample_norm_scores: List[float] = []
    answer_scores: List[float] = []
    tool_scores: List[float] = []
    # Aligned to eval_results line order: judge_unavailable → None, missing → 0.0. Anchor/replay
    # pool index by position, so equal-length alignment must be preserved.
    per_sample_aligned: List[Optional[float]] = []
    n_records = 0
    n_excluded = 0
    n_exec_error = 0
    n_tool_gt_missing = 0

    if results_path.exists():
        with open(results_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                n_records += 1
                if r.get("exec_error"):
                    n_exec_error += 1
                # judge unavailable: excluded from score and denominator; position holds None.
                if r.get("judge_unavailable"):
                    n_excluded += 1
                    per_sample_aligned.append(None)
                    continue
                answer, tool = score_sample_fn(r)
                answer_scores.append(answer)
                if r.get("tool_gt_missing"):
                    # tool GT missing → score on answer only (s_norm = answer); not added to
                    # tool_scores so tool_avg isn't inflated.
                    n_tool_gt_missing += 1
                    s_norm = answer
                else:
                    tool_scores.append(tool)
                    s = w_answer * answer + w_tool * tool
                    s_norm = (s / max_score) if max_score > 0 else s
                sample_norm_scores.append(s_norm)
                per_sample_aligned.append(s_norm)

    # Missing record (no prediction) → genuine failure, score 0.
    missing = max(0, total_samples - n_records)
    for _ in range(missing):
        sample_norm_scores.append(0.0)
        answer_scores.append(0.0)
        tool_scores.append(0.0)
        per_sample_aligned.append(0.0)

    n = len(sample_norm_scores) if sample_norm_scores else 1
    composite = sum(sample_norm_scores) / n

    _answer = round(sum(answer_scores) / n, 4) if answer_scores else 0.0
    _tool = round(sum(tool_scores) / len(tool_scores), 4) if tool_scores else 0.0
    breakdown = {
        "answer_avg": _answer,
        "tool_avg": _tool,
        "composite_score": round(composite, 4),
        "weights": weights,
    }
    if n_excluded:
        breakdown["n_judge_unavailable"] = n_excluded
        breakdown["n_scored"] = len(sample_norm_scores)
    if n_tool_gt_missing:
        breakdown["n_tool_gt_missing"] = n_tool_gt_missing
    if n_records > 0 and n_excluded == n_records:
        # All judge-unavailable: composite meaningless; flag for the caller.
        breakdown["all_judge_unavailable"] = True
    # Large-scale execution crash: composite meaningless; flag invalid for the caller.
    if n_exec_error:
        breakdown["n_exec_error"] = n_exec_error
        exec_fail_rate = n_exec_error / n_records if n_records > 0 else 0.0
        if exec_fail_rate >= _EXEC_FAILURE_INVALID_RATE:
            breakdown["all_execution_failed"] = True
            breakdown["execution_failure_rate"] = round(exec_fail_rate, 4)
    return composite, breakdown, per_sample_aligned


def run_workflow_and_eval(
    samples: List[Dict[str, Any]],
    graph: Optional["WFGraph"] = None,
    out_dir: Path = Path("."),
    verbose: bool = True,
    workflow_llm: Optional[str] = None,
    dataset_adapter: Union[str, Dict[str, Any], None] = "toolbench",
    score_weights: Optional[Dict[str, float]] = None,
    exec_config: Optional[Dict[str, Any]] = None,
    rollout_id: Optional[str] = None,
    working_memory: Optional[Any] = None,
    judge_llm: Optional[str] = None,
) -> Tuple[Dict[str, Any], List[Dict], set, set]:
    """Run the workflow on samples, evaluate, and return (metrics, failed_records, answer_failed, tool_failed)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = out_dir / "predictions.jsonl"
    samples_path = out_dir / "samples.jsonl"
    adapter = get_dataset_adapter(dataset_adapter) if isinstance(dataset_adapter, str) else (dataset_adapter or get_dataset_adapter("toolbench"))
    if callable(adapter.get("validate_samples")):
        adapter["validate_samples"](samples)
    run_workflow_on_validation(
        samples, graph=graph, predictions_path=predictions_path,
        samples_path=samples_path, verbose=verbose, workflow_llm=workflow_llm,
        dataset_adapter=adapter, exec_config=exec_config,
        rollout_id=rollout_id, working_memory=working_memory,
    )
    adapter["run_evaluation"](samples_path, predictions_path, out_dir, judge_llm=judge_llm)
    records, answer_failed, tool_failed = adapter["extract_failures"](out_dir)
    metrics = {
        "num_failed": len(records),
        "answer_failed": list(answer_failed),
        "tool_failed": list(tool_failed),
    }
    score_sample_fn = adapter["score_sample"]
    effective_weights = score_weights if score_weights is not None else adapter.get("score_weights")
    composite, breakdown, per_sample_composite = compute_composite_score(
        out_dir, len(samples), weights=effective_weights, score_sample_fn=score_sample_fn,
    )
    metrics["composite_score"] = composite
    metrics["score_breakdown"] = breakdown
    metrics["answer_score"] = breakdown.get("answer_avg", 0.0)
    metrics["tool_score"] = breakdown.get("tool_avg", 0.0)
    metrics["per_sample_composite"] = per_sample_composite
    return metrics, records, answer_failed, tool_failed


register_dataset_adapter("toolbench", _toolbench_adapter_factory)
