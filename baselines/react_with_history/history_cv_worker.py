"""Resumable, domain-isolated ReAct + retrieved-history repeated evaluations.

Only query text, a fixed allowed API shortlist, and frozen optimization-history
examples reach the agent. Rich scoring samples are kept outside that interface.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

from baselines.all_agent import cv_worker as shared
from baselines.react_with_history.history_cv import durable_bytes, write_json


COST_FIELDS = ("calls", "prompt_tokens", "completion_tokens", "total_tokens", "latency_seconds")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _object_sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _one(path: Path) -> dict:
    return shared._one(path)


def _write_jsonl(path: Path, row: dict) -> None:
    durable_bytes(path, (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))


def _profile(manifest: dict) -> None:
    runs = manifest.get("runs")
    unseen = manifest.get("experiment_kind") == "unseen_generalization"
    valid_split_runs = (
        manifest.get("split") == "test_unseen_tool" and type(runs) is int and 1 <= runs <= 20
        if unseen else manifest.get("split") == "test_seen_query" and type(runs) is int and runs == 10
    )
    allowed_models = ("gpt-4o-mini", "DeepSeek-V3.2", "deepseek-v3", "qwen3-32b") if unseen else ("gpt-4o-mini",)
    if (manifest.get("method") != "ReAct+History" or manifest.get("model") not in allowed_models
            or manifest.get("judge_model") not in ("gpt-4o", "gpt-4o-mini")
            or manifest.get("execution_temperature") != 0.7 or manifest.get("judge_temperature", 0) != 0
            or not valid_split_runs
            or manifest.get("max_steps") != 6 or manifest.get("shortlist_k") != 20
            or manifest.get("history_top_k") != 3
            or manifest.get("max_tokens_per_call") != 700 or manifest.get("completion_token_budget") != 4900
            or manifest.get("transport_retries") != 0
            or manifest.get("score_weights") != {"answer": 0.6, "tool": 0.4}):
        raise shared.WorkerFailure("Unexpected frozen ReAct+History profile", "configuration")
    shared._policy(manifest)


def _disable_transport_retries(client: Any, settings_object: Any = None) -> Any:
    """One audited reservation must correspond to at most one transport request."""
    if settings_object is None:
        from config.settings import settings as settings_object
    previous_retries, previous_sdk = settings_object.llm_max_retries, getattr(client, "_client", None)
    if previous_sdk is None or not callable(getattr(previous_sdk, "with_options", None)):
        raise shared.WorkerFailure("Cannot disable SDK transport retries on this client", "configuration")
    replacement = previous_sdk.with_options(max_retries=0)
    settings_object.llm_max_retries = 0
    client._client = replacement

    def restore() -> None:
        client._client = previous_sdk
        settings_object.llm_max_retries = previous_retries

    return restore


def _load_selection(root: Path, manifest: dict, domain: str) -> tuple[dict, dict[str, dict]]:
    spec = manifest["domains"][domain]
    path = (root / spec["selection_file"]).resolve()
    if not path.is_relative_to(root) or _sha(path) != spec["selection_sha256"]:
        raise shared.WorkerFailure("Selected history file/hash mismatch", "configuration")
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise shared.WorkerFailure("Selected history must be a nonempty list", "configuration")
    expected = spec["queries"]
    if ([(str(row.get("query_id")), row.get("query")) for row in rows]
            != [(str(row["query_id"]), row["query"]) for row in expected]):
        raise shared.WorkerFailure("History selection order/queries disagree with manifest", "configuration")
    if len({str(row["query_id"]) for row in rows}) != len(rows):
        raise shared.WorkerFailure("Duplicate selected query IDs", "configuration")
    by_id = {}
    for row in rows:
        qid = str(row["query_id"])
        if not re.fullmatch(r"[A-Za-z0-9_-]+", qid):
            raise shared.WorkerFailure("Unsafe query ID", "configuration")
        context, history_ids = row.get("history_context"), row.get("history_query_ids")
        limit = row.get("history_budget_bytes", manifest.get("history_max_bytes", 3000))
        if (not isinstance(context, str) or not context.strip()
                or type(limit) is not int or not 0 < limit <= manifest.get("history_max_bytes", 3000)
                or len(context.encode("utf-8")) > limit
                or not isinstance(history_ids, list) or len(history_ids) != 3
                or len({str(value) for value in history_ids}) != 3):
            raise shared.WorkerFailure(f"Invalid frozen history context for query_id={qid}", "configuration")
        by_id[qid] = row
    return spec, by_id


def _prepare_runtime(manifest: dict, domain: str, spec: dict, selection: dict[str, dict], directory: Path) -> dict:
    from baselines.all_agent.evaluation import DomainEvaluator
    from baselines.all_agent.run_baseline import SPLIT_ROOT, dataset_fingerprint
    from baselines.react_with_history.history_agent import react_once_resumable
    from baselines.react.react_agent import _shortlist
    from src.evaluation.split_integrity import load_query_splits, normalize_query
    from src.evaluation.toolbench_adapter import run_evaluation
    from src.llm.client import get_llm_client
    from src.llm.cost_tracker import get_tracker, use_tag
    from src.workflow.tool_usage_memory import set_tool_usage_memory

    if dataset_fingerprint(domain) != spec["dataset_fingerprint"]:
        raise shared.WorkerFailure("Current dataset differs from frozen history experiment", "data")
    splits = load_query_splits(SPLIT_ROOT / domain / f"{domain}-G2")
    opt_ids = {str(row["query_id"]) for row in splits["opt"]}
    opt_text = {normalize_query(row["query"]) for row in splits["opt"]}
    for row in selection.values():
        if any(str(qid) not in opt_ids for qid in row["history_query_ids"]):
            raise shared.WorkerFailure("History references a query outside the current optimization split", "data")
        if normalize_query(row["query"]) in opt_text:
            raise shared.WorkerFailure("Selected test query overlaps optimization history", "data")
    set_tool_usage_memory(None)
    evaluator = DomainEvaluator(domain, workflow_model=manifest["model"], judge_model=manifest["judge_model"],
                                score_weights=manifest["score_weights"], feedback_limit=0)
    prepared, adapter, allowed = evaluator._prepare(manifest["split"], 0)
    samples = {str(row["query_id"]): row for row in prepared}
    catalog = prepared[0].get("_domain_available_apis") or []
    if not catalog:
        raise shared.WorkerFailure("Empty full-test API catalog", "data")
    for qid, row in selection.items():
        if qid not in samples or not shared._identity(samples[qid], row):
            raise shared.WorkerFailure("Selected query does not match full current test split", "data")
        shared._check_ground_truth(samples[qid])
    shortlists = {qid: _shortlist(row["query"], catalog, manifest["shortlist_k"])
                  for qid, row in selection.items()}
    catalog_config = {"domain": domain, "catalog_api_count": len(catalog), "allowed_tool_count": len(allowed),
                      "full_split_samples": len(prepared), "catalog_sha256": _object_sha(catalog),
                      "shortlists_sha256": _object_sha(shortlists), "history_selection_sha256": spec["selection_sha256"]}
    if manifest["split"] == "test_unseen_tool":
        catalog_config["split"] = manifest["split"]
    catalog_path = directory / "catalog_config.json"
    if catalog_path.exists() and shared._json(catalog_path) != catalog_config:
        raise shared.WorkerFailure("Frozen runtime catalog/shortlist changed during resume", "configuration")
    write_json(catalog_path, catalog_config)

    def evaluate(*args: Any, **kwargs: Any) -> Any:
        with use_tag("react_history_judge"):
            return run_evaluation(*args, **kwargs)

    adapter["run_evaluation"] = evaluate
    runtime = {"samples": samples, "adapter": adapter, "selection": selection, "shortlists": shortlists,
               "catalog_config": catalog_config, "tracker": get_tracker(), "agent": react_once_resumable,
               "model_errors": []}
    client = get_llm_client()
    restore_transport = _disable_transport_retries(client)
    try:
        restore_audit = shared._install_chat_audit(runtime, client, manifest, directory / "call_config_audit.json")
        write_json(directory / "transport_config.json", {"application_retries": 0, "sdk_retries": 0,
                                                         "scope": "this_worker_process"})
    except BaseException:
        restore_transport()
        raise

    def restore() -> None:
        restore_audit()
        restore_transport()

    runtime["restore"] = restore
    return runtime


def _execute(runtime: dict, directory: Path, request: dict) -> dict:
    from src.llm.cost_tracker import use_tag

    qid = str(request["query_id"])
    history = runtime["selection"][qid]
    # Deliberately pass no rich scoring sample, GT, required tools, or expected answer.
    with use_tag("react_history_execution"):
        prediction = runtime["agent"](
            query=request["query"], shortlist=copy.deepcopy(runtime["shortlists"][qid]),
            domain=request["domain"], model=request["model"], temperature=request["execution_temperature"],
            max_steps=request["max_steps"], out_dir=directory / "agent",
            history_context=history["history_context"], token_budget=request["completion_token_budget"],
        )
    if (not isinstance(prediction, dict) or prediction.get("query", request["query"]) != request["query"]
            or not isinstance(prediction.get("final_answer"), str)
            or not isinstance(prediction.get("tool_call_trace"), list)):
        raise shared.WorkerFailure("History agent returned an invalid prediction contract", "invalid_prediction")
    return {**prediction, "query_id": request["query_id"], "query": request["query"]}


def _aggregate_execution_cost(directory: Path) -> None:
    attempts = sorted((directory / "execution_attempts").glob("attempt_*"))
    costs = [shared._json(path / "execution_cost.json") for path in attempts if (path / "execution_cost.json").exists()]
    incomplete = [path.name for path in attempts if not (path / "execution_cost.json").exists()]
    buckets: dict[str, dict] = {}
    for cost in costs:
        for name, values in cost.get("buckets", {}).items():
            bucket = buckets.setdefault(name, {key: 0 for key in COST_FIELDS})
            for key in COST_FIELDS:
                bucket[key] += values.get(key, 0)
    write_json(directory / "execution_cost.json", {
        "method": "ReAct+History", "phase": "execution", "attempts": [str(path.relative_to(directory)) for path in attempts],
        "totals": {key: sum(cost.get("totals", {}).get(key, 0) for cost in costs) for key in COST_FIELDS},
        "buckets": buckets, "elapsed_seconds": sum(cost.get("elapsed_seconds", 0) for cost in costs),
        "status": "incomplete_cost" if incomplete else costs[-1].get("status", "unknown") if costs else "unknown",
        "incomplete_attempts": incomplete, "inflight_cost_unknown": bool(incomplete),
        "resume_policy": "Continue the same agent checkpoint; never restart a completed prediction",
    })


def _execute_attempt(runtime: dict, directory: Path, request: dict) -> dict:
    attempts = directory / "execution_attempts"
    index = 1
    while (attempts / f"attempt_{index:03d}").exists():
        index += 1
    attempt = attempts / f"attempt_{index:03d}"
    attempt.mkdir(parents=True)
    write_json(attempt / "attempt.json", {"started_at": shared._now(), "request_sha256": _object_sha(request)})
    try:
        return shared._measure(runtime, lambda rt, unused, req: _execute(rt, directory, req), attempt, request, "execution")
    finally:
        _aggregate_execution_cost(directory)


def _saved_prediction(directory: Path, request: dict) -> dict | None:
    path = directory / "predictions.jsonl"
    if not path.exists():
        return None
    try:
        prediction = _one(path)
        if (("query_id" in prediction and str(prediction["query_id"]) != str(request["query_id"]))
                or ("query" in prediction and prediction["query"] != request["query"])):
            raise shared.WorkerFailure("Saved prediction belongs to a different query/context", "configuration")
        if not shared._identity(prediction, request):
            raise ValueError("Incomplete saved prediction identity")
        if not isinstance(prediction.get("final_answer"), str) or not isinstance(prediction.get("tool_call_trace"), list):
            raise ValueError("Incomplete saved prediction")
        return prediction
    except (OSError, ValueError) as exc:
        if (directory / "agent" / "checkpoint.json").exists():
            if path.exists():
                backup = directory / f"predictions.incomplete_{_sha(path)}.jsonl"
                if not backup.exists():
                    durable_bytes(backup, path.read_bytes())
            return None
        raise shared.WorkerFailure("Corrupt saved prediction; refusing another execution", "unsafe_execution_resume") from exc


def _ensure_sample(directory: Path, request: dict, sample: dict) -> None:
    path = directory / "samples.jsonl"
    expected = {key: value for key, value in sample.items()
                if not key.startswith("_domain_") and key not in ("require_tools", "require_tool_specs")}
    if path.exists():
        try:
            saved = _one(path)
        except (OSError, ValueError):
            saved = None
        if saved is not None:
            if not shared._identity(saved, request) or _object_sha(saved) != _object_sha(expected):
                raise shared.WorkerFailure("Saved scoring sample identity/data differs from frozen source", "configuration")
            return
        backup = directory / f"samples.incomplete_{_sha(path)}.jsonl"
        if not backup.exists():
            durable_bytes(backup, path.read_bytes())
    _write_jsonl(path, expected)


def _judge_recovery(directory: Path) -> None:
    previous = directory / "judge_inflight_recovery.json"
    unknown = set(shared._json(previous).get("attempts", [])) if previous.exists() else set()
    for attempt in (directory / "judge_attempts").glob("attempt_*"):
        if (attempt / "started.json").exists() and not (attempt / "finished.json").exists():
            unknown.add(attempt.name)
    if unknown:
        write_json(previous, {"attempts": sorted(unknown), "inflight_cost_unknown": True,
                              "reason": "A prior judge started without a durable finished marker; prior charges may be unrecorded"})


def _aggregate_judge_cost(directory: Path) -> None:
    attempts = sorted((directory / "judge_attempts").glob("attempt_*"))
    costs = [shared._json(path / "judge_attempt_001_cost.json") for path in attempts
             if (path / "judge_attempt_001_cost.json").exists()]
    incomplete = [path.name for path in attempts if not (path / "judge_attempt_001_cost.json").exists()]
    recovery = directory / "judge_inflight_recovery.json"
    unknown = bool(incomplete) or (recovery.exists() and shared._json(recovery).get("inflight_cost_unknown", False))
    buckets: dict[str, dict] = {}
    for cost in costs:
        for name, values in cost.get("buckets", {}).items():
            bucket = buckets.setdefault(name, {key: 0 for key in COST_FIELDS})
            for key in COST_FIELDS:
                bucket[key] += values.get(key, 0)
    write_json(directory / "judge_cost.json", {
        "method": "ReAct+History", "phase": "judge", "attempts": [str(path.relative_to(directory)) for path in attempts],
        "totals": {key: sum(cost.get("totals", {}).get(key, 0) for cost in costs) for key in COST_FIELDS},
        "buckets": buckets, "elapsed_seconds": sum(cost.get("elapsed_seconds", 0) for cost in costs),
        "incomplete_attempts": incomplete, "inflight_cost_unknown": unknown,
        "status": "incomplete_cost" if unknown else "complete",
    })


def _judge_attempt(runtime: dict, directory: Path, request: dict) -> None:
    _judge_recovery(directory)
    attempts = directory / "judge_attempts"
    index = 1
    while (attempts / f"attempt_{index:03d}").exists():
        index += 1
    attempt = attempts / f"attempt_{index:03d}"
    attempt.mkdir(parents=True)
    write_json(attempt / "started.json", {"at": shared._now(), "request_sha256": _object_sha(request),
                                          "judge_model": request["judge_model"]})
    try:
        shared._measure(runtime, lambda rt, unused, req: shared._judge(rt, directory, req), attempt, request, "judge")
    except BaseException:
        write_json(attempt / "finished.json", {"at": shared._now(), "status": "failed"})
        raise
    else:
        write_json(attempt / "finished.json", {"at": shared._now(), "status": "returned"})
    finally:
        _aggregate_judge_cost(directory)


def _evaluation(directory: Path, request: dict) -> dict | None:
    path = directory / "eval_results.jsonl"
    if not path.exists():
        return None
    try:
        result = _one(path)
    except (OSError, ValueError):
        return None
    if not shared._identity(result, request):
        raise shared.WorkerFailure("Saved judge record identity mismatch", "configuration")
    return result


def _result(request: dict, prediction: dict, evaluation: dict) -> dict:
    failed = bool(prediction.get("exec_error"))
    missing = not failed and (bool(evaluation.get("judge_unavailable")) or evaluation.get("answer_score") is None)
    if evaluation.get("tool_gt_missing"):
        raise shared.WorkerFailure("Scoring GT is missing", "invalid_ground_truth")
    answer, tool = (0.0, 0.0) if failed else (evaluation.get("answer_score"), evaluation.get("tool_score"))
    if not missing and any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1 for value in (answer, tool)):
        raise shared.WorkerFailure("Invalid numeric evaluation scores", "invalid_scores")
    result = {key: request[key] for key in (
        "method", "domain", "query_id", "query", "run", "model", "judge_model", "rerank_model",
        "execution_temperature", "judge_temperature", "override_scope", "score_weights", "dataset_fingerprint",
        "manifest_sha256", "selection_sha256", "history_context_sha256", "shortlist_sha256",
        "max_steps", "shortlist_k", "history_top_k", "completion_token_budget", "transport_retries",
    )}
    return {**result, "answer_score": answer, "tool_score": tool,
            "ES": None if missing else request["score_weights"]["answer"] * answer + request["score_weights"]["tool"] * tool,
            "exec_error": failed, "judge_unavailable": missing, "completed_at": shared._now()}


def _existing_result(directory: Path, request: dict) -> dict | None:
    path = directory / "result.json"
    if not path.exists():
        return None
    value = shared._json(path)
    if any(value.get(key) != item for key, item in request.items() if key in value or key in (
            "method", "domain", "query_id", "query", "run", "model", "judge_model", "execution_temperature",
            "score_weights", "manifest_sha256", "selection_sha256", "history_context_sha256", "shortlist_sha256")):
        raise shared.WorkerFailure("Saved result configuration/temperature/history identity mismatch", "configuration")
    if value.get("judge_unavailable") or value.get("ES") is None:
        return None
    if any(type(value.get(key)) not in (int, float) or not math.isfinite(value[key]) or not 0 <= value[key] <= 1
           for key in ("answer_score", "tool_score", "ES")):
        raise shared.WorkerFailure("Saved result has invalid scores", "invalid_scores")
    if not math.isclose(value["ES"], .6 * value["answer_score"] + .4 * value["tool_score"], abs_tol=1e-12):
        raise shared.WorkerFailure("Saved ES disagrees with score weights", "invalid_scores")
    return value


def _failure_kind(exc: Exception, runtime: dict | None = None) -> str:
    kind = getattr(exc, "kind", None)
    if kind:
        return kind
    errors = (runtime or {}).get("model_errors", [])
    if any(row.get("kind") == "authentication" for row in errors):
        return "authentication"
    if any(row.get("kind") == "transient" for row in errors):
        return "transient"
    return shared._kind(exc)


def run_worker(root: Path, domain: str) -> dict:
    import fcntl

    root = Path(root).resolve()
    if not domain or Path(domain).name != domain:
        raise ValueError("Invalid domain")
    directory = root / domain
    directory.mkdir(exist_ok=True)
    with (directory / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise shared.WorkerFailure("Another history worker owns this domain", "worker_locked") from exc
        progress = shared._Progress(directory / "progress.json", {
            "method": "ReAct+History", "domain": domain, "pid": __import__("os").getpid(),
            "state": "running", "phase": "preflight", "completed_runs": 0, "total_runs": 0,
            "started_at": shared._now(),
        })
        progress.start()
        runtime = None
        try:
            manifest_path = root / "manifest.json"
            manifest = shared._json(manifest_path)
            _profile(manifest)
            spec, selection = _load_selection(root, manifest, domain)
            shared._environment(manifest["model"])
            runtime = _prepare_runtime(manifest, domain, spec, selection, directory)
            runtime.setdefault("selection", selection)
            completed = 0
            progress.update(phase="running", total_runs=len(spec["queries"]) * manifest["runs"],
                            catalog_config=runtime.get("catalog_config", {}))
            for query in spec["queries"]:
                qid = str(query["query_id"])
                history = selection[qid]
                for run in range(1, manifest["runs"] + 1):
                    run_dir = directory / f"qid_{qid}" / f"run_{run:03d}"
                    run_dir.mkdir(parents=True, exist_ok=True)
                    request = {
                        "method": manifest["method"], "domain": domain, "query_id": query["query_id"], "query": query["query"],
                        "run": run, "model": manifest["model"], "judge_model": manifest["judge_model"],
                        **shared._request_policy(manifest), "score_weights": manifest["score_weights"],
                        "dataset_fingerprint": spec["dataset_fingerprint"], "manifest_sha256": _sha(manifest_path),
                        "selection_sha256": spec["selection_sha256"], "history_context_sha256": _object_sha(history["history_context"]),
                        "history_query_ids": history["history_query_ids"], "history_budget_bytes": history.get("history_budget_bytes", 3000),
                        "shortlist_sha256": _object_sha(runtime["shortlists"][qid]),
                        "max_steps": 6, "shortlist_k": 20, "history_top_k": 3,
                        "max_tokens_per_call": 700, "completion_token_budget": 4900, "transport_retries": 0,
                    }
                    request_path = run_dir / "request.json"
                    if request_path.exists() and shared._json(request_path) != request:
                        raise shared.WorkerFailure("Frozen run request identity changed", "configuration")
                    if not request_path.exists():
                        write_json(request_path, request)
                    progress.update(current_query_id=query["query_id"], current_run=run,
                                    phase="resume_check", completed_runs=completed)
                    _ensure_sample(run_dir, request, runtime["samples"][qid])
                    _judge_recovery(run_dir)
                    if (run_dir / "judge_attempts").exists():
                        _aggregate_judge_cost(run_dir)
                    existing = _existing_result(run_dir, request)
                    prediction = _saved_prediction(run_dir, request)
                    if existing is not None and prediction is not None:
                        completed += 1
                        progress.update(completed_runs=completed)
                        continue
                    if prediction is None:
                        started = run_dir / "execution_started.json"
                        checkpoint = run_dir / "agent" / "checkpoint.json"
                        has_agent_calls = any((run_dir / "agent" / "calls").glob("call_*"))
                        if not checkpoint.exists() and (existing is not None or has_agent_calls):
                            raise shared.WorkerFailure("Prior model calls/result lack a resumable agent checkpoint", "unsafe_execution_resume")
                        if not started.exists():
                            write_json(started, {"started_at": shared._now()})
                        progress.update(phase="executing")
                        runtime["model_errors"].clear()
                        try:
                            prediction = _execute_attempt(runtime, run_dir, request)
                        except Exception as exc:
                            kind = _failure_kind(exc, runtime)
                            if getattr(exc, "kind", None) or kind in ("authentication", "transient") or isinstance(exc, (ValueError, OSError)):
                                raise shared.WorkerFailure(f"History execution interrupted: {exc}", kind) from exc
                            prediction = {"query_id": query["query_id"], "query": query["query"],
                                          "final_answer": "", "tool_call_trace": [], "exec_error": True,
                                          "execution_error": str(exc)}
                        if any(row.get("kind") == "authentication" for row in runtime["model_errors"]):
                            raise shared.WorkerFailure("Execution authentication failed; inspect agent audit", "authentication")
                        _write_jsonl(run_dir / "predictions.jsonl", prediction)
                    if existing is not None:
                        completed += 1
                        progress.update(completed_runs=completed)
                        continue
                    evaluation = _evaluation(run_dir, request)
                    if prediction.get("exec_error"):
                        evaluation = {"query_id": query["query_id"], "query": query["query"], "answer_score": 0.0,
                                      "tool_score": 0.0, "exec_error": True, "answer_failed": ["execution_error"],
                                      "tool_failed": ["execution_error"]}
                        _write_jsonl(run_dir / "eval_results.jsonl", evaluation)
                    elif evaluation is None or evaluation.get("judge_unavailable") or evaluation.get("answer_score") is None:
                        progress.update(phase="judging")
                        runtime["model_errors"].clear()
                        _judge_attempt(runtime, run_dir, request)
                        evaluation = _evaluation(run_dir, request)
                        if any(row.get("kind") == "authentication" for row in runtime["model_errors"]):
                            raise shared.WorkerFailure("Answer judge authentication failed", "authentication")
                    if evaluation is None:
                        raise shared.WorkerFailure("Judge did not save a complete evaluation", "judge_unavailable")
                    result = _result(request, prediction, evaluation)
                    write_json(run_dir / "result.json", result)
                    if result["judge_unavailable"]:
                        # Missing/invalid judge output alone does not establish a
                        # transient network error eligible for automatic retries.
                        errors = runtime.get("model_errors", [])
                        kind = ("authentication" if any(row.get("kind") == "authentication" for row in errors)
                                else "transient" if any(row.get("kind") == "transient" for row in errors) else "unknown")
                        raise shared.WorkerFailure("Answer judge unavailable; keep prediction and resume judging only", kind)
                    completed += 1
                    progress.update(phase="run_complete", completed_runs=completed)
                    print(f"[{domain} ReAct+History] query_id={qid} run={run}/{manifest['runs']} completed={completed}", flush=True)
            return progress.update(state="complete", phase="complete", completed_runs=completed, finished_at=shared._now())
        except Exception as exc:
            return progress.update(state="failed", phase="failed", error=str(exc),
                                   error_kind=_failure_kind(exc, runtime), finished_at=shared._now())
        finally:
            if runtime is not None and runtime.get("restore"):
                runtime["restore"]()
            progress.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--domain", required=True)
    args = parser.parse_args()
    result = run_worker(args.out_dir, args.domain)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["state"] != "complete":
        sys.exit(1)


if __name__ == "__main__":
    main()
