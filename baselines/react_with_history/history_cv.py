"""Budgeted, restartable ReAct + retrieved training-history CV experiment."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time

from baselines.all_agent.run_baseline import ROOT, SPLIT_ROOT, dataset_fingerprint, export_history
from baselines.all_agent.repeat_cv import clean_environment
from src.evaluation.split_integrity import load_query_splits, normalize_query, validate_query_splits


DEFAULT_SELECTION = ROOT / "outputs/ab_test/all_agent_4o_mini_t0p7_repeat10_50each_20261026/manifest.json"
DEFAULT_HISTORY = ROOT / "outputs/ab_test/all_agent_4o_30rounds_20261024"
DEFAULT_OUT = ROOT / "outputs/ab_test/react_history_mini_t0p7_repeat10_50each_20261026"
WORKER = "baselines.react_with_history.history_cv_worker"
MODULE = "baselines.react_with_history.history_cv"
HISTORY_HEADER = (
    "Training-only API annotations, not execution logs. They contain no observations, "
    "parameter values, verified call order, or final answers. Use them as hints; "
    "call only currently available APIs and infer parameters from the current request.\n"
)


def react_environment() -> dict[str, str]:
    env = clean_environment("gpt-4o-mini")
    # Retries belong to durable per-call attempts, not an opaque inner loop.
    env["LLM_MAX_RETRIES"] = "0"
    return env


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def durable_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        descriptor = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def write_json(path: Path, value) -> None:
    durable_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", normalize_query(text))


def retrieve_history(query: str, records: list[dict], top_k: int = 3) -> list[dict]:
    """Deterministic BM25 over opt query text only; no model/API/GT retrieval."""
    documents = [Counter(_tokens(row["query"])) for row in records]
    frequency = Counter(token for doc in documents for token in doc)
    average = sum(sum(doc.values()) for doc in documents) / max(len(documents), 1)
    query_tokens = set(_tokens(query))
    scored = []
    for index, (record, document) in enumerate(zip(records, documents)):
        if normalize_query(record["query"]) == normalize_query(query):
            continue
        length = sum(document.values())
        score = 0.0
        for token in query_tokens:
            count = document[token]
            if count:
                idf = math.log(1 + (len(records) - frequency[token] + 0.5) / (frequency[token] + 0.5))
                score += idf * count * 2.5 / (count + 1.5 * (0.25 + 0.75 * length / max(average, 1)))
        scored.append((-score, index, record))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [record for _score, _index, record in scored[:top_k]]


def _clip_bytes(text: str, limit: int) -> str:
    return text.encode("utf-8")[:max(0, limit)].decode("utf-8", errors="ignore")


def history_context(records: list[dict], max_bytes: int = 3000) -> str:
    """A conservative UTF-8 byte cap avoids paying for a tokenizer dependency.

    API identifiers are never sliced into partial names. Truncated annotations
    explicitly record their omitted count. No execution observations are invented.
    """
    available = max_bytes - len(HISTORY_HEADER.encode())
    if available < 256 * len(records) or not records:
        raise ValueError("History budget is too small for the selected cases")
    per_case = available // len(records)
    cases = []
    for record in records:
        case = {"training_query_id": record["query_id"], "query": _clip_bytes(record["query"], 420),
                "annotated_apis": record["tool_sequence"],
                "api_notes": [{"tool_name": api["tool_name"], "api_name": api["api_name"],
                               "description": _clip_bytes(api.get("description", ""), 100)}
                              for api in record.get("api_descriptions", [])[:2]]}
        encode = lambda: json.dumps(case, ensure_ascii=False, separators=(",", ":"))
        if len(encode().encode()) + 1 > per_case:
            case.pop("api_notes", None)
        while len(encode().encode()) + 1 > per_case and len(case["query"].encode()) > 80:
            case["query"] = _clip_bytes(case["query"], len(case["query"].encode()) - 40)
        while len(encode().encode()) + 1 > per_case and case["annotated_apis"]:
            case["annotated_apis"] = case["annotated_apis"][:-1]
            case["omitted_api_count"] = len(record["tool_sequence"]) - len(case["annotated_apis"])
        if not case["annotated_apis"]:
            raise ValueError("A history case cannot fit its API identifiers in the budget")
        cases.append(encode())
    context = HISTORY_HEADER + "\n".join(cases)
    if len(context.encode()) > max_bytes:
        raise ValueError("History context exceeded the frozen byte budget")
    return context


def verify_manifest(root: Path, manifest: dict) -> None:
    if (manifest.get("method") != "ReAct+History" or manifest.get("model") != "gpt-4o-mini"
            or manifest.get("judge_model") not in ("gpt-4o", "gpt-4o-mini")
            or manifest.get("execution_temperature") != 0.7 or manifest.get("runs") != 10
            or manifest.get("score_weights") != {"answer": 0.6, "tool": 0.4}):
        raise ValueError("Frozen ReAct+History protocol is invalid")
    frozen_budget = {"max_steps": 6, "max_tokens_per_call": 700, "completion_token_budget": 4900,
                     "shortlist_k": 20, "history_top_k": 3, "history_max_bytes": 3000,
                     "judge_temperature": 0.0, "rerank_model": "gpt-4o-mini",
                     "split": "test_seen_query", "ddof": 1, "test_memory_updates": False,
                     "transport_retries": 0}
    if any(manifest.get(key) != value for key, value in frozen_budget.items()):
        raise ValueError("Frozen retrieval/execution budget changed")
    source_selection = Path(manifest["source_selection_manifest"])
    if sha256(source_selection) != manifest["source_selection_sha256"]:
        raise ValueError("Source selection manifest changed")
    if (manifest["n_queries"] != sum(len(spec["queries"]) for spec in manifest["domains"].values())
            or manifest["total_runs"] != manifest["n_queries"] * manifest["runs"]):
        raise ValueError("Frozen query/run counts are inconsistent")
    for domain, spec in manifest["domains"].items():
        if dataset_fingerprint(domain) != spec["dataset_fingerprint"]:
            raise ValueError(f"Current dataset differs from the frozen selection: {domain}")
        directory = SPLIT_ROOT / domain / f"{domain}-G2"
        validate_query_splits(directory)
        splits = load_query_splits(directory)
        seen = {str(row["query_id"]): row["query"] for row in splits["test_seen_query"]}
        if len(spec["queries"]) != 50 or len({str(row["query_id"]) for row in spec["queries"]}) != 50:
            raise ValueError(f"Expected exactly 50 unique queries: {domain}")
        for key, hash_key in (("selection_file", "selection_sha256"), ("history_file", "history_sha256")):
            path = (root / spec[key]).resolve()
            if not path.is_relative_to(root.resolve()) or sha256(path) != spec[hash_key]:
                raise ValueError(f"Frozen history/selection changed: {domain}")
        selection = read_json(root / spec["selection_file"])
        if [(str(row["query_id"]), row["query"]) for row in selection] != [
                (str(row["query_id"]), row["query"]) for row in spec["queries"]]:
            raise ValueError(f"Selection order or text changed: {domain}")
        opt_ids = {str(row["query_id"]) for row in splits["opt"]}
        for row in selection:
            if seen.get(str(row["query_id"])) != row["query"]:
                raise ValueError(f"Selected query left current seen split: {domain}")
            if len(row["history_context"].encode()) > manifest["history_max_bytes"]:
                raise ValueError("Selected history exceeds budget")
            if any(str(qid) not in opt_ids for qid in row["history_query_ids"]):
                raise ValueError("Retrieved history escaped opt-only whitelist")


def prepare(root: Path, selection_manifest: Path, history_root: Path, judge_model: str = "gpt-4o") -> dict:
    root, selection_manifest, history_root = root.resolve(), selection_manifest.resolve(), history_root.resolve()
    path = root / "manifest.json"
    if path.exists():
        manifest = read_json(path)
        if (manifest["judge_model"] != judge_model or manifest["source_selection_manifest"] != str(selection_manifest)
                or manifest["history_source_root"] != str(history_root)):
            raise ValueError("Resume must use the same history, selection, and judge model")
        verify_manifest(root, manifest)
        return manifest
    if root.exists() and any(root.iterdir()):
        raise ValueError("Output directory has files but no frozen manifest")
    previous = read_json(selection_manifest)
    domains, payloads = {}, {}
    for domain, spec in previous["domains"].items():
        if dataset_fingerprint(domain) != spec["dataset_fingerprint"]:
            raise ValueError("Source query selection is stale")
        queries = spec["queries"]
        if len(queries) != 50:
            raise ValueError("Expected 50 selected queries in each domain")
        source = history_root / domain / "all_agent/training_history.json"
        records = read_json(source)
        if records != export_history(domain):
            raise ValueError(f"Archived history differs from current opt-only export: {domain}")
        selected = []
        for query in queries:
            retrieved = retrieve_history(query["query"], records, 3)
            if len(retrieved) != 3:
                raise ValueError("Too few distinct training history records")
            selected.append({**query, "history_context": history_context(retrieved),
                             "history_query_ids": [row["query_id"] for row in retrieved],
                             "history_budget_bytes": 3000})
        selection_payload = (json.dumps(selected, ensure_ascii=False, indent=2) + "\n").encode()
        history_payload = source.read_bytes()
        payloads[f"{domain}/selected_history.json"] = selection_payload
        payloads[f"{domain}/history_pool.json"] = history_payload
        domains[domain] = {"queries": queries, "dataset_fingerprint": spec["dataset_fingerprint"],
                           "selection_file": f"{domain}/selected_history.json",
                           "selection_sha256": hashlib.sha256(selection_payload).hexdigest(),
                           "history_file": f"{domain}/history_pool.json",
                           "history_sha256": hashlib.sha256(history_payload).hexdigest(),
                           "history_records": len(records), "opt_only": True}
    manifest = {"schema_version": 1, "created_at": now(), "method": "ReAct+History",
                "source_selection_manifest": str(selection_manifest),
                "source_selection_sha256": sha256(selection_manifest), "history_source_root": str(history_root),
                "model": "gpt-4o-mini", "rerank_model": "gpt-4o-mini", "judge_model": judge_model,
                "execution_temperature": 0.7, "judge_temperature": 0.0, "runs": 10,
                "score_weights": {"answer": 0.6, "tool": 0.4}, "split": "test_seen_query", "ddof": 1,
                "max_steps": 6, "max_tokens_per_call": 700, "completion_token_budget": 4900,
                "shortlist_k": 20, "history_top_k": 3, "history_max_bytes": 3000,
                "history_retrieval": "Local deterministic BM25 over opt query text only; no paid retrieval calls",
                "history_type": "GT proxy API annotations, not real execution logs",
                "history_budget_note": "Conservative UTF-8 byte cap; no tokenizer download or retrieval-model cost",
                "transport_retries": 0,
                "budget_scope": "All execution chat max-token reservations, including parameter filling; judge cost separate",
                "resume_protocol": "Per-reply/action/observation durable checkpoints; unknown inflight model costs marked",
                "test_memory_updates": False, "n_queries": sum(len(spec["queries"]) for spec in domains.values()),
                "total_runs": 10 * sum(len(spec["queries"]) for spec in domains.values()), "domains": domains}
    root.mkdir(parents=True, exist_ok=True)
    for filename, payload in payloads.items():
        durable_bytes(root / filename, payload)
    write_json(path, manifest)
    verify_manifest(root, manifest)
    return manifest


def _alive(pid, root: Path, module: str, domain: str | None = None) -> bool:
    try:
        directory = Path("/proc") / str(int(pid))
        if (directory / "stat").read_text().rsplit(")", 1)[1].strip().split()[0] == "Z":
            return False
        command = [part.decode() for part in (directory / "cmdline").read_bytes().split(b"\0") if part]
        if module not in command or "--out-dir" not in command:
            return False
        if Path(command[command.index("--out-dir") + 1]).resolve() != root.resolve():
            return False
        if module == WORKER:
            return ("--domain" in command and (domain is None or command[command.index("--domain") + 1] == domain))
        return "--supervise" in command and not {"--status", "--detach", "--ensure-running"}.intersection(command)
    except (OSError, ValueError, TypeError, IndexError):
        return False


def status(root: Path) -> dict:
    root = root.resolve()
    manifest = read_json(root / "manifest.json")
    p = read_json(root / "progress.json") if (root / "progress.json").exists() else {}
    domains = {}
    for domain in manifest["domains"]:
        path = root / domain / "progress.json"
        item = read_json(path) if path.exists() else {"state": "pending", "completed_runs": 0}
        domains[domain] = {**item, "worker_alive": _alive(item.get("pid"), root, WORKER, domain)}
    summary_path = root / "cv_summary.json"
    return {"observed_at": now(), "state": p.get("state", "prepared"), "out_dir": str(root),
            "supervisor_alive": _alive(p.get("pid"), root, MODULE), "domains": domains,
            "completed_runs": sum(item.get("completed_runs", 0) for item in domains.values()),
            "total_runs": manifest["total_runs"], "model": manifest["model"], "judge_model": manifest["judge_model"],
            "counts": read_json(summary_path).get("counts", {}) if summary_path.exists() else {},
            "error": p.get("error"), "recovery": read_json(root / "recovery/installation.json")
            if (root / "recovery/installation.json").exists() else None}


def supervise(root: Path, workers: int = 2, max_restarts: int = 2) -> None:
    from baselines.all_agent.cv_stats import summarize

    manifest = read_json(root / "manifest.json")
    verify_manifest(root, manifest)
    lock = (root / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    old = read_json(root / "progress.json") if (root / "progress.json").exists() else {}
    attempts = {domain: old.get("attempts", {}).get(domain, 0) for domain in manifest["domains"]}
    retries = {domain: old.get("transient_retries", {}).get(domain, 0) for domain in manifest["domains"]}
    running, pending, completed, errors = {}, [], [], {}
    for domain in manifest["domains"]:
        path = root / domain / "progress.json"
        item = read_json(path) if path.exists() else {}
        if item.get("state") == "complete":
            completed.append(domain)
        elif _alive(item.get("pid"), root, WORKER, domain):
            running[domain] = {"pid": item["pid"], "process": None}
        else:
            pending.append(domain)
    (root / "logs").mkdir(exist_ok=True)
    progress = {"state": "running", "pid": os.getpid(), "started_at": old.get("started_at", now()),
                "workers": workers, "attempts": attempts, "transient_retries": retries}
    activity = {}
    try:
        while pending or running:
            while pending and len(running) < workers and not errors:
                domain = pending.pop(0)
                attempts[domain] += 1
                command = [sys.executable, "-u", "-B", "-m", WORKER, "--out-dir", str(root), "--domain", domain]
                with (root / "logs" / f"{domain}_attempt_{attempts[domain]:03d}.log").open("a") as stream:
                    proc = subprocess.Popen(command, cwd=ROOT, env=react_environment(),
                                            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                            start_new_session=True)
                running[domain] = {"pid": proc.pid, "process": proc}
                print(f"[react-history] start {domain} pid={proc.pid}", flush=True)
            for domain, entry in list(running.items()):
                proc = entry["process"]
                code = proc.poll() if proc is not None else (None if _alive(entry["pid"], root, WORKER, domain) else 0)
                if code is None:
                    continue
                running.pop(domain)
                path = root / domain / "progress.json"
                item = read_json(path) if path.exists() else {}
                if item.get("state") == "complete" and code == 0:
                    completed.append(domain)
                elif item.get("error_kind") == "transient" and retries[domain] < max_restarts:
                    retries[domain] += 1
                    pending.append(domain)
                else:
                    errors[domain] = {"exit_code": code, "kind": item.get("error_kind", "unknown"),
                                      "message": item.get("error", "Worker stopped without a checkpoint")}
            summary = summarize(root, manifest)
            alerts = {}
            for domain in running:
                path = root / domain / "progress.json"
                item = read_json(path) if path.exists() else {}
                phase = (item.get("phase"), item.get("current_query_id"), item.get("current_run"), item.get("completed_runs"))
                prior, changed = activity.get(domain, (None, time.monotonic()))
                if phase != prior:
                    changed = time.monotonic()
                activity[domain] = (phase, changed)
                if time.monotonic() - changed > 2400:
                    alerts[domain] = {"kind": "stalled_stage", "phase": item.get("phase")}
            progress.update(heartbeat_at=now(), completed_domains=completed,
                            active_workers={domain: entry["pid"] for domain, entry in running.items()},
                            pending_domains=pending, statistics_counts=summary["counts"], alerts=alerts)
            if errors:
                progress.update(error=errors, state="draining_after_failure" if running else "failed")
                if not running:
                    raise RuntimeError("Worker failed; automatic recovery will not bypass an explicit error")
            write_json(root / "progress.json", progress)
            if pending or running:
                time.sleep(10)
        counts = summarize(root, manifest)["counts"]
        if (counts["runs_valid"] != manifest["total_runs"] or counts["queries_complete"] != manifest["n_queries"]
                or counts["runs_invalid"] or counts["runs_missing"] or counts["runs_judge_unavailable"]):
            raise RuntimeError("Incomplete CV records after workers exited")
        progress.update(state="complete", completed_at=now(), heartbeat_at=now(), active_workers={}, statistics_counts=counts)
        write_json(root / "progress.json", progress)
    except BaseException as exc:
        progress.update(state="failed", heartbeat_at=now(), error=progress.get("error") or {"message": str(exc)})
        write_json(root / "progress.json", progress)
        raise
    finally:
        lock.close()


def launch(root: Path, workers: int = 2, max_restarts: int = 2) -> dict:
    with (root / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        snap = status(root)
        if snap["state"] == "complete" or snap["supervisor_alive"]:
            return {"state": "already_complete" if snap["state"] == "complete" else "already_running"}
        launcher = root / "launcher.json"
        if launcher.exists() and _alive(read_json(launcher).get("pid"), root, MODULE):
            return {"state": "already_running"}
        command = [sys.executable, "-u", "-B", "-m", MODULE, "--out-dir", str(root),
                   "--workers", str(workers), "--max-restarts", str(max_restarts), "--supervise"]
        (root / "logs").mkdir(exist_ok=True)
        with (root / "logs/supervisor.log").open("a") as output:
            proc = subprocess.Popen(command, cwd=ROOT, env=react_environment(), stdin=subprocess.DEVNULL,
                                    stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        write_json(launcher, {"pid": proc.pid, "started_at": now(), "command": command})
        return {"state": "launched", "pid": proc.pid, "out_dir": str(root)}


def install_recovery(root: Path) -> dict:
    """Register only this experiment's idempotent launcher in the user's cron."""
    manifest = read_json(root / "manifest.json")
    verify_manifest(root, manifest)
    recovery = root / "recovery"
    recovery.mkdir(exist_ok=True)
    (root / "logs").mkdir(exist_ok=True)
    old = subprocess.run(["crontab", "-l"], text=True, capture_output=True)
    if old.returncode not in (0, 1) or (old.returncode == 1 and "no crontab" not in old.stderr.lower()):
        raise RuntimeError(f"Cannot safely read the current crontab: {old.stderr.strip()}")
    marker = "codex-react-history-cv-" + hashlib.sha256(str(root).encode()).hexdigest()[:12]
    command = " ".join(shlex.quote(value) for value in (
        sys.executable, "-u", "-B", str(ROOT / "scripts/resume_react_history_cv.py"),
        "--out-dir", str(root), "--ensure-running"))
    command += " >> " + shlex.quote(str(root / "logs/recovery.log")) + " 2>&1"
    entries = [f"@reboot {command} # {marker}", f"*/5 * * * * {command} # {marker}"]
    remaining = [line for line in old.stdout.splitlines() if marker not in line]
    new_text = "\n".join(remaining + entries) + "\n"
    original_backup = recovery / "crontab.before.txt"
    if not original_backup.exists():
        durable_bytes(original_backup, old.stdout.encode())
    versioned_backup = recovery / ("crontab.before." + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".txt")
    durable_bytes(versioned_backup, old.stdout.encode())
    durable_bytes(recovery / "crontab.new.txt", new_text.encode())
    result = subprocess.run(["crontab", "-"], input=new_text, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"Failed to install recovery crontab: {result.stderr.strip()}")
    installed = subprocess.run(["crontab", "-l"], text=True, capture_output=True, check=True).stdout
    if any(entry not in installed.splitlines() for entry in entries):
        raise RuntimeError("Recovery crontab verification failed")
    value = {"installed_at": now(), "mode": "user crontab @reboot and every five minutes", "marker": marker,
             "entries": entries, "backup": str(versioned_backup), "original_backup": str(original_backup),
             "stop_file": str(root / "STOP"),
             "stops_on_complete_or_explicit_error": True}
    write_json(recovery / "installation.json", value)
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--selection-manifest", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--history-root", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--judge-model", choices=("gpt-4o", "gpt-4o-mini"), default="gpt-4o")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-restarts", type=int, default=2)
    action = parser.add_mutually_exclusive_group()
    for name in ("prepare-only", "status", "detach", "supervise", "ensure-running", "install-recovery"):
        action.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 4 or not 0 <= args.max_restarts <= 3:
        parser.error("workers must be 1..4 and max-restarts 0..3")
    root = args.out_dir.resolve()
    if args.status:
        print(json.dumps(status(root), ensure_ascii=False, indent=2))
        return
    if args.ensure_running:
        if not (root / "manifest.json").exists():
            return
        if (root / "STOP").exists():
            print(json.dumps({"state": "no_action", "reason": "STOP file present"}))
            return
        snap = status(root)
        if snap["state"] in ("failed", "complete", "draining_after_failure") or snap["supervisor_alive"]:
            print(json.dumps({"state": "no_action", "recorded_state": snap["state"]}))
            return
        verify_manifest(root, read_json(root / "manifest.json"))
        print(json.dumps(launch(root, args.workers, args.max_restarts)))
        return
    manifest = prepare(root, args.selection_manifest, args.history_root, args.judge_model)
    if args.prepare_only:
        print(json.dumps({"state": "prepared", "queries": manifest["n_queries"], "runs": manifest["total_runs"],
                          "model": manifest["model"], "judge_model": manifest["judge_model"], "out_dir": str(root)}, indent=2))
    elif args.install_recovery:
        print(json.dumps(install_recovery(root), ensure_ascii=False, indent=2))
    elif args.supervise:
        supervise(root, args.workers, args.max_restarts)
    else:
        print(json.dumps(launch(root, args.workers, args.max_restarts), indent=2))


if __name__ == "__main__":
    main()
