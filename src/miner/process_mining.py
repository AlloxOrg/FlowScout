"""Tool-call event-log construction + high-frequency variant filtering, feeding the
pm4py process-tree initializer (``pm4py_tree.py``). Builds an event log from the
optimization split's validated tool logs, prunes to high-frequency variants, and
optionally dumps pm4py-compatible artifacts. No pm4py dependency here.

Uses explicit validated invocation traces. Relevant-API sets do not establish
execution order and are rejected as mining input.
"""
from __future__ import annotations

import csv
import json
from src.evaluation.records import reference_trace

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# "Tool::API" activity separator.
ACT_SEP = "::"

# Preserve all validated traces by default; filtering is an explicit experiment choice.
DEFAULT_COVERAGE = 1.0     # keep most-frequent variants until ≥ this trace fraction
DEFAULT_MIN_COUNT = 1      # a variant must recur in ≥ this many traces to survive


@dataclass
class EventLog:
    """A tool-call event log: ordered activity sequences keyed by case."""
    traces: List[Tuple[str, List[str]]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.traces)

    def sequences(self) -> List[List[str]]:
        """Activity sequences only (drops case ids)."""
        return [acts for _, acts in self.traces]

    def activity_freq(self) -> Counter:
        """Per-activity trace frequency (counted once per trace it appears in)."""
        c: Counter = Counter()
        for _, acts in self.traces:
            for a in set(acts):
                c[a] += 1
        return c

    def variants(self) -> "Counter[Tuple[str, ...]]":
        """variant tuple → number of traces that follow it exactly."""
        c: Counter = Counter()
        for _, acts in self.traces:
            c[tuple(acts)] += 1
        return c


# §1. Event-log construction


def _record_trace(sample: Dict[str, Any], *, collapse_consecutive: bool = False) -> List[str]:
    """Preserve validated invocation order, including consecutive repeated calls."""
    calls = reference_trace(sample)
    activities = [f"{c['tool_name']}{ACT_SEP}{c['api_name']}" for c in calls]
    if collapse_consecutive:
        raise ValueError("Paper mining preserves repeated invocations; collapsing is unsupported")
    return activities


def _case_id(sample: Dict[str, Any], index: int) -> str:
    qid = sample.get("query_id", sample.get("qid"))
    return str(qid) if qid is not None else f"case_{index}"


def build_event_log(
    samples: Sequence[Dict[str, Any]],
    *,
    tool_whitelist: Optional[Set[str]] = None,
    collapse_consecutive: bool = False,
) -> EventLog:
    """Build a tool-call event log from optimization-set records.

    Args:
        samples: D_opt records carrying explicit reference_trace.
        tool_whitelist: if given, keep only activities whose *tool* name is in this
            set (matches the in-process tool whitelist used at init/opt time). The
            activity is ``Tool::API``; the tool is the part before ``ACT_SEP``.
        collapse_consecutive: drop consecutive duplicate activities.

    Returns:
        An EventLog; empty traces (no valid GT calls) are dropped.
    """
    traces: List[Tuple[str, List[str]]] = []
    for i, s in enumerate(samples):
        acts = _record_trace(s, collapse_consecutive=collapse_consecutive)
        if tool_whitelist is not None:
            acts = [a for a in acts if a.split(ACT_SEP, 1)[0] in tool_whitelist]
        if acts:
            traces.append((_case_id(s, i), acts))
    return EventLog(traces=traces)


# §2. High-frequency variant filtering


def filter_high_frequency_variants(
    log: EventLog,
    *,
    coverage: float = DEFAULT_COVERAGE,
    min_count: int = DEFAULT_MIN_COUNT,
    top_k: Optional[int] = None,
) -> Tuple[EventLog, Dict[str, Any]]:
    """Keep the head of the variant distribution; drop the long tail.

    Variants (ranked by trace count, ties broken by the variant tuple) are kept until
    cumulative coverage reaches ``coverage``; eligible only if recurring in ≥
    ``min_count`` traces, and capped by ``top_k`` when set.

    Returns (filtered_log, report); ``report`` records what was kept/dropped.
    """
    variants = log.variants()
    total = sum(variants.values())
    if total == 0:
        return EventLog(traces=[]), {
            "n_traces_in": 0, "n_traces_kept": 0,
            "n_variants_in": 0, "n_variants_kept": 0,
            "coverage_target": coverage, "coverage_achieved": 0.0,
        }

    ranked = sorted(variants.items(), key=lambda kv: (-kv[1], kv[0]))
    kept_variants: Set[Tuple[str, ...]] = set()
    cum = 0
    for variant, cnt in ranked:
        if cnt < min_count:
            break  # ranked desc → everything after is also below min_count
        if top_k is not None and len(kept_variants) >= top_k:
            break
        kept_variants.add(variant)
        cum += cnt
        if cum / total >= coverage:
            break

    filtered = [(cid, acts) for cid, acts in log.traces if tuple(acts) in kept_variants]
    report = {
        "n_traces_in": total,
        "n_traces_kept": len(filtered),
        "n_variants_in": len(variants),
        "n_variants_kept": len(kept_variants),
        "coverage_target": coverage,
        "coverage_achieved": (len(filtered) / total) if total else 0.0,
        "min_count": min_count,
        "top_k": top_k,
    }
    return EventLog(traces=filtered), report


# Trace statistics + artifact dump (pm4py-compatible)


def trace_stats(log: EventLog) -> Dict[str, Any]:
    """Trace length histogram + scale stats."""
    seqs = log.sequences()
    n = len(seqs)
    hist: Counter = Counter(len(s) for s in seqs)
    total_len = sum(len(s) for s in seqs)
    return {
        "n_traces": n,
        "n_variants": len(log.variants()),
        "n_activities": len({a for s in seqs for a in s}),
        "trace_length_histogram": {str(k): v for k, v in sorted(hist.items())},
        "mean_length": (total_len / n) if n else 0.0,
        "max_length": max((len(s) for s in seqs), default=0),
    }


def dump_artifacts(log: EventLog, out_dir: Path) -> Dict[str, Path]:
    """Write ``event_log.csv`` / ``variants.json`` / ``trace_stats.json``.

    Timestamps are synthetic (fixed epoch + per-event offset): discovery only needs
    consistent ordering within a case, and a fixed base keeps the dump reproducible.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "event_log.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "activity", "timestamp"])
        for cid, acts in log.traces:
            for j, act in enumerate(acts):
                w.writerow([cid, act, f"2020-01-01T00:00:{j:02d}"])

    variants_path = out_dir / "variants.json"
    with open(variants_path, "w", encoding="utf-8") as f:
        json.dump(
            [{"variant": list(v), "count": c}
             for v, c in sorted(log.variants().items(), key=lambda kv: (-kv[1], kv[0]))],
            f, ensure_ascii=False, indent=2,
        )

    stats_path = out_dir / "trace_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(trace_stats(log), f, ensure_ascii=False, indent=2)

    return {"event_log": csv_path, "variants": variants_path, "trace_stats": stats_path}


# Public orchestration


def prepare_event_log(
    samples: Sequence[Dict[str, Any]],
    *,
    tool_whitelist: Optional[Set[str]] = None,
    coverage: float = DEFAULT_COVERAGE,
    min_count: int = DEFAULT_MIN_COUNT,
    top_k: Optional[int] = None,
    out_dir: Optional[Path] = None,
) -> Tuple[EventLog, Dict[str, Any]]:
    """§1+§2: build the event log, filter to high-frequency variants, optionally dump.

    Returns (filtered_log, report); the report merges the filter report with pre/post
    trace stats.
    """
    raw_log = build_event_log(samples, tool_whitelist=tool_whitelist)
    filtered, report = filter_high_frequency_variants(
        raw_log, coverage=coverage, min_count=min_count, top_k=top_k
    )
    report["stats_before"] = trace_stats(raw_log)
    report["stats_after"] = trace_stats(filtered)
    if out_dir is not None:
        report["artifacts"] = {k: str(v) for k, v in dump_artifacts(filtered, out_dir).items()}
    return filtered, report
