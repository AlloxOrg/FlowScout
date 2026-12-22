"""Token + time cost statistics (bucketed by model x tag).

Process-level singleton ``CostTracker``; ``LLMClient`` calls ``record`` after each
successful call. Tags propagate via ``ContextVar`` (thread pools inherit them via
``copy_context()``). ``diff(prev, curr)`` gives per-round increments.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, Optional, Tuple

_DEFAULT_TAG = "uncategorized"
_current_tag: ContextVar[str] = ContextVar("llm_cost_tag", default=_DEFAULT_TAG)

# Accumulated fields (each bucket maintains its own copy)
_FIELDS = ("calls", "prompt_tokens", "completion_tokens", "total_tokens", "latency_seconds")


@contextmanager
def use_tag(tag: str) -> Iterator[None]:
    """Enter a tag scope; nesting automatically restores the outer level."""
    token = _current_tag.set(tag or _DEFAULT_TAG)
    try:
        yield
    finally:
        _current_tag.reset(token)


def current_tag() -> str:
    """Return the tag currently in scope."""
    return _current_tag.get()


def _empty_bucket() -> Dict[str, float]:
    return {k: 0 if k != "latency_seconds" else 0.0 for k in _FIELDS}


class CostTracker:
    """Thread-safe token/latency accumulator bucketed by (model, tag)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: Dict[Tuple[str, str], Dict[str, float]] = {}
        self._wall_start = time.time()

    def record(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_s: float,
        tag: Optional[str] = None,
    ) -> None:
        """Add one call's token and latency counts into the matching bucket."""
        key = (model or "unknown", tag if tag is not None else current_tag())
        pt = int(prompt_tokens or 0)
        ct = int(completion_tokens or 0)
        with self._lock:
            b = self._buckets.setdefault(key, _empty_bucket())
            b["calls"] += 1
            b["prompt_tokens"] += pt
            b["completion_tokens"] += ct
            b["total_tokens"] += pt + ct
            b["latency_seconds"] += float(latency_s or 0.0)

    def snapshot(self) -> Dict[str, Any]:
        """Deep copy of all buckets + totals + wall clock. Bucket keys are serialized
        to ``"<model>|<tag>"`` for JSON friendliness."""
        with self._lock:
            buckets = {f"{m}|{t}": dict(v) for (m, t), v in self._buckets.items()}
        totals = _empty_bucket()
        for v in buckets.values():
            for f in _FIELDS:
                totals[f] += v[f]
        return {
            "wall_clock_seconds": time.time() - self._wall_start,
            "totals": totals,
            "buckets": buckets,
        }

    @staticmethod
    def diff(prev: Optional[Dict[str, Any]], curr: Dict[str, Any]) -> Dict[str, Any]:
        """curr - prev (subtract per-field across buckets and totals). prev=None is treated as a zero baseline."""
        prev_b: Dict[str, Dict[str, float]] = (prev or {}).get("buckets", {}) or {}
        curr_b: Dict[str, Dict[str, float]] = curr.get("buckets", {}) or {}

        def _sub(c: Dict[str, float], p: Dict[str, float]) -> Dict[str, float]:
            return {f: c.get(f, 0) - p.get(f, 0) for f in _FIELDS}

        delta_buckets: Dict[str, Dict[str, float]] = {}
        for k in set(curr_b) | set(prev_b):
            delta_buckets[k] = _sub(curr_b.get(k, _empty_bucket()), prev_b.get(k, _empty_bucket()))
        delta_totals = _sub(curr.get("totals", _empty_bucket()), (prev or {}).get("totals", _empty_bucket()))
        delta_wall = curr.get("wall_clock_seconds", 0.0) - (prev or {}).get("wall_clock_seconds", 0.0)
        return {
            "wall_clock_seconds": delta_wall,
            "totals": delta_totals,
            "buckets": delta_buckets,
        }

    def reset(self) -> None:
        """Clear (for tests only; not called in the normal pipeline)."""
        with self._lock:
            self._buckets.clear()
            self._wall_start = time.time()

    def restore_from_snapshot(self, snap: Dict[str, Any]) -> None:
        """On resume, restore ``snapshot()`` output into ``_buckets`` and move
        ``_wall_start`` back by ``wall_clock_seconds`` for a continuous wall clock.
        ``"<model>|<tag>"`` bucket keys are split back into ``(model, tag)``."""
        buckets = (snap or {}).get("buckets") or {}
        prev_wall = float((snap or {}).get("wall_clock_seconds") or 0.0)
        with self._lock:
            self._buckets.clear()
            for k, v in buckets.items():
                if "|" in k:
                    model, tag = k.split("|", 1)
                else:
                    model, tag = k, _DEFAULT_TAG
                # Field robustness: keep only known _FIELDS, defaulting missing ones to 0
                self._buckets[(model, tag)] = {
                    f: (int(v.get(f, 0)) if f != "latency_seconds" else float(v.get(f, 0.0)))
                    for f in _FIELDS
                }
            self._wall_start = time.time() - prev_wall


_tracker = CostTracker()


def get_tracker() -> CostTracker:
    """Return the process-level CostTracker singleton."""
    return _tracker
