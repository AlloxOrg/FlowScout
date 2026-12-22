"""Query Replay Pool — regression protection over historical queries during MCTS.

Records evaluated samples in three LRU-capped categories (success/repaired/hard).
Before promoting a new best workflow, MCTS re-runs sampled historical queries and
rejects promotion if any score regresses past tolerance. Persisted to JSON.

Dataset-agnostic: depends only on the sample dict's generic ``query`` field; the
caller passes in the executable determination.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# The three categories are sampled in round-robin with equal weight.
POOL_CATEGORIES: Tuple[str, ...] = ("success", "repaired", "hard")


def sample_id(sample: Dict[str, Any]) -> str:
    """Stable ID from a sample; prefer the query field, else repr of the whole dict."""
    q = str(sample.get("query") or sample.get("goal") or "")
    if not q:
        q = repr(sorted(sample.items()))
    return hashlib.md5(q.encode("utf-8")).hexdigest()[:16]


def _slim_sample(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Strip the large ``_domain_`` fields (the API catalog can be several MB) since the
    pool is flushed to disk every round. available_apis is rebuilt from the workflow's
    own tools at replay time, so these are not needed.
    """
    return {
        k: v for k, v in sample.items()
        if not str(k).startswith("_domain_")
    }


@dataclass
class _SampleRecord:
    """Cumulative statistics of a single sample in the replay pool."""
    sample: Dict[str, Any]
    n_runs: int = 0
    n_exec: int = 0
    n_fail: int = 0
    last_exec: bool = False
    avg_score: float = 0.0
    best_score: float = 0.0

    def update(self, executable: bool, score: float) -> bool:
        """Return whether this sample failed on its previous run (before this update)."""
        was_failing = (self.n_runs > 0) and (not self.last_exec)
        self.n_runs += 1
        if executable:
            self.n_exec += 1
        else:
            self.n_fail += 1
        self.last_exec = executable
        self.avg_score = ((self.avg_score * (self.n_runs - 1)) + score) / self.n_runs
        if score > self.best_score:
            self.best_score = score
        return was_failing

    @property
    def is_hard(self) -> bool:
        """Hard: evaluated >=2 times and (avg score < 0.5 or failures >= half of runs)."""
        if self.n_runs < 2:
            return False
        return self.avg_score < 0.5 or self.n_fail * 2 >= self.n_runs

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample": self.sample,
            "n_runs": self.n_runs,
            "n_exec": self.n_exec,
            "n_fail": self.n_fail,
            "last_exec": self.last_exec,
            "avg_score": self.avg_score,
            "best_score": self.best_score,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "_SampleRecord":
        return cls(
            sample=_slim_sample(d.get("sample") or {}),
            n_runs=int(d.get("n_runs", 0)),
            n_exec=int(d.get("n_exec", 0)),
            n_fail=int(d.get("n_fail", 0)),
            last_exec=bool(d.get("last_exec", False)),
            avg_score=float(d.get("avg_score", 0.0)),
            best_score=float(d.get("best_score", 0.0)),
        )


@dataclass
class QueryReplayPool:
    """Historical query replay pool: three-category bucketing + LRU eviction + on-disk persistence."""

    max_per_category: int = 30
    persist_path: Optional[Path] = None
    _records: Dict[str, _SampleRecord] = field(default_factory=dict)
    _buckets: Dict[str, List[str]] = field(
        default_factory=lambda: {c: [] for c in POOL_CATEGORIES}
    )

    def __post_init__(self) -> None:
        if self.persist_path is not None:
            self.persist_path = Path(self.persist_path)
            if self.persist_path.exists():
                self._load_from(self.persist_path)

    def record(self, sample: Dict[str, Any], executable: bool, score: float = 0.0) -> None:
        """Record one evaluation result, bucket by category, and flush to disk."""
        sid = sample_id(sample)
        rec = self._records.get(sid)
        if rec is None:
            rec = _SampleRecord(sample=_slim_sample(sample))
            self._records[sid] = rec
        was_failing = rec.update(executable, score)

        if executable:
            self._touch_bucket("success", sid)
            if was_failing:
                self._touch_bucket("repaired", sid)
        if rec.is_hard:
            self._touch_bucket("hard", sid)

        if self.persist_path is not None:
            self._save_to(self.persist_path)

    def record_batch(
        self,
        eval_samples: List[Dict[str, Any]],
        failed_sample_ids: Set[str],
        avg_score: float = 0.0,
        per_sample_scores: Optional[Dict[str, float]] = None,
    ) -> None:
        """Batch-record: a sample is executable if its id is not in failed_sample_ids.

        per_sample_scores: {sample_id: score}, falling back to avg_score; provide it to
        correctly track each query's best_score.
        """
        per_sample_scores = per_sample_scores or {}
        for s in eval_samples:
            sid = sample_id(s)
            executable = sid not in failed_sample_ids
            score = per_sample_scores.get(sid, avg_score)
            self.record(s, executable=executable, score=score)

    def get_best_score(self, sample: Dict[str, Any]) -> float:
        """This sample's historical best score; 0 if never seen."""
        rec = self._records.get(sample_id(sample))
        return rec.best_score if rec else 0.0

    def _touch_bucket(self, cat: str, sid: str) -> None:
        bucket = self._buckets[cat]
        if sid in bucket:
            bucket.remove(sid)
        bucket.append(sid)
        # LRU: drop only from the bucket, keep the entry in _records
        while len(bucket) > self.max_per_category:
            bucket.pop(0)

    def stratified_sample(
        self,
        k: int,
        rng: Optional[random.Random] = None,
    ) -> List[Dict[str, Any]]:
        """Draw k samples with equal weight across categories; pad when one is short."""
        if k <= 0:
            return []
        rng = rng or random.Random()
        per_cat = max(1, k // len(POOL_CATEGORIES))
        picked: List[str] = []
        for cat in POOL_CATEGORIES:
            bucket = self._buckets[cat]
            if not bucket:
                continue
            take = min(per_cat, len(bucket))
            picked.extend(rng.sample(bucket, take))
        # Pad from all known samples at random when short.
        picked = list(dict.fromkeys(picked))
        if len(picked) < k:
            extras = [sid for sid in self._records.keys() if sid not in picked]
            rng.shuffle(extras)
            picked.extend(extras[: k - len(picked)])
        picked = picked[:k]
        return [self._records[sid].sample for sid in picked]

    def __len__(self) -> int:
        return len(self._records)

    def stats(self) -> Dict[str, int]:
        out = {f"n_{c}": len(self._buckets[c]) for c in POOL_CATEGORIES}
        out["n_unique"] = len(self._records)
        return out

    def is_empty(self) -> bool:
        return all(not bucket for bucket in self._buckets.values())

    def _save_to(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "max_per_category": self.max_per_category,
            "records": {sid: rec.to_dict() for sid, rec in self._records.items()},
            "buckets": {c: list(self._buckets.get(c, [])) for c in POOL_CATEGORIES},
        }
        # Atomic write: write to tmp, then rename
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        tmp.replace(path)

    def _load_from(self, path: Path) -> None:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.max_per_category = int(data.get("max_per_category", self.max_per_category))
        self._records = {
            sid: _SampleRecord.from_dict(d)
            for sid, d in (data.get("records") or {}).items()
        }
        buckets_in = data.get("buckets") or {}
        self._buckets = {c: list(buckets_in.get(c, [])) for c in POOL_CATEGORIES}


def check_regression_from_feedback(
    replay_pool: QueryReplayPool,
    per_sample_scores: Dict[str, float],
    anchor_sample_ids: Set[str],
    regression_tolerance: float = 0.05,
    min_pass_rate: float = 0.8,
    verbose: bool = False,
) -> Tuple[bool, Dict[str, Any]]:
    """Promotion regression check reusing this simulate's per-sample scores (no extra
    LLM calls). For each anchor, no-regression iff new_score >= best - tolerance; the
    gate passes iff the no-regression fraction >= min_pass_rate.

    NOTE: call BEFORE record_batch(), else best_score is already refreshed by this round.
    """
    if not anchor_sample_ids:
        return True, {"skipped": True, "reason": "no anchor samples in this rollout"}

    regressions: List[Dict[str, Any]] = []
    no_regress = 0
    n_seen = 0
    for sid in anchor_sample_ids:
        if sid not in per_sample_scores:
            continue
        new_score = float(per_sample_scores[sid])
        rec = replay_pool._records.get(sid)
        best = rec.best_score if rec else 0.0
        n_seen += 1
        if new_score + regression_tolerance >= best:
            no_regress += 1
        else:
            regressions.append({
                "sid": sid,
                "best": round(best, 4),
                "new": round(new_score, 4),
                "delta": round(new_score - best, 4),
            })

    if n_seen == 0:
        return True, {"skipped": True, "reason": "anchors have no recorded scores"}

    pass_rate = no_regress / n_seen
    passed = pass_rate >= min_pass_rate
    info = {
        "skipped": False,
        "n_checked": n_seen,
        "pass_rate": round(pass_rate, 4),
        "min_pass_rate": min_pass_rate,
        "regression_tolerance": regression_tolerance,
        "n_regressions": len(regressions),
        "regressions": regressions[:5],
        "passed": passed,
    }
    if verbose:
        tag = "PASS" if passed else "FAIL"
        print(
            f"    [Regression-Check {tag}] pass_rate={pass_rate:.3f} "
            f"(≥{min_pass_rate}), regressions={len(regressions)}/{n_seen}"
        )
    return passed, info
