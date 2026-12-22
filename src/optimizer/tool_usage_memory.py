"""Discriminative Tool-Usage Memory.

Records discriminative context (not frequency) for tool retrieval: pos/neg query+hint
tokens per API and vs-sibling win/lose contexts. A discriminative token is the smoothed
log-odds(pos vs neg); feedback scores candidates by overlap with query tokens.

Phase-staged GT gating: Init labels pos/neg with GT-derived tool_score in the ``init``
namespace; Opt labels with gold-free answer_score in ``opt``. query() in Opt/Test reads
only ``opt``, so unseen-tool tests are never contaminated by gold-tool traces.

Persisted to a standalone ``tool_usage_memory.json``; not in mcts_checkpoint.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from src.tools.ToolBench.runners import _retrieval_tokens

# pos/neg labeling thresholds (reward in [0,1]); the middle band carries no signal and is dropped.
POS_THRESH = 0.6
NEG_THRESH = 0.3
# Cold start: query() returns empty when observations are too few; re-rank falls back to pure lexical.
MIN_OBS = 3
# Discriminative tokens: |log-odds| cutoff + top-N.
DISC_MIN_ABS = 0.2
DISC_TOP_N = 20

_NAMESPACES = ("init", "opt")


def _empty_record() -> Dict[str, Any]:
    return {
        "pos_tokens": {},
        "neg_tokens": {},
        "pos_n": 0,
        "neg_n": 0,
        "discriminative_tokens": {},
        "vs_siblings": {},
        "usage_note": "",
        "updates": 0,
    }


def _empty_sibling() -> Dict[str, Any]:
    return {"win_ctx": {}, "lose_ctx": {}, "win_n": 0, "lose_n": 0}


def _bump(bag: Dict[str, int], tokens: Set[str]) -> None:
    for t in tokens:
        bag[t] = bag.get(t, 0) + 1


def _discriminative(pos: Dict[str, int], neg: Dict[str, int],
                    pos_n: int, neg_n: int) -> Dict[str, float]:
    """Smoothed log-odds: score[t] = log( (pos[t]+1)/(pos_n+2) / ((neg[t]+1)/(neg_n+2)) ).

    Keeps the top DISC_TOP_N tokens with |score| >= DISC_MIN_ABS.
    """
    scores: Dict[str, float] = {}
    for t in set(pos) | set(neg):
        p = (pos.get(t, 0) + 1) / (pos_n + 2)
        q = (neg.get(t, 0) + 1) / (neg_n + 2)
        s = math.log(p / q)
        if abs(s) >= DISC_MIN_ABS:
            scores[t] = round(s, 4)
    top = sorted(scores.items(), key=lambda kv: -abs(kv[1]))[:DISC_TOP_N]
    return dict(top)


class ToolUsageMemory:
    """Discriminative tool-usage memory indexed by api_name + sibling (dual namespace)."""

    def __init__(self, persist_path: Optional[Path] = None):
        self._mem: Dict[str, Dict[str, Dict[str, Any]]] = {ns: {} for ns in _NAMESPACES}  # namespace -> api -> record
        self._phase_ns: str = "opt"  # which namespace query() reads (set by set_phase)
        self.persist_path = Path(persist_path) if persist_path else None
        if self.persist_path and self.persist_path.exists():
            self.load(self.persist_path)

    def set_phase(self, enable_gt_tools: bool) -> None:
        """Init(enable_gt_tools=True) → read/write the init namespace; Opt/Test → opt."""
        self._phase_ns = "init" if enable_gt_tools else "opt"

    def update_from_selection(
        self,
        api_name: str,
        query: str,
        capability_hint: str,
        shortlist: List[str],
        reward: float,
        gt_derived: bool,
    ) -> None:
        if not api_name:
            return
        # Write namespace follows the signal source; must match the current phase.
        ns = "init" if gt_derived else "opt"
        assert ns == self._phase_ns, (
            f"namespace/phase mismatch: writing {ns} under phase {self._phase_ns}"
        )
        if reward >= POS_THRESH:
            polarity = "pos"
        elif reward <= NEG_THRESH:
            polarity = "neg"
        else:
            return  # middle band carries no signal

        tokens = _retrieval_tokens(query) | _retrieval_tokens(capability_hint)
        if not tokens:
            return
        rec = self._mem[ns].setdefault(api_name, _empty_record())
        if polarity == "pos":
            _bump(rec["pos_tokens"], tokens)
            rec["pos_n"] += 1
        else:
            _bump(rec["neg_tokens"], tokens)
            rec["neg_n"] += 1

        for sib in shortlist or []:
            if not sib or sib == api_name:
                continue
            sb = rec["vs_siblings"].setdefault(sib, _empty_sibling())
            if polarity == "pos":
                _bump(sb["win_ctx"], tokens)
                sb["win_n"] += 1
            else:
                _bump(sb["lose_ctx"], tokens)
                sb["lose_n"] += 1

        rec["updates"] += 1
        rec["discriminative_tokens"] = _discriminative(
            rec["pos_tokens"], rec["neg_tokens"], rec["pos_n"], rec["neg_n"]
        )

    def query(self, api_name: str) -> Dict[str, Any]:
        """API's discriminative info under the current phase namespace; empty on cold
        start / missing. Opt/Test reads only ``opt``, never leaking init's GT tokens.
        """
        rec = self._mem.get(self._phase_ns, {}).get(api_name)
        empty = {"discriminative_tokens": {}, "usage_note": "", "top_sibling_hint": ""}
        if not rec:
            return empty
        if (rec["pos_n"] + rec["neg_n"]) < MIN_OBS:
            return empty
        top_sib = self._top_sibling_hint(rec)
        return {
            "discriminative_tokens": dict(rec["discriminative_tokens"]),
            "usage_note": rec.get("usage_note", ""),
            "top_sibling_hint": top_sib,
        }

    @staticmethod
    def _top_sibling_hint(rec: Dict[str, Any]) -> str:
        """Sibling with the highest win rate weighted by sample count (a 'prefer over X' hint)."""
        best_sib, best_key = "", -1.0
        for sib, sb in (rec.get("vs_siblings") or {}).items():
            n = sb["win_n"] + sb["lose_n"]
            if n == 0:
                continue
            win_rate = sb["win_n"] / n
            key = win_rate * math.log(n + 1)
            if key > best_key:
                best_key, best_sib = key, sib
        return best_sib

    def save(self, path: Optional[Path] = None) -> None:
        path = Path(path or self.persist_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"namespaces": self._mem}, f, ensure_ascii=False, indent=2)

    def load(self, path: Optional[Path] = None) -> bool:
        path = Path(path or self.persist_path)
        if not path.exists():
            return False
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        ns_data = data.get("namespaces") or {}
        for ns in _NAMESPACES:
            for api, rec in (ns_data.get(ns) or {}).items():
                merged = _empty_record()
                merged.update(rec)
                # Coerce sub-field types for back-compat.
                merged["pos_tokens"] = dict(rec.get("pos_tokens") or {})
                merged["neg_tokens"] = dict(rec.get("neg_tokens") or {})
                merged["vs_siblings"] = {
                    s: {**_empty_sibling(), **sv}
                    for s, sv in (rec.get("vs_siblings") or {}).items()
                }
                self._mem[ns][api] = merged
        return True

    def iter_records(self, namespace: Optional[str] = None):
        ns = namespace or self._phase_ns
        return list(self._mem.get(ns, {}).items())

    def set_usage_note(self, api_name: str, note: str,
                       namespace: Optional[str] = None) -> None:
        ns = namespace or self._phase_ns
        rec = self._mem.get(ns, {}).get(api_name)
        if rec is not None:
            rec["usage_note"] = note or ""


# Process-level global accessor.
_TOOL_USAGE_MEMORY: Optional[ToolUsageMemory] = None


def set_tool_usage_memory(mem: Optional[ToolUsageMemory]) -> None:
    global _TOOL_USAGE_MEMORY
    _TOOL_USAGE_MEMORY = mem


def get_tool_usage_memory() -> Optional[ToolUsageMemory]:
    return _TOOL_USAGE_MEMORY
