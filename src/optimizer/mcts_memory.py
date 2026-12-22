# -*- coding: utf-8 -*-
"""MCTS three-layer memory management system.

Layer 1 TreeIndexMemory — hot: topology identity + search statistics (with eval_memo cache).
Layer 2 WorkingMemory   — single-rollout execution context (RolloutTrace per rollout).
Layer 3 SemanticMemory  — cold: cross-round experience (topology_stats / failure_patterns /
                          prune_rules), persisted to disk.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple, Union

if TYPE_CHECKING:
    from src.workflow.wf_graph import WFGraph

_logger = logging.getLogger(__name__)


def _get_known_static_nodes() -> frozenset:
    """Known static node set from DatasetToolConfig.

    On failure returns {} but warns: an empty set normalizes all nodes to 'LLM_dynamic',
    so the fingerprint can no longer distinguish topologies.
    """
    try:
        from src.nodes.definitions.dataset_config import get_active_dataset_config
        return frozenset(get_active_dataset_config().known_static_nodes)
    except Exception as exc:
        _logger.warning(
            "Failed to load dataset config for fingerprint normalization: %s. "
            "All nodes will be treated as dynamic.", exc,
        )
        return frozenset()


def _canonical_node_id(nid: str) -> str:
    """Normalize dynamic LLM node IDs to 'LLM_dynamic' so naming doesn't change the hash."""
    return nid if nid in _get_known_static_nodes() else "LLM_dynamic"


@dataclass
class WFGraphFingerprint:
    """Structural feature summary of a WFGraph, for hashing/indexing.

    Derived directly from WFGraph (not to_params()). control_block_sigs captures
    control-block internals (conditional/parallel/retry) so different control structures
    hash differently (the old version only covered mutable_chain).
    """
    chain: List[str]                                            # mutable node chain (ordered)
    branches: List[str] = field(default_factory=list)           # nodes with conditional branch out-edges
    retries: List[str] = field(default_factory=list)            # nodes with retry configuration
    parallels: List[str] = field(default_factory=list)          # parallel-structure nodes
    tool_set: List[str] = field(default_factory=list)           # base tool nodes
    loops: List[str] = field(default_factory=list)              # nodes with loop out-edges
    splits: List[str] = field(default_factory=list)             # split-type nodes
    routers: List[str] = field(default_factory=list)            # branch/router nodes
    collapsed: List[str] = field(default_factory=list)          # collapsed nodes
    control_block_sigs: List[str] = field(default_factory=list) # control-block structural signatures
    prompt_sigs: List[str] = field(default_factory=list)        # LLM node prompt-content signatures
    edge_sig: List[str] = field(default_factory=list)           # edge signatures (endpoints + kind; duplicates kept for parallel branch count)

    @classmethod
    def from_graph(cls, graph: "WFGraph") -> "WFGraphFingerprint":
        """Extract structural features directly from WFGraph (not via to_params())."""
        nodes = graph.nodes
        chain = graph.mutable_chain()

        branches = sorted([n for n in chain if f"cond_{n}" in nodes])
        retries = sorted([n for n in chain
                          if "retry_max" in (nodes[n].config if n in nodes else {})])
        parallels = sorted([nid for nid, wfn in nodes.items()
                            if wfn.config.get("parallel")])
        tool_set = sorted([
            nid for nid, wfn in nodes.items()
            if wfn.executor_kind == "tool"
        ])
        loops = sorted({e.source for e in graph.edges if e.kind == "loop"})
        splits = sorted([nid for nid, wfn in nodes.items()
                         if wfn.node_role == "fork"])
        routers = sorted([nid for nid, wfn in nodes.items()
                          if wfn.executor_kind == "control"])

        # Prompt-content + decoding-param signature so prompt-only mutations
        # (modify_prompt etc.) get distinct fingerprints and don't hit eval_memo.
        prompt_sigs: List[str] = []
        for nid in sorted(nodes.keys()):
            wfn = nodes[nid]
            cfg = getattr(wfn, "config", None) or {}
            ek = getattr(wfn, "executor_kind", "")
            if ek != "llm":
                continue
            sig_payload = {
                "p": cfg.get("prompt_template") or "",
                "sys": cfg.get("system_prompt") or "",
                "t": cfg.get("temperature"),
                "mt": cfg.get("max_tokens"),
                "m": cfg.get("model") or "",
            }
            sig_str = json.dumps(sig_payload, sort_keys=True, ensure_ascii=False, default=str)
            h = hashlib.md5(sig_str.encode("utf-8")).hexdigest()[:8]
            prompt_sigs.append(f"{nid}:{h}")

        # Control-block structural signatures (conditional / parallel / retry).
        cb_sigs: List[str] = []
        for cb_id, cb in sorted(graph.control_blocks.items()):
            cb_kind = getattr(cb, "kind", "")
            if cb_kind == "conditional":
                branch_keys = sorted((cb.branches or {}).keys())
                sig = (f"cond:{cb_id}"
                       f":branches={branch_keys}"
                       f":join={cb.join}"
                       f":members={len(cb.members)}")
            elif cb_kind == "parallel":
                sig = (f"par:{cb_id}"
                       f":branches={len(cb.branches or [])}"
                       f":join={cb.join}"
                       f":members={len(cb.members)}")
            elif cb_kind == "retry":
                sig = (f"retry:{cb_id}"
                       f":body={getattr(cb, 'body', '')}"
                       f":max={getattr(cb, 'max_retries', 1)}"
                       f":members={len(cb.members)}")
            else:
                sig = f"{cb_kind}:{cb_id}:members={len(cb.members)}"
            cb_sigs.append(sig)

        # Whole-graph edge signature (canonical endpoints + kind, duplicates kept).
        # On protected skeletons with an empty mutable_chain the WL chain hash degenerates;
        # this keeps insertion-position / branch differences producing distinct hashes so
        # the transposition table doesn't merge structural variants. (Removing identical
        # branches still yields the same hash — isomorphic, correct.)
        edge_sig = sorted(
            f"{_canonical_node_id(e.source)}>{_canonical_node_id(e.target)}:{e.kind}"
            for e in graph.edges
        )

        return cls(
            chain=chain,
            branches=branches,
            retries=retries,
            parallels=parallels,
            tool_set=tool_set,
            loops=loops,
            splits=splits,
            routers=routers,
            control_block_sigs=sorted(cb_sigs),
            prompt_sigs=prompt_sigs,
            edge_sig=edge_sig,
        )

    def wl_hash(self, iterations: int = 3) -> str:
        """Weisfeiler-Lehman style topology hash: multi-round neighborhood aggregation over
        chain/branches/retries (+ control_block_sigs) so equivalent graphs hash the same.
        """
        chain = self.chain
        branches = self.branches
        retries = self.retries
        parallels = self.parallels
        loops = self.loops
        routers = self.routers
        collapsed = self.collapsed
        splits = self.splits

        node_labels: Dict[str, str] = {}
        branch_set = set(branches)
        retry_set = set(retries)
        parallel_set = set(parallels)
        loop_set = set(loops)
        split_set = set(splits)

        for nid in chain:
            attrs = [_canonical_node_id(nid)]
            if nid in branch_set:
                attrs.append("B")
            if nid in retry_set:
                attrs.append("R")
            if nid in parallel_set:
                attrs.append("P")
            if nid in loop_set:
                attrs.append("L")
            if nid in split_set:
                attrs.append("S")
            node_labels[nid] = "|".join(attrs)

        for _ in range(iterations):
            new_labels: Dict[str, str] = {}
            for i, nid in enumerate(chain):
                neighbors = []
                if i > 0:
                    neighbors.append(node_labels.get(chain[i - 1], ""))
                if i < len(chain) - 1:
                    neighbors.append(node_labels.get(chain[i + 1], ""))
                combined = node_labels.get(nid, nid) + ":" + ",".join(sorted(neighbors))
                new_labels[nid] = hashlib.md5(combined.encode()).hexdigest()[:8]
            node_labels = new_labels

        label_list = [node_labels.get(nid, nid) for nid in chain]
        global_features = [
            f"chain_len={len(chain)}",
            f"br={'|'.join(branches)}",
            f"rt={'|'.join(retries)}",
            f"par={'|'.join(parallels)}",
            f"lp={'|'.join(loops)}",
            f"ro={'|'.join(routers)}",
            f"col={'|'.join(collapsed)}",
            f"sp={'|'.join(splits)}",
            f"cb={'||'.join(self.control_block_sigs)}",  # control-block structure in hash
            f"ps={'|'.join(self.prompt_sigs)}",          # LLM prompt content in hash
            f"es={'|'.join(self.edge_sig)}",             # whole-graph edge topology in hash
        ]
        fp_str = ";".join(label_list) + "||" + ";".join(global_features)
        return hashlib.sha256(fp_str.encode()).hexdigest()[:16]


def weisfeiler_lehman_hash(
    source: Union["WFGraph", "WFGraphFingerprint", Dict[str, Any]],
    iterations: int = 3,
) -> str:
    """WL topology hash. Accepts WFGraph, WFGraphFingerprint, or params dict (back-compat)."""
    if isinstance(source, WFGraphFingerprint):
        return source.wl_hash(iterations)
    if isinstance(source, dict):
        fp = WFGraphFingerprint(
            chain=list(source.get("chain") or []),
            branches=sorted(source.get("branches") or []),
            retries=sorted(source.get("retries") or []),
            parallels=sorted(source.get("parallels") or []),
            tool_set=sorted(source.get("tool_set") or []),
            loops=sorted(source.get("loops") or []),
            splits=sorted(source.get("splits") or []),
            routers=sorted(source.get("routers") or []),
            collapsed=sorted(source.get("collapsed") or []),
            control_block_sigs=sorted(source.get("control_block_sigs") or []),
            prompt_sigs=list(source.get("prompt_sigs") or []),
            edge_sig=sorted(source.get("edge_sig") or []),
        )
        return fp.wl_hash(iterations)
    return WFGraphFingerprint.from_graph(source).wl_hash(iterations)


# Layer 1 - Tree Index (TreeIndexMemory): MCTS tree core structure with embedded eval_memo reuse.
#  Data model:
#  - nodes_by_hash: topo_hash -> TreeNodeRecord
#  - edges: (parent_hash, child_hash, action_key) -> TreeEdgeRecord
#  - eval_memo: (topo_hash, task_hash) -> EvalMemo  [LRU + TTL]
#  - _transposition: wl_hash -> topo_hash


@dataclass
class EvalMemo:
    """Auxiliary cache entry within the tree index: a single evaluation result."""
    reward_mean: float
    eval_count: int = 1
    last_eval_ts: float = field(default_factory=time.time)
    feedback: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TreeNodeRecord:
    """Tree index node: topology identity + search statistics.

    DAG-capable (same topology reachable via different paths): incoming_edges /
    outgoing_edges. total_score / score_squared_sum names retained in serialized memory records.
    """
    topo_hash: str
    canonical_topology: Dict[str, Any] = field(default_factory=dict)  # canonical representation (for reconstruction)
    visit_count: int = 0
    total_score: float = 0.0
    score_squared_sum: float = 0.0
    incoming_edges: Set[str] = field(default_factory=set)    # set of parent topo_hash
    outgoing_edges: Dict[str, str] = field(default_factory=dict)  # action_key -> child topo_hash
    is_expanded: bool = False
    last_feedback: Optional[Dict[str, Any]] = field(default=None)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    @property
    def mean_value(self) -> float:
        return self.total_score / self.visit_count if self.visit_count > 0 else 0.0


@dataclass
class TreeEdgeRecord:
    """Tree index edge: records an expansion operation."""
    parent_hash: str
    child_hash: str
    action_key: str
    op_category: str = ""
    delta_op: Dict[str, Any] = field(default_factory=dict)


class TreeIndexMemory:
    """Layer 1: tree index + eval_memo auxiliary cache.

    Manages topology identity (topo_hash) and MCTS search statistics, a transposition
    table (different paths → equivalent topology), and an LRU+TTL eval_memo that reuses
    evaluation results per (topo_hash, task_hash).
    """

    def __init__(
        self,
        prune_threshold: int = 5,
        eval_memo_max_size: int = 512,
        eval_memo_ttl: float = 3600.0,
    ):
        self.nodes: Dict[str, TreeNodeRecord] = {}
        self.edges: Dict[Tuple[str, str, str], TreeEdgeRecord] = {}  # (p, c, action) -> edge
        self._transposition: Dict[str, str] = {}  # wl_hash -> topo_hash
        self._prune_threshold = prune_threshold
        # EvalMemo auxiliary cache (LRU + TTL)
        self._eval_memo: OrderedDict[str, EvalMemo] = OrderedDict()
        self._eval_memo_max = eval_memo_max_size
        self._eval_memo_ttl = eval_memo_ttl
        self._eval_memo_expiry: Dict[str, float] = {}
        self._eval_memo_hits = 0
        self._eval_memo_misses = 0

    @property
    def size(self) -> int:
        return len(self.nodes)

    # -- Node operations --

    def lookup(self, topo_hash: str) -> Optional[TreeNodeRecord]:
        """Look up a node by topo_hash."""
        record = self.nodes.get(topo_hash)
        if record:
            record.updated_at = time.time()
        return record

    def lookup_by_params(self, source: Any) -> Optional[TreeNodeRecord]:
        """Look up by WFGraph / WFGraphFingerprint / params dict (via WL hash)."""
        h = weisfeiler_lehman_hash(source)
        return self.lookup(h)

    def insert(
        self,
        topo_hash: str,
        parent_hash: Optional[str] = None,
        canonical_topology: Optional[Dict[str, Any]] = None,
    ) -> TreeNodeRecord:
        """Register a new topology node. If it already exists, return the existing record (transposition table merge)."""
        if topo_hash in self.nodes:
            record = self.nodes[topo_hash]
            if parent_hash:
                record.incoming_edges.add(parent_hash)
                # Also update the parent's outgoing_edges (if the parent exists).
                parent_rec = self.nodes.get(parent_hash)
                if parent_rec and topo_hash not in parent_rec.outgoing_edges.values():
                    parent_rec.outgoing_edges[f"_auto_{topo_hash[:6]}"] = topo_hash
            return record
        record = TreeNodeRecord(
            topo_hash=topo_hash,
            canonical_topology=canonical_topology or {},
            incoming_edges={parent_hash} if parent_hash else set(),
        )
        self.nodes[topo_hash] = record
        if parent_hash and parent_hash in self.nodes:
            parent_rec = self.nodes[parent_hash]
            if topo_hash not in parent_rec.outgoing_edges.values():
                parent_rec.outgoing_edges[f"_auto_{topo_hash[:6]}"] = topo_hash
        return record

    def update_stats(self, topo_hash: str, reward: float) -> None:
        """Update the visit count and accumulated score."""
        record = self.nodes.get(topo_hash)
        if not record:
            return
        record.visit_count += 1
        record.total_score += reward
        record.score_squared_sum += reward * reward
        record.updated_at = time.time()

    def register_delta_op(
        self,
        parent_hash: str,
        action_key: str,
        child_hash: str,
        op_category: str = "",
        delta_op: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record an expansion operation edge (parent -> child via action_key)."""
        parent_rec = self.nodes.get(parent_hash)
        if parent_rec:
            parent_rec.outgoing_edges[action_key] = child_hash
        child_rec = self.nodes.get(child_hash)
        if child_rec:
            child_rec.incoming_edges.add(parent_hash)
        edge_key = (parent_hash, child_hash, action_key)
        self.edges[edge_key] = TreeEdgeRecord(
            parent_hash=parent_hash,
            child_hash=child_hash,
            action_key=action_key,
            op_category=op_category,
            delta_op=delta_op or {},
        )

    def register_transposition(self, source: Any, topo_hash: str) -> bool:
        """Register transposition: if this graph's WL hash already maps to another topo_hash, return True (duplicate topology)."""
        wl = weisfeiler_lehman_hash(source)
        if wl in self._transposition:
            existing = self._transposition[wl]
            if existing != topo_hash:
                return True
        self._transposition[wl] = topo_hash
        return False

    def prune(
        self,
        min_visits: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> int:
        """Prune low-value nodes (keeping root nodes). Returns the number pruned."""
        min_v = min_visits if min_visits is not None else self._prune_threshold
        pruned = 0
        to_remove = []
        for h, record in self.nodes.items():
            if not record.incoming_edges:
                continue  # root node, never pruned
            if record.visit_count < min_v:
                if score_threshold is None or (
                    record.visit_count > 0 and record.mean_value < score_threshold
                ):
                    to_remove.append(h)
        for h in to_remove:
            record = self.nodes.pop(h)
            # Remove from parents' outgoing_edges.
            for ph in record.incoming_edges:
                parent_rec = self.nodes.get(ph)
                if parent_rec:
                    parent_rec.outgoing_edges = {
                        k: v for k, v in parent_rec.outgoing_edges.items() if v != h
                    }
            # Remove related edges.
            self.edges = {k: v for k, v in self.edges.items() if k[0] != h and k[1] != h}
            pruned += 1
        return pruned

    def get_stats(self) -> Dict[str, Any]:
        if not self.nodes:
            return {
                "size": 0,
                "transpositions": 0,
                "eval_memo_size": len(self._eval_memo),
                "eval_memo_hits": self._eval_memo_hits,
                "eval_memo_misses": self._eval_memo_misses,
            }
        visits = [r.visit_count for r in self.nodes.values()]
        scores = [r.mean_value for r in self.nodes.values()]
        return {
            "size": len(self.nodes),
            "transpositions": len(self._transposition),
            "max_visits": max(visits),
            "avg_visits": sum(visits) / len(visits),
            "max_avg_score": max(scores) if scores else 0.0,
            "eval_memo_size": len(self._eval_memo),
            "eval_memo_hits": self._eval_memo_hits,
            "eval_memo_misses": self._eval_memo_misses,
        }

    # -- EvalMemo operations (auxiliary cache) --

    def _eval_key(self, topo_hash: str, task_hash: str) -> str:
        return f"{topo_hash}::{task_hash}"

    def get_eval_memo(self, topo_hash: str, task_hash: str) -> Optional[EvalMemo]:
        """Query the evaluation cache (promote priority on LRU hit)."""
        key = self._eval_key(topo_hash, task_hash)
        expiry = self._eval_memo_expiry.get(key)
        if expiry and time.time() > expiry:
            self._eval_memo.pop(key, None)
            self._eval_memo_expiry.pop(key, None)
            self._eval_memo_misses += 1
            return None
        if key not in self._eval_memo:
            self._eval_memo_misses += 1
            return None
        self._eval_memo.move_to_end(key)
        self._eval_memo_hits += 1
        return self._eval_memo[key]

    def put_eval_memo(
        self,
        topo_hash: str,
        task_hash: str,
        reward: float,
        feedback: Dict[str, Any],
        latency_ms: float = 0.0,
        ttl: Optional[float] = None,
    ) -> None:
        """Store into or incrementally average-update the evaluation cache."""
        key = self._eval_key(topo_hash, task_hash)
        if key in self._eval_memo:
            memo = self._eval_memo[key]
            n = memo.eval_count
            memo.reward_mean = (memo.reward_mean * n + reward) / (n + 1)
            memo.eval_count = n + 1
            memo.feedback = feedback
            memo.last_eval_ts = time.time()
            self._eval_memo.move_to_end(key)
        else:
            self._eval_memo[key] = EvalMemo(
                reward_mean=reward,
                feedback=feedback,
            )
            effective_ttl = ttl if ttl is not None else self._eval_memo_ttl
            self._eval_memo_expiry[key] = time.time() + effective_ttl
        # LRU eviction
        while len(self._eval_memo) > self._eval_memo_max:
            oldest, _ = self._eval_memo.popitem(last=False)
            self._eval_memo_expiry.pop(oldest, None)


# Layer 2 - WorkingMemory: single-rollout execution scene, released by flush_rollout().
#  Written by WorkflowExecutor (the four hooks in executor.py).


@dataclass
class ToolCallTrace:
    """Trace record of a single tool call."""
    tool_name: str
    args_summary: Dict[str, Any]
    output_summary: str
    latency_ms: float = 0.0
    success: bool = True
    error: str = ""


@dataclass
class NodeExecutionTrace:
    """Execution scene record of a single node."""
    node_id: str
    node_type: str          # executor_kind
    node_role: str = ""
    input_summary: str = ""
    output_summary: str = ""
    messages: List[Dict[str, Any]] = field(default_factory=list)   # LLM conversation summary
    tool_calls: List[ToolCallTrace] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    status: str = "ok"      # ok | error | skipped
    error: str = ""


@dataclass
class RolloutTrace:
    """Complete execution trace of a single rollout."""
    rollout_id: str
    topo_hash: str = ""
    task_hash: str = ""
    node_traces: List[NodeExecutionTrace] = field(default_factory=list)
    total_tokens: int = 0
    total_latency_ms: float = 0.0
    final_reward: Optional[float] = None
    status: str = "running"   # running | completed | failed

    def summary(self) -> Dict[str, Any]:
        """Return a compact, serializable summary of the rollout trace."""
        error_nodes = [t.node_id for t in self.node_traces if t.status == "error"]
        tool_calls_total = sum(len(t.tool_calls) for t in self.node_traces)
        return {
            "rollout_id": self.rollout_id,
            "topo_hash": self.topo_hash,
            "task_hash": self.task_hash,
            "node_count": len(self.node_traces),
            "total_tokens": self.total_tokens,
            "total_latency_ms": round(self.total_latency_ms, 3),
            "error_nodes": error_nodes,
            "tool_calls_total": tool_calls_total,
            "final_reward": self.final_reward,
            "status": self.status,
        }


class WorkingMemory:
    """Layer 2: single-rollout execution context.

    Each rollout holds one RolloutTrace; WorkflowExecutor writes via append_node_trace(),
    and flush_rollout() releases it when the rollout ends.
    """

    def __init__(self):
        self._rollouts: Dict[str, RolloutTrace] = {}

    def create_rollout(
        self,
        rollout_id: str,
        topo_hash: str = "",
        task_hash: str = "",
    ) -> RolloutTrace:
        """Create an isolated memory space for a new rollout."""
        trace = RolloutTrace(rollout_id=rollout_id, topo_hash=topo_hash, task_hash=task_hash)
        self._rollouts[rollout_id] = trace
        return trace

    def get_rollout(self, rollout_id: str) -> Optional[RolloutTrace]:
        """Get the trace record of the specified rollout."""
        return self._rollouts.get(rollout_id)

    def append_node_trace(self, rollout_id: str, trace: NodeExecutionTrace) -> None:
        """Append a node execution record. Silently ignore if the rollout does not exist."""
        rollout = self._rollouts.get(rollout_id)
        if rollout is None:
            return
        rollout.node_traces.append(trace)
        rollout.total_tokens += trace.prompt_tokens + trace.completion_tokens
        rollout.total_latency_ms += trace.latency_ms

    def flush_rollout(self, rollout_id: str) -> Optional[RolloutTrace]:
        """Release the working memory of the specified rollout, returning the trace record before release."""
        return self._rollouts.pop(rollout_id, None)

    def get_summary(self, rollout_id: str) -> Dict[str, Any]:
        """Generate a rollout summary (for use by SemanticMemory)."""
        rollout = self._rollouts.get(rollout_id)
        if rollout is None:
            return {}
        return rollout.summary()

    def flush_all(self) -> None:
        """Release all working memory."""
        self._rollouts.clear()

    def get_stats(self) -> Dict[str, Any]:
        total_nodes = sum(len(r.node_traces) for r in self._rollouts.values())
        total_tokens = sum(r.total_tokens for r in self._rollouts.values())
        return {
            "active_rollouts": len(self._rollouts),
            "total_node_traces": total_nodes,
            "total_tokens": total_tokens,
        }


# Layer 3 SemanticMemory: cross-round experience persistence
#   (topology_stats / failure_patterns / prune_rules)


@dataclass
class TopologyStats:
    """Cross-round evaluation statistics for a single topology."""
    topo_hash: str
    topo_features: Dict[str, Any] = field(default_factory=dict)   # chain_len, cb_count, etc.
    eval_count: int = 0
    avg_reward: float = 0.0
    best_reward: float = 0.0
    last_reward: float = 0.0

    def update(self, reward: float) -> None:
        n = self.eval_count
        self.avg_reward = (self.avg_reward * n + reward) / (n + 1)
        self.eval_count = n + 1
        self.last_reward = reward
        if reward > self.best_reward:
            self.best_reward = reward

    def to_dict(self) -> Dict[str, Any]:
        return {
            "topo_hash": self.topo_hash,
            "topo_features": self.topo_features,
            "eval_count": self.eval_count,
            "avg_reward": round(self.avg_reward, 4),
            "best_reward": round(self.best_reward, 4),
            "last_reward": round(self.last_reward, 4),
        }


@dataclass
class FailurePattern:
    """A recurring failure pattern."""
    failure_sig: str
    cause: str = ""
    count: int = 0
    avg_reward: float = 0.0
    examples: List[str] = field(default_factory=list)
    raw_failure_labels: Dict[str, List[str]] = field(default_factory=dict)

    def update(
        self,
        cause: str,
        reward: float = 0.0,
        example: str = "",
        raw_failure_labels: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        n = self.count
        self.avg_reward = (self.avg_reward * n + reward) / (n + 1)
        self.count = n + 1
        if cause:
            self.cause = cause
        if example and len(self.examples) < 5:
            self.examples.append(example)
        for key, values in (raw_failure_labels or {}).items():
            if not values:
                continue
            merged = list(self.raw_failure_labels.get(key) or [])
            for value in values:
                if value not in merged and len(merged) < 20:
                    merged.append(value)
            self.raw_failure_labels[key] = merged

    def to_dict(self) -> Dict[str, Any]:
        return {
            "failure_sig": self.failure_sig,
            "cause": self.cause,
            "count": self.count,
            "avg_reward": round(self.avg_reward, 4),
            "examples": self.examples[:3],
            "raw_failure_labels": {
                k: list(v) for k, v in self.raw_failure_labels.items()
            },
        }


@dataclass
class PruneRule:
    """A pruning rule distilled from statistics."""
    rule_id: str
    trigger_type: str      # "low_reward" | "high_failure_count"
    condition: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    enabled: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "trigger_type": self.trigger_type,
            "condition": self.condition,
            "confidence": round(self.confidence, 4),
            "enabled": self.enabled,
        }


class SemanticMemory:
    """Layer 3: cross-round experience persistence.

    Three independent tables: topology_stats (good topologies → init priors),
    failure_patterns (recurring failures → pruning), prune_rules (distilled from stats).
    """

    def __init__(self):
        self.topology_stats: Dict[str, TopologyStats] = {}
        self.failure_patterns: Dict[str, FailurePattern] = {}
        self.prune_rules: List[PruneRule] = []

    # -- Topology statistics --

    def log_topology_outcome(
        self,
        topo_hash: str,
        reward: float,
        topo_features: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record a topology evaluation result, updating topology_stats."""
        if topo_hash not in self.topology_stats:
            self.topology_stats[topo_hash] = TopologyStats(
                topo_hash=topo_hash,
                topo_features=topo_features or {},
            )
        self.topology_stats[topo_hash].update(reward)

    # -- Failure patterns --

    def register_failure(
        self,
        failure_signature: str,
        cause: str,
        reward: float = 0.0,
        example: str = "",
        raw_failure_labels: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        """Register a failure pattern."""
        if failure_signature not in self.failure_patterns:
            self.failure_patterns[failure_signature] = FailurePattern(
                failure_sig=failure_signature
            )
        self.failure_patterns[failure_signature].update(
            cause, reward, example, raw_failure_labels=raw_failure_labels
        )

    def get_failure_signature(self, source: Any, feedback: Dict[str, Any]) -> str:
        """Abstract, dataset-agnostic failure signature from graph + feedback.

        Pruning/search only sees abstract counts and metric buckets; raw constraint
        labels are stored separately for audit.
        """
        topo = weisfeiler_lehman_hash(source)
        answer_count = len(feedback.get("answer_failed") or [])
        tool_count = len(feedback.get("tool_failed") or [])
        records_count = int(feedback.get("records_count") or 0)
        metrics = feedback.get("metrics") or {}
        score = float(metrics.get("composite_score") or 0.0)
        breakdown = metrics.get("score_breakdown") or {}

        def _bucket(value: float) -> str:
            if value <= 0.0:
                return "zero"
            if value < 0.3:
                return "low"
            if value < 0.7:
                return "mid"
            return "high"

        weak_dims = []
        for key in ("answer_avg", "tool_avg"):
            try:
                if float(breakdown.get(key, 1.0)) < 0.5:
                    weak_dims.append(key.replace("_avg", ""))
            except (TypeError, ValueError):
                continue
        dim_sig = ",".join(sorted(weak_dims)) if weak_dims else "none"
        return (
            f"{topo}|score={_bucket(score)}|records={'some' if records_count else 'none'}"
            f"|answer_count={min(answer_count, 5)}|tool_count={min(tool_count, 5)}"
            f"|weak={dim_sig}"
        )

    # -- Automatic distillation of pruning rules --

    def generate_prune_rules(
        self,
        low_reward_threshold: float = 0.15,
        high_failure_threshold: int = 3,
        min_eval_count: int = 3,
    ) -> List[PruneRule]:
        """Automatically distill pruning rules from statistics and append them to the prune_rules list (deduplicated)."""
        existing_ids = {r.rule_id for r in self.prune_rules}
        new_rules: List[PruneRule] = []

        # Rule 1: topology average reward persistently below threshold.
        for topo_hash, ts in self.topology_stats.items():
            if ts.eval_count >= min_eval_count and ts.avg_reward < low_reward_threshold:
                rule_id = f"low_reward_{topo_hash[:8]}"
                if rule_id not in existing_ids:
                    new_rules.append(PruneRule(
                        rule_id=rule_id,
                        trigger_type="low_reward",
                        condition={"topo_hash": topo_hash, "avg_reward": ts.avg_reward},
                        confidence=min(1.0, ts.eval_count / 10),
                    ))

        # Rule 2: failure signature recurrence count exceeds threshold.
        for sig, fp in self.failure_patterns.items():
            if fp.count >= high_failure_threshold:
                rule_id = f"high_fail_{hashlib.md5(sig.encode()).hexdigest()[:8]}"
                if rule_id not in existing_ids:
                    new_rules.append(PruneRule(
                        rule_id=rule_id,
                        trigger_type="high_failure_count",
                        condition={"failure_sig": sig, "count": fp.count},
                        confidence=min(1.0, fp.count / 10),
                    ))

        self.prune_rules.extend(new_rules)
        return new_rules

    def should_prune(
        self,
        topo_hash: str,
        failure_signature: Optional[str] = None,
        parent_hash: Optional[str] = None,
        op_category: Optional[str] = None,
    ) -> bool:
        """Whether to prune: consult failure_patterns + prune_rules."""
        # Failure signature: prune if failed >= 3 times (legacy logic).
        if failure_signature:
            fp = self.failure_patterns.get(failure_signature)
            if fp and fp.count >= 3:
                return True

        for rule in self.prune_rules:
            if not rule.enabled:
                continue
            cond = rule.condition
            if rule.trigger_type == "low_reward" and cond.get("topo_hash") == topo_hash:
                return True
            if rule.trigger_type == "high_failure_count" and failure_signature:
                if cond.get("failure_sig") == failure_signature:
                    return True

        return False

    # -- Persistence --

    def save(self, path: Path) -> None:
        """Serialize the semantic memory to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "topology_stats": {k: v.to_dict() for k, v in self.topology_stats.items()},
            "failure_patterns": {k: v.to_dict() for k, v in self.failure_patterns.items()},
            "prune_rules": [r.to_dict() for r in self.prune_rules],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, path: Path) -> bool:
        """Load the semantic memory from a JSON file (compatible with both new and old formats)."""
        path = Path(path)
        if not path.exists():
            return False
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # New format
        for k, v in data.get("topology_stats", {}).items():
            ts = TopologyStats(topo_hash=v.get("topo_hash", k),
                               topo_features=v.get("topo_features", {}))
            ts.eval_count = v.get("eval_count", 0)
            ts.avg_reward = v.get("avg_reward", 0.0)
            ts.best_reward = v.get("best_reward", 0.0)
            ts.last_reward = v.get("last_reward", 0.0)
            self.topology_stats[k] = ts

        for k, v in data.get("failure_patterns", {}).items():
            fp = FailurePattern(failure_sig=v.get("failure_sig", k),
                                cause=v.get("cause", ""))
            fp.count = v.get("count", 0)
            fp.avg_reward = v.get("avg_reward", 0.0)
            fp.examples = v.get("examples", [])
            fp.raw_failure_labels = {
                str(label): list(values or [])
                for label, values in (v.get("raw_failure_labels") or {}).items()
            }
            self.failure_patterns[k] = fp

        for v in data.get("prune_rules", []):
            self.prune_rules.append(PruneRule(
                rule_id=v.get("rule_id", ""),
                trigger_type=v.get("trigger_type", ""),
                condition=v.get("condition", {}),
                confidence=v.get("confidence", 0.0),
                enabled=v.get("enabled", True),
            ))

        # Legacy format: topology_patterns -> topology_stats
        for k, v in data.get("topology_patterns", {}).items():
            if k not in self.topology_stats:
                ts = TopologyStats(topo_hash=v.get("topo_hash", k))
                ts.eval_count = v.get("use_count", 0)
                ts.avg_reward = v.get("avg_reward", 0.0)
                self.topology_stats[k] = ts

        # Legacy format: failure_registry -> failure_patterns
        for sig, v in data.get("failure_registry", {}).items():
            if sig not in self.failure_patterns:
                fp = FailurePattern(failure_sig=sig, cause=v.get("cause", ""))
                fp.count = v.get("count", 0)
                self.failure_patterns[sig] = fp

        return True

    def get_stats(self) -> Dict[str, Any]:
        return {
            "topology_stats": len(self.topology_stats),
            "failure_patterns": len(self.failure_patterns),
            "prune_rules": len(self.prune_rules),
        }


class MCTSMemoryManager:
    """MCTS three-layer memory manager (TreeIndexMemory / WorkingMemory / SemanticMemory).

    Integration points by MCTS phase:
    - select:   transposition table detects topology equivalence
    - expand:   semantic-memory should_prune decision
    - simulate: eval_memo cache hit skips execution; working memory holds rollout context
    - backprop: tree index + eval_memo + semantic memory tables updated
    """

    def __init__(
        self,
        cache_max_size: int = 512,
        cache_ttl: float = 3600.0,
        prune_threshold: int = 5,
        semantic_memory_path: Optional[Path] = None,
    ):
        self.tree_index = TreeIndexMemory(
            prune_threshold=prune_threshold,
            eval_memo_max_size=cache_max_size,
            eval_memo_ttl=cache_ttl,
        )
        self.working_memory = WorkingMemory()
        self.semantic_memory = SemanticMemory()
        self._semantic_path = semantic_memory_path

        if semantic_memory_path:
            self.semantic_memory.load(semantic_memory_path)

    # -- select phase --

    def get_topo_hash(self, source: Any) -> str:
        """Compute the WL topology hash of a WFGraph / WFGraphFingerprint / params dict."""
        return weisfeiler_lehman_hash(source)

    def check_transposition(self, source: Any) -> Optional[TreeNodeRecord]:
        """Check whether the graph already has an equivalent topology in the transposition table; return TreeNodeRecord or None."""
        return self.tree_index.lookup_by_params(source)

    # -- expand phase --

    def should_prune_expansion(
        self,
        source: Any,
        feedback: Dict[str, Any],
        parent_hash: Optional[str] = None,
        category: Optional[str] = None,
    ) -> bool:
        """Check whether the expansion should be pruned (known failure patterns + pruning rules)."""
        topo_hash = weisfeiler_lehman_hash(source)
        sig = self.semantic_memory.get_failure_signature(source, feedback)
        return self.semantic_memory.should_prune(
            topo_hash=topo_hash,
            failure_signature=sig,
            parent_hash=parent_hash,
            op_category=category,
        )

    # -- simulate phase --

    def try_cache_hit(
        self, source: Any, task_hash: str
    ) -> Optional[Tuple[float, Dict[str, Any]]]:
        """Attempt an eval_memo hit. Return (reward, feedback) on hit, otherwise None."""
        topo_hash = weisfeiler_lehman_hash(source)
        memo = self.tree_index.get_eval_memo(topo_hash, task_hash)
        if memo is not None:
            return (memo.reward_mean, memo.feedback)
        return None

    def start_rollout(self, rollout_id: str, topo_hash: str = "", task_hash: str = "") -> None:
        """Start a new rollout: create a working-memory trace."""
        self.working_memory.create_rollout(rollout_id, topo_hash=topo_hash, task_hash=task_hash)

    def end_rollout(self, rollout_id: str) -> Optional[RolloutTrace]:
        """End the rollout: release the working memory."""
        return self.working_memory.flush_rollout(rollout_id)

    # -- backprop phase --

    def record_simulation(
        self,
        source: Any,
        task_hash: str,
        reward: float,
        feedback: Dict[str, Any],
        latency_ms: float = 0.0,
        category: str = "",
        parent_graph: Any = None,
        parent_reward: Optional[float] = None,
        task_tags: Optional[List[str]] = None,
    ) -> str:
        """Record the simulation result into the three-layer memory; return topo_hash."""
        topo_hash = weisfeiler_lehman_hash(source)
        parent_hash = weisfeiler_lehman_hash(parent_graph) if parent_graph is not None else None

        # Layer 1: tree index + eval_memo
        self.tree_index.insert(topo_hash, parent_hash=parent_hash)
        self.tree_index.update_stats(topo_hash, reward)
        self.tree_index.register_transposition(source, topo_hash)
        self.tree_index.put_eval_memo(topo_hash, task_hash, reward, feedback, latency_ms=latency_ms)

        # Layer 3: topology statistics
        fp = source if isinstance(source, WFGraphFingerprint) else (
            WFGraphFingerprint.from_graph(source) if not isinstance(source, dict) else None
        )
        topo_features: Dict[str, Any] = {}
        if fp is not None:
            topo_features = {
                "chain_len": len(fp.chain),
                "control_block_count": len(fp.control_block_sigs),
                "has_parallel": bool(fp.parallels),
                "has_retry": bool(fp.retries),
            }
        self.semantic_memory.log_topology_outcome(topo_hash, reward, topo_features)

        # Layer 3: register failure pattern when reward < 0.3
        if reward < 0.3 and feedback:
            sig = self.semantic_memory.get_failure_signature(source, feedback)
            reasons = feedback.get("sample_fail_reasons") or []
            cause = "; ".join(r for r in reasons[:3] if r) or "low score"
            raw_labels = {
                "answer_failed": sorted(str(v) for v in (feedback.get("answer_failed") or [])),
                "tool_failed": sorted(str(v) for v in (feedback.get("tool_failed") or [])),
            }
            self.semantic_memory.register_failure(
                sig, cause, reward=reward, raw_failure_labels=raw_labels
            )

        return topo_hash

    # -- Maintenance operations --

    def periodic_maintenance(self, score_threshold: float = 0.1) -> Dict[str, int]:
        """Periodic maintenance: prune low-value nodes and distill pruning rules."""
        pruned = self.tree_index.prune(score_threshold=score_threshold)
        new_rules = self.semantic_memory.generate_prune_rules()
        return {"pruned_nodes": pruned, "new_prune_rules": len(new_rules)}

    def save_semantic_memory(self, path: Optional[Path] = None) -> None:
        """Persist the semantic memory."""
        p = path or self._semantic_path
        if p:
            self.semantic_memory.save(p)

    def get_all_stats(self) -> Dict[str, Any]:
        """Get aggregated statistics across the three memory layers."""
        return {
            "layer1_tree_index": self.tree_index.get_stats(),
            "layer2_working_memory": self.working_memory.get_stats(),
            "layer3_semantic_memory": self.semantic_memory.get_stats(),
        }
