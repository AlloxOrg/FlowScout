# -*- coding: utf-8 -*-
"""WFGraph — workflow graph backed by a NetworkX DiGraph.

Nodes/edges are WFNode/WFEdge dataclasses; control structures are described by
ControlBlock. At most one directed edge between any pair of nodes.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field as _dc_field
from typing import Any, Dict, List, Optional, Union

import networkx as nx

from src.nodes.base_node import (
    ConditionalBlock,
    ControlBlock,
    MultiBranchBlock,
    ParallelBlock,
    RetryBlock,
    WFEdge,
    WFNode,
    control_block_from_dict,
)

# Prefixes of structural helper nodes (auto-created by mutation_operators; not mutated
# directly).
_STRUCTURAL_PREFIXES = (
    "cond_", "false_", "merge_",   # conditional diamond
    "split_", "join_",              # parallel fork/join
    "router_", "composite_",        # router / collapse composite node
    "default_",                     # default fallback branch of a tool router
)

def _is_structural_node(node_id: str) -> bool:
    """Whether this is a structural helper node (should not be directly mutated)."""
    return any(node_id.startswith(p) for p in _STRUCTURAL_PREFIXES)


@dataclass
class SerialSegmentRegion:
    """Serial segment of linearly connected mutable nodes (topologically ordered).
    Each node has in-degree=1 and out-degree=1 in the free subgraph, except head/tail.
    """
    kind: str = "serial"
    nodes: List[str] = _dc_field(default_factory=list)


@dataclass
class SingleNodeRegion:
    """Single-node region: mutable but does not form a linear segment with other free nodes."""
    kind: str = "single"
    node_id: str = ""


# EditableRegion: the operation targets of mutation_operators.
EditableRegion = Union[
    SerialSegmentRegion,
    SingleNodeRegion,
    ConditionalBlock,
    ParallelBlock,
    RetryBlock,
    MultiBranchBlock,
]


class WFGraph:
    """Workflow graph: NetworkX DiGraph backend with a WFNode/WFEdge typed interface.

    entry/exits are the workflow's entry/exit node IDs; control_blocks describes the
    conditional/parallel/retry control structures.
    """

    def __init__(
        self,
        entry: str = "",
        exits: Optional[List[str]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        import uuid as _uuid
        self._g: nx.DiGraph = nx.DiGraph()
        self.entry: str = entry
        self.exits: List[str] = list(exits or [])
        self.control_blocks: Dict[str, ControlBlock] = {}
        self.meta: Dict[str, Any] = {
            "id": f"wf_{_uuid.uuid4().hex[:8]}",
            "name": "",
            "description": "",
            **(meta or {}),
        }

    def add_node(
        self,
        node_id: str,
        executor_kind: str,
        node_role: str,
        name: str = "",
        spec: Optional[Dict[str, Any]] = None,
        config: Optional[Dict[str, Any]] = None,
        meta: Optional[Dict[str, Any]] = None,
        executor_type: str = "",
    ) -> "WFGraph":
        """Add a node typed by the two-layer model (executor_kind, node_role).

        config/spec are equivalent (spec is a back-compat alias); they are merged into
        WFNode.config. executor_type identifies the implementation class.
        """
        merged_config = dict(spec or {})
        if config:
            merged_config.update(config)
        wfnode = WFNode(
            id=node_id,
            name=name or node_id,
            executor_kind=executor_kind,
            node_role=node_role,
            config=merged_config,
            meta=dict(meta or {}),
            executor_type=executor_type,
        )
        self._g.add_node(node_id, wfnode=wfnode)
        return self

    def remove_node(self, node_id: str) -> "WFGraph":
        """Remove a node and all its associated edges; if it is the entry/exit, update accordingly."""
        if node_id in self._g:
            self._g.remove_node(node_id)
        if self.entry == node_id:
            self.entry = ""
        self.exits = [x for x in self.exits if x != node_id]
        return self

    def get_node(self, node_id: str) -> Optional[WFNode]:
        """Return the WFNode for node_id, or None if absent."""
        attrs = self._g.nodes.get(node_id)
        return attrs["wfnode"] if attrs else None

    def add_edge(
        self,
        from_: str,
        to: str,
        kind: str = "normal",
        route: str = "",
        edge_meta: Optional[Dict[str, Any]] = None,
    ) -> "WFGraph":
        """Add an edge. kind is the edge's structural role; route is the branch exit ("true"/"false"/"retry"/"")."""
        wfedge = WFEdge(
            source=from_,
            target=to,
            kind=kind,
            route=route,
            meta=dict(edge_meta or {}),
        )
        self._g.add_edge(from_, to, wfedge=wfedge)
        return self

    def remove_edge(
        self,
        from_: str,
        to: str,
        kind: Optional[str] = None,
        route: Optional[str] = None,
    ) -> "WFGraph":
        """Remove an edge. If both kind and route are None, remove all edges from from_ -> to."""
        if not self._g.has_node(from_) or not self._g.has_node(to):
            return self
        attrs = self._g[from_][to]
        wfe: WFEdge = attrs.get("wfedge")
        if wfe is not None:
            match = True
            if kind is not None and wfe.kind != kind:
                match = False
            if route is not None and wfe.route != route:
                match = False
            if match:
                self._g.remove_edge(from_, to)
        return self

    @property
    def nodes(self) -> Dict[str, WFNode]:
        """Return a {node_id: WFNode} dict."""
        return {nid: attrs["wfnode"]
                for nid, attrs in self._g.nodes(data=True)
                if "wfnode" in attrs}

    @property
    def edges(self) -> List[WFEdge]:
        """Return a list of WFEdge for all edges."""
        result = []
        for _, _, attrs in self._g.edges(data=True):
            wfe = attrs.get("wfedge")
            if wfe:
                result.append(wfe)
        return result

    @property
    def name(self) -> str:
        return self.meta.get("name", "")

    @name.setter
    def name(self, v: str) -> None:
        self.meta["name"] = v

    @property
    def id(self) -> str:
        return self.meta.get("id", "")

    @property
    def metadata(self) -> Dict[str, Any]:
        """Workflow-level extra metadata (topology, variant, etc.), stored in meta['metadata']."""
        return self.meta.setdefault("metadata", {})

    def topological_order(self) -> List[str]:
        """Alias for topo_sort(), for unified use by the execution layer."""
        return self.topo_sort()

    def successors(self, node_id: str) -> List[str]:
        """Return the IDs of node_id's direct successors."""
        return list(self._g.successors(node_id))

    def predecessors(self, node_id: str) -> List[str]:
        """Return the IDs of node_id's direct predecessors."""
        return list(self._g.predecessors(node_id))

    def topo_sort(self) -> List[str]:
        """Topological sort (Kahn's algorithm, guarantees deterministic order)."""
        in_deg = {n: self._g.in_degree(n) for n in self._g.nodes}
        adj = {n: list(self._g.successors(n)) for n in self._g.nodes}

        q = deque(sorted(n for n, d in in_deg.items() if d == 0))
        result: List[str] = []
        while q:
            n = q.popleft()
            result.append(n)
            for nxt in sorted(adj.get(n, [])):
                in_deg[nxt] -= 1
                if in_deg[nxt] == 0:
                    q.append(nxt)
        # Append remaining nodes in case of a cycle (e.g. retry back-edges).
        remaining = [n for n in self._g.nodes if n not in result]
        result.extend(sorted(remaining))
        return result

    def mutable_chain(self) -> List[str]:
        """Ordered mutable nodes (excluding start/end and structural helpers).

        Used by to_params()/serialization; the mutation layer should use
        decompose_regions(). ParallelBlock branch nodes belong to the fork region, not
        the serial chain, so they are excluded (keeps fingerprint.chain accurate).
        """
        from src.nodes.definitions.dataset_config import get_active_dataset_config
        from src.nodes.base_node import ParallelBlock
        _cfg = get_active_dataset_config()
        _structural_ids = set(_cfg.structural_protected_ids)

        parallel_branches: set = set()
        for cb in self.control_blocks.values():
            if isinstance(cb, ParallelBlock):
                parallel_branches.update(cb.branches or [])

        fixed = frozenset(
            nid for nid, wfn in self.nodes.items()
            if wfn.node_role in ("start", "end") or
               nid in _structural_ids
        ) | parallel_branches

        return [n for n in self.topo_sort()
                if n not in fixed and not _is_structural_node(n)]

    def decompose_regions(self) -> List[EditableRegion]:
        """Decompose the graph into editable regions (serial segments, single nodes,
        control blocks).

        Boundary/structural nodes are excluded; nodes already in a control block belong
        to it; remaining free nodes are merged into serial segments by in/out-degree=1
        connectivity (isolated → SingleNodeRegion). control_blocks are appended last.
        """
        from src.nodes.definitions.dataset_config import get_active_dataset_config
        nodes = self.nodes

        # Fixed: boundary + dataset structural-protected nodes (frozen, not mutated).
        _protected = get_active_dataset_config().structural_protected_ids
        fixed = frozenset(
            nid for nid, wfn in nodes.items()
            if wfn.node_role in ("start", "end") or nid in _protected
        )

        block_members: set = set()
        for cb in self.control_blocks.values():
            block_members.update(cb.members)

        # Free mutable nodes: not fixed, not a structural helper, not in a control block.
        topo = self.topo_sort()
        free_set = {
            nid for nid in topo
            if nid not in fixed
            and nid not in block_members
            and not _is_structural_node(nid)
            and nid in nodes
        }
        free_ordered = [nid for nid in topo if nid in free_set]

        # Greedily link forward, merging free nodes into serial segments.
        visited: set = set()
        regions: List[EditableRegion] = []

        for start_nid in free_ordered:
            if start_nid in visited:
                continue

            segment = [start_nid]
            visited.add(start_nid)
            current = start_nid

            while True:
                succs = self.successors(current)
                free_succs = [s for s in succs if s in free_set and s not in visited]
                if len(free_succs) != 1:
                    break
                candidate = free_succs[0]
                # Candidate must have exactly one free predecessor (current).
                free_preds = [p for p in self.predecessors(candidate) if p in free_set]
                if len(free_preds) != 1:
                    break
                segment.append(candidate)
                visited.add(candidate)
                current = candidate

            if len(segment) >= 2:
                regions.append(SerialSegmentRegion(nodes=segment))
            else:
                regions.append(SingleNodeRegion(node_id=start_nid))

        regions.extend(self.control_blocks.values())

        return regions

    def get_llm_specs(self) -> Dict[str, Any]:
        """Config dicts of all LLM nodes (excluding empty-config static base nodes).

        Used during MCTS expand to inherit the parent's dynamic llm_specs.
        """
        specs: Dict[str, Any] = {}
        for nid, wfn in self.nodes.items():
            if wfn.executor_kind == "llm" and wfn.config:
                specs[nid] = dict(wfn.config)
        return specs

    def merge_node_configs(self, specs: Dict[str, Any]) -> None:
        """Batch-update node configs in place (new values override; only existing nodes).

        specs: {node_id -> config_dict}. Used during MCTS expand to inject
        llm_specs/condition_specs directly into graph nodes.
        """
        for nid, spec in specs.items():
            if nid in self._g and isinstance(spec, dict):
                self._g.nodes[nid]["wfnode"].config.update(spec)

    def copy(self) -> "WFGraph":
        """Return a deep, independent copy (node/edge objects and control blocks are cloned)."""
        import copy as _copy

        g = WFGraph(
            entry=self.entry,
            exits=list(self.exits),
            meta=dict(self.meta),
        )
        g._g = self._g.copy()
        # nx .copy() shares WFNode/WFEdge values by reference; deep-copy them so a child's
        # in-place config update (merge_node_configs) doesn't mutate the parent and
        # pollute its topology hash (would cause self-loop deltas / wrong parent links).
        for _nid, attrs in g._g.nodes(data=True):
            wfn = attrs.get("wfnode")
            if wfn is not None:
                attrs["wfnode"] = _copy.deepcopy(wfn)
        for _u, _v, attrs in g._g.edges(data=True):
            wfe = attrs.get("wfedge")
            if wfe is not None:
                attrs["wfedge"] = _copy.deepcopy(wfe)
        g.control_blocks = {
            cid: control_block_from_dict(cb.to_dict())
            for cid, cb in self.control_blocks.items()
        }
        return g

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-persistable dict (new format)."""
        return {
            "nodes": {
                nid: {"name": wfn.name,
                      "config": dict(wfn.config), "meta": dict(wfn.meta),
                      "executor_type": wfn.executor_type,
                      "executor_kind": wfn.executor_kind,
                      "node_role": wfn.node_role}
                for nid, wfn in self.nodes.items()
            },
            "edges": [e.to_dict() for e in self.edges],
            "entry": self.entry,
            "exits": list(self.exits),
            "control_blocks": {
                cid: cb.to_dict() for cid, cb in self.control_blocks.items()
            },
            "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "WFGraph":
        """Deserialize from a dict (nodes typed by executor_kind / node_role)."""
        g = cls(
            entry=d.get("entry") or "",
            exits=list(d.get("exits") or []),
            meta=dict(d.get("meta") or {}),
        )
        for nid, ndata in (d.get("nodes") or {}).items():
            g.add_node(
                nid,
                ndata.get("executor_kind", ""),
                ndata.get("node_role", ""),
                name=ndata.get("name", nid),
                config=dict(ndata.get("config") or {}),
                meta=dict(ndata.get("meta") or {}),
                executor_type=ndata.get("executor_type", ""),
            )
        for edata in (d.get("edges") or []):
            g.add_edge(
                edata["source"], edata["target"],
                kind=edata.get("kind", "normal"),
                route=edata.get("route", ""),
                edge_meta=dict(edata.get("meta") or {}),
            )
        for cid, cdata in (d.get("control_blocks") or {}).items():
            g.control_blocks[cid] = control_block_from_dict({**cdata, "id": cid})
        return g

    def _detect_control_blocks(self) -> None:
        """Scan the graph for conditional diamond patterns and register the corresponding ControlBlock."""
        nodes = self.nodes
        for nid, wfn in nodes.items():
            if wfn.node_role != "if_else":
                continue
            preds = self.predecessors(nid)
            true_targets = []
            false_targets = []
            for e in self.edges:
                if e.source == nid:
                    if e.route == "true":
                        true_targets.append(e.target)
                    elif e.route == "false":
                        false_targets.append(e.target)
            if not (true_targets or false_targets):
                continue
            cb_id = f"cb_{nid}"
            members = [nid] + true_targets + false_targets
            self.control_blocks[cb_id] = ConditionalBlock(
                id=cb_id,
                entry=preds[0] if preds else nid,
                members=members,
            )



