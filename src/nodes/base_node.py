from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field as dc_field
from typing import Any, Dict, List, Literal, Optional, Union

@dataclass
class WFNode:
    """Workflow graph node.

    Node typing is the two-layer model: executor_kind (by what mechanism it runs) +
    node_role (its semantic role). See src.nodes.constraints.
    """
    id: str              # unique identifier within the graph
    name: str            # human readable name (non-unique)
    executor_kind: str   # executor type (boundary/llm/tool/code/template/control)
    node_role: str       # semantic role (start/end/reasoner/classifier/...)
    config: Dict[str, Any] = dc_field(default_factory=dict)  # execution config
    meta: Dict[str, Any] = dc_field(default_factory=dict)    # extra metadata
    executor_type: str = ""  # implementation class identifier

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "name": self.name,
                "config": dict(self.config), "meta": dict(self.meta),
                "executor_type": self.executor_type,
                "executor_kind": self.executor_kind,
                "node_role": self.node_role}


EdgeKind = Literal[
    "normal",    # plain sequential edge
    "branch",    # conditional branch edge
    "parallel",  # parallel split edge
    "loop",      # loop-back edge
]

EdgeRoute = str  # common values: "true" | "false" | "retry" | "" | "case_N"

# EdgeKind -> set of valid EdgeRoute values; None means the kind has no route restriction.
_ALLOWED_ROUTES_BY_KIND: Dict[str, Optional[set]] = {
    "normal":   {""},
    "branch":   None,           # branch edges allow any route label
    "parallel": {""},
    "loop":     {"retry", ""},
}


@dataclass
class WFEdge:
    """Workflow graph edge"""
    source: str
    target: str
    kind:  EdgeKind  = "normal"  # structural role of the edge
    route: EdgeRoute = ""        # branch result this exit corresponds to
    meta: Dict[str, Any] = dc_field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.source:
            raise ValueError("WFEdge.source cannot be empty")
        if not self.target:
            raise ValueError("WFEdge.target cannot be empty")
        if self.kind not in _ALLOWED_ROUTES_BY_KIND:
            raise ValueError(f"Unknown edge kind: '{self.kind}'")
        allowed = _ALLOWED_ROUTES_BY_KIND[self.kind]
        if allowed is not None and self.route not in allowed:
            raise ValueError(
                f"Invalid route='{self.route}' for kind='{self.kind}'. "
                f"Allowed: {sorted(allowed)}"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {"source": self.source, "target": self.target,
                "kind": self.kind, "route": self.route,
                "meta": dict(self.meta)}


@dataclass
class BaseControlBlock(ABC):
    """Base class for control structure blocks"""
    id: str
    entry: str
    members: List[str] = dc_field(default_factory=list)

    @abstractmethod
    def to_dict(self) -> Dict[str, Any]:
        ...


@dataclass
class ConditionalBlock(BaseControlBlock):
    """Conditional branch block (if/else diamond structure)"""
    kind: Literal["conditional"] = "conditional"
    branches: Dict[str, str] = dc_field(default_factory=dict)  # {"true": node_id, "false": node_id}
    join: Optional[str] = None                                  # join node ID

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "id": self.id,
                "entry": self.entry, "members": list(self.members),
                "branches": dict(self.branches), "join": self.join}


@dataclass
class ParallelBlock(BaseControlBlock):
    """Parallel branch block (fork/join structure)"""
    kind: Literal["parallel"] = "parallel"
    branches: List[str] = dc_field(default_factory=list)  # entry node of each parallel branch
    join: Optional[str] = None                            # join node ID

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "id": self.id,
                "entry": self.entry, "members": list(self.members),
                "branches": list(self.branches), "join": self.join}


@dataclass
class RetryBlock(BaseControlBlock):
    """Retry block"""
    kind: Literal["retry"] = "retry"
    body: str = ""
    success_exit: Optional[str] = None
    fail_exit: Optional[str] = None
    max_retries: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "id": self.id,
                "entry": self.entry, "members": list(self.members),
                "body": self.body, "success_exit": self.success_exit,
                "fail_exit": self.fail_exit, "max_retries": self.max_retries}


@dataclass
class MultiBranchBlock(BaseControlBlock):
    """Multi-branch routing block (switch-case multi-select).

    Router selects a subset (>=1) of paths to run in parallel, converging at the join node.
    Unlike ConditionalBlock (pick one, mutually exclusive), this allows multiple selections.
    """
    kind: Literal["multi_branch"] = "multi_branch"
    branches: Dict[str, str] = dc_field(default_factory=dict)  # {"case_0": node_id, ...}
    join: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "id": self.id,
                "entry": self.entry, "members": list(self.members),
                "branches": dict(self.branches), "join": self.join}


ControlBlock = Union[ConditionalBlock, ParallelBlock, RetryBlock, MultiBranchBlock]


def control_block_from_dict(d: Dict[str, Any]) -> ControlBlock:
    """Reconstruct a ControlBlock from its serialized dict form."""
    kind = d.get("kind")
    base = dict(id=d["id"], entry=d["entry"],
                members=list(d.get("members") or []))
    if kind == "conditional":
        return ConditionalBlock(**base,
                                branches=dict(d.get("branches") or {}),
                                join=d.get("join"))
    if kind == "parallel":
        return ParallelBlock(**base,
                             branches=list(d.get("branches") or []),
                             join=d.get("join"))
    if kind == "retry":
        return RetryBlock(**base,
                          body=d.get("body", ""),
                          success_exit=d.get("success_exit"),
                          fail_exit=d.get("fail_exit"),
                          max_retries=d.get("max_retries", 1))
    if kind == "multi_branch":
        return MultiBranchBlock(**base,
                                branches=dict(d.get("branches") or {}),
                                join=d.get("join"))
    raise ValueError(f"Unknown ControlBlock kind: '{kind}'")
