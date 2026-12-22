from __future__ import annotations

from typing import Any, Dict, List, Optional


class ToolNodeData:
    """Configuration data structure for a tool node"""

    def __init__(
        self,
        tool_name: str,
        tool_description: str,
        input_vars: Optional[List[str]] = None,
        output_vars: Optional[List[str]] = None,
        tool_params: Optional[Dict[str, Any]] = None,
    ):
        self.tool_name = tool_name
        self.tool_description = tool_description
        self.input_vars = input_vars or []
        self.output_vars = output_vars or []
        self.tool_params = tool_params or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "tool_description": self.tool_description,
            "input_vars": self.input_vars,
            "output_vars": self.output_vars,
            "tool_params": self.tool_params,
        }


class ToolNode:
    """Tool invocation node"""

    def __init__(self, id: str, data: Dict[str, Any]):
        self.id = id
        self.data = data

    @classmethod
    def create(
        cls,
        node_id: str,
        label: str = "",
        tool_name: str = "",
        tool_description: str = "",
        description: str = "",
        input_vars: Optional[List[str]] = None,
        output_vars: Optional[List[str]] = None,
        tool_params: Optional[Dict[str, Any]] = None,
    ) -> "ToolNode":
        tool_data = ToolNodeData(
            tool_name=tool_name,
            tool_description=tool_description,
            input_vars=input_vars or [],
            output_vars=output_vars or [],
            tool_params=tool_params or {},
        )
        return cls(id=node_id, data=tool_data.to_dict())

    @classmethod
    def create_from_spec(cls, spec: Dict[str, Any]) -> "ToolNode":
        node_id = spec.get("node_id") or spec.get("id")
        if not node_id:
            raise ValueError("spec must contain node_id or id")
        return cls.create(
            node_id=node_id,
            label=spec.get("label", ""),
            tool_name=spec.get("tool_name", ""),
            tool_description=spec.get("tool_description", ""),
            description=spec.get("description", ""),
            input_vars=spec.get("input_vars"),
            output_vars=spec.get("output_vars"),
            tool_params=spec.get("tool_params"),
        )