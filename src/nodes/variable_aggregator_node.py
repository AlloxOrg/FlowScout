"""Variable aggregation node: merges same-typed variables from branches/parallel paths (data merge, vs. ConditionNode's routing)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional


class VariableAggregatorNode:
    """Variable aggregation node"""

    def __init__(self, id: str, data: Dict[str, Any]):
        self.id = id
        self.data = data

    @property
    def input_vars(self) -> List[str]:
        return self.data.get("input_vars", [])

    @property
    def output_var(self) -> str:
        return self.data.get("output_var", "aggregated")

    @classmethod
    def create(
        cls,
        node_id: str,
        label: str = "",
        description: str = "",
        input_vars: Optional[List[str]] = None,
        output_var: str = "aggregated",
    ) -> "VariableAggregatorNode":
        data = {
            "label": label,
            "description": description,
            "input_vars": input_vars or [],
            "output_var": output_var,
        }
        return cls(id=node_id, data=data)

    @classmethod
    def create_from_spec(cls, spec: Dict[str, Any]) -> "VariableAggregatorNode":
        node_id = spec.get("node_id") or spec.get("id")
        if not node_id:
            raise ValueError("spec must contain node_id or id")
        return cls.create(
            node_id=node_id,
            label=spec.get("label", ""),
            description=spec.get("description", ""),
            input_vars=spec.get("input_vars"),
            output_var=spec.get("output_var", "aggregated"),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, **self.data}
