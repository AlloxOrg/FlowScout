from __future__ import annotations

from typing import Any, Dict, List, Optional


class ConditionNodeData:
    """Configuration data structure for a condition node"""

    def __init__(
        self,
        condition_expr: str,
        condition_description: str,
        true_label: str = "yes",
        false_label: str = "no",
        input_vars: Optional[List[str]] = None,
    ):
        self.condition_expr = condition_expr
        self.condition_description = condition_description
        self.true_label = true_label
        self.false_label = false_label
        self.input_vars = input_vars or []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "condition_expr": self.condition_expr,
            "condition_description": self.condition_description,
            "true_label": self.true_label,
            "false_label": self.false_label,
            "input_vars": self.input_vars,
        }


class ConditionNode:
    """Condition check node, IF/ELSE node"""

    def __init__(self, id: str, data: Dict[str, Any]):
        self.id = id
        self.data = data

    @classmethod
    def create(
        cls,
        node_id: str,
        label: str = "",
        condition_expr: str = "true",
        condition_description: str = "",
        description: str = "",
        true_label: str = "yes",
        false_label: str = "no",
        input_vars: Optional[List[str]] = None,
    ) -> "ConditionNode":
        cond_data = ConditionNodeData(
            condition_expr=condition_expr,
            condition_description=condition_description or label,
            true_label=true_label,
            false_label=false_label,
            input_vars=input_vars or [],
        )
        return cls(id=node_id, data=cond_data.to_dict())
