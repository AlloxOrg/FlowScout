"""Template formatting node: holds a template string and its in/out vars (internal, no external API)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional


class TemplateNode:
    """Template formatting node (data container for template string + in/out vars)."""

    def __init__(self, id: str, data: Dict[str, Any]):
        self.id = id
        self.data = data

    @property
    def template_str(self) -> str:
        return self.data.get("template_str", "")

    @property
    def input_vars(self) -> List[str]:
        return self.data.get("input_vars", [])

    @property
    def output_vars(self) -> List[str]:
        return self.data.get("output_vars", [])

    @classmethod
    def create(
        cls,
        node_id: str,
        label: str = "",
        description: str = "",
        template_str: str = "",
        input_vars: Optional[List[str]] = None,
        output_vars: Optional[List[str]] = None,
    ) -> "TemplateNode":
        data = {
            "label": label,
            "description": description,
            "template_str": template_str,
            "input_vars": input_vars or [],
            "output_vars": output_vars or [],
        }
        return cls(id=node_id, data=data)

    @classmethod
    def create_from_spec(cls, spec: Dict[str, Any]) -> "TemplateNode":
        node_id = spec.get("node_id") or spec.get("id")
        if not node_id:
            raise ValueError("spec must contain node_id or id")
        return cls.create(
            node_id=node_id,
            label=spec.get("label", ""),
            description=spec.get("description", ""),
            template_str=spec.get("template_str", ""),
            input_vars=spec.get("input_vars"),
            output_vars=spec.get("output_vars"),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, **self.data}
