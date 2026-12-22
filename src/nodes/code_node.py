"""Code execution node: pure computation / logic transform (no external API).

The ``code`` field holds a Python/JavaScript string executed by a sandbox at runtime.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional


class CodeNode:
    """Code execution node"""

    def __init__(self, id: str, data: Dict[str, Any]):
        self.id = id
        self.data = data

    @property
    def code(self) -> str:
        return self.data.get("code", "")

    @property
    def language(self) -> str:
        return self.data.get("language", "python3")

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
        code: str = "",
        language: str = "python3",
        input_vars: Optional[List[str]] = None,
        output_vars: Optional[List[str]] = None,
    ) -> "CodeNode":
        data = {
            "label": label,
            "description": description,
            "code": code,
            "language": language,
            "input_vars": input_vars or [],
            "output_vars": output_vars or [],
        }
        return cls(id=node_id, data=data)

    @classmethod
    def create_from_spec(cls, spec: Dict[str, Any]) -> "CodeNode":
        node_id = spec.get("node_id") or spec.get("id")
        if not node_id:
            raise ValueError("spec must contain node_id or id")
        return cls.create(
            node_id=node_id,
            label=spec.get("label", ""),
            description=spec.get("description", ""),
            code=spec.get("code", ""),
            language=spec.get("language", "python3"),
            input_vars=spec.get("input_vars"),
            output_vars=spec.get("output_vars"),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, **self.data}
