from __future__ import annotations

from typing import Any, Dict


class StartNode:
    """Workflow start node"""

    def __init__(self, id: str, data: Dict[str, Any]):
        self.id = id
        self.data = data

    @classmethod
    def create(cls, node_id: str = "start", query_var: str = "user_query") -> "StartNode":
        return cls(
            id=node_id,
            data={
                "input_vars": [
                    {
                        "name": query_var,
                        "type": "string",
                        "description": "User request.",
                        "required": True,
                    }
                ]
            },
        )
