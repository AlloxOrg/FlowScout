from __future__ import annotations

from typing import Any, Dict, List


class EndNode:
    """Workflow end node"""

    def __init__(self, id: str, data: Dict[str, Any]):
        self.id = id
        self.data = data

    @classmethod
    def create(
        cls,
        node_id: str = "finish",
        output_vars: List[str] | None = None,
    ) -> "EndNode":
        if output_vars is None:
            output_vars = ["travel_plan"]
        return cls(
            id=node_id,
            data={
                "output_vars": output_vars,
                "output_format": "markdown",
            },
        )
