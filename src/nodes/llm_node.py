"""LLM node templates; concrete config supplied via create_from_spec(spec) or create(**kwargs)."""
from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Optional


class LLMNodeData:
    """Configuration data structure for an LLM node"""

    def __init__(
        self,
        prompt_template: str,
        model: str = "gpt-4o",
        temperature: float = 0.0,
        max_tokens: int = 2000,
        input_vars: Optional[List[str]] = None,
        output_vars: Optional[List[str]] = None,
        system_prompt: Optional[str] = None,
    ):
        self.prompt_template = prompt_template
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.input_vars = input_vars or []
        self.output_vars = output_vars or []
        self.system_prompt = system_prompt

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt_template": self.prompt_template,
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "input_vars": self.input_vars,
            "output_vars": self.output_vars,
            "system_prompt": self.system_prompt,
        }


class LLMNode:
    """LLM inference node."""

    SPEC_KEYS: ClassVar[tuple] = (
        "node_id", "label", "description", "prompt_template", "input_vars", "output_vars",
        "system_prompt", "model", "temperature", "max_tokens",
    )

    def __init__(self, id: str, data: Dict[str, Any]):
        self.id = id
        self.data = data

    @classmethod
    def create(
        cls,
        node_id: str,
        label: str = "",
        prompt_template: str = "",
        description: str = "",
        model: str = "gpt-4o",
        temperature: float = 0.0,
        max_tokens: int = 2000,
        input_vars: Optional[List[str]] = None,
        output_vars: Optional[List[str]] = None,
        system_prompt: Optional[str] = None,
    ) -> "LLMNode":
        llm_data = LLMNodeData(
            prompt_template=prompt_template,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            input_vars=input_vars or [],
            output_vars=output_vars or [],
            system_prompt=system_prompt,
        )
        return cls(id=node_id, data=llm_data.to_dict())

    @classmethod
    def create_from_spec(cls, spec: Dict[str, Any]) -> "LLMNode":
        """Create an LLM node from a spec dict (requires node_id/id; other fields optional)."""
        node_id = spec.get("node_id") or spec.get("id")
        if not node_id:
            raise ValueError("spec must contain node_id or id")
        kwargs = {k: v for k, v in spec.items() if k in cls.SPEC_KEYS and k != "node_id"}
        return cls.create(node_id=node_id, **kwargs)
