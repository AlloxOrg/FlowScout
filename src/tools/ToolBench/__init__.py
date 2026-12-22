"""ToolBench dataset workflow tools; the concrete API is supplied by the query's
available_apis."""
from __future__ import annotations

from src.tools.runner import register_runner
from .runners import run_tool_dispatch, run_tool_retrieval


def register_runners() -> None:
    """Register ToolBench runners into the global runner registry."""
    # Key is the tool_name from tool_specs, not node_id.
    register_runner("api_dispatch", run_tool_dispatch)
    register_runner("tool_retrieval", run_tool_retrieval)
