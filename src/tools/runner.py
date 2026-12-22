"""Execution interface for workflow tool nodes. The executor calls
run_tool(tool_name, context, params); each dataset registers its runner."""
from __future__ import annotations

from typing import Any, Callable, Dict, Set

# tool_name -> (context, params) -> None; writes results into context.
ToolRunner = Callable[[Dict[str, Any], Dict[str, Any]], None]

_RUNNERS: Dict[str, ToolRunner] = {}
_LOADED_DATASETS: Set[str] = set()


def register_runner(tool_name: str, runner: ToolRunner) -> None:
    """Register a workflow tool: tool_name maps to a (context, params) -> None callable."""
    _RUNNERS[tool_name] = runner


def _load_toolbench() -> None:
    from src.tools.ToolBench import register_runners as _reg
    _reg()


_DATASET_LOADERS: Dict[str, Callable[[], None]] = {
    "toolbench": _load_toolbench,
}


def ensure_dataset_runners_loaded(dataset_name: str = "toolbench") -> None:
    """Lazily load the runner for the specified dataset. Unknown datasets fall back to toolbench."""
    if dataset_name in _LOADED_DATASETS:
        return
    loader = _DATASET_LOADERS.get(dataset_name)
    if loader is None:  # unknown dataset -> toolbench
        loader = _DATASET_LOADERS["toolbench"]
    loader()
    _LOADED_DATASETS.add(dataset_name)


def run_tool(
    tool_name: str,
    context: Dict[str, Any],
    params: Dict[str, Any],
) -> None:
    """Execute the tool and write the result into context; ValueError if unregistered."""
    if not _LOADED_DATASETS:
        ensure_dataset_runners_loaded("toolbench")
    if tool_name not in _RUNNERS:
        for ds in _DATASET_LOADERS:
            if ds not in _LOADED_DATASETS:
                ensure_dataset_runners_loaded(ds)
    if tool_name not in _RUNNERS:
        raise ValueError(
            f"Workflow tool '{tool_name}' is not registered. Available: {list(_RUNNERS.keys())}"
        )
    _RUNNERS[tool_name](context, params)
