"""Tool/sample preparation helpers for the CLI modes (imported one-way by main.py)."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Dict, Optional

import typer
from rich.console import Console

console = Console()


def _resolve_path(p: str) -> Path:
    """Resolve relative paths against the project root (two levels up from src/cli/)."""
    path = Path(p)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[2] / path
    return path


def _apply_tool_whitelist(spec: str) -> None:
    """``--tool-whitelist <tool_split.json>:<train|test>`` → set_tool_whitelist.

    Restricts in-process tool registration. Must run before any tool registration (prepare_samples).
    """
    if not spec:
        return
    from src.nodes.definitions.tool_specs import set_tool_whitelist
    path_part, sep, which = spec.rpartition(":")
    if not sep or which not in ("train", "test") or not path_part:
        raise typer.BadParameter(
            "--tool-whitelist format should be <tool_split.json>:<train|test>"
        )
    p = _resolve_path(path_part)
    if not p.exists():
        console.print(f"[red]tool_split file does not exist: {p}[/red]")
        raise typer.Exit(1)
    with open(p, "r", encoding="utf-8") as f:
        ts = json.load(f)
    # 新划分用 seen_tools/unseen_tools；回退旧字段 train_tools/test_tools 兼容存量数据。
    if which == "train":
        names = set(ts.get("seen_tools") or ts.get("train_tools") or [])
    else:
        names = set(ts.get("unseen_tools") or ts.get("test_tools") or [])
    set_tool_whitelist(names)
    console.print(f"[dim]tool whitelist: {which} ({len(names)} tools) ← {p.name}[/dim]")


def _prepare_init_samples_and_tools(
    samples: list,
    source_path: Path,
    dataset: str,
) -> tuple:
    """Run the adapter's prepare_samples and resolve the tool node set.

    For dynamic_tools datasets (e.g. ToolBench), prepare_samples registers each sample's
    api_list as tool specs and attaches IDs to sample['_domain_tool_set']; falls back to
    DatasetToolConfig.initial_tool_set otherwise. Returns (prepared_samples, tool_set).
    """
    from src.nodes.definitions import get_initial_tool_set
    from src.nodes.definitions.dataset_config import get_active_dataset_config
    from src.optimizer.runtime import get_dataset_adapter

    adapter = get_dataset_adapter(dataset)
    prepared = samples
    if callable(adapter.get("prepare_samples")):
        prepared = adapter["prepare_samples"](samples, source_path)

    cfg = get_active_dataset_config()

    # 把每条样本的 GT relevant APIs 解析成 require_tools 挂回样本，供 MCTS expand
    # 阶段做 prefilling / 缺失工具检查。
    sample_to_input = adapter.get("sample_to_input")
    if callable(sample_to_input):
        for s in prepared:
            try:
                mapped = sample_to_input(s)
            except Exception:
                continue
            if mapped.get("require_tools"):
                s["require_tools"] = mapped["require_tools"]
                s["require_tool_specs"] = mapped["require_tool_specs"]

    # 优先用 dynamic_tools 数据集挂在样本上的 domain tool set
    tool_set: list = []
    if cfg.dynamic_tools and prepared:
        tool_set = list(prepared[0].get("_domain_tool_set") or [])
    if not tool_set:
        tool_set = list(get_initial_tool_set())
    return prepared, tool_set


def _select_samples_for_init(samples: list, limit: int, seed: Optional[int]) -> list:
    """Select initialization samples before diversity sampling.

    limit<=0 → full set; otherwise random sampling (uses global random when seed=None).
    """
    if limit <= 0 or limit >= len(samples):
        return list(samples)
    return random.Random(seed).sample(list(samples), limit)
