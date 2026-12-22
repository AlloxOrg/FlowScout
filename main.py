from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel

sys.path.insert(0, str(Path(__file__).parent))

from config.settings import settings
from config.defaults import (
    EARLY_STOP_PATIENCE,
    EXPLORATION,
    EXPLORATION_MIN,
    FAULT_P_ERR,
    FAULT_RECOVER_AFTER,
    FAULT_SEED,
)
from src.cli.tool_setup import (
    _apply_tool_whitelist,
    _prepare_init_samples_and_tools,
    _resolve_path,
    _select_samples_for_init,
)

app = typer.Typer(
    name="workflow-gen",
    help="Automatic workflow generation and multi-round optimization (ToolBench dataset)",
    add_completion=False,
)
console = Console()


def _load_initial_graph(path: Path):
    from src.workflow.wf_graph import WFGraph
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return WFGraph.from_dict(json.load(f))


# 3 个内部模式实现（按 --mode 派发）
def _mode_init(input_file: str, dataset: str, output: str,
               limit: int,
               workflow_llm: Optional[str], mcts_llm: Optional[str],
               seed: Optional[int], verbose: bool,
               tool_whitelist: str = "") -> Path:
    """Generate the initial workflow via process-mining of the optimization set."""
    from src.nodes.definitions.dataset_config import set_active_dataset
    from src.optimizer import runtime

    try:
        set_active_dataset(dataset)
    except ValueError:
        set_active_dataset("toolbench")

    _apply_tool_whitelist(tool_whitelist)

    csv_path = _resolve_path(input_file)
    if not csv_path.exists():
        console.print(f"[red]input file does not exist: {csv_path}[/red]")
        raise typer.Exit(1)

    raw = runtime.load_samples(csv_path, limit=0)
    samples = _select_samples_for_init(raw, limit, seed)
    if not samples:
        console.print("[yellow]no samples loaded[/yellow]")
        raise typer.Exit(1)

    samples, tool_set = _prepare_init_samples_and_tools(samples, csv_path, dataset)

    out = Path(output) if output else Path("outputs/init_workflow/init_workflow.json")
    if out.suffix.lower() != ".json":
        out = out / "init_workflow.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    if verbose:
        console.print(
            Panel(
                f"Training set: {csv_path}  |  D_init: {len(samples)}  |  Dataset: {dataset}\n"
                f"Tool nodes: {len(tool_set)}  |  Output: {out}",
                title="Init (Process-Mining: pm4py inductive miner)", border_style="magenta",
            )
        )

    from src.miner.process_mining import prepare_event_log
    from src.miner.pm4py_tree import build_initial_workflow_from_tree

    elog, report = prepare_event_log(samples, out_dir=out.parent / "process_mining")
    if verbose:
        console.print(
            f"[dim]event log: {report['stats_before']['n_traces']} traces → "
            f"{report['n_traces_kept']} kept "
            f"({report['n_variants_kept']}/{report['n_variants_in']} variants, "
            f"coverage {report['coverage_achieved']:.2f})[/dim]"
        )
    graph = build_initial_workflow_from_tree(elog)
    if verbose:
        console.print(
            f"[dim]process tree → {graph.metadata.get('tree_n_slots')} tool slots; "
            f"dropped {len(graph.metadata.get('tree_dropped') or [])} by bounding[/dim]"
        )

    # Bind abstract tool nodes to the adapter's runtime tool-retrieval (idempotent).
    adapter = runtime.get_dataset_adapter(dataset)
    prep = adapter.get("prepare_workflow") if isinstance(adapter, dict) else None
    if callable(prep):
        graph = prep(graph)
    runtime.save_workflow_artifacts(
        graph, out, out.with_suffix(".md"),
        title=getattr(graph, "name", None) or "init workflow",
    )

    console.print(f"[green]Saved:[/green] {out}")
    return out


def _write_final_cost_summary(out_dir: Path, run_start_snapshot, label: str) -> None:
    """Write token/latency accumulated since run_start_snapshot to cost_summary_run.json.

    Covers the whole task, including LLM calls outside the optimization loop.
    """
    try:
        from src.llm.cost_tracker import get_tracker
        tracker = get_tracker()
        delta = tracker.diff(run_start_snapshot, tracker.snapshot())
        delta["label"] = label
        path = out_dir / "cost_summary_run.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(delta, f, ensure_ascii=False, indent=2)
        t = delta.get("totals", {})
        console.print(
            f"[dim][cost] {label}: tokens={t.get('total_tokens', 0)} "
            f"calls={t.get('calls', 0)} "
            f"llm_latency={t.get('latency_seconds', 0):.1f}s "
            f"wall={delta.get('wall_clock_seconds', 0):.1f}s → {path.name}[/dim]"
        )
    except Exception as exc:  # noqa: BLE001
        console.print(f"[yellow][cost] write summary failed: {exc}[/yellow]")


def _mode_run(input_file: str, workflow_path: str, dataset: str,
              limit: int, output: str, workflow_llm: Optional[str],
              tool_whitelist: str = "",
              judge_llm: Optional[str] = None) -> None:
    """Execute the specified workflow on INPUT_FILE and evaluate (no optimization). Formerly run-workflow."""
    from src.nodes.definitions.dataset_config import set_active_dataset
    from src.optimizer import runtime
    from src.workflow.wf_graph import WFGraph
    from src.llm.cost_tracker import get_tracker
    _run_snapshot = get_tracker().snapshot()

    try:
        set_active_dataset(dataset)
    except ValueError:
        set_active_dataset("toolbench")

    csv_path = _resolve_path(input_file)
    if not csv_path.exists():
        console.print(f"[red]input file does not exist: {csv_path}[/red]")
        raise typer.Exit(1)

    _apply_tool_whitelist(tool_whitelist)

    wf_path: Optional[Path] = None
    if workflow_path:
        wf_path = _resolve_path(workflow_path)
        if not wf_path.exists():
            console.print(f"[red]workflow file does not exist: {wf_path}[/red]")
            raise typer.Exit(1)

    if output:
        out_dir = Path(output)
    elif wf_path is not None:
        out_dir = wf_path.parent / f"run_{csv_path.stem}"
    else:
        out_dir = Path("outputs/initial_test")
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = runtime.load_samples(csv_path, limit=limit)
    if not samples:
        console.print("[yellow]no samples loaded[/yellow]")
        raise typer.Exit(1)

    # prepare_samples 挂载 domain 工具集并反查 GT；划分文件只含 query_id+query，缺这步 tool GT 会缺失。
    _adapter = runtime.get_dataset_adapter(dataset)
    if callable(_adapter.get("prepare_samples")):
        samples = _adapter["prepare_samples"](samples, csv_path)

    console.print(
        Panel(
            f"Input: {csv_path}  |  Samples: {len(samples)}\n"
            f"Workflow: {wf_path or 'built-in default'}  |  LLM: {workflow_llm or 'gpt-4o-mini'}\n"
            f"Output: {out_dir}",
            title="Run Workflow", border_style="cyan",
        )
    )
    graph = None
    if wf_path is not None:
        with open(wf_path, "r", encoding="utf-8") as f:
            graph = WFGraph.from_dict(json.load(f))
    metrics, _records, _af, _tf = runtime.run_workflow_and_eval(
        samples, graph=graph, out_dir=out_dir,
        verbose=True, workflow_llm=workflow_llm,
        dataset_adapter=dataset, judge_llm=judge_llm,
    )
    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    _write_final_cost_summary(out_dir, _run_snapshot, label="run")
    console.print(
        f"\n[green]Done:[/green] {out_dir}  "
        f"composite={metrics.get('composite_score')}  "
        f"answer={metrics.get('answer_score')}  tool={metrics.get('tool_score')}"
    )


def _mode_optimize(input_file: str, output: str, dataset: str,
                   workflow_path: str, resume: str,
                   rounds: int, limit: int, batch_size: int,
                   workflow_llm: Optional[str], mcts_llm: Optional[str],
                   judge_llm: Optional[str],
                   early_stop_patience: int,
                   seed: Optional[int],
                   verbose: bool,
                   tool_whitelist: str = "",
                   dev_file: str = "", dev_limit: int = 0,
                   exploration: float = EXPLORATION,
                   fault_injection: str = "off",
                   search_algorithm: str = "mcts",
                   no_miner: bool = False) -> None:
    """MCTS multi-round optimization (core mode)."""
    # 故障注入 env 必须写在所有 import 之前(runners.py 每次调用再读)。off=不写 env。
    import os as _os
    _fi = str(fault_injection or "off").strip().lower()
    if _fi in ("eval", "full"):
        _os.environ["TOOLBENCH_FAULT_INJECT"] = _fi
        _os.environ["TOOLBENCH_FAULT_P_ERR"] = str(float(FAULT_P_ERR))
        _os.environ["TOOLBENCH_FAULT_SEED"] = str(int(FAULT_SEED))
        _os.environ["TOOLBENCH_FAULT_RECOVER_AFTER"] = str(int(FAULT_RECOVER_AFTER))
    elif _fi != "off":
        raise typer.BadParameter(
            f"--fault-injection must be one of off/eval/full, got {fault_injection!r}"
        )

    from src.nodes.definitions.dataset_config import set_active_dataset
    from src.llm.cost_tracker import get_tracker
    _run_snapshot = get_tracker().snapshot()

    try:
        set_active_dataset(dataset)
    except ValueError:
        set_active_dataset("toolbench")

    csv_path = _resolve_path(input_file)
    if not csv_path.exists():
        console.print(f"[red]optimization set does not exist: {csv_path}[/red]")
        raise typer.Exit(1)

    _apply_tool_whitelist(tool_whitelist)

    dev_path: Optional[Path] = None
    if dev_file:
        dev_path = _resolve_path(dev_file)
        if not dev_path.exists():
            console.print(f"[red]--dev-file does not exist: {dev_path}[/red]")
            raise typer.Exit(1)

    if dev_path is None:
        candidate = csv_path.parent / "dev.jsonl"
        if candidate.exists():
            dev_path = candidate
        else:
            raise typer.BadParameter("Optimization requires --dev-file with independent validation records")

    resume_path: Optional[Path] = None
    if resume:
        resume_path = _resolve_path(resume).resolve()
        if not resume_path.exists():
            console.print(f"[red]--resume directory does not exist: {resume_path}[/red]")
            raise typer.Exit(1)

    out_dir = resume_path if resume_path else (
        Path(output) / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    initial_graph = None
    from src.optimizer.mcts import find_checkpoint, optimization_loop
    if resume_path:
        ckpt_file = find_checkpoint(out_dir)
        if workflow_path:
            console.print(
                "[red]--resume restores the complete search tree and cannot be combined with -w. "
                "To start from a workflow, use -w with a new output directory.[/red]"
            )
            raise typer.Exit(1)
        if ckpt_file is None:
            raise typer.BadParameter("--resume requires a complete MCTS checkpoint")
        if verbose:
            console.print(f"[dim]checkpoint detected: {ckpt_file}[/dim]")
    elif workflow_path:
        ip = _resolve_path(workflow_path)
        if not ip.exists():
            console.print(f"[red]--workflow does not exist: {ip}[/red]")
            raise typer.Exit(1)
        initial_graph = _load_initial_graph(ip)

    if verbose:
        resume_hint = " [continue exploring]" if resume_path else ""
        init_hint = (
            f"init=loaded ({len(initial_graph.nodes)} nodes)"
            if initial_graph else "init=process-mining"
        )
        console.print(
            Panel(
                f"[bold]Automatic workflow generation + MCTS multi-round optimization{resume_hint}[/bold]\n"
                f"Optimization set: {csv_path}  |  Samples: {limit or 'all'}  |  Rounds: {rounds}  |  {init_hint}\n"
                f"workflow-llm: [cyan]{workflow_llm or 'gpt-4o-mini'}[/cyan]  "
                f"mcts-llm: [cyan]{mcts_llm or 'gpt-4o'}[/cyan]\n"
                f"Output: [cyan]{out_dir}[/cyan]",
                title="Workflow Optimize", border_style="blue",
            )
        )

    _opt_t0 = datetime.now()
    optimization_loop(
        str(csv_path), limit=limit, rounds=rounds, out_dir=out_dir,
        initial_graph=initial_graph, verbose=verbose, resume=bool(resume_path),
        exploration=exploration, random_seed=seed,
        workflow_llm=workflow_llm, mcts_llm=mcts_llm, judge_llm=judge_llm,
        dataset_adapter=dataset,
        search_algorithm=search_algorithm, no_miner=no_miner,
        batch_size=batch_size,
        early_stop_patience=early_stop_patience,
        dev_path=str(dev_path) if dev_path else None,
        dev_limit=dev_limit,
        exploration_min=EXPLORATION_MIN,
    )
    _write_final_cost_summary(out_dir, _run_snapshot, label="optimize")
    console.print(
        f"\n[green]Done:[/green] {out_dir}/optimized_workflow.json  "
        f"+ optimization_history.json  (task took {(datetime.now() - _opt_t0).total_seconds():.1f}s)"
    )


# 唯一入口：python main.py [INPUT_FILE] [args]
@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    input_file: str = typer.Argument(
        None, help="Dataset path (JSONL/CSV)",
    ),
    mode: str = typer.Option(
        "optimize", "--mode", "-m",
        help="optimize (default, MCTS optimization) | init (generate initial workflow only) | run (execute existing workflow)",
    ),
    # 共用
    output: str = typer.Option("", "--output", "-o", help="Output path or directory"),
    dataset: str = typer.Option("toolbench", "--dataset", "-d",
        help="toolbench"),
    workflow: str = typer.Option("", "--workflow", "-w",
        help="Workflow JSON: required in run mode; used as starting point in optimize mode; unused in init"),
    workflow_llm: Optional[str] = typer.Option("gpt-4o-mini", "--workflow-llm",
        help="Workflow execution LLM"),
    mcts_llm: Optional[str] = typer.Option("gpt-4o", "--mcts-llm",
        help="MCTS expansion LLM"),
    judge_llm: Optional[str] = typer.Option("gpt-5.4", "--judge-llm",
        help="Evaluation LLM-as-judge model (ToolBench G-Eval evaluation; defaults to the paper evaluation model gpt-5.4)"),
    # optimize 主要参数
    rounds: int = typer.Option(30, "--rounds", "-r", help="MCTS iteration rounds"),
    limit: int = typer.Option(0, "--limit", "-n",
        help="Upper bound on participating samples; 0=all. Also used as the sample count limit in init"),
    batch_size: int = typer.Option(0, "--batch-size", "-B",
        help="Must be 0: each candidate is evaluated on the full optimization set"),
    resume: str = typer.Option("", "--resume", "-R",
        help="optimize mode: continue exploring from this directory"),
    # 早停
    early_stop_patience: int = typer.Option(EARLY_STOP_PATIENCE, "--early-stop-patience",
        help="Stop after N candidates without a strictly better validation score; 0=disable"),
    # 数据集划分 / 工具白名单
    tool_whitelist: str = typer.Option("", "--tool-whitelist",
        help="Tool whitelist <tool_split.json>:<train|test>; restricts Init/Opt/Dev to TrainTools only, "
             "and unseen-tool tests to TestTools only"),
    dev_file: str = typer.Option("", "--dev-file",
        help="optimize mode: Dev set JSONL, used for early stopping and selecting W*"),
    dev_limit: int = typer.Option(0, "--dev-limit",
        help="optimize mode: upper bound on Dev set samples; 0=all"),
    # UCB / 探索
    exploration: float = typer.Option(EXPLORATION, "--exploration",
        help="Selection exploration coefficient; cosine annealed to config.EXPLORATION_MIN"),
    # 评测故障注入（子参数在 config/defaults.py）
    fault_injection: str = typer.Option("off", "--fault-injection",
        help="ToolBench fault injection level: off | eval | full. eval=only during final scoring; "
             "full=also during MCTS rollouts so the search can prefer control flow. "
             "P_ERR / SEED / RECOVER_AFTER 在 config/defaults.py 调"),
    search_algorithm: str = typer.Option("mcts", "--search-algorithm", help="mcts / beam (width 3) / none (NoMCTS)"),
    no_miner: bool = typer.Option(False, "--no-miner", help="Start from a planner/synthesizer skeleton with no tool nodes"),
    # 通用
    seed: Optional[int] = typer.Option(None, "--seed", help="Random seed"),
    verbose: bool = typer.Option(True, "--verbose/--quiet"),
):
    """Automatic workflow generation and multi-round optimization.

    \b
    Usage (by --mode):
      MCTS optimization (default):  python main.py -d toolbench -r 3 -n 100 -B 0 data/opt.jsonl
      Generate initial workflow:    python main.py -m init data/opt.jsonl
      Execute existing workflow:    python main.py -m run -w wf.json -d toolbench data/test.jsonl

    \b
    Suggested starting point for small experiments:
      python main.py -d toolbench -r 2 -n 20 -B 0 \\
        --workflow-llm gpt-4o-mini --mcts-llm gpt-4o-mini data/opt.jsonl
    """
    # 当前无子命令，保留接口
    if ctx.invoked_subcommand is not None:
        return

    m = (mode or "optimize").lower()
    if m == "init":
        if not input_file:
            console.print("[red]init mode requires INPUT_FILE[/red]")
            raise typer.Exit(1)
        _mode_init(
            input_file=input_file, dataset=dataset, output=output,
            limit=limit,
            workflow_llm=workflow_llm, mcts_llm=mcts_llm,
            seed=seed, verbose=verbose, tool_whitelist=tool_whitelist,
        )
    elif m == "run":
        if not input_file:
            console.print("[red]run mode requires INPUT_FILE[/red]")
            raise typer.Exit(1)
        _mode_run(
            input_file=input_file, workflow_path=workflow,
            dataset=dataset, limit=limit, output=output,
            workflow_llm=workflow_llm, tool_whitelist=tool_whitelist,
            judge_llm=judge_llm,
        )
    elif m == "optimize":
        if not input_file:
            console.print("[red]optimize mode requires INPUT_FILE[/red]")
            raise typer.Exit(1)
        _mode_optimize(
            input_file=input_file, output=output or "outputs/workflow_optimized",
            dataset=dataset, workflow_path=workflow,
            resume=resume,
            rounds=rounds, limit=limit, batch_size=batch_size,
            workflow_llm=workflow_llm, mcts_llm=mcts_llm, judge_llm=judge_llm,
            early_stop_patience=early_stop_patience,
            seed=seed, verbose=verbose, tool_whitelist=tool_whitelist,
            dev_file=dev_file, dev_limit=dev_limit,
            exploration=exploration,
            fault_injection=fault_injection,
            search_algorithm=search_algorithm, no_miner=no_miner,
        )
    else:
        raise typer.BadParameter(f"--mode must be optimize/init/run, got {mode!r}")


if __name__ == "__main__":
    app()
