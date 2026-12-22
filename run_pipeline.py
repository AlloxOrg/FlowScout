"""Init → Opt → Test → Report 流程编排：逐阶段以独立子进程调用 main.py。

独立子进程保证 TOOL_SPECS 全局态干净、工具白名单互不污染。

用法:
  python run_pipeline.py --domain Finance
  # 断点续跑(从 pipeline_config.json 复用参数,Opt 走 checkpoint 续):
  python run_pipeline.py --resume outputs/pipeline/Finance/<时间戳>
"""
import argparse
import glob
import json
import os
import subprocess
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
SPLIT_ROOT = os.path.join(ROOT, "data", "domain_split")

sys.path.insert(0, ROOT)
from config.defaults import (  # noqa: E402
    EARLY_STOP_PATIENCE,
    EXPLORATION,
    FAULT_P_ERR,
    FAULT_RECOVER_AFTER,
    FAULT_SEED,
)

from src.optimizer.mcts import find_checkpoint

# Value-type params --resume can reuse and CLI can override (argparse default None
# = sentinel; resume → saved, fresh → this table). Tuning sub-knobs live in config/defaults.py.
_DEFAULTS = {
    "rounds": 30, "opt_limit": 0, "test_limit": 0, "dev_limit": 0,
    "init_limit": 0,
    "batch_size": 0,
    "early_stop_patience": EARLY_STOP_PATIENCE,
    "workflow_llm": "gpt-4o-mini", "mcts_llm": "gpt-4o", "judge_llm": "gpt-5.4",
    "exploration": EXPLORATION,
    "fault_injection": "off",       # off | eval | full;子参在 defaults.py
}
# 布尔开关 → CLI flag 串(store_true 无法区分"未传/传False",改用 sys.argv 探测)。
_BOOL_FLAGS = {
    "mock": "--mock",
}


def _flag_passed(flag: str) -> bool:
    """命令行是否显式出现某 flag(支持 --x 与 --x=val 两种写法)。"""
    return any(a == flag or a.startswith(flag + "=") for a in sys.argv[1:])


def _resolve_config(args, saved: dict) -> dict:
    """合并有效配置:CLI 显式值 > saved(续跑) > _DEFAULTS(fresh)。saved 为空=fresh run。"""
    eff: dict = {}
    for k, default in _DEFAULTS.items():
        cli_val = getattr(args, k)
        if cli_val is not None:
            eff[k] = cli_val
        elif k in saved:
            eff[k] = saved[k]
        else:
            eff[k] = default
    for k, flag in _BOOL_FLAGS.items():
        if _flag_passed(flag):
            eff[k] = True
        else:
            eff[k] = bool(saved.get(k, False))
    return eff


def run_stage(name, argv, mock, fault_env=None, log_path=None):
    """以子进程运行 main.py;失败即终止整个 pipeline。

    fault_env: 合并进子进程环境的 TOOLBENCH_FAULT_* (Init 不传 → 生成期不受故障影响)。
    log_path: 若提供则 tee 子进程 stdout+stderr 到该文件(append)并实时回显终端。
    """
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    if mock:
        env["MOCK_LLM"] = "true"
    if fault_env:
        env.update({k: str(v) for k, v in fault_env.items()})
    cmd = [sys.executable, "-u", os.path.join(ROOT, "main.py")] + argv
    banner = f"\n{'='*70}\n[{name}] {' '.join(cmd)}\n{'='*70}"
    print(banner, flush=True)
    t0 = datetime.now()
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        # line buffering 保证 tail -f 可观察;append 让 resume 续跑不丢上次日志。
        with open(log_path, "a", encoding="utf-8", buffering=1) as logf:
            logf.write(banner + "\n")
            proc = subprocess.Popen(
                cmd, cwd=ROOT, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                bufsize=1, text=True,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                logf.write(line)
            proc.wait()
            rc = proc.returncode
    else:
        rc = subprocess.run(cmd, cwd=ROOT, env=env).returncode
    dt = (datetime.now() - t0).total_seconds()
    if rc != 0:
        sys.exit(f"[{name}] 失败 (exit {rc})")
    print(f"[{name}] 完成 ({dt:.1f}s)", flush=True)


class _Tee:
    """把 orchestrator 自己的 print tee 到终端和文件(子进程 stdout 由 run_stage 单独 tee)。"""

    def __init__(self, path):
        import atexit
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # append 与 run_stage 一致,resume 累积而不覆盖
        self._f = open(path, "a", encoding="utf-8", buffering=1)
        self._stdout, self._stderr = sys.stdout, sys.stderr
        sys.stdout = self
        sys.stderr = self
        atexit.register(self.close)

    def write(self, s):
        self._stdout.write(s)
        self._f.write(s)
        return len(s)

    def flush(self):
        self._stdout.flush()
        self._f.flush()

    def close(self):
        if self._f.closed:
            return
        sys.stdout, sys.stderr = self._stdout, self._stderr
        self._f.close()


def _fault_env_from_cfg(cfg):
    """fault_injection != 'off' → 返回 runners.py 需要的 env vars,否则 None(off 为 no-op)。
    子参数(p_err/seed/recover_after) 读 config/defaults.py。"""
    level = str(cfg.get("fault_injection") or "off").strip().lower()
    if level == "off":
        return None
    if level not in ("eval", "full"):
        sys.exit(f"--fault-injection must be off/eval/full, got {level!r}")
    return {
        "TOOLBENCH_FAULT_INJECT": level,
        "TOOLBENCH_FAULT_P_ERR": FAULT_P_ERR,
        "TOOLBENCH_FAULT_SEED": FAULT_SEED,
        "TOOLBENCH_FAULT_RECOVER_AFTER": FAULT_RECOVER_AFTER,
    }


def main():
    ap = argparse.ArgumentParser(description="Init→Opt→Dev→Test 流程编排")
    ap.add_argument("--domain", default=None, help="Finance | Travel | Sports | Weather（fresh 必填；续跑从配置读）")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--split-root", default=None, help="Domain split root, or a directory containing the four splits (default data/domain_split)")
    ap.add_argument("--resume", default="",
                    help="续跑：指向某次 pipeline 输出目录（含 pipeline_config.json），"
                         "自动复用全部参数；Opt 走 mcts_checkpoint 续，再补 Test+Report")
    # 布尔开关（store_true；续跑不传则复用 saved，传了才覆盖为 True）
    ap.add_argument("--mock", action="store_true", help="mock LLM,零成本冒烟")
    # 值型参数：默认 None 作哨兵，区分"续跑复用 / CLI 覆盖"
    ap.add_argument("--rounds", type=int, default=None, help="Opt MCTS 轮次（默认30）")
    ap.add_argument("--opt-limit", type=int, default=None, help="Opt 样本上限,0=全部")
    ap.add_argument("--test-limit", type=int, default=None, help="每个测试集样本上限,0=全部")
    ap.add_argument("--dev-limit", type=int, default=None, help="Dev 集样本上限,0=全部")
    ap.add_argument("--batch-size", type=int, default=None, help="必须为0（每轮评估全量优化集）")
    ap.add_argument("--init-limit", type=int, default=None,
                    help="Init 阶段样本上限,0=全部")
    ap.add_argument("--early-stop-patience", type=int, default=None,
                    help=f"默认 {EARLY_STOP_PATIENCE}")
    ap.add_argument("--workflow-llm", default=None, help="默认 gpt-4o-mini")
    ap.add_argument("--mcts-llm", default=None, help="默认 gpt-4o")
    ap.add_argument("--judge-llm", default=None, help="默认 gpt-5.4")
    ap.add_argument("--exploration", type=float, default=None,
                    help=f"UCB 探索系数（默认 {EXPLORATION}）")
    # 故障注入：透传 env 到 Opt/Test 子进程(Init 不受影响);子参数在 config/defaults.py
    ap.add_argument("--fault-injection", default=None,
                    help="ToolBench 评测故障注入: off | eval | full（默认 off）"
                         "；子参数(P_ERR/SEED/RECOVER_AFTER) 在 config/defaults.py")
    args = ap.parse_args()

    resume = bool(args.resume)

    # 续跑：定位目录 + 读取 saved config
    saved: dict = {}
    if resume:
        out = os.path.abspath(args.resume)
        cfg_path = os.path.join(out, "pipeline_config.json")
        if not os.path.isdir(out):
            sys.exit(f"--resume 目录不存在: {out}")
        if not os.path.exists(cfg_path):
            sys.exit(f"--resume 目录缺少 pipeline_config.json: {cfg_path}")
        with open(cfg_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        domain = args.domain or saved.get("domain")
        if not domain:
            sys.exit("续跑配置缺少 domain")
    else:
        domain = args.domain
        if not domain:
            sys.exit("fresh run 需要 --domain")

    cfg = _resolve_config(args, saved)
    if cfg['batch_size'] != 0:
        sys.exit('--batch-size 必须为 0：每轮评估全量优化集')
    for key in ('rounds', 'opt_limit', 'test_limit', 'dev_limit', 'init_limit', 'early_stop_patience'):
        if cfg[key] < 0: sys.exit(f'{key} 不能为负数')
    fault_env = _fault_env_from_cfg(cfg)
    # Report removed options stored in an earlier pipeline configuration.
    _legacy = sorted(set(saved) - set(cfg) - {"domain", "split_root"})
    if _legacy:
        print(f"[resume] saved keys no longer used: {_legacy}",
              flush=True)

    # jsonl 已拉平到域目录,直接以 domain_dir 为输入根。
    split_root = os.path.abspath(args.split_root or saved.get("split_root") or SPLIT_ROOT)
    domain_dir = split_root if os.path.isfile(os.path.join(split_root, 'opt.jsonl')) else os.path.join(split_root, domain)
    tool_split = os.path.join(domain_dir, "tool_split.json")
    for p in (tool_split,
              os.path.join(domain_dir, "available_apis.json"),
              os.path.join(domain_dir, "opt.jsonl"), os.path.join(domain_dir, "dev.jsonl"),
              os.path.join(domain_dir, "test_seen_query.jsonl"),
              os.path.join(domain_dir, "test_unseen_tool.jsonl")):
        if not os.path.exists(p):
            sys.exit(f"缺少输入文件: {p}")

    from src.evaluation.split_integrity import load_splits, validate_splits
    from src.evaluation.records import validate_records
    try:
        splits = load_splits(domain_dir)
        validate_splits(splits)
        for name, records in splits.items():
            validate_records(records)
    except (ValueError, KeyError, TypeError) as exc:
        sys.exit(f'数据预检失败，尚未执行任何阶段: {exc}。完整划分仍缺参考记录时，可显式指定 --split-root data/domain_split/{domain}/reference_subset')

    if not resume:
        # fresh：输出落到带时间戳子目录，避免与其它运行踩踏。
        out = args.out_dir or os.path.join(
            ROOT, "outputs", "pipeline", domain,
            datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
        )
        if os.path.isdir(out) and os.listdir(out):
            sys.exit(f"输出目录非空，可能与其它运行冲突: {out}（换 --out-dir 或清空后重试）")
        os.makedirs(out, exist_ok=True)

    # 日志统一落 <out>/logs/: orchestrator → 00_pipeline.log(_Tee);子进程 → per-stage log。
    logs_dir = os.path.join(out, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    _Tee(os.path.join(logs_dir, "00_pipeline.log"))

    # 首次运行立即保存；续跑成功恢复 Opt 后再保存，避免失败尝试改写原配置。
    cfg_to_save = {"domain": domain, "split_root": split_root, **cfg}
    if not resume:
        with open(os.path.join(out, "pipeline_config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg_to_save, f, ensure_ascii=False, indent=2)
    mode_tag = "RESUME" if resume else "FRESH"
    print(f"[{mode_tag}] out={out}\n[config] {json.dumps(cfg_to_save, ensure_ascii=False)}",
          flush=True)
    print(f"[logs] {logs_dir}/  (00_pipeline.log + per-stage logs)", flush=True)

    wl_train = f"{tool_split}:train"
    wl_test = f"{tool_split}:test"
    if fault_env:
        print(f"[fault] injecting in Opt/Test: {fault_env}", flush=True)

    def _opt_extra_flags():
        """Shared exploration setting for workflow generation."""
        return ["--exploration", str(cfg["exploration"])]

    # typer 要求 OPTION 在位置参数 INPUT_FILE 之前,故 INPUT_FILE 一律放末尾。
    # ---- Stage 1: Init（续跑且已产出则跳过）----
    init_wf = os.path.join(out, "init", "init_workflow.json")
    if resume and os.path.exists(init_wf):
        print(f"[Init] 跳过（已存在 {init_wf}）", flush=True)
    else:
        init_argv = [
            "-m", "init",
            "-d", "toolbench", "-o", init_wf,
            "--tool-whitelist", wl_train,
            "--dev-file", os.path.join(domain_dir, "dev.jsonl"),
            "--workflow-llm", cfg["workflow_llm"], "--mcts-llm", cfg["mcts_llm"],
        ]
        if cfg["init_limit"] > 0:
            init_argv += ["-n", str(cfg["init_limit"])]
        # 用全部 opt 作为 init 挖掘集（init ⊂ opt）。
        init_argv.append(os.path.join(domain_dir, "opt.jsonl"))
        run_stage("Init", init_argv, cfg["mock"],
                  log_path=os.path.join(logs_dir, "01_init.log"))
        if not os.path.exists(init_wf):
            sys.exit(f"Init 未产出 workflow: {init_wf}")

    # ---- Stage 2: Opt (+ Dev 选型) ----
    opt_out = os.path.join(out, "opt")
    # 续跑：找最近的 opt 内层目录(优先有 checkpoint 的)走 --resume;找不到则当 fresh Opt。
    opt_inner = None
    if resume:
        inner_dirs = [d for d in glob.glob(os.path.join(opt_out, "*")) if os.path.isdir(d)]
        ckpt_dirs = [d for d in inner_dirs
                     if find_checkpoint(d) is not None]
        if ckpt_dirs:
            opt_inner = max(ckpt_dirs, key=os.path.getmtime)
        elif inner_dirs:
            print('[Opt] 未发现完整检查点，将从 Init 图创建新的搜索目录。', flush=True)

    opt_argv = [
        "-m", "optimize", "-d", "toolbench",
        "--dev-file", os.path.join(domain_dir, "dev.jsonl"),
        "--tool-whitelist", wl_train,
        "-r", str(cfg["rounds"]), "-B", str(cfg["batch_size"]),
        "--early-stop-patience", str(cfg["early_stop_patience"]),
        "--workflow-llm", cfg["workflow_llm"], "--mcts-llm", cfg["mcts_llm"],
        "--judge-llm", cfg["judge_llm"],
    ] + _opt_extra_flags()
    if opt_inner is not None:
        # checkpoint 续跑：--resume 指向内层目录，且不传 -w（与 main.py 冲突保护一致）
        opt_argv += ["--resume", opt_inner]
        print(f"[Opt] resume from {opt_inner}", flush=True)
    else:
        opt_argv += ["-w", init_wf, "-o", opt_out]
    if cfg["opt_limit"] > 0:
        opt_argv += ["-n", str(cfg["opt_limit"])]
    if cfg["dev_limit"] > 0:
        opt_argv += ["--dev-limit", str(cfg["dev_limit"])]
    opt_argv.append(os.path.join(domain_dir, "opt.jsonl"))
    run_stage("Opt", opt_argv, cfg["mock"], fault_env=fault_env,
              log_path=os.path.join(logs_dir, "02_opt.log"))
    if resume:
        with open(os.path.join(out, "pipeline_config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg_to_save, f, ensure_ascii=False, indent=2)

    wf_candidates = sorted(
        glob.glob(os.path.join(opt_out, "*", "optimized_workflow.json")),
        key=os.path.getmtime,
    )
    if not wf_candidates:
        sys.exit(f"Opt 未产出 optimized_workflow.json (在 {opt_out})")
    w_star = wf_candidates[-1]
    print(f"\n[W*] {w_star}", flush=True)

    # ---- Stage 3: Test ----
    def test_argv(jsonl, whitelist, sub):
        a = [
            "-m", "run", "-d", "toolbench",
            "-w", w_star, "-o", os.path.join(out, sub),
            "--tool-whitelist", whitelist,
            "--workflow-llm", cfg["workflow_llm"], "--judge-llm", cfg["judge_llm"],
        ]
        if cfg["test_limit"] > 0:
            a += ["-n", str(cfg["test_limit"])]
        a.append(os.path.join(domain_dir, jsonl))
        return a

    run_stage("Test-seen", test_argv("test_seen_query.jsonl", wl_train, "test_seen"),
              cfg["mock"], fault_env=fault_env,
              log_path=os.path.join(logs_dir, "03_test_seen.log"))
    run_stage("Test-unseen", test_argv("test_unseen_tool.jsonl", wl_test, "test_unseen"),
              cfg["mock"], fault_env=fault_env,
              log_path=os.path.join(logs_dir, "04_test_unseen.log"))

    # ---- Stage 4: Report ----
    def load_metrics(sub):
        p = os.path.join(out, sub, "metrics.json")
        if not os.path.exists(p):
            return None
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)

    seen = load_metrics("test_seen")
    unseen = load_metrics("test_unseen")

    # Opt 阶段 time/token 从 W* 同目录的 cost_summary_run.json 读。
    opt_cost = None
    _cost_p = os.path.join(os.path.dirname(w_star), "cost_summary_run.json")
    if os.path.exists(_cost_p):
        with open(_cost_p, "r", encoding="utf-8") as f:
            _c = json.load(f)
        _t = _c.get("totals") or {}
        opt_cost = {
            "wall_clock_seconds": _c.get("wall_clock_seconds"),
            "total_tokens": _t.get("total_tokens"),
            "calls": _t.get("calls"),
        }

    report = {
        "domain": domain,
        "w_star": w_star,
        "config": cfg_to_save,
        "opt_cost": opt_cost,
        "test_seen_query": seen,
        "test_unseen_tool": unseen,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    report_path = os.path.join(out, "pipeline_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    def fmt(m):
        if not m:
            return "  (无 metrics)"
        bd = m.get("score_breakdown") or {}
        if bd.get("all_execution_failed"):
            # 执行层大面积崩溃时 composite 无意义，标为无效而非误导分。
            return (f"  INVALID — execution failed "
                    f"(rate={bd.get('execution_failure_rate')})  "
                    f"[composite={m.get('composite_score')} 仅供排查]")
        return (f"  composite={m.get('composite_score')}  "
                f"answer={m.get('answer_score')}  tool={m.get('tool_score')}")
    print(f"\n{'='*70}\n[Pipeline Report] domain={domain}\n{'='*70}")
    print(f"W* = {w_star}")
    if opt_cost:
        print(f"Opt cost: "
              f"wall={opt_cost['wall_clock_seconds']:.1f}s  "
              f"tokens={opt_cost['total_tokens']}  calls={opt_cost['calls']}")
    print(f"test_seen_query  (TrainTools):\n{fmt(seen)}")
    print(f"test_unseen_tool (TestTools):\n{fmt(unseen)}")
    print(f"\n报告已写出: {report_path}")


if __name__ == "__main__":
    main()
