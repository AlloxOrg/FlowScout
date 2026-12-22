"""Workflow execution engine: runs nodes in topological order (parallel-ready),
writing upstream results into the shared context dict. Tool nodes dispatch via
src.tools.run_tool to dataset-specific runners; everything else is dataset-agnostic.
"""
from __future__ import annotations

import ast
import builtins
import contextvars
import copy
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional

_logger = logging.getLogger(__name__)

# Thread-pool ceiling when executing ready nodes in parallel.
_MAX_PARALLEL_WORKERS = 32

# Code-node sandbox: expose only the safe builtins needed for pure arithmetic /
# logic transforms; import / IO / reflection are disabled.
_SAFE_CODE_BUILTINS: Dict[str, Any] = {
    _n: getattr(builtins, _n)
    for _n in (
        "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter",
        "float", "format", "int", "len", "list", "map", "max", "min", "pow",
        "range", "repr", "reversed", "round", "set", "sorted", "str", "sum",
        "tuple", "zip", "isinstance", "ArithmeticError", "Exception",
        "IndexError", "KeyError", "StopIteration", "TypeError", "ValueError",
        "ZeroDivisionError",
    )
}


def _validate_code_safety(code_src: str) -> Optional[str]:
    """Reject code-node source that imports or accesses dunder/private attributes
    (blocks sandbox escapes like ``().__class__.__bases__``). Returns rejection reason or None."""
    try:
        tree = ast.parse(code_src, mode="exec")
    except SyntaxError as exc:
        return f"syntax error: {exc}"
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            return "import statements are not allowed"
        if isinstance(n, ast.Attribute) and str(n.attr).startswith("_"):
            return f"access to private/dunder attribute '{n.attr}' is not allowed"
    return None


from src.nodes.base_node import WFNode, RetryBlock
from src.workflow.wf_graph import WFGraph

if TYPE_CHECKING:
    from src.optimizer.mcts_memory import WorkingMemory

# Tool node id -> context key it writes (from DatasetToolConfig).
def _get_tool_output_keys() -> Dict[str, str]:
    from src.nodes.definitions.dataset_config import get_active_dataset_config
    return get_active_dataset_config().tool_output_keys


def _parse_subtasks(raw: Any) -> List[str]:
    """Parse subtask descriptions from an llm_plan ``subtasks`` output (dict/list or
    JSON-fenced string). Empty list => no usable plan; caller falls back to capability_hint.
    """
    if not raw:
        return []
    items: Any
    if isinstance(raw, dict):
        items = raw.get("subtasks") or raw.get("sub_tasks") or []
    elif isinstance(raw, list):
        items = raw
    else:
        s = str(raw).strip()
        if s.startswith("```"):                      # strip markdown fence
            s = s.strip("`")
            if s[:4].lower() == "json":
                s = s[4:]
        try:
            obj = json.loads(s)
        except (json.JSONDecodeError, ValueError):
            return []
        items = obj.get("subtasks") if isinstance(obj, dict) else (obj if isinstance(obj, list) else [])
    out: List[str] = []
    for it in items or []:
        d = (it.get("description") or it.get("capability") or it.get("task") or "") if isinstance(it, dict) else str(it)
        d = " ".join(str(d).split())
        if d:
            out.append(d)
    return out


def _loads_lenient(response: str):
    """Parse a JSON object/array from an LLM response that may be ```json-fenced or have
    leading prose. Returns the parsed value, or None. Tolerant because models fence JSON
    even under response_format=json, and a strict check silently drops every key."""
    if not isinstance(response, str):
        return None
    s = response.strip()
    if s.startswith("```"):                      # strip markdown fence
        s = s.strip("`")
        if s[:4].lower() == "json":
            s = s[4:]
        s = s.strip()
    if not (s.startswith("{") or s.startswith("[")):
        # Tolerate leading prose: take the body between the first { and the last }.
        i, j = s.find("{"), s.rfind("}")
        if i == -1 or j <= i:
            return None
        s = s[i:j + 1]
    try:
        return json.loads(s)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None


# Cap on tool-call count to prevent runaway planning; tuned in config/defaults.py.
from config.defaults import TOOL_MAX_CALLS as _TOOL_MAX_CALLS

_TOOL_FAILURE_STATUSES = frozenset({"error", "stable_cache_error", "skipped"})


def _tool_result_is_failure(value: Any) -> bool:
    """True when a tool runner result indicates upstream failure (not just absent).
    Conservative: only flags when the whole output indicates failure; partial
    successes inside a batch don't trigger."""
    if not value:
        return True
    if not isinstance(value, dict):
        return False
    status = str(value.get("status") or "").lower()
    if status in _TOOL_FAILURE_STATUSES:
        return True
    inner = value.get("results")
    if isinstance(inner, list) and inner:
        return all(_tool_result_is_failure(item) for item in inner)
    return False


def _tool_output_keys_for_merge(nid: str) -> List[str]:
    """Keys this tool node needs to write back during parallel merge (possibly multiple)"""
    from src.nodes.definitions.dataset_config import get_active_dataset_config
    cfg = get_active_dataset_config()
    merge_map = cfg.all_tool_output_keys_for_merge
    if nid in merge_map:
        return merge_map[nid]
    k = cfg.tool_output_keys.get(nid)
    if k:
        return [k]
    try:
        from src.nodes.definitions.tool_specs import TOOL_SPECS
        spec = TOOL_SPECS.get(nid) or {}
        return list(spec.get("output_vars") or [])
    except Exception as exc:
        _logger.debug("tool spec lookup failed for %s, using empty output keys: %s", nid, exc)
        return []


@dataclass
class ExecutionResult:
    """Result of a single workflow execution. Dataset-specific values live in context."""
    strategy: str
    workflow_name: str
    context: Dict[str, Any] = field(default_factory=dict)  # all node outputs
    intermediate: List[Dict[str, Any]] = field(default_factory=list)  # per-step results

    judge_score: float = 0.0
    judge_reasoning: str = ""
    rank: int = 0

    # Wall-clock seconds across all LLM + tool nodes.
    elapsed_seconds: float = 0.0

    def get(self, key: str, default: Any = None) -> Any:
        return self.context.get(key, default)

    def summary(self) -> str:
        """List the tool output keys present in context."""
        parts = [f"[{self.strategy}]"]
        tool_keys = _get_tool_output_keys()
        for nid, key in tool_keys.items():
            if key in self.context:
                v = self.context[key]
                if isinstance(v, list):
                    parts.append(f"{key}: {len(v)} items")
                elif isinstance(v, dict):
                    parts.append(f"{key}: {list(v.keys())[:3]}")
                else:
                    parts.append(f"{key}: {v}")
        return " | ".join(parts)


class WorkflowExecutor:
    """Execute all nodes in the workflow DAG in topological order."""

    def execute(
        self,
        workflow,
        inputs: Dict[str, Any],
        strategy_params: Optional[Dict[str, Any]] = None,
        strategy_name: str = "default",
        verbose: bool = False,
        rollout_id: Optional[str] = None,
        working_memory: Optional["WorkingMemory"] = None,
        _compiled: Optional[Any] = None,
        node_selector: Optional[Any] = None,
    ) -> ExecutionResult:
        """Execute a workflow.

        Args:
            inputs: initial context key-values (per-dataset, e.g. query/instruction).
            strategy_params: tool-selection params; may include workflow_llm_model.
            verbose: collect per-step intermediate results into result.intermediate.
        """
        params = strategy_params or {}
        context: Dict[str, Any] = {**inputs}
        intermediate: List[Dict[str, Any]] = []
        observations: List[Dict[str, Any]] = []
        agent_scheduled: set = set()
        _exec_t0 = time.time()

        node_map: Dict[str, WFNode] = workflow.nodes
        order = _compiled.order if _compiled is not None else workflow.topological_order()
        graph = _compiled.dependencies if _compiled is not None else workflow._g
        # Stable per-tool-node index (topo order): _execute_tool_node maps slot i to the
        # i-th llm_plan subtask, so the plan drives tool retrieval.
        context["_tool_slot_order"] = {
            nid: i for i, nid in enumerate(
                n for n in order
                if getattr(node_map.get(n), "executor_kind", "") == "tool"
            )
        }
        executed: set = {"start"}  # start never runs but counts as "done", else successors never become ready
        skipped: set = set()       # branch gating: nodes on unmatched branches (treated as done but not run)

        # Multi-member RetryBlocks (iterative repair loops). Single-member blocks
        # (add_retry/add_loop) are handled by node-level retry_max instead.
        retry_blocks: List[RetryBlock] = [
            cb for cb in (getattr(workflow, "control_blocks", {}) or {}).values()
            if isinstance(cb, RetryBlock) and len(getattr(cb, "members", []) or []) > 1
        ]
        retry_evaluator_ids = {cb.entry for cb in retry_blocks}
        # Nested process loops are dispatched by their enclosing region, not independently.
        retry_blocks = [cb for cb in retry_blocks if not any(
            set(cb.members) < set(other.members) for other in retry_blocks)]
        loop_member_ids: set = set()
        for _cb in retry_blocks:
            loop_member_ids.update(_cb.members)
        done_blocks: set = set()

        def predecessors_done(nid: str) -> bool:
            preds = list(graph.predecessors(nid))
            # Skipped predecessors count as done so merge/join nodes don't stall.
            return all((p in executed) or (p in skipped) for p in preds)

        def get_ready() -> List[str]:
            ready: List[str] = []
            for nid in order:
                if nid in executed or nid in skipped:
                    continue
                if nid in loop_member_ids:
                    continue   # repair-loop members are scheduled by _run_retry_block
                if nid == "start":
                    continue
                if nid == "finish":
                    continue
                if graph.has_node(nid) and predecessors_done(nid):
                    ready.append(nid)
            return ready

        def apply_branch_decision(branch_nid: str) -> None:
            """After a control node executes, skip downstream nodes of unmatched routes.
            Propagation stops at merge nodes (multi-in-edge, with a non-skipped sibling
            in-edge) so the surviving branch can continue past the merge.

            Decision formats (multi-select wins): ``<nid>_selected_routes`` (List[str]) keeps
            all hit paths; ``<nid>_result`` (str) keeps only the matched route. If the decision
            matches no route, skip nothing (over-compute rather than deadlock).
            """
            out_edges = (_compiled.branch_edges.get(branch_nid, []) if _compiled is not None
                         else [e for e in workflow.edges if e.source == branch_nid and e.kind == "branch"])
            if not out_edges:
                return

            # Multi-select decision.
            selected = context.get(f"{branch_nid}_selected_routes")
            if isinstance(selected, list) and selected:
                selected_set = {str(r) for r in selected if r}
                matching = [e for e in out_edges if e.route in selected_set]
                if not matching:
                    return
                losing_targets: List[str] = []
                for e in out_edges:
                    if not e.route or e.route in selected_set:
                        continue
                    losing_targets.append(e.target)
                if not losing_targets:
                    return
            else:
                # Single-select decision.
                result = context.get(f"{branch_nid}_result")
                if not result:
                    return
                # No matching route -> decision invalid, skip nothing.
                matching = [e for e in out_edges if e.route == result]
                if not matching:
                    return
                # Unmatched branches (empty-route edges are not losing).
                losing_targets = []
                for e in out_edges:
                    if not e.route or e.route == result:
                        continue
                    losing_targets.append(e.target)
                if not losing_targets:
                    return
            # Collect nodes reachable from unmatched branches, stopping at multi-in merges.
            def _can_skip(nid: str) -> bool:
                in_preds = list(graph.predecessors(nid))
                if len(in_preds) <= 1:
                    return True
                # Multi-in: skippable only when every in-edge comes from a losing path.
                for p in in_preds:
                    if p not in pending_skip and p != branch_nid:
                        if p not in skipped:  # live sibling/external input -> merge point
                            return False
                return True

            pending_skip: set = set()
            stack = list(losing_targets)
            while stack:
                nid = stack.pop()
                if nid in pending_skip or nid in skipped or nid in executed:
                    continue
                if not _can_skip(nid):
                    continue
                pending_skip.add(nid)
                for succ in graph.successors(nid):
                    stack.append(succ)
            skipped.update(pending_skip)

        def _is_llm(n) -> bool:
            return n.executor_kind == "llm"

        def _is_tool(n) -> bool:
            return n.executor_kind == "tool"

        def _is_code(n) -> bool:
            return n.executor_kind == "code"

        def _is_control(n) -> bool:
            return n.executor_kind == "control"

        def _is_router_llm(n) -> bool:
            """LLM-style routing node (classifier/router/multi_router): executor_kind is llm
            but node_role marks routing semantics; result must be set post-LLM."""
            return n.node_role in ("router", "classifier", "multi_router")

        def _is_multi_router(n) -> bool:
            cfg = self._resolve_config(n) if n else {}
            return n.node_role == "multi_router" or cfg.get("select_mode") == "multi"

        def _dispatch(node: WFNode, ctx: Dict[str, Any]) -> None:
            """Single-node execution dispatch (without retry)."""
            if _compiled is not None:
                _compiled.node_functions[node.id](self, node, ctx, params, workflow, node_map, rollout_id, working_memory)
                return
            if self._is_verifier(node) or node.id in retry_evaluator_ids:
                self._execute_verifier_node(node, ctx, params)
            elif self._is_semantic_router(node):
                self._execute_semantic_router(node, ctx, params)
            elif _is_code(node):
                self._execute_code_node(node, ctx)
            elif _is_llm(node):
                self._execute_llm_node(node, ctx, params,
                                       rollout_id=rollout_id,
                                       working_memory=working_memory)
                if _is_router_llm(node):
                    self._set_router_result_from_llm_output(node, ctx)
            elif _is_tool(node):
                self._execute_tool_node(node, ctx, params,
                                        rollout_id=rollout_id,
                                        working_memory=working_memory)
            elif _is_control(node) and node.node_role == "aggregator":
                self._execute_aggregator_node(node, workflow, node_map, ctx)
            elif _is_control(node):
                self._execute_condition_node(node, ctx)

        def dispatch(node: WFNode, ctx: Dict[str, Any]) -> None:
            # Capture every attempt, including errors, independently of verbose logging.
            if node_selector is not None:
                if node.id in agent_scheduled:
                    agent_scheduled.remove(node.id)
                elif node_selector([node.id], node_map, ctx) != node.id:
                    raise ValueError('Executor agent selected an unavailable node')
            cfg = self._resolve_config(node)
            if _is_llm(node):
                self._auto_fill_llm_inputs(node, workflow, node_map, ctx)
            keys_before = set(ctx)
            tool_offset = len(ctx.get("_tool_call_trace") or [])
            input_keys = set(cfg.get("input_vars") or [])
            if _is_tool(node):
                input_keys.update(["query", "sub_tasks", "available_apis"])
            obs = {"node_id": node.id, "executor_kind": node.executor_kind,
                   "input": copy.deepcopy({k: ctx.get(k) for k in input_keys}),
                   "system_prompt": cfg.get("system_prompt", ""),
                   "prompt_template": cfg.get("prompt_template", ""), "error": None}
            observations.append(obs)
            started = time.monotonic()
            try:
                _dispatch(node, ctx)
            except Exception as exc:
                obs["error"] = str(exc)
                try:
                    exc.node_observations = observations
                except Exception:
                    pass
                raise
            finally:
                output_keys = set(cfg.get("output_vars") or []) | (set(ctx) - keys_before)
                obs["output"] = copy.deepcopy({k: ctx.get(k) for k in output_keys if not k.startswith("_")})
                obs["tool_calls"] = copy.deepcopy((ctx.get("_tool_call_trace") or [])[tool_offset:])
                obs["elapsed_seconds"] = time.monotonic() - started

        def run_with_retry(node: WFNode, ctx: Dict[str, Any]) -> None:
            """Node-level retry. retry_max==0 => execute once, no post-check. On failure or
            low-quality output, the reason is written to ctx['_retry_feedback'] for the next
            attempt's prompt. An exception on the final attempt writes an error trace and re-raises."""
            cfg = self._resolve_config(node)
            try:
                retry_max = int(cfg.get("retry_max", 0) or 0)
            except (TypeError, ValueError):
                retry_max = 0
            try:
                loop_iters = int(cfg.get("loop_max_iter", 0) or 0)
            except (TypeError, ValueError):
                loop_iters = 0
            t0 = time.time()
            for attempt in range(retry_max + 1):
                # Fault injection needs a distinct seed per attempt, else one failure replays N times.
                ctx["_tool_attempt"] = attempt
                try:
                    dispatch(node, ctx)
                except Exception as exc:  # noqa: BLE001
                    if attempt < retry_max:
                        ctx["_retry_feedback"] = f"the previous attempt raised an error: {exc}"
                        continue
                    if rollout_id and working_memory is not None:
                        self._write_error_trace(
                            rollout_id, working_memory, node,
                            latency_ms=(time.time() - t0) * 1000, error=str(exc),
                        )
                    raise
                if retry_max == 0:
                    break  # no post-check
                reason = self._post_check(node, ctx)
                if reason and attempt < retry_max:
                    ctx["_retry_feedback"] = f"the previous attempt produced invalid output: {reason}"
                    continue
                if reason:
                    _logger.warning("Node %s still invalid after %d retries: %s",
                                    node.id, retry_max, reason)
                break
            ctx.pop("_retry_feedback", None)

            # add_loop refinement: re-run an LLM node loop_iters-1 times, feeding the previous
            # output back as guidance. Not failure-driven; runs even when output is already valid.
            if loop_iters > 1 and getattr(node, "executor_kind", "") == "llm":
                for _ in range(loop_iters - 1):
                    prev = self._node_output_text(node, ctx)
                    if not prev:
                        break
                    ctx["_refine_feedback"] = prev
                    try:
                        dispatch(node, ctx)
                    except Exception as exc:  # noqa: BLE001
                        _logger.warning("Refinement pass on %s failed: %s", node.id, exc)
                        break
                    finally:
                        ctx.pop("_refine_feedback", None)

        def run_one(nid: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
            node = node_map.get(nid)
            if not node:
                return {}
            if node.node_role == "passthrough":
                return copy.deepcopy(ctx)
            c = copy.deepcopy(ctx)
            run_with_retry(node, c)
            return c

        def _run_retry_block(cb: RetryBlock) -> None:
            """Execute a multi-member RetryBlock (iterative repair loop).

            Run body->evaluator; on pass exit, on fail run the repair node to produce guidance,
            write _retry_feedback, re-run body, until pass or loop_max exhausted.
            """
            cfg = self._resolve_config(node_map[cb.entry])
            if cfg.get("process_tree_loop"):
                def run_region(members):
                    import networkx as nx
                    region = set(members)
                    local = nx.DiGraph()
                    local.add_nodes_from(members)
                    edges = [e for e in workflow.edges if e.kind != "loop" and e.source in region and e.target in region]
                    local.add_edges_from((e.source, e.target) for e in edges)
                    active, completed = set(), set()
                    nested = [b for b in workflow.control_blocks.values()
                              if isinstance(b, RetryBlock) and set(b.members) < region]
                    nested = [b for b in nested if not any(set(b.members) < set(o.members) for o in nested)]
                    nested_members = {m: b for b in nested for m in b.members}
                    for nid in nx.topological_sort(local):
                        if nid in completed:
                            continue
                        incoming = [e for e in edges if e.target == nid]
                        def enabled(edge):
                            if edge.source not in active:
                                return False
                            if edge.kind != "branch":
                                return True
                            selected = context.get(edge.source + "_selected_routes")
                            if isinstance(selected, list):
                                return edge.route in selected
                            value = str(context.get(edge.source + "_result", ""))
                            if value in ("pass", "fail"):
                                value = "true" if value == "pass" else "false"
                            return not value or edge.route == value
                        if incoming and not any(enabled(e) for e in incoming):
                            completed.add(nid)
                            continue
                        if nid in nested_members:
                            inner = nested_members[nid]
                            _run_retry_block(inner)
                            completed.update(inner.members)
                            active.update(inner.members)
                            continue
                        node = node_map[nid]
                        if self._needs_sub_task_fill(node):
                            self._fill_sub_task_results(nid, workflow, node_map, context)
                        run_with_retry(node, context)
                        completed.add(nid)
                        active.add(nid)
                passed = False
                for attempt in range(cb.max_retries):
                    context["_tool_attempt"] = attempt
                    run_region(cfg["do_members"])
                    self._fill_sub_task_results(cb.entry, workflow, node_map, context)
                    dispatch(node_map[cb.entry], context)
                    passed = self._verdict_passed(context.get(cb.entry + "_result"))
                    if passed:
                        break
                    if attempt + 1 < cb.max_retries:
                        run_region(cfg["redo_members"])
                context[cb.entry + "_last_verdict"] = context.get(cb.entry + "_result")
                context[cb.entry + "_exhausted"] = not passed
                # Bounded retry always exits to synthesis, where failures remain observable.
                context[cb.entry + "_result"] = "true"
                return

            member_set = set(cb.members)
            eval_id = cb.entry
            repair_id = next((m for m in cb.members if m.startswith("repair_")), None)
            cond_id = next((m for m in cb.members if m.startswith("cond_")), None)
            # Loop-body order: local topo order over the body's non-loop edges, body-first, with
            # whole-graph order as tie-break. The whole-graph topo order can't be used directly —
            # the loop back-edge scrambles it, letting the evaluator score stale/empty output.
            cand = [m for m in cb.members if m not in (repair_id, cond_id)]
            cand_set = set(cand)
            indeg = {m: 0 for m in cand}
            adj: Dict[str, List[str]] = {m: [] for m in cand}
            for e in workflow.edges:
                if e.kind == "loop" or e.source not in cand_set or e.target not in cand_set:
                    continue
                adj[e.source].append(e.target)
                indeg[e.target] += 1
            order_idx = {nid: i for i, nid in enumerate(order)}
            _key = lambda m: (m != cb.body, order_idx.get(m, len(order)))
            frontier = sorted([m for m in cand if indeg[m] == 0], key=_key)
            body_chain: List[str] = []
            while frontier:
                m = frontier.pop(0)
                body_chain.append(m)
                for t in adj[m]:
                    indeg[t] -= 1
                    if indeg[t] == 0:
                        frontier.append(t)
                frontier.sort(key=_key)
            if len(body_chain) != len(cand):  # still cyclic -> append leftovers in whole-graph order
                for m in sorted(cand, key=lambda m: order_idx.get(m, len(order))):
                    if m not in body_chain:
                        body_chain.append(m)
            loop_max = max(int(getattr(cb, "max_retries", 1) or 1), 1)
            for m in cb.members:
                if m not in node_map:
                    continue
                mc = self._resolve_config(node_map[m])
                for key in ("retry_max", "loop_max_iter"):
                    try:
                        loop_max = max(loop_max, int(mc.get(key, 0) or 0))
                    except (TypeError, ValueError):
                        pass

            for it in range(loop_max):
                # Pass attempt through to the tool gateway (see run_with_retry), else injected
                # dirty data/errors replay verbatim and repair can never recover.
                context["_tool_attempt"] = it
                for m in body_chain:
                    bnode = node_map.get(m)
                    if not bnode:
                        continue
                    try:
                        dispatch(bnode, context)
                    except Exception as exc:  # noqa: BLE001
                        context[f"{eval_id}_result"] = "fail"
                        context.setdefault(f"{eval_id}_reason", f"node {m} raised: {exc}")
                        break
                if self._verdict_passed(context.get(f"{eval_id}_result")):
                    break
                if it < loop_max - 1 and repair_id and repair_id in node_map:
                    try:
                        dispatch(node_map[repair_id], context)
                    except Exception as exc:  # noqa: BLE001
                        _logger.warning("Repair node %s failed: %s", repair_id, exc)
                    guidance = self._node_output_text(node_map[repair_id], context)
                    context["_retry_feedback"] = (
                        "a reviewer rejected the previous result. Apply this repair "
                        "guidance and produce a corrected result: "
                        + (guidance or str(context.get(f"{eval_id}_reason")
                                          or "revise the output"))
                    )
                else:
                    _logger.warning("Retry block %s exhausted without a passing verdict", cb.id)
                    break
            context.pop("_retry_feedback", None)
            # Merge data fetched by loop tools into sub_task_results: repair_<eval> is the cond
            # false-branch successor, not a graph predecessor of downstream aggregators, so
            # _fill_sub_task_results' predecessor walk can't reach it. Without this the post-loop
            # synthesizer reads the stale pre-loop aggregate.
            loop_tool_out: Dict[str, Any] = {}
            for m in cb.members:
                mnode = node_map.get(m)
                if mnode is not None and getattr(mnode, "executor_kind", "") == "tool":
                    val = context.get(f"{m}_result")
                    if val is not None:
                        loop_tool_out[m] = val
            if loop_tool_out:
                sub = context.get("sub_task_results")
                if isinstance(sub, dict):
                    for k, v in loop_tool_out.items():
                        sub.setdefault(k, v)
                else:
                    context["sub_task_results"] = loop_tool_out
            if cond_id:
                context[f"{cond_id}_result"] = "true"

        def _ready_retry_block() -> Optional[RetryBlock]:
            """Next repair loop whose body's external predecessors are all done."""
            for cb in retry_blocks:
                if cb.id in done_blocks:
                    continue
                if cb.body in skipped:
                    skipped.update(cb.members)
                    done_blocks.add(cb.id)
                    continue
                if not cb.body or not graph.has_node(cb.body):
                    done_blocks.add(cb.id)
                    continue
                ext_preds = [p for p in graph.predecessors(cb.body)
                             if p not in cb.members]
                if all((p in executed) or (p in skipped) for p in ext_preds):
                    return cb
            return None

        while True:
            blk = _ready_retry_block()
            if blk is not None:
                _run_retry_block(blk)
                executed.update(blk.members)
                done_blocks.add(blk.id)
                continue
            ready = get_ready()
            if not ready:
                break
            if node_selector is not None:
                chosen = node_selector(ready, node_map, context)
                if chosen not in ready:
                    raise ValueError('Executor agent selected a non-ready node')
                ready = [chosen]
                agent_scheduled.add(chosen)
            keys_before = set(context.keys()) if verbose else set()
            if len(ready) == 1:
                nid = ready[0]
                node = node_map.get(nid)
                if node and self._needs_sub_task_fill(node):
                    self._fill_sub_task_results(nid, workflow, node_map, context)
                if node:
                    run_with_retry(node, context)
                executed.add(nid)
                if node and (_is_control(node) or _is_router_llm(node)
                             or self._is_verifier(node)):
                    apply_branch_decision(nid)
                if verbose:
                    step = self._step_output(nid, node, context, keys_before)
                    if step:
                        intermediate.append(step)
            else:
                # Run ready nodes in parallel; merge back only the keys each writes.
                base_context = copy.deepcopy(context)
                # Sibling tool-slot mutual exclusion: when >=2 tool_retrieval slots are ready
                # together, share one claimed set (on self, so it survives each worker's deepcopy)
                # so siblings down-weight APIs already picked and don't all pick the same one.
                _tool_ready = [
                    r for r in ready
                    if node_map.get(r) and _is_tool(node_map[r])
                    and self._resolve_config(node_map[r]).get("tool_name") == "tool_retrieval"
                ]
                self._sibling_claim = (
                    {"apis": set(), "lock": threading.Lock(), "members": set(_tool_ready)}
                    if len(_tool_ready) >= 2 else None
                )
                with ThreadPoolExecutor(max_workers=min(len(ready), _MAX_PARALLEL_WORKERS)) as ex:
                    # copy_context() carries ContextVars (e.g. LLM cost tag) into the worker, else
                    # pooled LLM calls land in the default "uncategorized" bucket.
                    futures = {
                        ex.submit(contextvars.copy_context().run, run_one, nid, base_context): nid
                        for nid in ready
                    }
                    for fut in as_completed(futures):
                        nid = futures[fut]
                        try:
                            ctx = fut.result()
                            node = node_map.get(nid)
                            if node and _is_tool(node):
                                # Recover static merge keys + this node's unique {nid}_result /
                                # {nid}_sub*. The {nid}_ prefix keeps siblings that share merge
                                # keys from overwriting each other.
                                recover = set(_tool_output_keys_for_merge(nid))
                                recover.add(f"{nid}_result")
                                recover |= {
                                    k for k in ctx
                                    if isinstance(k, str) and k.startswith(f"{nid}_sub")
                                }
                                for out_key in recover:
                                    if out_key in ctx:
                                        context[out_key] = ctx[out_key]
                                if "_tool_call_trace" in ctx:
                                    context.setdefault("_tool_call_trace", [])
                                    context["_tool_call_trace"].extend((ctx.get("_tool_call_trace") or [])[len(base_context.get("_tool_call_trace") or []):])
                                # Selection trace also writes into the worker's deep copy.
                                if "_tool_selection_trace" in ctx:
                                    context.setdefault("_tool_selection_trace", [])
                                    context["_tool_selection_trace"].extend((ctx.get("_tool_selection_trace") or [])[len(base_context.get("_tool_selection_trace") or []):])
                            elif node and _is_llm(node):
                                for ov in (self._resolve_config(node).get("output_vars") or []):
                                    if ov in ctx:
                                        context[ov] = ctx[ov]
                                # router-LLM nodes also merge _result / _selected_routes back
                                if _is_router_llm(node) or self._is_verifier(node):
                                    for rk in (f"{nid}_result", f"{nid}_selected_routes", f"{nid}_reason"):
                                        if rk in ctx:
                                            context[rk] = ctx[rk]
                            else:
                                # A control/code worker starts from the same snapshot as
                                # its siblings. Merging that entire snapshot can erase a
                                # tool sibling's newly appended calls or other outputs.
                                for key, value in ctx.items():
                                    if key not in base_context or value != base_context[key]:
                                        context[key] = value
                        except Exception as exc:
                            # Keep downstream alive (error already traced); log so bugs aren't swallowed.
                            _logger.warning("Parallel node %s failed: %s", nid, exc, exc_info=True)
                        executed.add(nid)
                        if node and (_is_control(node) or _is_router_llm(node)
                                     or self._is_verifier(node)):
                            apply_branch_decision(nid)
                        if verbose and node_map.get(nid):
                            step = self._step_output(nid, node_map[nid], context, keys_before)
                            if step:
                                intermediate.append(step)
                self._sibling_claim = None

        context["_node_observations"] = observations
        self._promote_terminal_answer(workflow, context, node_map)
        result = self._build_result(context, strategy_name, workflow.name, intermediate)
        result.elapsed_seconds = time.time() - _exec_t0
        return result

    # Roles that produce the final answer text (reasoner/judge/classifier are auxiliary).
    _ANSWER_ROLES = {"synthesizer", "refiner", "generator", "summarizer", "answer"}

    def _promote_terminal_answer(
        self,
        workflow: WFGraph,
        context: Dict[str, Any],
        node_map: Dict[str, WFNode],
    ) -> None:
        """Copy the terminal answer-producing node's output into context['synthesized'].

        extract_validation_payload reads context['synthesized'] first. When post-synthesis
        nodes exist (e.g. a regenerate/merge branch), their answer-producing LLM output should
        win over the upstream synthesizer. Walks back through control/non-answer nodes; auxiliary
        reasoner/judge terminals are skipped, so plain synth->reason->finish graphs are unchanged.
        """
        g = workflow._g
        if not g.has_node("finish"):
            return
        visited: set = set()
        found: Optional[tuple] = None

        def _back(nid: str) -> None:
            nonlocal found
            if found is not None or nid in visited:
                return
            visited.add(nid)
            wfn = node_map.get(nid)
            if wfn is not None and getattr(wfn, "executor_kind", "") == "llm" \
                    and (getattr(wfn, "node_role", "") or "") in self._ANSWER_ROLES:
                cfg = self._resolve_config(wfn)
                val = None
                for k in (cfg.get("output_vars") or []):
                    if context.get(k) not in (None, "", [], {}):
                        val = context[k]
                        break
                if val in (None, "", [], {}):
                    val = context.get(nid + "_output")
                if val not in (None, "", [], {}):
                    found = (nid, val)
                    return
            # Non-answer node / no output -> keep walking back.
            for p in g.predecessors(nid):
                _back(p)

        for p in g.predecessors("finish"):
            _back(p)
        if found is not None and context.get("synthesized") is not found[1]:
            context["synthesized"] = found[1]

    def _resolve_config(self, node: WFNode) -> Dict[str, Any]:
        """Node's full execution config: prefer node.config, fall back to the static spec when
        sparse. Tool nodes without tool_name fall back to the static spec."""
        cfg = node.config or {}
        if node.executor_kind == "tool":
            if cfg.get("tool_name"):
                return cfg
        else:
            if cfg.get("prompt_template") or cfg.get("tool_name") or cfg.get("code"):
                return cfg
        try:
            from src.nodes.definitions import create_node
            wf_node = create_node(node.id)
            return wf_node.data
        except Exception as exc:
            _logger.debug("Static spec fallback failed for node %s: %s", node.id, exc)
            return cfg

    @staticmethod
    def _needs_sub_task_fill(node: WFNode) -> bool:
        """Whether the node needs sub_task_results auto-filled (by input_vars or synthesizer config)."""
        cfg = node.config or {}
        input_vars = cfg.get("input_vars") or []
        if "sub_task_results" in input_vars:
            return True
        from src.nodes.definitions.dataset_config import get_active_dataset_config
        cfg_synth = get_active_dataset_config().synthesizer_node_id
        if cfg_synth:
            return node.id == cfg_synth or (node.name or "") == cfg_synth
        # No synthesizer configured: fall back to name-based detection.
        return "synthesizer" in (node.name or "").lower() or "synthesizer" in node.id.lower()

    def _fill_sub_task_results(
        self,
        agg_id: str,
        workflow: WFGraph,
        node_map: Dict[str, WFNode],
        context: Dict[str, Any],
    ) -> None:
        """Fill context['sub_task_results'] from an aggregation node's predecessor outputs.
        Recurses through control predecessors (variable_aggregator, etc.) so tool outputs
        reach the LLM regardless of intermediate aggregation nodes."""
        if "sub_task_results" in context and context["sub_task_results"]:
            return
        if not workflow._g.has_node(agg_id):
            return
        results: Dict[str, Any] = {}
        visited: set = set()

        def _collect(nid: str) -> None:
            if nid in visited:
                return
            visited.add(nid)
            keys = _tool_output_keys_for_merge(nid)
            found = {key: context[key] for key in keys if key in context}
            if found:
                results[nid] = found if len(found) > 1 else next(iter(found.values()))
                return
            # Control nodes have no output of their own; recurse upstream.
            wfn = node_map.get(nid)
            if wfn and wfn.executor_kind == "control":
                for pred in workflow._g.predecessors(nid):
                    _collect(pred)
                return
            val = context.get(nid + "_output") or context.get(nid + "_result")
            if val is not None:
                results[nid] = val

        for nid in workflow._g.predecessors(agg_id):
            _collect(nid)

        context["sub_task_results"] = results

    def _collect_predecessor_outputs(
        self,
        node_id: str,
        workflow: WFGraph,
        node_map: Dict[str, WFNode],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Gather a node's predecessor outputs into a dict keyed by producer (tool node id /
        llm output_var), recursing through control nodes. Shared by aggregator execution and
        LLM input auto-fill so both see identical data."""
        pred_outputs: Dict[str, Any] = {}
        visited: set = set()

        def _collect(pid: str) -> None:
            if pid in visited:
                return
            visited.add(pid)
            pnode = node_map.get(pid)
            if pnode is None:
                return
            if pnode.executor_kind == "tool":
                # Prefer canonical {pid}_result (already aggregates subtasks on fan-out); else
                # fall back to merge keys / fan-out subkeys.
                base = context.get(f"{pid}_result")
                if base is not None:
                    pred_outputs[pid] = base
                else:
                    keys = list(_tool_output_keys_for_merge(pid) or [])
                    k0 = _get_tool_output_keys().get(pid)
                    if k0:
                        keys.append(k0)
                    keys += [
                        k for k in context
                        if isinstance(k, str) and k.startswith(f"{pid}_sub")
                    ]
                    found = {k: context[k] for k in dict.fromkeys(keys) if k in context}
                    if found:
                        pred_outputs[pid] = found if len(found) > 1 else next(iter(found.values()))
            elif pnode.executor_kind == "llm":
                for ov in (self._resolve_config(pnode).get("output_vars") or []):
                    if ov in context:
                        pred_outputs[ov] = context[ov]
            elif pnode.executor_kind == "control":
                # Control nodes produce nothing; recurse upstream to the real producers.
                for up in workflow._g.predecessors(pid):
                    _collect(up)

        if workflow._g.has_node(node_id):
            for pid in workflow._g.predecessors(node_id):
                _collect(pid)
        return pred_outputs

    def _execute_aggregator_node(
        self,
        node: WFNode,
        workflow: WFGraph,
        node_map: Dict[str, WFNode],
        context: Dict[str, Any],
    ) -> None:
        """Aggregator node: merge predecessor outputs into ``output_var`` (default
        ``'aggregated'``) plus ``<nid>_result``. The aggregator's out-edge is non-branch, so
        apply_branch_decision is a no-op and writing a dict here does not affect routing."""
        cfg = self._resolve_config(node)
        merged = self._collect_predecessor_outputs(node.id, workflow, node_map, context)
        out_var = cfg.get("output_var") or "aggregated"
        context[out_var] = merged
        context[f"{node.id}_result"] = merged

    def _auto_fill_llm_inputs(
        self,
        node: WFNode,
        workflow: WFGraph,
        node_map: Dict[str, WFNode],
        context: Dict[str, Any],
    ) -> None:
        """Auto-fill input_vars missing/empty in context from predecessor outputs, so the
        LLM prompt template doesn't receive empty values."""
        input_vars = self._resolve_config(node).get("input_vars") or []
        missing = [v for v in input_vars if not context.get(v)]
        if not missing:
            return

        if not workflow._g.has_node(node.id):
            return
        pred_outputs = self._collect_predecessor_outputs(node.id, workflow, node_map, context)

        if pred_outputs:
            aggregated = json.dumps(pred_outputs, ensure_ascii=False, indent=2)
        else:
            prompt_missing = any(v in {"prompt", "custom_prompt"} for v in missing)
            if not prompt_missing:
                return
            visible_context = {
                k: v for k, v in context.items()
                if not str(k).startswith("_") and k not in {"tool_set", "available_apis"}
            }
            aggregated = (
                "Complete the task using the available context. Return the best "
                "final answer you can produce.\n\n"
                "Context:\n"
                + json.dumps(visible_context, ensure_ascii=False, indent=2)
            )
        for var in missing:
            context[var] = aggregated

    def _execute_llm_node(
        self,
        node: WFNode,
        context: Dict[str, Any],
        params: Dict[str, Any],
        rollout_id: Optional[str] = None,
        working_memory: Optional[Any] = None,
    ) -> None:
        """Generic LLM node: fill prompt_template from context per input_vars, call the LLM,
        write output_vars back to context. Dataset-agnostic."""
        cfg = self._resolve_config(node)
        prompt_template = cfg.get("prompt_template") or ""
        input_vars = cfg.get("input_vars") or []
        output_vars = cfg.get("output_vars") or []
        system_prompt = cfg.get("system_prompt") or ""
        model = params.get("workflow_llm_model") or cfg.get("model")
        temperature = float(os.environ.get("FLOWSCOUT_EXECUTION_TEMPERATURE", cfg.get("temperature", 0.0)))
        max_tokens = int(cfg.get("max_tokens", 2000))

        # Fill {{var_name}} placeholders from context.
        filled = prompt_template
        for var in input_vars:
            val = context.get(var)
            if val is None:
                val = ""
            if isinstance(val, (dict, list)):
                val = json.dumps(val, ensure_ascii=False, indent=0)
            else:
                val = str(val)
            filled = filled.replace("{{" + var + "}}", val)

        # Retry/repair-loop feedback appended to the prompt (cleanup is the orchestrator's job).
        retry_fb = context.get("_retry_feedback")
        if retry_fb:
            filled += (
                f"\n\n[Retry guidance] {retry_fb}\n"
                "Address the issue above and produce a corrected result."
            )

        # add_loop refinement: feed the previous round's output back to improve on (not failure-driven).
        refine_fb = context.get("_refine_feedback")
        if refine_fb:
            prev = refine_fb if isinstance(refine_fb, str) else json.dumps(refine_fb, ensure_ascii=False)
            filled += (
                f"\n\n[Refinement] Your previous answer was:\n{prev}\n"
                "Improve it: fix inaccuracies, fill gaps, and make it more complete and "
                "well-structured while preserving correct content. Return only the improved result."
            )

        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": filled})

        from src.llm.client import get_llm_client
        client = get_llm_client()
        t0 = time.time()
        response = client.chat(messages, model=model, temperature=temperature, max_tokens=max_tokens)
        latency_ms = (time.time() - t0) * 1000

        # Single output: write directly (parsed to dict/list if JSON). Multiple: parse JSON, write by key.
        if len(output_vars) == 1:
            key = output_vars[0]
            parsed = _loads_lenient(response)
            context[key] = parsed if parsed is not None else response
        else:
            context[node.id + "_output"] = response
            parsed = _loads_lenient(response)
            if isinstance(parsed, dict):
                for k, v in parsed.items():
                    if k in output_vars:
                        context[k] = v

        if rollout_id and working_memory is not None:
            try:
                from src.optimizer.mcts_memory import NodeExecutionTrace
                prompt_tokens = len(filled) // 4 + 1
                completion_tokens = len(response) // 4 + 1
                trace = NodeExecutionTrace(
                    node_id=node.id,
                    node_type=node.executor_kind or "llm",
                    node_role=node.node_role or "",
                    input_summary=filled[:200],
                    output_summary=response[:200],
                    messages=[{"role": "user", "content_summary": filled[:100]},
                               {"role": "assistant", "content_summary": response[:100]}],
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    latency_ms=latency_ms,
                    status="ok",
                )
                working_memory.append_node_trace(rollout_id, trace)
            except (IOError, OSError, AttributeError) as _trace_exc:
                # A trace-write failure must not block execution.
                _logger.debug("trace append failed: %s", _trace_exc)

    def _execute_tool_node(
        self,
        node: WFNode,
        context: Dict[str, Any],
        params: Dict[str, Any],
        rollout_id: Optional[str] = None,
        working_memory: Optional[Any] = None,
    ) -> None:
        """Tool node: invoke the concrete implementation (e.g. ToolBench) via the tools interface."""
        from src.tools.runner import run_tool
        cfg = self._resolve_config(node)
        tool_name = cfg.get("tool_name", "")
        tool_params = dict(cfg.get("tool_params") or {})
        call_params = {**params, **tool_params}
        base_out = tool_params.get("output_key") or f"{node.id}_result"

        # Planner-driven dynamic tool calls: each tool node handles its slot index;
        # lead (idx=0) absorbs overflow. Total calls = min(subtasks, cap).
        subs = _parse_subtasks(context.get("subtasks"))
        slot_order = context.get("_tool_slot_order") or {}
        calls = [call_params]  # default: single call when no subtasks / not tool_retrieval
        fanout = False
        if subs and tool_name == "tool_retrieval" and node.id in slot_order:
            idx = slot_order[node.id]
            n_nodes = len(slot_order) or 1
            my = [idx] if idx < len(subs) else []
            if idx == 0:  # lead absorbs overflow subtasks (beyond the node count)
                my += list(range(n_nodes, min(len(subs), _TOOL_MAX_CALLS)))
            if not my:
                return  # fewer subtasks than nodes -> this slot needs no call
            fanout = True
            calls = [
                {**call_params, "capability_hint": subs[si], "retrieval_query": subs[si],
                 "output_key": f"{node.id}_sub{si}"}
                for si in my
            ]
        t0 = time.time()
        try:
            chosen: set = set()
            results: Dict[str, Any] = {}
            sib = getattr(self, "_sibling_claim", None)
            sib_on = bool(sib) and tool_name == "tool_retrieval" and node.id in sib["members"]
            for cp in calls:
                if sib_on:
                    # Select + register atomically: else concurrent siblings both read an empty
                    # claimed set and pick the same top-1 API. Only 2-3 cached calls are serialized.
                    with sib["lock"]:
                        # Sibling-claimed APIs are hard-excluded; own fan-out dedup soft-downweights.
                        cp = {**cp}
                        if sib["apis"]:
                            cp["hard_exclude_apis"] = sorted(sib["apis"])
                        if chosen:
                            cp["exclude_apis"] = sorted(chosen)
                        run_tool(tool_name, context, cp)
                        tr = context.get("_tool_selection_trace") or []
                        pick = tr[-1].get("chosen") if tr else None
                        if pick:
                            chosen.add(pick)
                            sib["apis"].add(pick)
                else:
                    if chosen:
                        cp = {**cp, "exclude_apis": sorted(chosen)}
                    run_tool(tool_name, context, cp)
                    tr = context.get("_tool_selection_trace") or []
                    if tr and tr[-1].get("chosen"):
                        chosen.add(tr[-1]["chosen"])
                ok = cp.get("output_key")
                if ok and ok in context:
                    results[ok] = context[ok]
            if fanout:
                # Write aggregated subtask results to the canonical output key plus the merge
                # keys parallel merge recovers, so downstream sees all the data.
                out_val = results if len(results) != 1 else next(iter(results.values()))
                merge_keys = _tool_output_keys_for_merge(node.id) or [base_out]
                for k in set(merge_keys) | {base_out}:
                    context[k] = out_val
            latency_ms = (time.time() - t0) * 1000
            # Working-memory trace.
            if rollout_id and working_memory is not None:
                try:
                    from src.optimizer.mcts_memory import NodeExecutionTrace, ToolCallTrace
                    tc = ToolCallTrace(
                        tool_name=tool_name,
                        args_summary={k: str(v)[:50] for k, v in call_params.items() if not k.startswith("_")},
                        output_summary=str(context.get(tool_name + "_result", ""))[:200],
                        latency_ms=latency_ms,
                        success=True,
                    )
                    trace = NodeExecutionTrace(
                        node_id=node.id,
                        node_type=node.executor_kind or "tool",
                        node_role=node.node_role or "",
                        input_summary=f"tool={tool_name}",
                        output_summary=tc.output_summary,
                        tool_calls=[tc],
                        latency_ms=latency_ms,
                        status="ok",
                    )
                    working_memory.append_node_trace(rollout_id, trace)
                except Exception:
                    pass
        except Exception as exc:
            latency_ms = (time.time() - t0) * 1000
            if rollout_id and working_memory is not None:
                try:
                    from src.optimizer.mcts_memory import NodeExecutionTrace, ToolCallTrace
                    tc = ToolCallTrace(
                        tool_name=tool_name,
                        args_summary={},
                        output_summary="",
                        latency_ms=latency_ms,
                        success=False,
                        error=str(exc),
                    )
                    trace = NodeExecutionTrace(
                        node_id=node.id,
                        node_type=node.executor_kind or "tool",
                        node_role=node.node_role or "",
                        input_summary=f"tool={tool_name}",
                        tool_calls=[tc],
                        latency_ms=latency_ms,
                        status="error",
                        error=str(exc),
                    )
                    working_memory.append_node_trace(rollout_id, trace)
                except Exception:
                    pass
            raise

    def _set_router_result_from_llm_output(self, node: WFNode, context: Dict[str, Any]) -> None:
        """Infer the hit case route from an LLM-style router's output.

        multi (or node_role="multi_router") -> write ``<nid>_selected_routes`` (List[str]);
        else (single-select/classifier) -> write ``<nid>_result`` (str). Matching scans output_vars
        then router_targets, case-insensitive substring, longest-first (so ``"case_tool_A"`` doesn't
        match ``"tool_AB"``). No match: single-select defaults to the first case; multi-select writes
        nothing (apply_branch_decision then runs all branches).
        """
        cfg = self._resolve_config(node)
        cases = cfg.get("cases") or []
        targets = cfg.get("router_targets") or []
        is_multi = (node.node_role == "multi_router") or (cfg.get("select_mode") == "multi")

        output_text = ""
        for ov in (cfg.get("output_vars") or []):
            v = context.get(ov)
            if isinstance(v, str):
                output_text += v + "\n"
            elif isinstance(v, (list, dict)):
                try:
                    output_text += json.dumps(v, ensure_ascii=False) + "\n"
                except Exception:
                    output_text += str(v) + "\n"
        # Fallback: scan common keys.
        for fallback_key in ("output", "result", "classification", "choice",
                             "synthesized", "selected", "selected_routes"):
            v = context.get(fallback_key)
            if isinstance(v, str) and v:
                output_text += "\n" + v
            elif isinstance(v, list):
                try:
                    output_text += "\n" + json.dumps(v, ensure_ascii=False)
                except Exception:
                    output_text += "\n" + str(v)
        output_lc = output_text.lower()

        matchers: List[tuple] = []
        for c in cases:
            if not isinstance(c, dict) or not c.get("route"):
                continue
            for needle in (c.get("route"), c.get("label")):
                if needle:
                    matchers.append((str(needle).lower(), c["route"]))
        # router_targets fallback.
        for tgt in targets:
            matchers.append((str(tgt).lower(), f"case_{tgt}"))
        # Longest needle first to avoid short strings matching falsely.
        matchers.sort(key=lambda x: -len(x[0]))

        if is_multi:
            hit_routes: List[str] = []
            seen: set = set()
            for needle, route in matchers:
                if needle and needle in output_lc and route not in seen:
                    hit_routes.append(route)
                    seen.add(route)
            if hit_routes:
                context[f"{node.id}_selected_routes"] = hit_routes
            # No match -> write nothing; apply_branch_decision runs all branches (fallback).
            return

        # Single-select: first hit wins.
        result_key = f"{node.id}_result"
        for needle, route in matchers:
            if needle and needle in output_lc:
                context[result_key] = route
                return

        # No match -> fall back to the first case.
        for c in cases:
            if isinstance(c, dict) and c.get("route"):
                context[result_key] = c["route"]
                return

    def _semantic_route_select(
        self,
        node: WFNode,
        cases: List[Dict[str, Any]],
        context: Dict[str, Any],
        params: Optional[Dict[str, Any]],
    ) -> Optional[str]:
        """Pick a single route from the query via the LLM, using each case's condition_desc
        (a domain-general "when to use this tool" criterion). Returns the route, or None when
        undecidable (caller falls back to condition_expr)."""
        query = str(context.get("query") or context.get("goal") or "").strip()
        if not query:
            return None
        opts: List[tuple] = []
        for c in cases:
            if not isinstance(c, dict) or not c.get("route"):
                continue
            desc = str(c.get("condition_desc") or c.get("label") or c["route"]).strip()
            opts.append((str(c["route"]), desc))
        if len(opts) < 2:
            return None

        listing = "\n".join(f"  - [{r}] {d}" for r, d in opts)
        prompt = (
            "Route the user query to exactly ONE path, based on what each path is for.\n\n"
            f"User query:\n{query}\n\n"
            f"Available paths (route id in brackets, then what it handles):\n{listing}\n\n"
            "Reply with ONLY the bracketed route id of the single best-matching path. "
            "If no specific path clearly applies, pick the default path."
        )
        try:
            from src.llm.client import get_llm_client
            client = get_llm_client()
            model = (params or {}).get("workflow_llm_model")
            resp = client.chat(
                [
                    {"role": "system", "content": "You are a precise router. Output only one route id."},
                    {"role": "user", "content": prompt},
                ],
                model=model, temperature=0.0, max_tokens=60,
            )
        except Exception:
            return None
        resp_lc = (resp or "").lower()
        # Longest route first so a short route isn't shadowed by a longer one.
        for route, _ in sorted(opts, key=lambda x: -len(x[0])):
            if route.lower() in resp_lc:
                return route
        return None

    def _semantic_route_select_multi(
        self,
        node: WFNode,
        cases: List[Dict[str, Any]],
        context: Dict[str, Any],
        params: Optional[Dict[str, Any]],
    ) -> Optional[List[str]]:
        """Pick ALL relevant routes from the query via the LLM (using each case's condition_desc)
        for parallel multi-branch execution. Returns hit routes, or None when undecidable."""
        query = str(context.get("query") or context.get("goal") or "").strip()
        if not query:
            return None
        opts: List[tuple] = []
        for c in cases:
            if not isinstance(c, dict) or not c.get("route"):
                continue
            desc = str(c.get("condition_desc") or c.get("label") or c["route"]).strip()
            opts.append((str(c["route"]), desc))
        if len(opts) < 2:
            return None

        listing = "\n".join(f"  - [{r}] {d}" for r, d in opts)
        prompt = (
            "Select ALL tool paths whose purpose is relevant to the user query — "
            "one or more.\n\n"
            f"User query:\n{query}\n\n"
            f"Available paths (route id in brackets, then what it handles):\n{listing}\n\n"
            "Reply with ONLY the bracketed route ids of every relevant path, "
            "comma-separated. Pick every path needed to fully answer the query; "
            "omit the ones that are irrelevant."
        )
        try:
            from src.llm.client import get_llm_client
            client = get_llm_client()
            model = (params or {}).get("workflow_llm_model")
            resp = client.chat(
                [
                    {"role": "system", "content": "You are a precise multi-router. Output only route ids."},
                    {"role": "user", "content": prompt},
                ],
                model=model, temperature=0.0, max_tokens=160,
            )
        except Exception:
            return None
        resp_lc = (resp or "").lower()
        hit = [r for r, _ in sorted(opts, key=lambda x: -len(x[0])) if r.lower() in resp_lc]
        return hit or None

    def _is_semantic_router(self, node: WFNode) -> bool:
        """Semantic tool router: node_role router/multi_router with cases carrying
        condition_desc (routes by query semantics at runtime)."""
        if node.node_role not in ("router", "multi_router"):
            return False
        cfg = self._resolve_config(node)
        cases = cfg.get("cases")
        return isinstance(cases, list) and any(
            isinstance(c, dict) and (c.get("condition_desc") or "").strip()
            for c in cases
        )

    def _execute_semantic_router(
        self,
        node: WFNode,
        context: Dict[str, Any],
        params: Optional[Dict[str, Any]],
    ) -> None:
        """Semantic tool router: LLM routes by each case's condition_desc.
        Single-select writes ``<nid>_result`` (LLM failure -> first case); multi-select writes
        ``<nid>_selected_routes`` (LLM failure -> nothing, all branches run)."""
        cfg = self._resolve_config(node)
        cases = cfg.get("cases") or []
        is_multi = (node.node_role == "multi_router") or (cfg.get("select_mode") == "multi")
        if is_multi:
            routes = self._semantic_route_select_multi(node, cases, context, params)
            if routes:
                context[f"{node.id}_selected_routes"] = routes
            return
        route = self._semantic_route_select(node, cases, context, params)
        if not route:
            route = next(
                (c.get("route") for c in cases
                 if isinstance(c, dict) and c.get("route")),
                None,
            )
        if route:
            context[f"{node.id}_result"] = route

    def _execute_condition_node(self, node: WFNode, context: Dict[str, Any]) -> None:
        """Control node: dispatch decision format by node_role / select_mode.

        - if_else: eval condition_expr -> ``<nid>_result`` = "true"/"false".
        - router (single-select): first truthy case wins -> ``<nid>_result`` = route;
          no match -> first case as default.
        - multi_router (multi-select): all truthy routes -> ``<nid>_selected_routes`` (List[str]);
          empty -> write nothing, apply_branch_decision passes all branches.

        condition_desc-carrying tool routers go through _execute_semantic_router instead.
        No cases / no condition_expr -> default true branch.
        """
        cfg = self._resolve_config(node)
        result_key = f"{node.id}_result"
        is_multi = (node.node_role == "multi_router") or (cfg.get("select_mode") == "multi")

        # Router style: cases take priority.
        cases = cfg.get("cases")
        if isinstance(cases, list) and cases:
            if is_multi:
                hit: List[str] = []
                for case in cases:
                    if not isinstance(case, dict):
                        continue
                    route = case.get("route")
                    expr = case.get("condition_expr") or ""
                    if not route or not expr:
                        continue
                    ok, value = self._safe_eval_condition(expr, context)
                    if ok and value:
                        hit.append(str(route))
                if hit:
                    context[f"{node.id}_selected_routes"] = hit
                # Empty -> write nothing; apply_branch_decision passes all branches.
                return

            for case in cases:
                if not isinstance(case, dict):
                    continue
                route = case.get("route")
                if not route:
                    continue
                expr = case.get("condition_expr") or ""
                if not expr:
                    continue
                ok, value = self._safe_eval_condition(expr, context)
                if ok and value:
                    context[result_key] = str(route)
                    return
            # No case matched -> use the first as the default.
            first_route = next(
                (c.get("route") for c in cases if isinstance(c, dict) and c.get("route")),
                None,
            )
            if first_route:
                context[result_key] = str(first_route)
                return

        # if_else style.
        expr = cfg.get("condition_expr")
        if expr:
            ok, value = self._safe_eval_condition(expr, context)
            if ok:
                context[result_key] = "true" if value else "false"
            else:
                context[result_key] = "true"
            return

        # No expression -> default true (no-op condition node).
        context[result_key] = "true"

    def _is_verifier(self, node: WFNode) -> bool:
        """Explicit verifier node (node_role=="verifier"). Judge-role LLMs are excluded;
        they're only invoked as verdict nodes by _run_retry_block."""
        return getattr(node, "node_role", "") == "verifier"

    @staticmethod
    def _verdict_passed(verdict: Any) -> bool:
        """Normalize a verdict to bool. Undecidable -> pass (avoids spinning)."""
        v = str(verdict or "").strip().lower()
        if v in ("fail", "false", "no", "reject", "rejected", "invalid", "incorrect"):
            return False
        return True

    def _node_output_text(self, node: WFNode, context: Dict[str, Any]) -> str:
        """Text representation of a node's output (for repair guidance in the next prompt)."""
        cfg = self._resolve_config(node)
        for ov in (cfg.get("output_vars") or []):
            val = context.get(ov)
            if val:
                return val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
        raw = context.get(node.id + "_output") or context.get(node.id + "_result")
        return str(raw) if raw else ""

    def _post_check(self, node: WFNode, context: Dict[str, Any]) -> Optional[str]:
        """Post-check after successful execution; returns failure reason or None. Only when retry_max>0."""
        if self._is_verifier(node) or self._is_semantic_router(node):
            return None
        if node.node_role in ("router", "classifier", "multi_router"):
            return None
        ek = getattr(node, "executor_kind", "")
        if ek == "tool":
            keys = _tool_output_keys_for_merge(node.id)
            if not keys:
                return None
            vals = [context.get(k) for k in keys]
            # Retry when all keys are empty or all indicate upstream failure.
            if all((not v) or _tool_result_is_failure(v) for v in vals):
                return "tool returned an empty or error result"
            return None
        if ek == "llm":
            return self._validate_llm_output(node, context)
        if ek == "code":
            return self._validate_llm_output(node, context)
        return None

    def _validate_llm_output(self, node: WFNode, context: Dict[str, Any]) -> Optional[str]:
        """Non-empty / schema validation of LLM node output. Conservative, to avoid false retries."""
        cfg = self._resolve_config(node)
        output_vars = cfg.get("output_vars") or []
        if not output_vars:
            return None
        if len(output_vars) == 1:
            val = context.get(output_vars[0])
            if val is None or val == "" or val == [] or val == {}:
                return f"output '{output_vars[0]}' is empty"
        else:
            if not context.get(node.id + "_output"):
                return "node produced no output"
        expected_keys = cfg.get("expected_keys") or []
        expects_json = bool(expected_keys) or ("json" in (cfg.get("prompt_template") or "").lower())
        if expects_json and len(output_vars) == 1:
            val = context.get(output_vars[0])
            parsed = val
            if isinstance(val, str):
                try:
                    parsed = json.loads(val.strip())
                except Exception:
                    return "output is not valid JSON"
            if expected_keys and isinstance(parsed, dict):
                missing = [k for k in expected_keys if k not in parsed]
                if missing:
                    return f"output is missing required keys: {missing}"
        return None

    def _execute_verifier_node(
        self,
        node: WFNode,
        context: Dict[str, Any],
        params: Optional[Dict[str, Any]],
    ) -> None:
        """Verifier node: cheap structural check then LLM quality verdict, writing
        ``<nid>_result`` ("pass"/"fail") and ``<nid>_reason``. Routes like if_else via
        apply_branch_decision."""
        cfg = self._resolve_config(node)
        input_vars = cfg.get("input_vars") or []
        for v in input_vars:
            val = context.get(v)
            if val is None or val == "" or val == [] or val == {}:
                context[f"{node.id}_result"] = "fail"
                context[f"{node.id}_reason"] = f"required input '{v}' is empty"
                return

        if input_vars:
            target = "\n".join(f"{v}: {context.get(v)}" for v in input_vars)
        else:
            target = json.dumps(
                {k: v for k, v in context.items() if not str(k).startswith("_")},
                ensure_ascii=False,
            )[:2000]
        query = str(context.get("query") or context.get("goal") or "")
        base_prompt = cfg.get("prompt_template") or (
            "You are a strict reviewer. Decide whether the result below adequately "
            "and correctly addresses the task."
        )
        prompt = (
            f"{base_prompt}\n\nTask / query:\n{query}\n\nResult under review:\n{target}\n\n"
            "Respond with exactly two lines:\n"
            "VERDICT: PASS or VERDICT: FAIL\n"
            "REASON: <one short sentence>"
        )
        verdict, reason = "pass", ""
        try:
            from src.llm.client import get_llm_client
            client = get_llm_client()
            model = (params or {}).get("workflow_llm_model") or cfg.get("model")
            resp = client.chat(
                [{"role": "system", "content": "You are a precise reviewer."},
                 {"role": "user", "content": prompt}],
                model=model, temperature=0.0, max_tokens=200,
            ) or ""
            low = resp.lower()
            if "verdict: fail" in low or "verdict:fail" in low:
                verdict = "fail"
            for line in resp.splitlines():
                if line.strip().lower().startswith("reason:"):
                    reason = line.split(":", 1)[1].strip()
                    break
        except Exception as exc:  # noqa: BLE001
            # LLM unavailable -> treat as pass (don't block execution).
            reason = f"verifier llm unavailable: {exc}"
        context[f"{node.id}_result"] = verdict
        context[f"{node.id}_reason"] = reason or (
            "passed review" if verdict == "pass" else "did not pass review")

    def _execute_code_node(self, node: WFNode, context: Dict[str, Any]) -> None:
        """Code node: run pure arithmetic/logic transforms in a restricted sandbox.
        The ``code`` field must define ``main(...)`` (params = input_vars, returns a dict
        keyed by output_vars). Sandbox exposes only _SAFE_CODE_BUILTINS; source is checked
        by _validate_code_safety."""
        cfg = self._resolve_config(node)
        language = str(cfg.get("language") or "python3").lower()
        if language not in ("python", "python3"):
            raise ValueError(f"code node {node.id}: unsupported language {language!r}")
        code_src = cfg.get("code") or ""
        input_vars = cfg.get("input_vars") or []
        output_vars = cfg.get("output_vars") or []
        if not code_src.strip():
            _logger.debug("code node %s has an empty code body, skipped", node.id)
            return

        reason = _validate_code_safety(code_src)
        if reason:
            raise ValueError(f"code node {node.id}: unsafe code rejected — {reason}")

        ns: Dict[str, Any] = {"__builtins__": _SAFE_CODE_BUILTINS}
        exec(compile(code_src, f"<code:{node.id}>", "exec"), ns)  # noqa: S102 restricted sandbox
        main_fn = ns.get("main")
        if not callable(main_fn):
            raise ValueError(f"code node {node.id}: code must define a `main(...)` function")

        result = main_fn(**{v: context.get(v) for v in input_vars})

        if isinstance(result, dict):
            context[node.id + "_output"] = result
            keys = output_vars or list(result.keys())
            for k in keys:
                if k in result:
                    context[k] = result[k]
        elif len(output_vars) == 1:
            context[output_vars[0]] = result
        else:
            context[node.id + "_output"] = result

    def _safe_eval_condition(self, condition_expr: str, context: Dict[str, Any]) -> tuple:
        """Evaluate condition_expr in a restricted environment (numeric/bool values, simple
        comparison/logic ops). Returns (success, boolean)."""
        if not condition_expr or not isinstance(condition_expr, str):
            return True, True
        allowed_names = set()
        safe_ctx: Dict[str, Any] = {}
        for k, v in context.items():
            if k.startswith("_") or "." in k or " " in k:
                continue
            try:
                if v is None:
                    safe_ctx[k] = None
                elif isinstance(v, (bool, int, float)):
                    safe_ctx[k] = v
                elif isinstance(v, (list, dict)):
                    safe_ctx[k] = bool(v and len(v) > 0) if isinstance(v, list) else bool(v)
                elif isinstance(v, str):
                    try:
                        safe_ctx[k] = float(v)
                    except ValueError:
                        safe_ctx[k] = bool(v)
                else:
                    continue
                allowed_names.add(k)
            except Exception:
                continue
        # LLM-generated exprs often use JS-style literals; normalize to Python, else they'd be
        # undefined names and silently degenerate to a constant branch.
        _JS_LITERALS = {"true": True, "false": False, "null": None, "none": None}
        try:
            ast.parse(condition_expr, mode="eval")
            code = compile(condition_expr, "<condition>", "eval")
            ns = {"__builtins__": {}}
            missing: List[str] = []
            for name in code.co_names:
                if name in _JS_LITERALS:
                    ns[name] = _JS_LITERALS[name]
                elif name in safe_ctx:
                    ns[name] = safe_ctx[name]
                else:
                    ns[name] = 0
                    missing.append(name)
            if missing:
                # Vars not in context => degenerate branch ([[conditional-branch-bug]]); warn.
                _logger.warning(
                    "condition_expr %r references undefined context vars %s "
                    "(defaulted to 0); branch may be degenerate", condition_expr, missing)
                context.setdefault("_condition_warnings", []).append({
                    "condition_expr": condition_expr,
                    "undefined_vars": missing,
                })
            result = eval(code, ns)
            return True, bool(result)
        except Exception:
            return False, True

    def _step_output(
        self,
        node_id: str,
        node: Any,
        context: Dict[str, Any],
        keys_before: set,
    ) -> Optional[Dict[str, Any]]:
        """Single-step intermediate result summary (for verbose output)."""
        keys_after = set(context.keys())
        added = keys_after - keys_before
        if not added:
            return {"node_id": node_id, "label": getattr(node, "name", node_id), "type": getattr(node, "node_role", ""), "output": "(passthrough)"}
        # Short summary of newly added context keys.
        summary_parts = []
        for k in sorted(added):
            v = context.get(k)
            if isinstance(v, list):
                summary_parts.append(f"{k}: [{len(v)} items]")
            elif isinstance(v, dict):
                if "summary" in v:
                    summary_parts.append(f"{k}: {v['summary']}")
                else:
                    summary_parts.append(f"{k}: {{{', '.join(list(v.keys())[:4])}}}")
            elif isinstance(v, (int, float, bool)):
                summary_parts.append(f"{k}: {v}")
            else:
                summary_parts.append(f"{k}")
        return {
            "node_id": node_id,
            "label": getattr(node, "name", node_id),
            "type": getattr(node, "node_role", ""),
            "output_keys": list(added),
            "output": "; ".join(summary_parts[:5]) if summary_parts else str(list(added)),
        }

    def _write_error_trace(
        self,
        rollout_id: str,
        working_memory: Any,
        node: WFNode,
        latency_ms: float,
        error: str,
    ) -> None:
        """Write a node execution error trace to working memory (internal helper)."""
        try:
            from src.optimizer.mcts_memory import NodeExecutionTrace
            trace = NodeExecutionTrace(
                node_id=node.id,
                node_type=node.executor_kind or "unknown",
                node_role=node.node_role or "",
                latency_ms=latency_ms,
                status="error",
                error=error,
            )
            working_memory.append_node_trace(rollout_id, trace)
        except Exception:
            pass

    def _build_result(
        self, context: Dict[str, Any], strategy: str, wf_name: str,
        intermediate: Optional[List[Dict[str, Any]]] = None,
    ) -> ExecutionResult:
        return ExecutionResult(
            strategy=strategy,
            workflow_name=wf_name,
            context=context,
            intermediate=intermediate or [],
        )

