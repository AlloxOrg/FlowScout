"""Budgeted historical ReAct with step-level durable resume.

Completed replies and cache observations are reused. A request interrupted before
its response became durable may be retried, is charged its original reservation,
and is explicitly marked as having unknown in-flight cost (not exactly-once).
"""
from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from baselines.react.react_agent import _format_tools, _obs_text, _parse_turn


MAX_TOKENS = 700
MAX_STEPS = 6
MAX_BUDGET = 4900


class HistoryAgentInfrastructureError(RuntimeError):
    def __init__(self, message: str, kind: str = "unknown"):
        super().__init__(message)
        self.kind = kind


class _BudgetExhausted(RuntimeError):
    pass


def _error_kind(error: Any) -> str:
    import re
    if getattr(error, "kind", None) in ("authentication", "transient", "unknown"):
        return error.kind
    text = str(error)
    if re.search(r"\b(?:401|403)\b|invalid_api_key|insufficient_quota|authentication_error", text, re.I):
        return "authentication"
    if re.search(r"timeout|timed out|connection|\b(?:429|500|502|503|504)\b|temporar|unavailable|reset", text, re.I):
        return "transient"
    return "unknown"


def _get_client():
    from src.llm.client import get_llm_client
    return get_llm_client()


def _get_tracker():
    from src.llm.cost_tracker import get_tracker
    return get_tracker()


def _run_tool_dispatch(context: dict, params: dict) -> None:
    from src.tools.ToolBench.runners import run_tool_dispatch
    run_tool_dispatch(context, params)


def _load(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", mode="w", encoding="utf-8", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        # Persist the directory entry as well as the file contents.
        descriptor = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _save(path: Path, state: dict) -> None:
    _atomic(path, state)


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _prompt(query: str, shortlist: list[dict], history: str, steps: int) -> list[dict]:
    system = (
        "You are a tool-using ReAct agent. Solve the current request using only the listed APIs. "
        "Training history below is GT PROXY ANNOTATION, not real execution observations: "
        "tool names/order are labels and contain no verified parameters, results, or failures. "
        "Use historical examples only as hints. Never claim they are observations for this request. "
        "Only actual tool responses produced during this run are evidence. History cannot add "
        "tools to the current allowed shortlist.\n\n"
        "Reply with exactly one of:\n"
        'Thought: <brief reasoning>\nAction: {"tool_name":"<exact allowed tool>",'
        '"api_name":"<exact allowed API>","params":{...}}\n'
        "or Thought: <brief reasoning>\nFinish: <complete answer from actual observations>.\n"
        "Fill required arguments from the current request; do not invent results. "
        f"You have at most {steps} action/reasoning turns plus one final answer call."
    )
    user = ("Historical GT proxy annotations (reference only; NOT observations):\n"
            "<historical_gt_proxy>\n" + history + "\n</historical_gt_proxy>\n\n"
            "Current user query:\n" + query + "\n\nAllowed APIs for THIS run:\n" + _format_tools(shortlist))
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _prediction(state: dict) -> dict:
    return {"query": state["query"], "final_answer": state.get("final_answer", ""),
        "tool_call_trace": copy.deepcopy(state["context"].get("_tool_call_trace", [])),
        "exec_error": bool(state.get("exec_error")), "gen_seconds": state["gen_seconds"],
        "exec_seconds": state["exec_seconds"], "reasoning_calls": state["reasoning_calls"],
        "chat_attempts": state["call_sequence"], "reserved_completion_tokens": state["reserved_completion_tokens"],
        "token_budget": state["token_budget"], "inflight_cost_unknown": bool(state["inflight_cost_unknown"]),
        "unknown_inflight_calls": list(state.get("unknown_inflight_calls", [])),
        "failure_reason": state.get("failure_reason"), "history_source": "GT proxy annotations"}


def react_once_resumable(
    query: str, shortlist: list[dict], domain: str, model: str, temperature: float,
    max_steps: int, out_dir: Path, history_context: str, token_budget: int = MAX_BUDGET,
) -> dict:
    if type(max_steps) is not int or not 0 <= max_steps <= MAX_STEPS:
        raise ValueError("max_steps must be an integer in 0..6")
    if type(token_budget) is not int or not 1 <= token_budget <= MAX_BUDGET:
        raise ValueError("token_budget must be an integer in 1..4900")
    if type(temperature) not in (int, float) or not math.isfinite(temperature) or not 0 <= temperature <= 2:
        raise ValueError("temperature must be a finite number in 0..2")
    if not isinstance(query, str) or not query.strip() or not isinstance(history_context, str) or not shortlist:
        raise ValueError("Nonempty query/shortlist and string history_context are required")
    pairs = [(str(spec.get("tool_name", "")), str(spec.get("api_name", ""))) for spec in shortlist]
    if any(not tool or not api for tool, api in pairs) or len(pairs) != len(set(pairs)):
        raise ValueError("The allowed shortlist must contain unique nonempty (tool_name, api_name) pairs")
    allowed = set(pairs)
    directory = Path(out_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    request = {"version": 1, "query": query, "shortlist": shortlist, "domain": domain,
        "model": model, "temperature": temperature, "max_steps": max_steps,
        "history_context": history_context, "token_budget": token_budget, "max_tokens_per_call": MAX_TOKENS}
    request_hash = _digest(request)
    request_path, checkpoint_path = directory / "request.json", directory / "checkpoint.json"
    with (directory / "react.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise HistoryAgentInfrastructureError("Another ReAct execution owns this run", "run_locked") from exc
        if request_path.exists():
            if _load(request_path) != {"request_sha256": request_hash, "request": request}:
                raise ValueError("Resumable ReAct request identity changed")
        else:
            if checkpoint_path.exists():
                raise ValueError("Checkpoint exists without its frozen request identity")
            _atomic(request_path, {"request_sha256": request_hash, "request": request})
        if checkpoint_path.exists():
            state = _load(checkpoint_path)
            if state.get("request_sha256") != request_hash:
                raise ValueError("Checkpoint request hash mismatch")
        else:
            state = {"request_sha256": request_hash, "query": query, "phase": "ready", "turn": 0,
                "messages": _prompt(query, shortlist, history_context, max_steps),
                "context": {"query": query, "available_apis": copy.deepcopy(shortlist)},
                "reply": None, "pending_action": None, "pending_llm": None,
                "closing": False, "closing_prompt_added": False,
                "gen_seconds": 0.0, "exec_seconds": 0.0, "reasoning_calls": 0,
                "call_sequence": 0, "call_attempts": {}, "consumed_replies": [],
                "reserved_completion_tokens": 0, "token_budget": token_budget,
                "budget_events": [], "tool_reply_calls": {},
                "inflight_cost_unknown": False, "unknown_inflight_calls": []}
            _save(checkpoint_path, state)
        if state["phase"] == "done":
            return _prediction(state)
        client, tracker = _get_client(), _get_tracker()
        original_chat = client.chat
        operation = {"name": "reasoning"}
        infrastructure_errors: list[Exception] = []

        def budgeted_chat(*args: Any, **kwargs: Any) -> str:
            messages = kwargs.get("messages", args[0] if args else [])
            tool_reply_key = None
            if operation["name"] == "parameter_fill":
                tool_reply_key = _digest({"turn": state["turn"], "messages": messages,
                    "model": kwargs.get("model", model), "temperature": kwargs.get("temperature", temperature)})
                previous = state.setdefault("tool_reply_calls", {}).get(tool_reply_key)
                if previous is not None:
                    previous_dir = directory / previous["call_dir"]
                    if (previous_dir / "response.json").exists():
                        saved = _load(previous_dir / "response.json")
                        if saved.get("call_sha256") != previous["call_sha256"] or not isinstance(saved.get("reply"), str):
                            raise ValueError("Saved parameter-fill reply does not match its request")
                        return saved["reply"]
                    error_path = previous_dir / "error.json"
                    if error_path.exists() and _load(error_path).get("kind") == "authentication":
                        exc = HistoryAgentInfrastructureError("Previous parameter-fill request failed authentication", "authentication")
                        infrastructure_errors.append(exc)
                        raise exc
                    if previous["call_dir"] not in state["unknown_inflight_calls"]:
                        state["unknown_inflight_calls"].append(previous["call_dir"])
                    state["inflight_cost_unknown"] = True
                    _save(checkpoint_path, state)
            remaining = token_budget - state["reserved_completion_tokens"]
            reserve = 0 if operation["name"] == "reasoning" and state["closing"] else min(MAX_TOKENS, token_budget)
            requested_cap = kwargs.get("max_tokens", MAX_TOKENS)
            cap = min(MAX_TOKENS, int(requested_cap), remaining - reserve)
            if cap <= 0:
                raise _BudgetExhausted("No completion-token allowance remains outside the final-answer reserve")
            kwargs = dict(kwargs)
            kwargs["max_tokens"] = cap
            state["call_sequence"] += 1
            sequence = state["call_sequence"]
            call_dir = directory / "calls" / f"call_{sequence:04d}"
            call_request = {"request_sha256": request_hash, "call": sequence, "turn": state["turn"],
                "operation": operation["name"], "model": kwargs.get("model", model),
                "temperature": kwargs.get("temperature", temperature), "max_tokens": cap,
                "messages": copy.deepcopy(messages)}
            call_hash = _digest(call_request)
            _atomic(call_dir / "request.json", {**call_request, "call_sha256": call_hash})
            event = {"call": sequence, "operation": operation["name"], "max_tokens": cap, "status": "inflight"}
            state["reserved_completion_tokens"] += cap
            state["budget_events"].append(event)
            if operation["name"] == "reasoning":
                state["pending_llm"] = {"call_dir": str(call_dir.relative_to(directory)), "call_sha256": call_hash}
                state["phase"] = "llm_inflight"
            elif tool_reply_key is not None:
                state["tool_reply_calls"][tool_reply_key] = {"call_dir": str(call_dir.relative_to(directory)), "call_sha256": call_hash}
            _save(checkpoint_path, state)
            before, started = tracker.snapshot(), time.monotonic()
            try:
                reply = original_chat(*args, **kwargs)
                if not isinstance(reply, str):
                    raise TypeError("LLM response must be text")
            except BaseException as exc:
                cost = tracker.diff(before, tracker.snapshot())
                cost.update({"max_tokens": cap, "operation": operation["name"], "status": "failed",
                    "elapsed_seconds": time.monotonic() - started, "call_sha256": call_hash})
                _atomic(call_dir / "cost.json", cost)
                kind = _error_kind(exc)
                _atomic(call_dir / "error.json", {"error": str(exc), "kind": kind, "call_sha256": call_hash})
                event["status"] = "failed"
                if isinstance(exc, Exception):
                    infrastructure_errors.append(exc)
                _save(checkpoint_path, state)
                raise
            cost = tracker.diff(before, tracker.snapshot())
            elapsed = time.monotonic() - started
            cost.update({"max_tokens": cap, "operation": operation["name"], "status": "complete",
                "elapsed_seconds": elapsed, "call_sha256": call_hash})
            # Response is durable BEFORE checkpoint commit; resume can replay this
            # local response even if the checkpoint still says llm_inflight.
            _atomic(call_dir / "response.json", {"reply": reply, "call_sha256": call_hash,
                "elapsed_seconds": elapsed, "usage": cost})
            _atomic(call_dir / "cost.json", cost)
            event["status"] = "response_saved"
            return reply

        client.chat = budgeted_chat

        def accept_response(pending: dict) -> None:
            call_dir = directory / pending["call_dir"]
            saved = _load(call_dir / "response.json")
            if saved.get("call_sha256") != pending["call_sha256"] or not isinstance(saved.get("reply"), str):
                raise ValueError("Saved model response does not match its request")
            call_key = pending["call_dir"]
            if call_key not in state["consumed_replies"]:
                state["messages"].append({"role": "assistant", "content": saved["reply"]})
                state["gen_seconds"] += saved["elapsed_seconds"]
                state["reasoning_calls"] += 1
                state["consumed_replies"].append(call_key)
            state.update(reply=saved["reply"], pending_llm=None, phase="reply_saved")
            _save(checkpoint_path, state)

        def finish(answer: str, error: str | None = None) -> dict:
            state.update(phase="done", final_answer=answer, exec_error=bool(error), failure_reason=error)
            _save(checkpoint_path, state)
            result = _prediction(state)
            _atomic(directory / "prediction.json", result)
            return result

        try:
            while True:
                phase = state["phase"]
                if phase == "llm_inflight":
                    pending = state["pending_llm"]
                    call_dir = directory / pending["call_dir"]
                    if (call_dir / "response.json").exists():
                        accept_response(pending)
                        continue
                    error_path = call_dir / "error.json"
                    if error_path.exists() and _load(error_path).get("kind") == "authentication":
                        raise HistoryAgentInfrastructureError("Previous model call failed authentication; manual recovery required", "authentication")
                    if pending["call_dir"] not in state["unknown_inflight_calls"]:
                        state["unknown_inflight_calls"].append(pending["call_dir"])
                    state.update(inflight_cost_unknown=True, pending_llm=None, phase="ready")
                    _save(checkpoint_path, state)
                    continue
                if phase == "ready":
                    remaining = token_budget - state["reserved_completion_tokens"]
                    if remaining <= 0:
                        return finish("", "completion_budget_exhausted_without_final_answer")
                    state["closing"] = bool(state["closing"] or state["turn"] >= max_steps or remaining <= MAX_TOKENS)
                    if state["closing"] and not state["closing_prompt_added"]:
                        state["messages"].append({"role": "user", "content": "No more tool actions are allowed. Now output Finish: <final answer> based only on the actual observations collected in this run. State plainly what could not be retrieved."})
                        state["closing_prompt_added"] = True
                        _save(checkpoint_path, state)
                    key = str(state["turn"])
                    state["call_attempts"][key] = state["call_attempts"].get(key, 0) + 1
                    operation["name"] = "reasoning"
                    try:
                        client.chat(state["messages"], model=model, temperature=temperature, max_tokens=MAX_TOKENS)
                    except _BudgetExhausted:
                        state.update(closing=True, phase="ready")
                        _save(checkpoint_path, state)
                        continue
                    except Exception as exc:
                        raise HistoryAgentInfrastructureError(str(exc), _error_kind(exc)) from exc
                    accept_response(state["pending_llm"])
                    continue
                if phase == "reply_saved":
                    kind, payload = _parse_turn(state["reply"])
                    state.update(parsed_kind=kind, parsed_payload=payload,
                        pending_action=payload if kind == "action" else None, phase="action_parsed")
                    _save(checkpoint_path, state)
                    continue
                if phase == "action_parsed":
                    kind, payload = state["parsed_kind"], state["parsed_payload"]
                    if kind == "finish":
                        return finish(str(payload))
                    if state["closing"]:
                        return finish(str(payload) if isinstance(payload, str) else "",
                                      "final_call_returned_action" if kind == "action" else None)
                    if kind == "action":
                        pair = (str(payload.get("tool_name", "")), str(payload.get("api_name", "")))
                        params = payload.get("params", {})
                        if pair in allowed and isinstance(params, dict):
                            state["pending_action"] = {"tool_name": pair[0], "api_name": pair[1], "params": params}
                            state["phase"] = "tool_pending"
                            _save(checkpoint_path, state)
                            continue
                        feedback = "Protocol feedback (NO tool was called): action must use an exact allowed (tool_name, api_name) pair and an object params. Historical annotations do not expand the allowed list."
                    else:
                        feedback = "Protocol feedback (NO tool was called): return one Action: {...} or Finish: <answer>."
                    state.update(observation=feedback, phase="observation_saved")
                    _save(checkpoint_path, state)
                    continue
                if phase == "tool_pending":
                    action = state["pending_action"]
                    action_hash = _digest(action)
                    observation_path = directory / "tools" / f"turn_{state['turn']:03d}" / "observation.json"
                    if observation_path.exists():
                        observation = _load(observation_path)
                        if observation.get("action_sha256") != action_hash:
                            raise ValueError("Saved observation belongs to a different pending action")
                    else:
                        context = copy.deepcopy(state["context"])
                        infrastructure_errors.clear()
                        operation["name"] = "parameter_fill"
                        started = time.monotonic()
                        try:
                            _run_tool_dispatch(context, {"api_name": action["api_name"], "tool_name": action["tool_name"],
                                "category_name": domain, "api_params": action["params"], "output_key": "tool_result",
                                "model": model, "workflow_llm_model": model})
                        except Exception as exc:
                            raise HistoryAgentInfrastructureError(str(exc), _error_kind(exc)) from exc
                        if infrastructure_errors:
                            exc = infrastructure_errors[-1]
                            raise HistoryAgentInfrastructureError(str(exc), _error_kind(exc)) from exc
                        observation = {"action_sha256": action_hash, "context": context,
                            "text": "Observation: " + _obs_text(context.get("tool_result")),
                            "elapsed_seconds": time.monotonic() - started}
                        _atomic(observation_path, observation)
                    state["context"] = observation["context"]
                    state["exec_seconds"] += observation["elapsed_seconds"]
                    state.update(observation=observation["text"], phase="observation_saved")
                    _save(checkpoint_path, state)
                    continue
                if phase == "observation_saved":
                    state["messages"].append({"role": "user", "content": state["observation"]})
                    state.update(turn=state["turn"] + 1, reply=None, pending_action=None, phase="ready")
                    _save(checkpoint_path, state)
                    continue
                if phase == "done":
                    return _prediction(state)
                raise ValueError(f"Unknown checkpoint phase: {phase!r}")
        finally:
            client.chat = original_chat
