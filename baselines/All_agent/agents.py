"""GPT-backed Miner, Executor, and Optimizer roles for FlowScout."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from baselines.all_agent.agent import _parse_object, _validate_payload
from src.llm.client import get_llm_client
from src.workflow.wf_graph import WFGraph


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


_WFGRAPH_CONTRACT = """Shared WFGraph/runtime contract:
- Return a complete graph object with these JSON types: nodes is an object keyed by
  node ID, edges is an array, entry is the string "start", exits is the array
  ["finish"], control_blocks is an object (use {} when there are no blocks), and meta
  is an object. Use 3..64 uniquely named nodes. Every node has
  executor_kind, node_role, name, config, and meta. All nodes must be on a valid
  start-to-finish path; every edge endpoint must exist.
- Use only supported llm, tool, template, control, and boundary executors. Do not use
  code execution, arbitrary Python, shell, files, or external APIs.
- Valid roles are boundary start/end; LLM reasoner, task_splitter, extractor, generator,
  summarizer, synthesizer, judge, refiner, classifier, answer, or custom; tool custom;
  template custom/answer; and control if_else, loop, aggregator, or fork.
- Each edge has source, target, kind, and route. Use normal/parallel edges with an empty
  route and branch edges with a named route. Branch routes must match the router's
  declared cases; branches should rejoin where appropriate.
- The start node is a boundary/start node. The finish node is a boundary/end node
  exposing synthesized. The graph is acyclic; represent any retry with supported
  bounded retry settings in the range 0..3, never a literal feedback edge. A retry
  control block uses existing graph node IDs for entry, members, body, success_exit,
  and fail_exit, plus max_retries in 0..3.
- Every LLM node includes its complete system_prompt, prompt_template, input_vars,
  output_vars, response_format (text or json), temperature, and max_tokens. Every
  placeholder in its prompt_template must be declared in input_vars. These fields all
  belong inside that node's config object, not alongside config at the node level.
- Every tool node is an abstract capability slot: executor_kind="tool",
  node_role="custom", and its config object contains tool_name="tool_retrieval",
  input_vars include query
  and available_apis, output_vars=["<node_id>_result"], and tool_params contain
  output_key="<node_id>_result" plus a reusable capability_hint. Do not bind
  api_name/api_spec/concrete API IDs. Example node shape:
  {"executor_kind":"tool","node_role":"custom","name":"Get data",
   "config":{"tool_name":"tool_retrieval","input_vars":["query","available_apis"],
   "output_vars":["GetData_result"],"tool_params":{"output_key":"GetData_result",
   "capability_hint":"retrieve the relevant reusable data"}},"meta":{}}.
- Include node ID "Synthesizer" with role="synthesizer", inputs query and
  sub_task_results, and output_vars=["synthesized"]. Its prompt answers the full
  query from actual tool results, states when evidence is missing, and uses both
  {{query}} and {{sub_task_results}}. Every tool node must reach it; it must reach
  finish.
- Runtime inputs may include query, goal, available_apis, and api_catalog_text.
  Never use training labels or ground-truth fields (including _gt_*, relevant_apis,
  require_tools, require_tool_specs, or required_call_order) as runtime inputs.
- Add branches, aggregators, parallel blocks, or bounded retry blocks only when useful;
  their routes, members, joins, and references must satisfy the runtime schema."""


class _GPT4oAgent:
    def __init__(self, role: str, artifact_dir: str | Path, model: str = "gpt-4o") -> None:
        self.role = role
        self.model = model
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.call_index = 0

    def call(self, system: str, payload: Any, *, max_tokens: int = 12000,
             temperature: float = 0.0) -> str:
        self.call_index += 1
        stem = self.artifact_dir / f"{self.call_index:06d}_{self.role}"
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": _json(payload)},
        ]
        stem.with_suffix(".request.json").write_text(
            _json({"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}) + "\n",
            encoding="utf-8",
        )
        started = time.monotonic()
        try:
            response = get_llm_client().chat(
                messages, model=self.model, temperature=temperature, max_tokens=max_tokens,
            )
        except Exception as exc:
            stem.with_suffix(".error.json").write_text(
                _json({"type": type(exc).__name__, "message": str(exc),
                       "elapsed_seconds": time.monotonic() - started}) + "\n",
                encoding="utf-8",
            )
            raise
        stem.with_suffix(".response.txt").write_text(response, encoding="utf-8")
        return response


class WorkflowMinerAgent(_GPT4oAgent):
    """Infer an abstract coordination workflow from optimization histories."""

    SUMMARY_SYSTEM = """You are the evidence analyst inside FlowScout's Workflow Miner.
Summarize this batch of optimization-only task records into compact, reusable patterns
for a later graph-design step. Records contain query_id, query, tool_sequence, and
possibly api_descriptions. Sequences are annotated proxy histories, not verified
execution logs: adjacency does not prove data dependency or causality. Group similar
tool capabilities and recurring task shapes; distinguish repeated evidence from a
single example, preserve conflicting patterns, and state uncertainty. Do not propose a
workflow or invent observations/parameter dependencies. Keep API names as evidence only;
the final graph must use abstract capabilities. Cite supporting query_ids.

Return JSON only with keys patterns, counterexamples_or_variants, uncertainties, and
evidence_query_ids. Be compact enough for the combined summaries to fit in one later
graph-design request."""

    SYSTEM = """You are FlowScout's Workflow Miner Agent. Your sole task is to mine a
reusable coordination skeleton from the supplied mined-pattern summaries and instantiate
that skeleton as the initial executable WFGraph. You do not execute candidates, score
them, or revise them from development feedback; the Executor and Optimizer are separate
stages. Summaries include evidence query IDs and uncertainty; preserve those distinctions.
Generalize capabilities and task structure; never memorize a query or bind the workflow
to a concrete training API.

Return exactly one JSON object: {"rationale":"evidence-backed mining summary",
"workflow":<complete WFGraph>}. The workflow should encode only recurring structure
supported by the summaries. Use a planner, alternatives, parallelism, or retry only when
the evidence supports them; otherwise prefer a simple reusable skeleton.

""" + _WFGRAPH_CONTRACT

    def mine(self, records: list[dict]) -> tuple[WFGraph, str]:
        batches: list[list[dict]] = []
        batch: list[dict] = []
        batch_chars = 0
        for record in records:
            size = len(_json(record))
            if batch and batch_chars + size > 24000:
                batches.append(batch)
                batch, batch_chars = [], 0
            batch.append(record)
            batch_chars += size
        if batch:
            batches.append(batch)
        if not batches:
            raise ValueError("Miner Agent received no optimization records")

        summaries = []
        for batch_index, current_batch in enumerate(batches):
            payload: dict[str, Any] = {"batch_index": batch_index, "records": current_batch}
            system = self.SUMMARY_SYSTEM
            for attempt in range(2):
                response = self.call(system, payload, max_tokens=1600)
                try:
                    summary = _parse_object(response)
                    if not summary:
                        raise ValueError("empty mining summary")
                    break
                except Exception as exc:
                    if attempt:
                        raise ValueError(f"Miner summary batch {batch_index} failed: {exc}") from exc
                    system += "\nReturn a nonempty JSON object with the required keys. Error: " + str(exc)
                    payload = {"batch_index": batch_index, "records": current_batch,
                               "invalid_response": response}
            summaries.append({
                "batch_index": batch_index,
                "record_count": len(current_batch),
                "query_ids": [row.get("query_id") for row in current_batch],
                "summary": summary,
            })

        system = self.SYSTEM
        payload = {"mined_pattern_summaries": summaries,
                   "total_record_count": len(records)}
        for attempt in range(2):
            response = self.call(system, payload, max_tokens=12000)
            try:
                parsed = _parse_object(response)
                graph = _validate_payload(parsed.get("workflow", parsed))
                break
            except Exception as exc:
                if attempt:
                    raise ValueError(f"Miner Agent failed workflow validation: {exc}") from exc
                system += (
                    "\nYour previous response failed validation. Fix every issue and return "
                    "the complete JSON workflow. Validation error: " + str(exc)
                )
                payload = {"mined_pattern_summaries": summaries,
                           "total_record_count": len(records),
                           "invalid_response": response}
        graph.metadata.update({"generator": "flowscout_miner_agent", "model": self.model,
                               "rationale": parsed.get("rationale", "")})
        return graph, str(parsed.get("rationale") or "")


class WorkflowExecutorAgent(_GPT4oAgent):
    """Schedule among currently ready nodes during one query execution."""

    SYSTEM = """You are FlowScout's Workflow Executor Agent. At this step, choose which
currently-ready workflow node the runtime should execute next.

You receive ready_nodes, descriptions of those nodes (role, capability hint, inputs,
and outputs), plus the query and selected runtime values/results produced so far.
The runtime has already enforced graph dependencies: choose exactly one ID from
ready_nodes. Use the query and available results to prioritize useful work. Do not
invent IDs, claim a node has run, rewrite the graph, change a branch condition, or
perform a tool/API call yourself. The runtime executes the chosen node and handles
tool/API retrieval and argument generation. If only one node is ready, choose it.

Return only JSON matching {"next_node":"<one ready node ID>"}."""

    def choose_next_node(self, *, ready_node_ids: list[str], nodes: dict,
                         context: dict[str, Any]) -> str:
        if not ready_node_ids:
            raise ValueError("Executor Agent received no ready nodes")
        public_nodes = {}
        for nid, node in nodes.items():
            cfg = getattr(node, "config", {}) or {}
            public_nodes[nid] = {
                "name": getattr(node, "name", nid),
                "executor_kind": getattr(node, "executor_kind", ""),
                "node_role": getattr(node, "node_role", ""),
                "capability_hint": (cfg.get("tool_params") or {}).get("capability_hint"),
                "input_vars": cfg.get("input_vars", []),
                "output_vars": cfg.get("output_vars", []),
            }
        visible_context = {}
        for key, value in context.items():
            if key.startswith("_") or key in {"available_apis", "api_catalog_text"}:
                continue
            if key == "query" or key in {"goal", "subtasks", "sub_task_results"} or key.endswith("_result"):
                visible_context[key] = value
        compact = _json(visible_context)
        if len(compact) > 12000:
            visible_context = {"query": context.get("query", ""),
                               "context_keys": sorted(k for k in context if not k.startswith("_")),
                               "recent_outputs": compact[-9000:]}
        payload = {"ready_nodes": ready_node_ids,
                   "node_descriptions": public_nodes,
                   "query_context": visible_context}
        system = self.SYSTEM
        selected = ""
        for attempt in range(2):
            response = self.call(system, payload, max_tokens=256)
            try:
                selected = str(_parse_object(response).get("next_node", ""))
                if selected not in ready_node_ids:
                    raise ValueError(f"selected {selected!r}; ready={ready_node_ids}")
                break
            except Exception as exc:
                if attempt:
                    raise ValueError(f"Executor Agent failed to choose a ready node: {exc}") from exc
                system += "\nChoose exactly one ID from: " + ", ".join(ready_node_ids)
                payload = {**payload, "invalid_response": response, "validation_error": str(exc)}
        context.setdefault("_execution_agent_trace", []).append({
            "ready": list(ready_node_ids), "selected": selected,
        })
        return selected


class WorkflowOptimizerAgent(_GPT4oAgent):
    """Revise candidate topology from execution diagnostics and validation scores."""

    SYSTEM = """You are FlowScout's Workflow Optimizer Agent. Your task is to improve the
candidate WFGraph using only the supplied development evaluation feedback. You do not
execute the graph or inspect test data. The feedback is selective and may contain only
low-scoring examples plus aggregate answer/tool scores; it may not include node-level
traces or concrete API identities. Do not claim a specific node or API caused a failure
unless the supplied evidence shows that. If evidence is weak, make a conservative,
general change or retain the candidate rather than inventing a diagnosis.

Use repeated evidence across examples to target workflow structure or prompts. Treat
aggregate scores as coarse guardrails; do not infer per-query successes or node behavior
unless they appear in the supplied examples. Avoid fitting one query and keep tool nodes
abstract. A topology or tool-capability change (adding/removing nodes, changing edges,
branches, retries, or a tool slot's capability_hint) is allowed only when the same issue
is evidenced by at least two distinct supplied query_ids. Cite at least two such IDs in
evidence_query_ids. Do not invent or cite IDs absent from the feedback. With fewer than
two distinct supporting examples, keep node IDs, node roles, tool capability hints,
edges, and control_blocks unchanged; at most make a general prompt refinement that is
directly supported by the available evidence. Never add a special case for one query.

Every change must be a complete valid workflow. Return exactly one JSON object:
{"rationale":"brief diagnosis and evidence-backed changes",
"evidence_query_ids":["..."],"workflow":<complete revised WFGraph>}.

""" + _WFGRAPH_CONTRACT

    @staticmethod
    def _structure(graph: WFGraph) -> str:
        payload = graph.to_dict()
        nodes = {}
        for nid, node in payload.get("nodes", {}).items():
            cfg = node.get("config") or {}
            params = cfg.get("tool_params") or {}
            nodes[nid] = {
                "executor_kind": node.get("executor_kind"),
                "node_role": node.get("node_role"),
                "tool_name": cfg.get("tool_name"),
                "capability_hint": params.get("capability_hint"),
            }
        structure = {
            "entry": payload.get("entry"),
            "exits": payload.get("exits"),
            "nodes": nodes,
            "edges": sorted(
                (edge.get("source"), edge.get("target"), edge.get("kind"), edge.get("route"))
                for edge in payload.get("edges", [])
            ),
            "control_blocks": payload.get("control_blocks", {}),
        }
        return json.dumps(structure, ensure_ascii=False, sort_keys=True)

    def revise(self, graph: WFGraph, feedback: dict, round_index: int) -> tuple[WFGraph, str]:
        feedback_rows = feedback.get("execution_feedback") or []
        available_ids = {
            str(row["query_id"])
            for row in feedback_rows
            if isinstance(row, dict) and row.get("query_id") is not None
        }
        payload: dict[str, Any] = {
            "round": round_index,
            "candidate_workflow": graph.to_dict(),
            "development_feedback": feedback,
            "structural_edit_policy": {
                "minimum_distinct_supporting_query_ids": 2,
                "available_feedback_query_ids": sorted(available_ids),
                "structural_changes_allowed_only_with_repeated_evidence": True,
            },
        }
        system = self.SYSTEM
        rejected_structural_edit = False
        for attempt in range(2):
            response = self.call(system, payload, max_tokens=16000, temperature=0.2)
            try:
                parsed = _parse_object(response)
                revised = _validate_payload(parsed.get("workflow", parsed))
                cited_ids = {
                    str(value) for value in (parsed.get("evidence_query_ids") or [])
                }
                supported_ids = cited_ids & available_ids
                has_repeated_support = (
                    len(available_ids) >= 2
                    and len(supported_ids) >= 2
                    and cited_ids.issubset(available_ids)
                )
                if (self._structure(revised) != self._structure(graph)
                        and not has_repeated_support):
                    rejected_structural_edit = True
                    raise ValueError(
                        "unsupported topology/tool-capability change: cite at least two "
                        "distinct query_ids from the supplied feedback that show the same issue; "
                        "otherwise preserve node IDs/roles, tool capability hints, edges, and control_blocks"
                    )
                break
            except Exception as exc:
                if attempt:
                    if rejected_structural_edit:
                        return graph.copy(), (
                            "Retained the candidate after rejecting a structural edit without "
                            "repeated evidence from two distinct development queries."
                        )
                    raise ValueError(f"Optimizer Agent failed workflow validation: {exc}") from exc
                system += (
                    "\nYour previous response violated the workflow or evidence rules. Correct "
                    "the reported issue and return the complete JSON workflow. Validation error: "
                    + str(exc)
                )
                payload = {**payload, "invalid_response": response}
        rationale = str(parsed.get("rationale") or "")
        revised.metadata.update({"generator": "flowscout_optimizer_agent", "model": self.model,
                                 "round_index": round_index, "rationale": rationale})
        return revised, rationale
