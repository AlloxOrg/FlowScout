from __future__ import annotations

import re
from typing import Dict, List, Optional, Set

from src.nodes.base_node import (
    ConditionalBlock, MultiBranchBlock, ParallelBlock, RetryBlock, WFEdge, WFNode,
)
from src.workflow.wf_graph import WFGraph


# kind -> Mermaid style class definitions
_KIND_STYLES: Dict[str, str] = {
    "start":    "classDef startStyle fill:#52c41a,stroke:#389e0d,color:#fff,font-weight:bold",
    "end":      "classDef endStyle fill:#f5222d,stroke:#cf1322,color:#fff,font-weight:bold",
    "llm":      "classDef llmStyle fill:#1890ff,stroke:#096dd9,color:#fff",
    "tool":     "classDef toolStyle fill:#722ed1,stroke:#531dab,color:#fff",
    "branch":   "classDef condStyle fill:#fa8c16,stroke:#d46b08,color:#fff",
    "code":     "classDef codeStyle fill:#13c2c2,stroke:#006d75,color:#fff",
    "template": "classDef tplStyle fill:#eb2f96,stroke:#c41d7f,color:#fff",
    "pass":     "classDef passStyle fill:#d9d9d9,stroke:#8c8c8c,color:#333",
    "retry":    "classDef retryStyle stroke:#fa541c,stroke-width:2px,stroke-dasharray:5 5",
}

# executor_kind / node_role -> CSS class name
def _kind_to_class(executor_kind: str = "", node_role: str = "") -> Optional[str]:
    if node_role == "start":
        return "startStyle"
    if node_role == "end":
        return "endStyle"
    if executor_kind == "code":
        return "codeStyle"
    if executor_kind == "template":
        return "tplStyle"
    if node_role == "passthrough":
        return "passStyle"
    if executor_kind == "llm":
        return "llmStyle"
    if executor_kind == "tool":
        return "toolStyle"
    if executor_kind == "control":
        return "condStyle"
    return None

# kind / node_role -> icon (node_role takes precedence)
_KIND_ICONS: Dict[str, str] = {
    # boundary
    "start":        "🚀",
    "end":          "🏁",
    "passthrough":  "⬜",
    # llm roles
    "reasoner":     "🤔",
    "task_splitter":"📋",
    "extractor":    "🔍",
    "generator":    "✍️",
    "summarizer":   "📝",
    "synthesizer":  "⊕",
    "judge":        "✅",
    "refiner":      "🔧",
    "classifier":   "🗂️",
    "custom":       "🤖",
    # control
    "if_else":      "❓",
    "loop":         "🔁",
    "aggregator":   "⊕",
    "fork":         "⑂",
    "answer":       "💬",
    # executor_kind fallbacks (used when node_role has no icon)
    "llm":          "🤖",
    "tool":         "🔧",
}


def _escape_label(text: str) -> str:
    """Escape special characters in Mermaid labels."""
    text = text.replace('"', "'")
    text = text.replace("[", "【").replace("]", "】")
    text = text.replace("{", "｛").replace("}", "｝")
    text = text.replace("(", "（").replace(")", "）")
    return text


def _node_mermaid_id(node_id: str) -> str:
    """Convert a node ID into a valid Mermaid identifier; 'end' is reserved, so -> 'finish'."""
    safe = re.sub(r"[^a-zA-Z0-9_]", "_", node_id)
    return "finish" if safe == "end" else safe


class MermaidRenderer:
    """Renders a WFGraph into Mermaid flowchart syntax, with distinct shapes/colors per node type."""

    def __init__(self, direction: str = "TD"):
        self.direction = direction

    def render(self, workflow: WFGraph) -> str:
        """Render the workflow into a Mermaid flowchart string."""
        lines: List[str] = []
        lines.append(f"flowchart {self.direction}")
        lines.append("")

        # Collect members of blocks needing a subgraph (Conditional/Parallel/MultiBranch).
        # RetryBlock members stay in topological order to avoid layout confusion.
        cb_member_ids: Set[str] = set()
        for cb in workflow.control_blocks.values():
            if isinstance(cb, (ConditionalBlock, ParallelBlock, MultiBranchBlock)):
                cb_member_ids.update(cb.members)
                if hasattr(cb, "join") and cb.join:
                    cb_member_ids.add(cb.join)

        lines.append("    %% ── Node definitions ──────────────────────")
        for node in self._ordered_nodes(workflow):
            if node.id not in cb_member_ids:
                node_def = self._render_node(node)
                lines.append(f"    {node_def}")
        lines.append("")

        # Conditional/Parallel/MultiBranch blocks rendered as subgraphs.
        for cb in workflow.control_blocks.values():
            if isinstance(cb, ConditionalBlock):
                lines.extend(self._render_conditional_block(cb, workflow))
            elif isinstance(cb, ParallelBlock):
                lines.extend(self._render_parallel_block(cb, workflow))
            elif isinstance(cb, MultiBranchBlock):
                lines.extend(self._render_multi_branch_block(cb, workflow))
        lines.append("")

        lines.append("    %% ── Edges ────────────────────────")
        for edge in workflow.edges:
            edge_def = self._render_edge(edge, workflow)
            lines.append(f"    {edge_def}")
        lines.append("")

        retry_blocks = [cb for cb in workflow.control_blocks.values() if isinstance(cb, RetryBlock)]
        if retry_blocks:
            lines.append("    %% ── Retry/Loop ─────────────────────")
            for rb in retry_blocks:
                body_id = _node_mermaid_id(rb.body)
                entry_id = _node_mermaid_id(rb.entry)
                label = f"🔁 retry ≤{rb.max_retries}"
                lines.append(f'    {body_id} -.->|"{label}"| {entry_id}')
            lines.append("")

        lines.append("    %% ── Node styles ─────────────────────")
        for style in _KIND_STYLES.values():
            lines.append(f"    {style}")
        lines.append("")

        lines.append("    %% ── Style assignment ─────────────────────")
        for assignment in self._render_class_assignments(workflow):
            lines.append(f"    {assignment}")

        return "\n".join(lines)

    def render_with_metadata(self, workflow: WFGraph) -> str:
        """Render Mermaid code with metadata comments."""
        header = "\n".join([
            f"%% Workflow: {workflow.name}",
            f"%% ID: {workflow.id}",
            f"%% Query: {workflow.meta.get('query', '')[:50]}{'...' if len(workflow.meta.get('query', '')) > 50 else ''}",
            "",
        ])
        return header + self.render(workflow)

    def render_to_file(self, workflow: WFGraph, path: str, with_metadata: bool = True) -> None:
        """Save the Mermaid code to a file."""
        content = self.render_with_metadata(workflow) if with_metadata else self.render(workflow)

        if path.endswith(".md"):
            content = f"# {workflow.name}\n\n```mermaid\n{content}\n```\n"

        with open(path, "w", encoding="utf-8") as f:
            f.write(content)

    # ── Internal rendering methods ──

    def _ordered_nodes(self, workflow: WFGraph) -> List[WFNode]:
        """Return nodes in topological order, appending any not covered by it."""
        order = workflow.topological_order()
        node_map = workflow.nodes
        ordered = [node_map[nid] for nid in order if nid in node_map]
        ordered_ids = {n.id for n in ordered}
        for n in node_map.values():
            if n.id not in ordered_ids:
                ordered.append(n)
        return ordered

    def _render_node(self, node: WFNode) -> str:
        """Render a single node into Mermaid syntax."""
        mid = _node_mermaid_id(node.id)
        # Icon by node_role first, falling back to executor_kind.
        icon = _KIND_ICONS.get(node.node_role) or _KIND_ICONS.get(node.executor_kind, "🔷")
        label = _escape_label(node.name or node.id)
        full_label = f"{icon} {label}"

        ek = node.executor_kind or ""
        nr = node.node_role or ""

        if nr in ("start", "end"):
            return f'{mid}(["{full_label}"])'
        if ek == "tool":
            return f'{mid}["{full_label}"]'
        if ek == "control":
            return f'{mid}{{"{full_label}"}}'
        if ek == "code":
            return f'{mid}[["{full_label}"]]'
        if nr == "passthrough":
            return f'{mid}["{full_label}"]'
        # llm / template
        return f'{mid}[/"{full_label}"/]'

    def _render_edge(self, edge: WFEdge, workflow: Optional[WFGraph] = None) -> str:
        """Render a single edge into Mermaid syntax. For router sources, prefer the
        matching case's ``label`` as the edge label, else the route name."""
        from_id = _node_mermaid_id(edge.source)
        to_id = _node_mermaid_id(edge.target)

        if edge.kind == "parallel":
            return f"{from_id} ==> {to_id}"

        display = None
        if edge.kind in ("branch", "loop") and edge.route:
            display = edge.route
            if workflow is not None:
                src_node = workflow.nodes.get(edge.source)
                cases = (src_node.config or {}).get("cases") if src_node else None
                if isinstance(cases, list):
                    for c in cases:
                        if isinstance(c, dict) and c.get("route") == edge.route:
                            display = c.get("label") or edge.route
                            break
        if display:
            display = _escape_label(display)
            return f'{from_id} -->|"{display}"| {to_id}'
        return f"{from_id} --> {to_id}"

    def _render_conditional_block(self, cb: ConditionalBlock, workflow: WFGraph) -> List[str]:
        """Render a conditional-branch block as a subgraph"""
        lines: List[str] = []
        entry_name = workflow.nodes[cb.entry].name if cb.entry in workflow.nodes else cb.entry
        sg_id = _node_mermaid_id(cb.id)
        lines.append(f'    subgraph {sg_id}["❓ Conditional branch: {_escape_label(entry_name)}"]')
        for mid in cb.members:
            wfn = workflow.nodes.get(mid)
            if wfn:
                lines.append(f"        {self._render_node(wfn)}")
        if cb.join and cb.join not in cb.members:
            wfn = workflow.nodes.get(cb.join)
            if wfn:
                lines.append(f"        {self._render_node(wfn)}")
        lines.append("    end")
        lines.append(f"    style {sg_id} fill:none,stroke:#fa8c16,stroke-width:2px,stroke-dasharray:5 5")
        lines.append("")
        return lines

    def _render_parallel_block(self, cb: ParallelBlock, workflow: WFGraph) -> List[str]:
        """Render a parallel-branch block as a subgraph"""
        lines: List[str] = []
        entry_name = workflow.nodes[cb.entry].name if cb.entry in workflow.nodes else cb.entry
        sg_id = _node_mermaid_id(cb.id)
        lines.append(f'    subgraph {sg_id}["⑂ Parallel branch: {_escape_label(entry_name)}"]')
        for mid in cb.members:
            wfn = workflow.nodes.get(mid)
            if wfn:
                lines.append(f"        {self._render_node(wfn)}")
        if cb.join and cb.join not in cb.members:
            wfn = workflow.nodes.get(cb.join)
            if wfn:
                lines.append(f"        {self._render_node(wfn)}")
        lines.append("    end")
        lines.append(f"    style {sg_id} fill:none,stroke:#722ed1,stroke-width:2px,stroke-dasharray:5 5")
        lines.append("")
        return lines

    def _render_multi_branch_block(self, cb: MultiBranchBlock, workflow: WFGraph) -> List[str]:
        """Render a multi-branch routing block as a subgraph (switch-case multi-select)"""
        lines: List[str] = []
        entry_name = workflow.nodes[cb.entry].name if cb.entry in workflow.nodes else cb.entry
        sg_id = _node_mermaid_id(cb.id)
        lines.append(f'    subgraph {sg_id}["⇉ Multi-branch routing: {_escape_label(entry_name)}"]')
        for mid in cb.members:
            wfn = workflow.nodes.get(mid)
            if wfn:
                lines.append(f"        {self._render_node(wfn)}")
        if cb.join and cb.join not in cb.members:
            wfn = workflow.nodes.get(cb.join)
            if wfn:
                lines.append(f"        {self._render_node(wfn)}")
        lines.append("    end")
        lines.append(f"    style {sg_id} fill:none,stroke:#fa8c16,stroke-width:2px,stroke-dasharray:5 5")
        lines.append("")
        return lines

    def _render_class_assignments(self, workflow: WFGraph) -> List[str]:
        """Generate class style-assignment statements."""
        type_groups: Dict[str, List[str]] = {}
        for node in workflow.nodes.values():
            cls = _kind_to_class(node.executor_kind, node.node_role)
            if cls:
                type_groups.setdefault(cls, []).append(_node_mermaid_id(node.id))

        # retryStyle for nodes inside RetryBlocks.
        retry_node_ids: List[str] = []
        for cb in workflow.control_blocks.values():
            if isinstance(cb, RetryBlock):
                for mid in cb.members:
                    retry_node_ids.append(_node_mermaid_id(mid))
        if retry_node_ids:
            type_groups.setdefault("retryStyle", []).extend(retry_node_ids)

        assignments = []
        for cls, node_ids in type_groups.items():
            ids_str = ",".join(node_ids)
            assignments.append(f"class {ids_str} {cls}")
        return assignments

    def get_legend(self) -> str:
        """Return the legend description."""
        return "\n".join([
            "## Node types",
            "| Shape | Type | Description |",
            "|------|------|------|",
            "| 🚀 Rounded rectangle | Start node | Workflow entry |",
            "| 🤖 Parallelogram | LLM node | Large language model reasoning |",
            "| 🔧 Rectangle | Tool node | External tool/API call |",
            "| 💻 Double-bordered rectangle | Code node | Code execution / logic transform |",
            "| 💬 Parallelogram | Template node | Template-rendered output |",
            "| ⬜ Rectangle | Passthrough node | Data pass-through |",
            "| ❓ Diamond | Conditional node | Branch decision |",
            "| 🏁 Rounded rectangle | End node | Workflow exit |",
            "",
            "## Edge types",
            "| Style | Type | Description |",
            "|------|------|------|",
            "| → Solid line | Normal edge | Sequential execution |",
            "| ⇒ Bold line | Parallel edge | Parallel execution |",
            "| →｜label｜ | Branch edge | Conditional branch (route annotated) |",
            "| -.-> | Retry edge | Retry/loop back |",
        ])
