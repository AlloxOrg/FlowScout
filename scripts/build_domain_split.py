#!/usr/bin/env python3
"""Build domain splits from validated records and reviewed functional pairs.

No functional matches are inferred from API counts. Provide a JSON list of
{seen_tool, unseen_tool, rationale, approved: true, reviewer} pairs of usable,
functionally similar tools, together with a fixed usable API catalog.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.records import reference_trace, validate_records
from src.evaluation.split_integrity import validate_splits


def _tools_of(record):
    return {call["tool_name"] for call in reference_trace(record)}


def load_pairs(path):
    pairs = json.loads(Path(path).read_text())
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("tool-pairs must be a nonempty JSON list")
    used = set()
    for pair in pairs:
        seen, unseen = pair.get("seen_tool"), pair.get("unseen_tool")
        if not seen or not unseen or seen == unseen or seen in used or unseen in used:
            raise ValueError("Functional pairs must use distinct, non-overlapping tool names")
        if not str(pair.get("rationale", "")).strip():
            raise ValueError("Each reviewed functional pair needs a rationale")
        if pair.get("approved") is not True or not str(pair.get("reviewer", "")).strip():
            raise ValueError("Each functional pair needs approved=true and a named reviewer")
        used.update([seen, unseen])
    return pairs


def build(domain, pool_path, out_dir, seed, pairs_path, catalog_path=None):
    pool = [json.loads(line) for line in Path(pool_path).read_text().split('\n') if line.strip()]
    validate_records(pool)
    pairs = load_pairs(pairs_path)
    seen = {p["seen_tool"] for p in pairs}
    unseen = {p["unseen_tool"] for p in pairs}
    if catalog_path is None:
        raise ValueError("A fixed usable-API catalog is required")
    catalog = json.loads(Path(catalog_path).read_text())
    names = {a["tool_name"] for a in catalog}
    if not (seen | unseen) <= names:
        raise ValueError("A functional pair names tools absent from the usable catalog")
    catalog = [a for a in catalog if a["tool_name"] in seen | unseen]
    api_names = {(a["tool_name"], a["api_name"]) for a in catalog}
    seen_q, unseen_q, dropped = [], [], []
    for record in pool:
        tools = _tools_of(record)
        if tools and tools <= seen:
            seen_q.append(record)
        elif tools and tools <= unseen:
            unseen_q.append(record)
        else:
            dropped.append(record["query_id"])
    for record in seen_q + unseen_q:
        if any((c["tool_name"], c["api_name"]) not in api_names for c in reference_trace(record)):
            raise ValueError("A retained record invokes an API absent from the usable catalog")
    rng = random.Random(seed)
    rng.shuffle(seen_q)
    rng.shuffle(unseen_q)
    # Allocate seen queries 5:2:3; match unseen test size by sampling, not relabeling.
    n_opt = round(len(seen_q) * 0.5)
    n_val = round(len(seen_q) * 0.2)
    n_test = len(seen_q) - n_opt - n_val
    if min(n_opt, n_val, n_test) == 0:
        raise ValueError("Not enough seen queries to produce three nonempty splits")
    if len(unseen_q) < n_test:
        raise ValueError(f"Need {n_test} unseen queries for equal test sizes, have {len(unseen_q)}")
    outputs = {"opt": seen_q[:n_opt], "dev": seen_q[n_opt:n_opt+n_val],
               "test_seen_query": seen_q[n_opt+n_val:], "test_unseen_tool": unseen_q[:n_test]}
    validate_splits(outputs)
    out_dir = Path(out_dir)
    # Existing sample manifests contain historical statistics; never overwrite them implicitly.
    targets = [out_dir / f"{name}.jsonl" for name in outputs] + [out_dir / "tool_split.json", out_dir / "available_apis.json"]
    if any(p.exists() for p in targets):
        raise FileExistsError("Output contains existing split files; choose a new --out directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, records in outputs.items():
        (out_dir / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    (out_dir / "available_apis.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=2))
    manifest = {"domain": domain, "seed": seed, "method": "reviewed functional tool pairs; seen queries 5:2:3",
                "seen_tools": sorted(seen), "unseen_tools": sorted(unseen), "functional_pairs": pairs,
                "seen_split_ratio": [5, 2, 3], "test_seen_equals_unseen": True,
                "split_sizes": {k: len(v) for k, v in outputs.items()},
                "dropped_query_ids": dropped, "unseen_unused": len(unseen_q)-n_test}
    (out_dir / "tool_split.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps(manifest["split_sizes"]))
    return outputs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domain", required=True)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--tool-pairs", type=Path, required=True, help="Reviewed functional matches of usable tools")
    ap.add_argument("--catalog", type=Path, required=True, help="Usable API catalog generated from the chosen tool environment")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20260518)
    args = ap.parse_args()
    build(args.domain, args.pool, args.out, args.seed, args.tool_pairs, args.catalog)


if __name__ == "__main__":
    main()
