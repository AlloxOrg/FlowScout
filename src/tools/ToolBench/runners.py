"""ToolBench tool runners: resolve APIs from the query's ``available_apis``
catalog, write results into context, and record a tool-call trace."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import re
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .api_resolver import resolve_api_spec
from .stable_cache import (
    _cache_root,
    list_cached_param_sets,
    lookup_response,
    replay_path,
    stable_result_for_spec,
)

_logger = logging.getLogger(__name__)
_PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Semantic shortlist pre-filter by embedding cosine similarity (replaces weak lexical
# token-overlap, which put the correct tool in the shortlist only ~47% of the time).
# TOOL_SEMANTIC_RETRIEVAL=0 disables.
_SEMANTIC_ON = os.getenv("TOOL_SEMANTIC_RETRIEVAL", "1") != "0"
_SEM_TOPK = int(os.getenv("TOOL_SEM_TOPK", "40"))
_SEM_CHUNK = int(os.getenv("TOOL_SEM_CHUNK", "256"))   # catalog embedding batch size
_API_EMB_CACHE: Dict[str, Any] = {}   # api text -> embedding (process-level)
_EMB_LOCK = threading.Lock()          # serialize catalog embedding: one thread computes, others reuse

# Disk persistence: the embedding endpoint is slow (~190s for the 1834-entry Finance
# catalog), so compute once and reuse across runs. Override path via TOOL_EMB_CACHE.
_EMB_CACHE_FILE = os.getenv(
    "TOOL_EMB_CACHE",
    str(_cache_root() / "emb_cache" / "text-embedding-3-small.json"),
)
_disk_loaded = False


def _load_disk_cache() -> None:
    global _disk_loaded
    if _disk_loaded:
        return
    _disk_loaded = True
    try:
        if os.path.exists(_EMB_CACHE_FILE):
            with open(_EMB_CACHE_FILE, encoding="utf-8") as f:
                _API_EMB_CACHE.update(json.load(f))
            _logger.info("loaded %d api embeddings from %s", len(_API_EMB_CACHE), _EMB_CACHE_FILE)
    except Exception as exc:  # pragma: no cover
        _logger.warning("emb cache load failed: %s", exc)


def _save_disk_cache() -> None:
    try:
        os.makedirs(os.path.dirname(_EMB_CACHE_FILE), exist_ok=True)
        tmp = _EMB_CACHE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_API_EMB_CACHE, f)
        os.replace(tmp, _EMB_CACHE_FILE)
    except Exception as exc:  # pragma: no cover
        _logger.warning("emb cache save failed: %s", exc)


_API_TEXT_MAXLEN = int(os.getenv("TOOL_SEM_TEXTLEN", "300"))


def _api_text(spec: Dict[str, Any]) -> str:
    """Short tool text for embedding: name + description prefix.

    Truncation matters: some api_description fields run to 30k chars, blowing up
    catalog embedding time with no matching benefit.
    """
    name = " ".join(str(spec.get(k, "")) for k in ("tool_name", "api_name")).strip()
    desc = str(spec.get("api_description") or spec.get("description") or "")
    return (name + " " + desc).strip()[:_API_TEXT_MAXLEN]


@lru_cache(maxsize=4096)
def _query_emb_cached(text: str):
    """Embedding for query/subtask text, cached by text (queries recur across rounds/rollouts/slots)."""
    from src.llm.client import get_llm_client
    from src.llm.embeddings import get_semantic_embeddings
    return tuple(get_semantic_embeddings([text], get_llm_client())[0])


def _semantic_shortlist(retrieval_text: str, apis: List[Dict[str, Any]], top_n: int):
    """Return top_n candidates by embedding cosine similarity; None on failure so the caller falls back to lexical."""
    if not retrieval_text or not apis:
        return None
    try:
        from src.llm.client import get_llm_client
        from src.llm.embeddings import cosine_distance, get_semantic_embeddings
        _load_disk_cache()
        texts = [_api_text(s) for s in apis]
        missing = [t for t in dict.fromkeys(texts) if t and t not in _API_EMB_CACHE]
        if missing:
            # Double-checked locking: one thread computes the catalog embedding, the rest
            # reuse the cache, avoiding duplicate oversized ~1800-entry requests.
            with _EMB_LOCK:
                missing = [t for t in missing if t not in _API_EMB_CACHE]
                client = get_llm_client()
                for i in range(0, len(missing), _SEM_CHUNK):
                    chunk = missing[i:i + _SEM_CHUNK]
                    for t, e in zip(chunk, get_semantic_embeddings(chunk, client)):
                        _API_EMB_CACHE[t] = e
                if missing:
                    _save_disk_cache()
        qemb = _query_emb_cached(retrieval_text)
        # Dimension mismatch (e.g. an embedding degraded to bag-of-words) -> fall back to lexical.
        first = next((_API_EMB_CACHE.get(t) for t in texts if _API_EMB_CACHE.get(t)), None)
        if not first or len(first) != len(qemb):
            return None
        order = sorted(range(len(apis)),
                       key=lambda i: cosine_distance(qemb, _API_EMB_CACHE.get(texts[i]) or []))
        return [apis[i] for i in order[:top_n]]
    except Exception as exc:  # pragma: no cover
        _logger.debug("semantic shortlist failed, fallback to lexical: %s", exc)
        return None


def _api_category(spec: Dict[str, Any]) -> str:
    return spec.get("category") or spec.get("category_name") or ""


def _mock_result_for_spec(spec: Dict[str, Any], api_params: Dict[str, Any]) -> Dict[str, Any]:
    category = _api_category(spec) or "?"
    tool_name = spec.get("tool_name") or "?"
    name = spec.get("api_name") or "?"
    return {
        "status": "mock_ok",
        "api": f"{category}.{tool_name}.{name}",
        "params_used": api_params,
        "mock_response": f"<mock result for {name}>",
    }


# Strict grounding: stop the cache layer from manufacturing false "exact" hits.
# Closes two failure modes: (a) a single-cached-set API snapped to its only param
# set even when that value is absent from the query; (b) content-free cached payloads
# (id-only lists, {"Name":"City"} placeholders) reaching synthesis and being fabricated
# into "grounded" answers. TOOLBENCH_STRICT_GROUNDING=0 reproduces legacy behavior.
_STRICT_GROUNDING = os.getenv("TOOLBENCH_STRICT_GROUNDING", "1") != "0"


def _is_degenerate_response(resp: Any) -> bool:
    """True when a cached response carries no usable content: empty, a tiny stub,
    an id-only record list, or a literal {"Name": "City"} placeholder list."""
    if resp is None or resp == "" or resp == [] or resp == {}:
        return True
    if isinstance(resp, str):
        return len(resp.strip()) < 8
    if isinstance(resp, list) and resp:
        rows = [x for x in resp if isinstance(x, dict)]
        if len(rows) == len(resp):
            union = set().union(*(set(r.keys()) for r in rows)) if rows else set()
            if union and union <= {"id"}:  # id-only records
                return True
            # literal placeholder names, e.g. [{"id":1,"Name":"City"}]
            names = [str(r.get("Name") or r.get("name") or "").strip().lower()
                     for r in rows]
            if names and all(n in ("", "city", "string", "name") for n in names):
                return True
    return False


def _result_for_spec(spec: Dict[str, Any], api_params: Dict[str, Any]) -> Dict[str, Any]:
    """Preserve fixed replay observations and report exact misses explicitly."""
    recorded = replay_path() is not None
    stable = stable_result_for_spec(spec, api_params)
    if stable is not None:
        if not recorded and _STRICT_GROUNDING and _is_degenerate_response(stable.get("response")):
            # Blank content-free payloads so synthesis can't fabricate grounding from
            # noise. The call still records, so tool_correctness is unaffected.
            stable = dict(stable)
            stable["response"] = None
            stable["degenerate"] = True
        return stable
    from config.settings import settings
    if settings.mock_mode and not recorded:
        return _mock_result_for_spec(spec, api_params)
    return {"status": "error", "error": "exact_cache_miss", "response": None,
            "params_used": api_params, "source": "stabletoolbench_server_cache"}


# Fault injection (transient_error). Off -> no-op. Decision is deterministic in
# (query_id, api, params, attempt); guaranteed recovery after attempt >= K-1 exposes
# retry_max==0 graphs while letting add_retry recover. Injected result mirrors the
# stable_cache_error shape so the judge can't key on the source field.
# See [[mtcs-control-flow-emergence]].
_FAULT_ENV_KEY = "TOOLBENCH_FAULT_INJECT"
_FAULT_SEED_KEY = "TOOLBENCH_FAULT_SEED"
_FAULT_P_ERR_KEY = "TOOLBENCH_FAULT_P_ERR"
_FAULT_RECOVER_KEY = "TOOLBENCH_FAULT_RECOVER_AFTER"


def _fault_mode() -> str:
    return (os.environ.get(_FAULT_ENV_KEY) or "off").strip().lower()


def _fault_active() -> bool:
    """True when fault injection should fire. eval/full both inject; off is the no-op."""
    return _fault_mode() in ("eval", "full")


def _fault_seed() -> str:
    return os.environ.get(_FAULT_SEED_KEY) or "42"


def _fault_p_err() -> float:
    try:
        p = float(os.environ.get(_FAULT_P_ERR_KEY) or "0.30")
    except (TypeError, ValueError):
        return 0.30
    return max(0.0, min(1.0, p))


def _fault_recover_after() -> int:
    try:
        k = int(os.environ.get(_FAULT_RECOVER_KEY) or "2")
    except (TypeError, ValueError):
        return 2
    return max(1, k)


def _fault_decision(qid: Any, api_name: str, params: Dict[str, Any], attempt: int) -> str:
    """Deterministic "error"/"ok" per (qid, api, params, attempt): replayable, and
    bumping attempt is what lets retry change the outcome. seed env varies the noise
    realization for A/B sweeps without touching code."""
    try:
        params_json = json.dumps(params or {}, sort_keys=True, ensure_ascii=False)
    except Exception:  # noqa: BLE001
        params_json = str(params)
    sig = f"{_fault_seed()}|{qid or ''}|{api_name or ''}|{params_json}|{attempt}"
    h = hashlib.sha256(sig.encode("utf-8")).digest()
    n = int.from_bytes(h[:8], "big") / float(1 << 64)
    return "error" if n < _fault_p_err() else "ok"


def _fault_inject(
    spec: Dict[str, Any],
    api_params: Dict[str, Any],
    ctx_meta: Optional[Dict[str, Any]],
    result: Dict[str, Any],
) -> Tuple[bool, Dict[str, Any]]:
    """Return (injected, result). Deterministic recovery: once attempt >= K-1
    (default K=2) injection never fires, so retry_max >= K-1 can always recover."""
    attempt = int((ctx_meta or {}).get("attempt") or 0)
    if attempt >= _fault_recover_after() - 1:
        return False, result
    qid = (ctx_meta or {}).get("query_id") or ""
    api_name = spec.get("api_name") or ""
    if _fault_decision(qid, api_name, api_params, attempt) != "error":
        return False, result
    category = _api_category(spec) or "?"
    tool_name = spec.get("tool_name") or "?"
    return True, {
        "status": "stable_cache_error",
        "api": f"{category}.{tool_name}.{api_name}",
        "params_used": api_params,
        "match_tier": None,
        "error": "transient upstream failure (injected)",
        "response": None,
        # Same source as the real stable_cache error path: no identifiable watermark.
        "source": "stabletoolbench_server_cache",
    }


def _dispatch_call(
    spec: Dict[str, Any],
    api_params: Dict[str, Any],
    ctx_meta: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Any], bool]:
    """Resolve a single API call result, with optional fault injection. Returns
    (result, injected); when injection is off, a pass-through over _result_for_spec."""
    result = _result_for_spec(spec, api_params)
    if _fault_active() and ctx_meta is not None:
        injected, result = _fault_inject(spec, api_params, ctx_meta, result)
        return result, injected
    return result, False


def _ctx_meta_for_dispatch(context: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Build ctx_meta from context iff fault injection is on, else None."""
    if not _fault_active():
        return None
    return {
        "query_id": context.get("query_id") or context.get("_query_id") or "",
        "attempt": context.get("_tool_attempt", 0),
    }


def _append_trace(
    trace: List[Dict[str, Any]],
    spec: Dict[str, Any],
    api_params: Dict[str, Any],
    result: Dict[str, Any],
    *,
    injected: bool = False,
) -> None:
    entry = {
        "api_name": spec.get("api_name") or "?",
        "category": _api_category(spec) or "?",
        "tool_name": spec.get("tool_name") or "?",
        "params": api_params,
        "result": result,
    }
    if injected:
        # Marker kept as a sibling of result; _format_trace_evidence reads only
        # result, so the judge never sees it.
        entry["_injected_fault"] = True
    trace.append(entry)


def _param_names(raw_params: Any) -> List[str]:
    if not isinstance(raw_params, list):
        return []
    return [
        str(p.get("name"))
        for p in raw_params
        if isinstance(p, dict) and p.get("name")
    ]


def _concrete_default(param: Dict[str, Any]) -> Any:
    default = param.get("default")
    if default in (None, ""):
        return None
    value = str(default).strip()
    placeholders = {"dd-mm-yyyy", "yyyy-mm-dd", "string", "number", "none", "null"}
    if value.lower() in placeholders:
        return None
    return default


def _coerce_param_value(value: Any, param: Dict[str, Any]) -> Any:
    if value in (None, ""):
        return value
    typ = str(param.get("type") or "").upper()
    if "NUMBER" not in typ:
        return value
    try:
        num = float(str(value).strip())
        return int(num) if num.is_integer() else num
    except Exception:
        return value


def _param_schema_by_name(spec: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    params = (spec.get("required_parameters") or []) + (spec.get("optional_parameters") or [])
    return {
        str(p.get("name")): p
        for p in params
        if isinstance(p, dict) and p.get("name")
    }


def _normalize_scalar(value: Any, param: Dict[str, Any]) -> Any:
    if value in (None, ""):
        return None
    if isinstance(value, str):
        value = value.strip()
        if value == "":
            return None
        value = re.sub(r"\s+", " ", value)
        if "," in value:
            value = ",".join(part.strip() for part in value.split(",") if part.strip())
    typ = str(param.get("type") or "").upper()
    if "BOOLEAN" in typ or typ == "BOOL":
        if isinstance(value, bool):
            return value
        lowered = str(value).strip().lower()
        if lowered in {"true", "1", "yes", "y"}:
            return True
        if lowered in {"false", "0", "no", "n"}:
            return False
        return value
    if "NUMBER" in typ or "INTEGER" in typ or "FLOAT" in typ:
        return _coerce_param_value(value, param)
    return value


def _canonicalize_value(value: Any, param: Dict[str, Any]) -> Any:
    if isinstance(value, list):
        items = [_canonicalize_value(v, param) for v in value]
        return [v for v in items if v is not None]
    if isinstance(value, dict):
        return {
            str(k): _canonicalize_value(v, {})
            for k, v in sorted(value.items(), key=lambda item: str(item[0]))
            if _canonicalize_value(v, {}) is not None
        }
    return _normalize_scalar(value, param)


def canonicalize_api_params(spec: Dict[str, Any], api_params: Dict[str, Any]) -> Dict[str, Any]:
    """Return deterministic API params for trace, scoring, and record/replay keys."""
    if not isinstance(api_params, dict):
        return {}
    if replay_path() is not None:
        # Whitespace, empty values and numeric JSON types are part of the
        # recorded invocation. Formatting them can turn an exact hit into a miss.
        json.dumps(api_params, allow_nan=False)
        return copy.deepcopy(api_params)
    schema = _param_schema_by_name(spec)
    canonical: Dict[str, Any] = {}
    for raw_key, raw_value in api_params.items():
        key = str(raw_key).strip()
        if not key:
            continue
        value = _canonicalize_value(raw_value, schema.get(key, {}))
        if value is not None and value != "":
            canonical[key] = value
    return {key: canonical[key] for key in sorted(canonical)}


def _safe_json_from_text(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except (json.JSONDecodeError, TypeError):
        pass
    patterns = [
        r"```json\s*([\s\S]*?)\s*```",
        r"```\s*([\s\S]*?)\s*```",
        r"\{[\s\S]*\}",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if not m:
            continue
        candidate = m.group(1) if "```" in pat else m.group(0)
        try:
            obj = json.loads(candidate.strip())
            return obj if isinstance(obj, dict) else None
        except (json.JSONDecodeError, TypeError):
            continue
    return None


def _rule_fill_params(query: str, spec: Dict[str, Any]) -> Dict[str, Any]:
    params: Dict[str, Any] = {}
    required = spec.get("required_parameters") or []
    optional = spec.get("optional_parameters") or []
    all_params = [
        p for p in required + optional
        if isinstance(p, dict) and p.get("name")
    ]

    radius_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:km|kilometer|kilometre)", query, re.I)
    for param in all_params:
        name = str(param.get("name"))
        default = _concrete_default(param)
        if name == "radius_km" and radius_match:
            params[name] = _coerce_param_value(radius_match.group(1), param)
        elif default is not None and name in _param_names(required):
            params[name] = _coerce_param_value(default, param)

    if "activity_type_number" in _param_names(required) and "activity_type_number" not in params:
        params["activity_type_number"] = 0
    if "disaster_type_number" in _param_names(required) and "disaster_type_number" not in params:
        params["disaster_type_number"] = 0

    return params


def _llm_fill_params(
    query: str,
    spec: Dict[str, Any],
    model: Optional[str] = None,
    cached_examples: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    required = spec.get("required_parameters") or []
    optional = spec.get("optional_parameters") or []
    compact_spec = {
        "category_name": _api_category(spec),
        "tool_name": spec.get("tool_name") or "",
        "api_name": spec.get("api_name") or "",
        "api_description": spec.get("api_description") or spec.get("description") or "",
        "required_parameters": required,
        "optional_parameters": optional,
    }
    # Inject known-good cached param values, so under a generic query the model
    # prefers values that hit the cache.
    cache_menu = ""
    if cached_examples:
        sample = [c for c in cached_examples if c][:8]
        if sample:
            menu_hint = (
                "(use one ONLY for a parameter the query leaves unspecified; NEVER use "
                "one to override a value the query states explicitly):"
                if _STRICT_GROUNDING else
                "(prefer one of these when the query does not pin a specific value):"
            )
            cache_menu = (
                "\n\nKnown valid parameter values seen for this API "
                + menu_hint + "\n"
                + "\n".join("  " + json.dumps(c, ensure_ascii=False) for c in sample)
            )
    # Strict: a value the query states explicitly always wins over the cache menu;
    # substituting a cached value produced exact-looking but wrong data + fabrication.
    rule5 = (
        "5. When the query explicitly states a value (city, destination, date, name, etc.), "
        "use that exact value even if it is absent from the cached list below — never "
        "substitute a cached value for it. Use a cached value only for a parameter the "
        "query does not specify.\n\n"
        if _STRICT_GROUNDING else
        "5. When the query is generic and a known valid value is listed below, prefer that value.\n\n"
    )
    prompt = (
        "Fill ToolBench API parameters from the user query.\n"
        "Return JSON only with this shape:\n"
        '{"api_params": {"name": "value"}, "missing_required": ["name"]}\n\n'
        "Rules:\n"
        "1. Fill every required parameter when the value can be inferred from the query or from a concrete schema default.\n"
        "2. Do not use placeholder defaults such as DD-MM-YYYY.\n"
        "3. For enum-like NUMBER parameters, use the number described in the parameter description. "
        "If the user asks generally and an ALL option exists, choose 0.\n"
        "4. Fill optional parameters only when the query clearly provides them.\n"
        + rule5
        + f"User query:\n{query}\n\n"
        + f"API schema:\n{json.dumps(compact_spec, ensure_ascii=False, indent=2)}"
        + f"{cache_menu}"
    )
    from src.llm.client import get_llm_client

    raw = get_llm_client().chat(
        [{"role": "user", "content": prompt}],
        model=model,
        temperature=0.0,
        max_tokens=500,
    )
    parsed = _safe_json_from_text(raw) or {}
    api_params = parsed.get("api_params") if isinstance(parsed, dict) else {}
    return api_params if isinstance(api_params, dict) else {}


def _reconcile_params_with_cache(
    query: str,
    spec: Dict[str, Any],
    params: Dict[str, Any],
    cached_sets: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Snap filled params to a cached param set on a genuine exact/subset miss:
    the single cached set when unambiguous, else the set best grounded in the query."""
    # A partially matching cached call must not overwrite generated arguments.
    # For example, matching a city does not justify changing the requested units.
    if replay_path() is not None or not cached_sets or lookup_response(spec, params) is not None:
        return params
    query_lower = str(query or "").lower()

    def _grounded(cs: Dict[str, Any]) -> int:
        return sum(
            1 for v in cs.values()
            if str(v).strip() and str(v).strip().lower() in query_lower
        )

    if len(cached_sets) == 1:
        cs = cached_sets[0]
        has_values = any(str(v).strip() for v in cs.values())
        # Legacy snaps unconditionally. Strict only snaps when the lone cached set has
        # no matchable values (e.g. a no-arg API) or its values appear in the query;
        # otherwise let the call miss rather than disguise an irrelevant entry as exact.
        if not _STRICT_GROUNDING or not has_values or _grounded(cs) > 0:
            return canonicalize_api_params(spec, dict(cs))
        return params
    best, best_score = None, 0
    for cs in cached_sets:
        score = _grounded(cs)
        if score > best_score:
            best, best_score = cs, score
    if best is not None:
        return canonicalize_api_params(spec, dict(best))
    return params


def _fill_api_params(
    context: Dict[str, Any],
    spec: Dict[str, Any],
    existing: Dict[str, Any],
    model: Optional[str] = None,
    ground_query: Optional[str] = None,
) -> Dict[str, Any]:
    query = str(context.get("query") or context.get("goal") or "")
    # Grounding text for cache reconcile: prefer this slot's planner subtask
    # (retrieval_query), else the full query. The full query mixes in words from other
    # subtasks, which can mark an unrelated cached set as grounded; subtask grounding
    # avoids that cross-subtask bleed.
    ground = str(ground_query or "").strip() or query
    if existing:
        # Even pre-filled params must reconcile with cache, to avoid hallucinated
        # uuid/dates falling through to approx.
        return _reconcile_params_with_cache(
            ground, spec,
            canonicalize_api_params(spec, dict(existing)),
            list_cached_param_sets(spec),
        )
    cache = context.setdefault("_toolbench_param_cache", {})
    cache_key = json.dumps([spec.get('tool_name', ''), spec.get('api_name', ''), query, ground], ensure_ascii=False)
    if cache_key in cache:
        return dict(cache[cache_key])

    cached_sets = list_cached_param_sets(spec)
    params: Dict[str, Any] = {}
    try:
        params.update(_llm_fill_params(query, spec, model=model, cached_examples=cached_sets))
    except Exception as exc:
        context.setdefault("_toolbench_param_fill_errors", []).append({
            "api_name": spec.get("api_name") or "",
            "error": str(exc),
        })

    fallback = _rule_fill_params(query, spec)
    by_name = _param_schema_by_name(spec)
    for name, value in fallback.items():
        if name not in params or (replay_path() is None and params.get(name) in (None, "")):
            params[name] = value
    for name, param in by_name.items():
        if name in params and replay_path() is None:
            params[name] = _coerce_param_value(params[name], param)

    params = canonicalize_api_params(spec, params)
    params = _reconcile_params_with_cache(ground, spec, params, cached_sets)
    cache[cache_key] = dict(params)
    return params


def _params_from_context_value(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        nested = value.get("api_params")
        if isinstance(nested, dict):
            return nested
        return value
    if isinstance(value, str):
        parsed = _safe_json_from_text(value)
        if isinstance(parsed, dict):
            nested = parsed.get("api_params")
            if isinstance(nested, dict):
                return nested
            return parsed
    return {}


def run_tool_dispatch(context: Dict[str, Any], params: Dict[str, Any]) -> None:
    """Dispatch a ToolBench API call.

    Params: api_name (omit to batch all APIs in the selected domain); api_params;
    output_key (context key for the result); category_name/domain (category filter).
    """
    api_name = params.get("api_name") or ""
    api_params = params.get("api_params") or {}
    params_context_key = params.get("api_params_context_key") or ""
    if not api_params and params_context_key:
        api_params = _params_from_context_value(context.get(params_context_key))
    out_key = params.get("output_key") or "tool_result"
    category_name = params.get("category_name") or params.get("domain") or ""
    tool_name = params.get("tool_name") or ""
    model = params.get("workflow_llm_model") or params.get("model")

    available = context.get("available_apis") or []
    domain_apis = [
        spec for spec in available
        if not category_name or _api_category(spec) == category_name
    ]
    if tool_name:
        domain_apis = [
            spec for spec in domain_apis
            if (spec.get("tool_name") or "") == tool_name
        ]
    trace = context.setdefault("_tool_call_trace", [])

    ctx_meta = _ctx_meta_for_dispatch(context)

    if not api_name:
        api_params = canonicalize_api_params({}, api_params)
        per_call: List[Tuple[Dict[str, Any], bool]] = [
            _dispatch_call(spec, api_params, ctx_meta) for spec in domain_apis
        ]
        results = [r for r, _ in per_call]
        result = {
            "status": "ok" if results else "skipped",
            "category": category_name or None,
            "api_count": len(results),
            "results": results,
        }
        context[out_key] = result
        for spec, (item, injected) in zip(domain_apis, per_call):
            _append_trace(
                trace, spec, item.get("params_used") or {}, item,
                injected=injected,
            )
        return

    spec = resolve_api_spec(domain_apis, api_name)
    if spec is None:
        result = {
            "status": "error",
            "reason": f"API {api_name!r} not found in available_apis",
            "category": category_name or None,
            "available": [a.get("api_name") for a in domain_apis],
        }
        context[out_key] = result
        trace.append({"api_name": api_name, "params": api_params, "result": result})
        return

    api_params = _fill_api_params(
        context, spec, api_params, model=model,
        ground_query=params.get("retrieval_query") or params.get("capability_hint") or "",
    )
    api_params = canonicalize_api_params(spec, api_params)
    if params_context_key:
        context[params_context_key] = {"api_params": dict(api_params), "missing_required": []}
    result, injected = _dispatch_call(spec, api_params, ctx_meta)
    context[out_key] = result
    _append_trace(trace, spec, api_params, result, injected=injected)


# domain-level tool retrieval node
_RETRIEVAL_STOPWORDS = {
    "the", "a", "an", "of", "for", "and", "or", "to", "with", "by", "on", "in",
    "is", "are", "i", "my", "me", "want", "need", "get", "please", "can", "you",
    "retrieval", "lookup", "data", "tool", "tools", "api", "apis", "info",
    "information", "service", "query", "search", "current", "give",
}


def _retrieval_tokens(text: str) -> set:
    return {
        t for t in re.split(r"[^a-z0-9]+", str(text or "").lower())
        if t and len(t) > 2 and t not in _RETRIEVAL_STOPWORDS
    }


_DISC_WEIGHT = 1.0  # discriminative-token term weight relative to lexical hits
_HINT_WEIGHT = 3.0  # capability_hint (subtask) token weight vs query tokens: drives each
                    # slot by its own subtask, avoiding slots colliding on the same tool
_LEX_FUSE_TOPK = 12  # lexical shortlist size on the no-semantic fallback path
_RRF_C = int(os.getenv("TOOL_RRF_C", "60"))  # Reciprocal Rank Fusion constant: score = Σ 1/(C+rank)

# LLM rerank: shortlist recall ~0.97 but reranker yield ~0.48 — the bottleneck is
# picking the right candidate, not recall. RRF fusion of semantic+lexical ranks (see
# _RRF_C) lifts GT to the top (recall@12 ~0.993). _RERANK_MENU_K truncates the menu fed
# to the LLM: default 0 = no truncation; A/B showed truncating to 12 slightly hurts gpt-4o,
# so off by default. Weak rerankers (e.g. gpt-4o-mini) overload more; try 12 for them.
_RERANK_MENU_K = int(os.getenv("TOOL_RERANK_MENU_K", "0"))
_RERANK_MAX_TOKENS = int(os.getenv("TOOL_RERANK_MAX_TOKENS", "512"))
# Reranker model decoupled from workflow_llm: discrimination-sensitive, so a strong model
# pays off (A/B: gpt-4o-mini 0.373 vs gpt-4o 0.480). TOOL_RERANK_MODEL="" falls back to
# the caller-provided model.
_RERANK_MODEL = os.getenv("TOOL_RERANK_MODEL", "gpt-4o").strip() or None


def _lexical_scored(
    tokens: set,
    hint_tokens: set,
    apis: List[Dict[str, Any]],
    mem: Any,
) -> List[tuple]:
    """Score every API by token overlap (capability_hint up-weighted) plus tool-usage
    discriminative terms. Returns ``(score, spec)`` sorted descending."""
    scored: List[tuple] = []
    for spec in apis:
        text = " ".join(str(spec.get(k, "")) for k in (
            "tool_name", "api_name", "api_description", "description")).lower()
        hit = sum((_HINT_WEIGHT if t in hint_tokens else 1.0) for t in tokens if t in text)
        disc_score = 0.0
        if mem is not None:
            disc = mem.query(str(spec.get("api_name") or "")).get(
                "discriminative_tokens", {})
            if disc:
                disc_score = sum(disc.get(t, 0.0) for t in tokens)
        scored.append((hit + _DISC_WEIGHT * disc_score, spec))
    scored.sort(key=lambda x: -x[0])
    return scored


def _select_api_name(
    query: str,
    capability_hint: str,
    apis: List[Dict[str, Any]],
    model: Optional[str],
    exclude_apis: Optional[set] = None,
    retrieval_text: Optional[str] = None,
    hard_exclude_apis: Optional[set] = None,
) -> tuple:
    """Select the single best-matching api_name for the query (+capability_hint).

    Semantic/lexical pre-filter -> LLM rerank; falls back to top-1 when the LLM is
    unavailable or parsing fails. Returns ``(api_name, sel_meta)``; empty catalog ->
    ``("", {})``. sel_meta records the shortlist/chosen/query/hint for later trace mining.
    """
    if not apis:
        return "", {}
    def identity(spec):
        return (_api_category(spec), str(spec.get('tool_name') or ''), str(spec.get('api_name') or ''))
    hint_tokens = _retrieval_tokens(capability_hint)
    query_tokens = _retrieval_tokens(query)
    tokens = hint_tokens | query_tokens

    # Tool-usage memory (lazy-loaded to avoid circular import).
    try:
        from src.optimizer.tool_usage_memory import get_tool_usage_memory
        _mem = get_tool_usage_memory()
    except Exception:
        _mem = None

    # Pre-filter shortlist: prefer semantic (embedding cosine), fall back to lexical.
    semantic = None
    if _SEMANTIC_ON and len(apis) > 1:
        # Prefer the caller's retrieval_text (per-slot subtask). Don't fold the full query
        # in — when query dominates, slots all converge on the same tool.
        rt = retrieval_text or (f"{capability_hint}. {query}".strip(". ").strip() if capability_hint else query)
        semantic = _semantic_shortlist(rt, apis, _SEM_TOPK)
    # Lexical/discriminative recall, always computed and fused with semantic via RRF so a
    # GT strong in EITHER signal rises to the top (recall@12 0.88 -> 0.993).
    lex_scored = _lexical_scored(tokens, hint_tokens, apis, _mem)
    lex_pos = [s for f, s in lex_scored if f > 0]
    if semantic:
        sem_rank = {identity(s): i for i, s in enumerate(semantic)}
        lex_rank = {identity(s): i for i, s in enumerate(lex_pos)}
        spec_by_name = {}
        for s in list(semantic) + lex_pos:
            spec_by_name.setdefault(identity(s), s)

        def _rrf(nm: str) -> float:
            score = 0.0
            if nm in sem_rank:
                score += 1.0 / (_RRF_C + sem_rank[nm])
            if nm in lex_rank:
                score += 1.0 / (_RRF_C + lex_rank[nm])
            return score

        ranked = sorted(set(sem_rank) | set(lex_rank), key=lambda nm: (-_rrf(nm), nm))
        shortlist = [spec_by_name[nm] for nm in ranked[:_SEM_TOPK]]
    else:
        # No semantic: positively-scored ones, else fall back to the full top 25.
        shortlist = lex_pos[:_LEX_FUSE_TOPK] or [s for _, s in lex_scored[:25]]

    # Hard exclude APIs taken by parallel sibling slots, but keep at least 1 candidate
    # (if all excluded, fall back to no filtering).
    if hard_exclude_apis:
        kept = [s for s in shortlist if str(s.get("api_name") or "") not in hard_exclude_apis]
        if kept:
            shortlist = kept

    # Cross-call dedup: demote APIs already chosen by sibling subtasks to the tail
    # (not a hard delete — still selectable when a repeat is genuinely needed).
    if exclude_apis:
        fresh = [s for s in shortlist if str(s.get("api_name") or "") not in exclude_apis]
        used = [s for s in shortlist if str(s.get("api_name") or "") in exclude_apis]
        shortlist = fresh + used

    def _meta(chosen: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "chosen": chosen.get('api_name') or '',
            "chosen_tool": chosen.get('tool_name') or '',
            "chosen_category": _api_category(chosen),
            "shortlist": [str(s.get("api_name") or "") for s in shortlist],
            "shortlist_identities": [list(identity(s)) for s in shortlist],
            "capability_hint": capability_hint,
            "query": query,
        }

    if len(shortlist) == 1:
        picked = str(shortlist[0].get("api_name") or "")
        return picked, _meta(shortlist[0])

    # Menu fed to the LLM, optionally truncated to top K to reduce overload (shortlist is
    # semantic-first, so recall impact is tiny). _meta still records the full shortlist.
    menu_items = shortlist[:_RERANK_MENU_K] if _RERANK_MENU_K > 0 else shortlist

    def _param_names(spec: Dict[str, Any]) -> str:
        params = spec.get("required_parameters") or []
        names = []
        for p in params[:6]:
            nm = p.get("name") if isinstance(p, dict) else p
            if nm:
                names.append(str(nm))
        return ", ".join(names)

    menu_lines = []
    for s in menu_items:
        desc = str(s.get("api_description") or s.get("description") or "")[:200]
        method = str(s.get("method") or "").strip()
        head = f"- {s.get('api_name')} (tool={s.get('tool_name')}, category={_api_category(s)}"
        head += f", {method})" if method else ")"
        line = f"{head}: {desc}"
        req = _param_names(s)
        if req:
            line += f"\n    required params: {req}"
        # Inject usage_note / prefer-over hints from tool-usage memory.
        if _mem is not None:
            info = _mem.query(str(s.get("api_name") or ""))
            note = info.get("usage_note") or ""
            sib = info.get("top_sibling_hint") or ""
            extra = []
            if note:
                extra.append(f"use-when: {note}")
            if sib:
                extra.append(f"prefer over {sib} for matching queries")
            if extra:
                line += "\n    (" + "; ".join(extra) + ")"
        menu_lines.append(line)
    hint_line = f"Capability needed: {capability_hint}\n" if capability_hint else ""
    prompt = (
        "You are selecting the single API that best serves the user's need.\n\n"
        f"User query: {query}\n{hint_line}\n"
        "Selection guidance:\n"
        "- Pick the API whose RESPONSE would directly contain the entities and fields the "
        "task asks for (e.g. an exchanges-list API for exchanges, a coin/market API for coin data).\n"
        "- Match the API's required parameters to what the query actually provides or asks about; "
        "an API needing inputs the query can't supply is usually wrong.\n"
        "- Avoid forecasting, prediction, sentiment, or social-spike APIs unless the task "
        "explicitly asks for forecasts/sentiment.\n\n"
        "Candidate APIs:\n" + "\n".join(menu_lines) + "\n\n"
        "First compare the two or three closest candidates in one or two sentences, then commit.\n"
        'Return JSON only: {"reason": "<brief comparison>", '
        '"api_name": "<exact api_name from the list>", '
        '"tool_name": "<exact provider from the list>", "category_name": "<exact category from the list>"}'
    )
    try:
        from src.llm.client import get_llm_client
        raw = get_llm_client().chat(
            [{"role": "user", "content": prompt}],
            model=_RERANK_MODEL or model, temperature=0.0, max_tokens=_RERANK_MAX_TOKENS,
        )
        reply = _safe_json_from_text(str(raw or '')) or {}
        matches = [s for s in menu_items if s.get('api_name') == reply.get('api_name')
                   and (not reply.get('tool_name') or s.get('tool_name') == reply['tool_name'])
                   and (not reply.get('category_name') or _api_category(s) == reply['category_name'])]
        if len(matches) == 1:
            return str(matches[0]['api_name']), _meta(matches[0])
    except Exception:
        pass
    fallback = str(shortlist[0].get("api_name") or "")
    return fallback, _meta(shortlist[0])


def run_tool_retrieval(context: Dict[str, Any], params: Dict[str, Any]) -> None:
    """Runner for the domain-level tool retrieval node: select the best-matching
    api_name from context['available_apis'], then reuse run_tool_dispatch to call it.
    Not bound to a fixed API — picks a suitable tool per query/tool set.
    """
    query = str(context.get("query") or context.get("goal") or "")
    capability_hint = str(params.get("capability_hint") or "")
    category_name = params.get("category_name") or params.get("domain") or ""
    model = params.get("workflow_llm_model") or params.get("model")
    out_key = params.get("output_key") or "tool_result"

    available = context.get("available_apis") or []
    # Empty available_apis usually means the tool catalog didn't load (cache misconfig)
    # -> 0 calls, floor score. Warn + record instead of silently degrading.
    if not available:
        reason = "available_apis is empty — sample.api_list / gt_index missing or filtered out (check tool whitelist + STABLETOOLBENCH_CACHE_DIR)"
        _logger.warning("run_tool_retrieval: %s", reason)
        context.setdefault("_tool_selection_trace", []).append(
            {"chosen": "", "skipped": True, "reason": reason,
             "capability_hint": capability_hint, "query": query}
        )
        context[out_key] = {"status": "skipped", "reason": reason}
        return
    domain_apis = [
        spec for spec in available
        if not category_name or _api_category(spec) == category_name
    ]
    # Empty after category filtering -> fall back to no filtering.
    if not domain_apis:
        domain_apis = list(available)
    exclude_apis = set(params.get("exclude_apis") or ())  # cross-call dedup across this node's subtasks
    # APIs taken by parallel sibling slots, hard-removed from the candidate menu.
    hard_exclude_apis = set(params.get("hard_exclude_apis") or ())
    # Subtask-driven retrieval text: retrieve by the subtask itself, keeping each slot focused.
    retrieval_text = params.get("retrieval_query") or None
    api_name, sel_meta = _select_api_name(
        query, capability_hint, domain_apis, model,
        exclude_apis=exclude_apis or None, retrieval_text=retrieval_text,
        hard_exclude_apis=hard_exclude_apis or None)
    # Record the selection (shortlist + chosen) for later trace mining.
    if sel_meta:
        context.setdefault("_tool_selection_trace", []).append(sel_meta)
    if not api_name:
        reason = "no API selected from non-empty catalog"
        _logger.warning("run_tool_retrieval: %s (catalog=%d)", reason, len(domain_apis))
        context.setdefault("_tool_selection_trace", []).append(
            {"chosen": "", "skipped": True, "reason": reason,
             "capability_hint": capability_hint, "query": query}
        )
        context[out_key] = {"status": "skipped", "reason": reason}
        return
    # Keep the provider identity through dispatch: bare API names can collide.
    dispatch_params = {**params, "api_name": api_name,
                       "tool_name": sel_meta.get('chosen_tool') or '',
                       "category_name": sel_meta.get('chosen_category') or ''}
    run_tool_dispatch(context, dispatch_params)
