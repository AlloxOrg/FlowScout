"""StableToolBench server_cache adapter (read-only; no live calls).

Reads two offline artifacts:
* ``tools/<category>/<tool_slug>.json``: RapidAPI tool metadata.
* ``tool_response_cache/.../<api_slug>.json``: responses keyed by ``str(dict(api_params))``.
"""
from __future__ import annotations

import ast
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


_PROJECT_ROOT = Path(__file__).resolve().parents[3]
# Cache root holds tools/, tool_response_cache/, response_examples/, emb_cache/.
# Default layout is flat under data/; STABLETOOLBENCH_CACHE_DIR overrides.
_DATA_ROOT = _PROJECT_ROOT / "data"
_DEFAULT_CACHE_ROOT = _DATA_ROOT
# Priority: flat data/ -> legacy wrapped tool_env/toolenv/server_cache.
_CANDIDATE_CACHE_ROOTS = (
    _DATA_ROOT,
    _DATA_ROOT / "tool_env",
    _DATA_ROOT / "toolenv",
    _DATA_ROOT / "server_cache",
)


def _cache_root() -> Path:
    override = os.environ.get("STABLETOOLBENCH_CACHE_DIR")
    if override:
        return Path(override)
    # Layout compatibility: pick the first candidate that actually holds the cache
    # (data/ always exists, so key on the tools/ subdir rather than the dir itself).
    for root in _CANDIDATE_CACHE_ROOTS:
        if (root / "tools").is_dir():
            return root
    return _DEFAULT_CACHE_ROOT


def _slug(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[^0-9a-z]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "unknown"


def _category(spec: Dict[str, Any]) -> str:
    return str(spec.get("category") or spec.get("category_name") or "").strip()


def _candidate_tool_slugs(spec: Dict[str, Any]) -> List[str]:
    values = [
        spec.get("tool_name"),
        spec.get("tool"),
        spec.get("tool_title"),
        spec.get("title"),
    ]
    out: List[str] = []
    for value in values:
        slug = _slug(value)
        if slug not in out:
            out.append(slug)
    return out


def _candidate_api_slugs(spec: Dict[str, Any]) -> List[str]:
    values = [
        spec.get("api_name"),
        spec.get("name"),
    ]
    out: List[str] = []
    for value in values:
        slug = _slug(value)
        if slug not in out:
            out.append(slug)
    return out


@lru_cache(maxsize=4096)
def _read_json_cached(path_str: str) -> Optional[Any]:
    """Cached JSON load keyed by absolute path. None if missing/parse error.

    enrich_api_spec probes the same file for multiple slug variants; caching drops
    disk IO from N*slug reads to N (~10x faster under Windows AV scanning).
    """
    try:
        with open(path_str, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _read_json(path: Path) -> Optional[Any]:
    return _read_json_cached(str(path))


def _normalize_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _normalize_value(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, list):
        return [_normalize_value(v) for v in value]
    return value


def _params_equal(left: Any, right: Any) -> bool:
    # JSON types are part of an exact invocation: True must not match 1.
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def _parse_cache_key(raw_key: str) -> Optional[Dict[str, Any]]:
    try:
        parsed = ast.literal_eval(raw_key)
    except (ValueError, SyntaxError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _response_cache_paths(spec: Dict[str, Any], cache_root: Optional[Path] = None) -> Iterable[Path]:
    root = (cache_root if cache_root is not None else _cache_root()) / "tool_response_cache"
    category = _category(spec)
    api_slugs = _candidate_api_slugs(spec)
    tool_slugs = _candidate_tool_slugs(spec)

    for tool_slug in tool_slugs:
        for api_slug in api_slugs:
            if category:
                yield root / category / f"{tool_slug}_for_{category}" / f"{api_slug}.json"
            yield root / f"{api_slug}.json"


@lru_cache(maxsize=4)
def _flat_cache_owners(root_str: str):
    """Index all installed metadata, including providers outside the active split."""
    owners = {}
    for path in sorted((Path(root_str) / 'tools').glob('*/*.json')):
        metadata = _read_json(path)
        if not isinstance(metadata, dict):
            continue
        tool = metadata.get('tool_name') or metadata.get('title')
        if not tool:
            continue
        for api in metadata.get('api_list', []):
            name = api.get('name')
            if name:
                owners.setdefault(_slug(name), set()).add((path.parent.name, tool, name))
    return owners


def _cache_path_is_attributable(path: Path, spec: Dict[str, Any]) -> bool:
    """A flat API filename is usable only when its documented owner is unique."""
    root = _cache_root()
    audit = _read_json(root / 'domain_split' / 'environment_manifest.json') or {}
    relative = str(path.relative_to(root))
    if any(item.get('path') == relative for item in audit.get('quarantined_cache_files', [])):
        return False
    if path.parent != root / 'tool_response_cache':
        return True
    owners = _flat_cache_owners(str(root.resolve())).get(path.stem, set())
    identity = (_category(spec), spec.get('tool_name') or spec.get('tool'),
                spec.get('api_name') or spec.get('name'))
    return owners == {identity}


# Tier-3 approximate match: when the API has cache entries but no param match, fall
# back to a representative entry so the LLM sees a real shape instead of <mock>.
_ALLOW_APPROX_CACHE = os.environ.get("STABLETOOLBENCH_APPROX_CACHE", "0").strip().lower() not in (
    "0", "false", "no", "",
)


def _payload_failure(payload: Any, depth: int = 0) -> Optional[str]:
    """Recognize explicit API failure envelopes while preserving recorded bytes."""
    if depth > 8:
        return 'Excessively nested response envelope'
    original = payload
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            try:
                payload = ast.literal_eval(payload)
            except (ValueError, SyntaxError):
                from src.evaluation.records import observation_prefix_payload
                payload = observation_prefix_payload(payload)
                if isinstance(payload,str):payload=None
    if isinstance(payload, dict):
        lowered = {str(key).casefold(): value for key, value in payload.items()}
        status = lowered.get('status', lowered.get('statuscode'))
        if (lowered.get('success') is False or lowered.get('ok') is False or status is False or
                str(status).casefold() in ('error', 'failed', 'false') or
                (str(status).isdigit() and 400 <= int(status) <= 599) or lowered.get('error') or
                lowered.get('errorcode') not in (None,0,'0','')):
            return str(lowered.get('error') or lowered.get('message') or 'Recorded API failure')
        if 'response' in lowered and 'error' in lowered:
            failure = _payload_failure(lowered['response'], depth + 1)
            if failure:
                return failure
    elif isinstance(payload,str) and payload!=original:
        return _payload_failure(payload,depth+1)
    response_text = str(original).lower()
    if response_text.lstrip().startswith(('error:', 'access denied', 'internal server error',
            'invalid access token', 'invalid stock ticker', 'resource not found')):
        return 'Recorded API application or access failure'
    if any(marker in response_text for marker in (
            'invalid api key', 'api key is invalid', 'you are not subscribed to this api',
            "api doesn't exists", "api doesn't exist", 'heroku | application error',
            'you are not subscribed to any plan', 'you are not allowed to access this endpoint',
            'this endpoint is disabled for your subscription', '596 service not found',
            'the request to the api has timed out',
            'request failed with status code', 'could not decode result data')):
        return 'Recorded API authentication, availability or application failure'
    if isinstance(payload,dict) and re.search(r'endpoint\s+.+does not exist',str(payload.get('message','')),re.I):
        return 'Recorded endpoint does not exist'
    return None


def _wrap_cached_value(value: Any) -> Dict[str, Any]:
    wrapped = dict(value) if isinstance(value, dict) else {"error": "", "response": value}
    if not wrapped.get('error'):
        failure = _payload_failure(wrapped.get('response',value))
        if failure:
            wrapped['error'] = failure
    return wrapped


def replay_path() -> Optional[Path]:
    """Use the project's frozen response snapshot by default when installed."""
    explicit = os.environ.get('STABLETOOLBENCH_REPLAY_FILE')
    if explicit:
        return Path(explicit)
    default = _cache_root() / 'tool_response_cache' / 'observed_response_cache.jsonl'
    return default if default.is_file() else None


def _iter_cache_entries(spec: Dict[str, Any]):
    """Yield (parsed_param_dict, raw_value) for every cache entry of this API.

    Skips the generic ``unknown.json`` catch-all when the spec has a real api_name,
    so grounding never snaps onto the placeholder response.
    """
    snapshot = replay_path()
    if snapshot:
        from src.tools.ToolBench.recorded_replay import entries
        yield from entries(snapshot, spec)
        return
    has_real_api = any(s != "unknown" for s in _candidate_api_slugs(spec))
    for path in _response_cache_paths(spec):
        if has_real_api and path.stem == "unknown":
            continue
        if not path.is_file() or not _cache_path_is_attributable(path, spec):
            continue
        data = _read_json(path)
        if not isinstance(data, dict):
            continue
        for raw_key, value in data.items():
            parsed_key = _parse_cache_key(str(raw_key))
            if parsed_key is None:
                continue
            yield parsed_key, value


def _keys_subset_match(cached_key: Any, api_params: Any) -> bool:
    """True when cached_key ⊆ api_params with overlapping values equal (handles the
    LLM filling extra optional params the cached entry doesn't key on)."""
    nk = _normalize_value(cached_key or {})
    np = _normalize_value(api_params or {})
    if not isinstance(nk, dict) or not isinstance(np, dict) or not nk:
        return False
    return all(k in np and np[k] == v for k, v in nk.items())


def _lookup_with_tier(
    spec: Dict[str, Any],
    api_params: Dict[str, Any],
    allow_approx: bool,
) -> tuple:
    """Tiered cache lookup. Returns (cached_value, tier) or (None, None).

    tier ∈ {"exact", "subset", "approx"}:
      * exact  — normalized param dict equals a cached key
      * subset — a cached key ⊆ filled params with matching overlapping values
      * approx — no param match but the API has a representative non-error entry
    """
    entries = list(_iter_cache_entries(spec))
    if not entries:
        return None, None
    for parsed_key, value in entries:
        if json.dumps(parsed_key, sort_keys=True) == json.dumps(api_params, sort_keys=True):
            return value, "exact"
    if replay_path():
        return None, None
    if os.environ.get("TOOLBENCH_LEGACY_SUBSET_CACHE", "0") == "1":
        for parsed_key, value in entries:
            if _keys_subset_match(parsed_key, api_params):
                return value, "subset"
    if allow_approx:
        empty_fallback = None
        for _parsed_key, value in entries:
            if isinstance(value, dict):
                if value.get("error"):
                    continue
                resp = value.get("response")
                if resp in (None, "", [], {}):
                    empty_fallback = empty_fallback or value
                    continue
                return value, "approx"
            return _wrap_cached_value(value), "approx"
        if empty_fallback is not None:
            return empty_fallback, "approx"
    return None, None


def lookup_response(spec: Dict[str, Any], api_params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return a cached ``{"error", "response"}`` for an exact/subset match, else None.

    Approximate fallback is intentionally excluded so callers can detect a genuine
    param miss; tier-3 approx matching lives in ``stable_result_for_spec``.
    """
    value, _tier = _lookup_with_tier(spec, api_params, allow_approx=False)
    return _wrap_cached_value(value) if value is not None else None


def list_cached_param_sets(spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Enumerate the concrete param dicts the response cache holds for an API
    (de-duplicated). Param-fill prefers these so filled params hit the exact-match
    lookup instead of a mock; empty when the API has no cached entries.
    """
    out: List[Dict[str, Any]] = []
    seen: set = set()
    for parsed_key, _value in _iter_cache_entries(spec):
        if not isinstance(parsed_key, dict):
            continue
        sig = json.dumps(_normalize_value(parsed_key), sort_keys=True, ensure_ascii=False)
        if sig in seen:
            continue
        seen.add(sig)
        out.append(parsed_key)
    return out


def has_response_cache(spec: Dict[str, Any]) -> bool:
    """True when the response cache holds at least one entry for this API.

    Used to prune the candidate pool to cache-backed APIs. Any recorded entry (even
    error/empty) counts; a missing cache file does not.
    """
    return any(True for _ in _iter_cache_entries(spec))


def has_usable_response_cache(spec: Dict[str, Any]) -> bool:
    """True when at least one cached entry carries a non-error, non-empty response.

    Stricter than ``has_response_cache``: drops APIs whose entries are all errors or
    empty, keeping the candidate pool to APIs that can actually return content.
    """
    for _parsed_key, value in _iter_cache_entries(spec):
        value = _wrap_cached_value(value)
        if value.get("error"):
            continue
        if value.get("response") in (None, "", [], {}):
            continue
        return True
    return False


def lookup_tool_spec(spec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return StableToolBench tool metadata matching a query-provided API spec."""
    category = _category(spec)
    if not category:
        return None
    for tool_slug in _candidate_tool_slugs(spec):
        path = _cache_root() / "tools" / category / f"{tool_slug}.json"
        data = _read_json(path)
        if isinstance(data, dict):
            return data
    return None


def enrich_api_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Merge query-provided API metadata with the cache tool schema. The query sample
    is authoritative for identity; the cache only fills missing fields/param schemas."""
    merged = dict(spec)
    tool_spec = lookup_tool_spec(spec)
    if not isinstance(tool_spec, dict):
        return merged

    api_slugs = set(_candidate_api_slugs(spec))
    for api in tool_spec.get("api_list") or []:
        if not isinstance(api, dict):
            continue
        if _slug(api.get("name")) not in api_slugs:
            continue
        merged.setdefault("api_description", api.get("description") or "")
        merged.setdefault("description", api.get("description") or "")
        merged.setdefault("method", api.get("method") or "")
        merged.setdefault("required_parameters", api.get("required_parameters") or [])
        merged.setdefault("optional_parameters", api.get("optional_parameters") or [])
        merged.setdefault("url", api.get("url") or "")
        merged.setdefault("host", tool_spec.get("host") or "")
        merged.setdefault("tool_description", tool_spec.get("tool_description") or "")
        merged.setdefault("tool_title", tool_spec.get("title") or tool_spec.get("tool_name") or "")
        break
    return merged


def list_apis_in_category(
    category: str,
    require_response_cache: bool = False,
) -> List[Dict[str, Any]]:
    """Enumerate every (tool, api) pair cached under tools/<category>/.

    Each returned dict matches the sample api_list shape and can be fed directly to
    register_toolbench_api_specs. Missing dirs / parse failures yield an empty list.
    ``require_response_cache`` drops APIs with no response-cache entry.
    """
    if not category:
        return []
    cat_dir = _cache_root() / "tools" / category
    if not cat_dir.is_dir():
        return []
    out: List[Dict[str, Any]] = []
    seen: set = set()
    for path in sorted(cat_dir.glob("*.json")):
        tool = _read_json(path)
        if not isinstance(tool, dict):
            continue
        tool_name = tool.get("tool_name") or tool.get("name") or path.stem
        tool_description = tool.get("tool_description") or ""
        host = tool.get("host") or ""
        tool_title = tool.get("title") or tool_name
        for api in tool.get("api_list") or []:
            if not isinstance(api, dict):
                continue
            api_name = api.get("name") or ""
            if not api_name:
                continue
            key = (category, str(tool_name), str(api_name))
            if key in seen:
                continue
            seen.add(key)
            spec = {
                "category_name": category,
                "category": category,
                "tool_name": tool_name,
                "tool_title": tool_title,
                "tool_description": tool_description,
                "host": host,
                "api_name": api_name,
                "api_description": api.get("description") or "",
                "description": api.get("description") or "",
                "method": api.get("method") or "",
                "url": api.get("url") or "",
                "required_parameters": api.get("required_parameters") or [],
                "optional_parameters": api.get("optional_parameters") or [],
            }
            if require_response_cache and not has_response_cache(spec):
                continue
            out.append(spec)
    return out


def stable_result_for_spec(spec: Dict[str, Any], api_params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Build the runner result from the response cache if possible. Falls back to a
    representative entry (tier-3, ``stable_cache_approx``) when the API has cache data
    but no param match, grounding the LLM on a real response instead of a mock."""
    value, tier = _lookup_with_tier(spec, api_params, allow_approx=_ALLOW_APPROX_CACHE)
    if value is None:
        return None
    cached = _wrap_cached_value(value)
    category = _category(spec) or "?"
    tool_name = spec.get("tool_name") or "?"
    api_name = spec.get("api_name") or "?"
    error = cached.get("error") or ""
    response = cached.get("response")
    if tier == "approx":
        status = "stable_cache_approx"
    elif error:
        status = "stable_cache_error"
    else:
        status = "stable_cache_ok"
    return {
        "status": status,
        "api": f"{category}.{tool_name}.{api_name}",
        "params_used": api_params,
        "match_tier": tier,
        "error": error,
        "response": response,
        "source": "stabletoolbench_server_cache",
    }
