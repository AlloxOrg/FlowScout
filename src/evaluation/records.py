"""Reference records and exact invocation matching for paper equations (2)–(4).

Gold traces are explicit; a relevant-API list is not an execution trace.
"""
from __future__ import annotations

import ast
import json
import re
import xml.etree.ElementTree as ET
from typing import Any

TRACE_FIELDS = ("reference_trace", "validated_trace", "tool_orchestration_log")
ANSWER_FIELDS = ("reference_answer", "reference_result")


def observation_payload(value):
    """Decode historical JSON/Python-literal response wrappers without repairing data."""
    for _ in range(8):
        if isinstance(value,dict) and 'error' in value and 'response' in value:
            if value.get('error'):return value
            value=value['response']
        elif isinstance(value,str):
            try:decoded=json.loads(value)
            except (ValueError,TypeError):
                try:decoded=ast.literal_eval(value)
                except (ValueError,SyntaxError):return value
            if decoded==value:return value
            value=decoded
        else:break
    return value


def observation_quality(value):
    """Evidence flags, not a judgment that the reference answer is correct."""
    value=observation_payload(value)
    empty=value in (None,'',[],{})
    if isinstance(value,dict):
        collections=[value[k] for k in ('data','results','items') if k in value]
        empty=empty or bool(collections) and all(v in (None,'',[],{}) for v in collections)
    truncated=isinstance(value,str) and value.rstrip().endswith(('...','…'))
    if isinstance(value,str) and value.lstrip().startswith(('{','[')):
        # Some source caches stop at a fixed length without adding an ellipsis.
        # observation_payload already tried both JSON and Python literal decoding.
        truncated=True
    if isinstance(value,str) and value.lstrip().startswith('<'):
        try:ET.fromstring(value)
        except ET.ParseError:truncated=True
    return {'truncated':truncated,
            'empty':bool(empty)}


def observation_prefix_payload(value):
    """Read only complete fields/items from a recorder-truncated response prefix.

    This is audit evidence, never a reconstructed tool response. An unfinished
    string/number/key is dropped; only container delimiters may be closed.
    """
    value=observation_payload(value)
    if not isinstance(value,str) or not observation_quality(value)['truncated']:return value
    text=value.rstrip()
    if text.endswith('...'):text=text[:-3]
    elif text.endswith('…'):text=text[:-1]
    # Some recorders truncate the outer JSON wrapper around a Python repr.
    for _ in range(8):
        match=re.match(r'^\s*\{"error"\s*:\s*""\s*,\s*"response"\s*:\s*"',text)
        if not match:break
        fragment=text[match.end():];decoded=None
        for cut in range(min(12,len(fragment))):
            try:decoded=json.loads('"'+(fragment[:-cut] if cut else fragment)+'"');break
            except ValueError:continue
        if decoded is None:return None
        text=decoded
    # XML paths are inspected separately using only completed parser events.
    if text.lstrip().startswith('<'):return text
    stack=[];quote=None;escaped=False;boundaries=[]
    for i,char in enumerate(text):
        if quote:
            if escaped:escaped=False
            elif char=='\\':escaped=True
            elif char==quote:quote=None
        elif char in ('"',"'"):quote=char
        elif char in '{[':stack.append('}' if char=='{' else ']')
        elif char in '}]':
            if not stack or stack.pop()!=char:return None
        elif char==',' and stack:boundaries.append((i,tuple(stack)))
    if not quote and text.rstrip().endswith(('}',']')):boundaries.append((len(text),tuple(stack)))
    for end,closers in reversed(boundaries):
        candidate=text[:end]+''.join(reversed(closers))
        try:decoded=json.loads(candidate)
        except ValueError:
            try:decoded=ast.literal_eval(candidate)
            except (ValueError,SyntaxError):continue
        if isinstance(decoded,(dict,list)):return decoded
    return None


def normalize_call(call: dict) -> dict:
    if not isinstance(call, dict) or not call.get("tool_name"):
        raise ValueError("Each invocation needs a nonempty tool_name")
    if "params" not in call and "arguments" not in call:
        raise ValueError("Each invocation needs explicit params/arguments (use {} for no arguments)")
    params = call.get("params", call.get("arguments"))
    if isinstance(params, str):
        params = json.loads(params)
    if not isinstance(params, dict):
        raise ValueError("Invocation parameters must be a JSON object")
    # Do not lowercase names, coerce argument values, or discard repeated calls.
    json.dumps(params, allow_nan=False)
    return {"tool_name": str(call["tool_name"]),
            "api_name": str(call.get("api_name") or ""), "params": params}


def projected_observation_answer(observation, selectors: list[dict]) -> str:
    """Project recorded fields for explicitly derived questions, without inference.

    Paths use literal object keys and integer list offsets. A truncated capture
    can supply only complete fields recovered by observation_prefix_payload.
    Missing fields, nulls and duplicate output labels are errors.
    """
    payload = observation_prefix_payload(observation)
    if not selectors:
        raise ValueError('An observation projection needs explicit fields')
    answer = {}
    for selector in selectors:
        name = selector.get('name')
        path = selector.get('path')
        if not isinstance(name, str) or not name or name in answer or not isinstance(path, list):
            raise ValueError('Invalid observation projection')
        value = payload
        for key in path:
            if isinstance(value, dict) and isinstance(key, str) and key in value:
                value = value[key]
            elif isinstance(value, list) and type(key) is int and 0 <= key < len(value):
                value = value[key]
            else:
                raise ValueError('Projection field missing from recorded observation')
        if value is None or value in ('', [], {}):
            raise ValueError('Projection field contains no substantive evidence')
        answer[name] = value
    return json.dumps(answer, ensure_ascii=False, sort_keys=True, allow_nan=False)


def reference_trace(sample: dict) -> list[dict]:
    for key in TRACE_FIELDS:
        if key in sample:
            raw = sample[key]
            if not isinstance(raw, list):
                raise ValueError(f"{key} must be an ordered list of invocations")
            return [normalize_call(c) for c in raw]
    raise ValueError(f"query_id={sample.get('query_id')}: missing reference_trace; "
                     "relevant_apis cannot substitute for a validated execution trace")


def reference_answer(sample: dict) -> Any:
    for key in ANSWER_FIELDS:
        if key in sample and sample[key] is not None and sample[key] != "":
            return sample[key]
    raise ValueError(f"query_id={sample.get('query_id')}: missing reference_answer/reference_result")


def validate_records(samples: list[dict]) -> None:
    if not samples:
        raise ValueError("Evaluation requires a nonempty set of reference records")
    seen = set()
    for sample in samples:
        qid = sample.get("query_id")
        if qid is None or str(qid) in seen:
            raise ValueError(f"Missing or duplicate query_id: {qid!r}")
        seen.add(str(qid))
        if not sample.get("query"):
            raise ValueError(f"query_id={qid}: missing query")
        reference_trace(sample)
        reference_answer(sample)


def invocation_key(call: dict) -> str:
    return json.dumps(normalize_call(call), sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)


def validate_call_schema(call: dict, spec: dict) -> None:
    """Check native JSON argument names and types without coercing values."""
    params = normalize_call(call)['params']
    required = {p['name'] for p in spec.get('required_parameters', [])}
    schemas = {p['name']: p for field in ('required_parameters', 'optional_parameters')
               for p in spec.get(field, [])}
    if required - params.keys() or params.keys() - schemas.keys():
        raise ValueError('Arguments outside declared schema')

    def matches(value, schema):
        types = schema.get('type', [])
        types = [types] if isinstance(types, str) else types
        checks = {'string': isinstance(value, str), 'boolean': type(value) is bool,
            'integer': type(value) is int or (type(value) is float and value.is_integer()),
            'number': type(value) in (int, float), 'array': isinstance(value, list),
            'object': isinstance(value, dict), 'null': value is None}
        if types and not any(checks.get(t, False) for t in types):
            return False
        return not (isinstance(value, list) and schema.get('items')) or all(matches(v, schema['items']) for v in value)

    for name, value in params.items():
        if not matches(value, schemas[name]):
            raise ValueError(f'Argument {name!r} disagrees with declared type {schemas[name].get("type")}')


def tool_correctness(sample: dict, trace: list[dict]) -> tuple[float, dict]:
    expected = [invocation_key(c) for c in reference_trace(sample)]
    # Malformed produced calls still count in the denominator and never match.
    actual = []
    for call in trace:
        try:
            actual.append(invocation_key(call))
        except (ValueError, TypeError):
            actual.append(None)
    previous = [0] * (len(actual) + 1)
    for ref in expected:
        current = [0]
        for j, got in enumerate(actual, 1):
            current.append(previous[j - 1] + 1 if ref == got
                           else max(previous[j], current[-1]))
        previous = current
    matched = previous[-1]
    denom = max(len(expected), len(actual))
    # Eq. 2 is undefined for two empty traces; explicitly define perfect agreement.
    score = matched / denom if denom else 1.0
    return score, {"metric": "exact_invocation_lcs", "lcs_length": matched,
                   "reference_calls": len(expected), "produced_calls": len(actual),
                   "denominator": denom, "empty_trace_convention": "both_empty=1"}
