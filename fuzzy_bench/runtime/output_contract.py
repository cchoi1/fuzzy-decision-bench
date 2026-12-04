"""Check the structured side output an LLM phase returns (`output_contract.yaml`).

Besides its state changes, a dynamics reply may carry named arrays of rows, such
as admission decisions or deal updates. The contract declares each array once:

    schemas:                       # row shapes
      application_decision:
        fields: {action_index: integer, outcome: {type: string, enum: [admit, rejected]}}
        required: [action_index, outcome]
        defaults: {...}            # filled in for missing fields
        variants:                  # extra fields/required/defaults when `when` matches
          - when: {outcome: admit}
            required: [tier]
    arrays:                        # what the model may return
      application_decisions:
        item_schema: application_decision
        join:                      # each row answers one request from the engine
          request_group: applications
          key: action_index        # or row_key / request_key when the names differ
          allow_orphans: false     # every row must answer a request
          cardinality: exactly_one_per_request
        field_matches:             # row fields that must equal request fields
          - {when: {outcome: admit}, row: tier, request: target_tier, normalize: lower_strip}
        missing_result: {...}      # used for a request no row answers

Field rules: `type` (string, integer, number, boolean, list, object, any),
`nullable`, `enum` (or `values`), `min`, `max`, `clamp`, `finite`,
`non_empty` and `normalize` (strip, lower_strip) for strings, and
`items`/`min_items` for lists. An object field with `fields` is checked like
a row; one without is passed through.

The contract is used three ways: `response_properties` builds the JSON schema
sent to the model, `normalize_payload` checks and cleans each row, and
`validate_relations` / `resolve_payload` line rows up with their requests.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from fuzzy_bench.runtime.issues import ValidationIssue, issue


@dataclass(frozen=True)
class OutputValidationResult:
    """The rows that passed (array name -> cleaned rows) and the problems found."""

    payload: dict[str, list[dict[str, Any]]]
    issues: tuple[ValidationIssue, ...]


@dataclass(frozen=True)
class OutputContract:
    """Row schemas and the arrays that use them, read from `output_contract.yaml`."""

    schemas: dict[str, dict[str, Any]]
    arrays: dict[str, dict[str, Any]]
    issues: tuple[ValidationIssue, ...] = ()

    @classmethod
    def from_path(cls, path: str | Path) -> "OutputContract":
        with open(path) as handle:
            return cls.from_dict(yaml.safe_load(handle) or {})

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "OutputContract":
        """Read the contract. Each array must name an `item_schema` that exists; problems are recorded."""
        issues: list[ValidationIssue] = []
        schemas = {
            str(name): dict(spec)
            for name, spec in (raw.get("schemas") or {}).items()
            if isinstance(spec, Mapping)
        }
        arrays: dict[str, dict[str, Any]] = {}
        for name, spec in (raw.get("arrays") or {}).items():
            if not isinstance(spec, Mapping):
                issues.append(issue("array spec must be a mapping", path=f"arrays.{name}"))
                continue
            item_schema = str(spec.get("item_schema") or "")
            if not item_schema:
                issues.append(issue("array spec missing item_schema", path=f"arrays.{name}.item_schema"))
                continue
            if item_schema not in schemas:
                issues.append(issue(
                    f"unknown item_schema {item_schema!r}",
                    path=f"arrays.{name}.item_schema",
                    code="unknown_schema",
                ))
            arrays[str(name)] = dict(spec)
        return cls(schemas=schemas, arrays=arrays, issues=tuple(issues))

    def empty_payload(self) -> dict[str, list[dict[str, Any]]]:
        return {name: [] for name in self.arrays}

    def _schema(self, array_name: str) -> dict[str, Any] | None:
        return self.schemas.get(str(self.arrays[array_name].get("item_schema") or ""))

    def normalize_payload(self, payload: Mapping[str, Any] | None) -> OutputValidationResult:
        """Check every row of every declared array. Rows that fail are dropped and their problems
        recorded; undeclared arrays are ignored and a missing array counts as empty."""
        data = payload if isinstance(payload, Mapping) else {}
        out = self.empty_payload()
        issues: list[ValidationIssue] = list(self.issues)
        for array_name in self.arrays:
            rows = data.get(array_name) or []
            if not isinstance(rows, list):
                issues.append(issue("expected an array", path=array_name, code="not_an_array"))
                continue
            schema = self._schema(array_name)
            if schema is None:
                continue
            for idx, raw_row in enumerate(rows):
                row, row_issues = _validate_record(raw_row, schema, path=f"{array_name}[{idx}]")
                if row is not None:
                    out[array_name].append(row)
                issues.extend(row_issues)
        return OutputValidationResult(payload=out, issues=tuple(issues))

    def validate_relations(
        self,
        payload: Mapping[str, Any],
        requests: Mapping[str, Any],
    ) -> tuple[ValidationIssue, ...]:
        """Check that rows of each joined array line up with their requests: no orphan rows (with
        `allow_orphans: false`), field matches hold, at most one row per request, and with
        `cardinality: exactly_one_per_request` every request has exactly one row."""
        issues: list[ValidationIssue] = []
        for array_name, spec in self.arrays.items():
            join = _join(spec)
            if join is None:
                continue
            group, row_key, request_key = join
            rows = payload.get(array_name) or []
            request_rows = requests.get(group) or []
            if not isinstance(rows, list) or not isinstance(request_rows, list):
                continue
            by_value = {
                _hashable(request.get(request_key)): request
                for request in request_rows
                if isinstance(request, Mapping)
            }
            counts: dict[Any, int] = {}
            for idx, row in enumerate(rows):
                if not isinstance(row, Mapping):
                    continue
                value = _hashable(row.get(row_key))
                counts[value] = counts.get(value, 0) + 1
                if spec["join"].get("allow_orphans", True) is False and value not in by_value:
                    issues.append(issue(
                        f"row key {row_key}={row.get(row_key)!r} has no matching "
                        f"{group}.{request_key} request",
                        path=f"{array_name}[{idx}]",
                        code="orphan_row",
                    ))
                    continue
                if value in by_value:
                    issues.extend(_field_match_issues(array_name, idx, row, by_value[value], spec.get("field_matches")))
            # `resolve_payload` keeps one row per request, so a second row is a problem.
            for value, count in counts.items():
                if value in by_value and count > 1:
                    issues.append(issue(
                        f"{count} rows matched request key {value!r}; expected at most one",
                        path=array_name,
                        code="duplicate_request_rows",
                    ))
            if spec["join"].get("cardinality") == "exactly_one_per_request":
                # Built and walked as a set, so issues come out in the same order as before.
                for value in {_hashable(r.get(request_key)) for r in request_rows if isinstance(r, Mapping)}:
                    if counts.get(value, 0) != 1:
                        issues.append(issue(
                            f"request key {value!r} matched {counts.get(value, 0)} rows; expected exactly one",
                            path=array_name,
                            code="missing_request_row",
                        ))
        return tuple(issues)

    def resolve_payload(
        self,
        payload: Mapping[str, Any],
        requests: Mapping[str, Any],
    ) -> dict[str, list[dict[str, Any]]]:
        """Match each row to its request. A joined array becomes one row per request, in request
        order: the request's fields, overlaid with the row's (or with `missing_result` when no row
        answers it; without one the request is left out). Unjoined arrays pass through.

        Duplicate rows for one request (left after the retry) are settled without depending on
        row order: if the schema has a `score` field, the highest finite score wins; otherwise
        rows that agree on `outcome` keep the first, and rows that disagree are all dropped."""
        resolved = self.empty_payload()
        for array_name, spec in self.arrays.items():
            rows = payload.get(array_name) or []
            if not isinstance(rows, list):
                continue
            join = _join(spec)
            if join is None:
                resolved[array_name] = [dict(row) for row in rows if isinstance(row, Mapping)]
                continue
            group, row_key, request_key = join
            request_rows = requests.get(group) or []
            if not isinstance(request_rows, list):
                continue
            by_score = "score" in _field_map((self._schema(array_name) or {}).get("fields"))
            chosen: dict[Any, dict[str, Any]] = {}
            conflicted: set = set()
            for row in rows:
                if not isinstance(row, Mapping):
                    continue
                key = _hashable(row.get(row_key))
                current = chosen.get(key)
                if current is None or (by_score and _higher_score(row, current)):
                    chosen[key] = dict(row)
                elif not by_score and row.get("outcome") != current.get("outcome"):
                    conflicted.add(key)
            for key in conflicted:
                chosen.pop(key, None)
            missing = spec.get("missing_result")
            for request in request_rows:
                if not isinstance(request, Mapping):
                    continue
                row = chosen.get(_hashable(request.get(request_key)))
                if row is None:
                    if not isinstance(missing, Mapping):
                        continue
                    row = dict(missing)
                resolved[array_name].append({**dict(request), **row})
        return resolved

    def response_properties(self) -> dict[str, Any]:
        """The JSON schema of each declared array, for the model's response format."""
        return {
            name: {"type": "array", "items": _record_to_json_schema(schema)}
            for name in self.arrays
            if (schema := self._schema(name)) is not None
        }


def extract_json_object(content: str) -> dict[str, Any]:
    """Pull the first JSON object out of a model reply: a ```json block if there is one, else the
    first balanced `{...}`. Trailing commas are removed. Returns {} if nothing can be read."""
    if not content:
        return {}
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL)
    raw = fence.group(1) if fence else None
    if raw is None:
        depth, start = 0, -1
        for idx, char in enumerate(content):
            if char == "{":
                if depth == 0:
                    start = idx
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0 and start >= 0:
                    raw = content[start:idx + 1]
                    break
    if not raw:
        return {}
    try:
        parsed = json.loads(re.sub(r",\s*([}\]])", r"\1", raw))
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


# ── Joins ──────────────────────────────────────────────────────────────────


def _join(spec: Mapping[str, Any]) -> tuple[str, str, str] | None:
    """(request group, row key, request key) for an array with a usable `join`, else None."""
    join = spec.get("join")
    if not isinstance(join, Mapping):
        return None
    row_key = str(join.get("row_key") or join.get("key") or "")
    request_key = str(join.get("request_key") or join.get("key") or "")
    if not row_key or not request_key:
        return None
    return str(join.get("request_group") or ""), row_key, request_key


def _higher_score(candidate: Mapping[str, Any], current: Mapping[str, Any]) -> bool:
    """True if `candidate` has a finite score above `current`'s (a missing score never wins)."""
    def score(row: Mapping[str, Any]) -> float | None:
        value = row.get("score")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            return None
        return float(value)

    new, old = score(candidate), score(current)
    return new is not None and (old is None or new > old)


def _field_match_issues(
    array_name: str,
    row_idx: int,
    row: Mapping[str, Any],
    request: Mapping[str, Any],
    matches: Any,
) -> list[ValidationIssue]:
    """Problems with the `field_matches` rules: when `when` matches the row, `row` field must equal
    `request` field after `normalize` (skipped when the request field is empty, unless
    `skip_if_request_missing: false`)."""
    if not isinstance(matches, list):
        return []
    issues: list[ValidationIssue] = []
    for match in matches:
        if not isinstance(match, Mapping):
            continue
        when = match.get("when")
        if isinstance(when, Mapping) and not all(row.get(str(f)) in _as_tuple(v) for f, v in when.items()):
            continue
        row_field, request_field = str(match.get("row") or ""), str(match.get("request") or "")
        if not row_field or not request_field:
            continue
        request_value, row_value = request.get(request_field), row.get(row_field)
        if match.get("skip_if_request_missing", True) and request_value in (None, ""):
            continue
        mode = str(match.get("normalize") or "")
        if _match_form(row_value, mode) == _match_form(request_value, mode):
            continue
        message = str(match.get("message") or f"{row_field!r} must match request field {request_field!r}")
        issues.append(issue(
            f"{message}; request {request_field}={request_value!r}, row {row_field}={row_value!r}",
            path=f"{array_name}[{row_idx}].{row_field}",
            code=str(match.get("code") or "field_match_mismatch"),
        ))
    return issues


def _match_form(value: Any, mode: str) -> Any:
    """A value as compared by a field match. `lower_strip_base` keeps only the part before ":"."""
    if not isinstance(value, str):
        return value
    if mode == "lower_strip_base":
        return value.strip().lower().partition(":")[0].strip()
    return _normalize_string(value, mode)


# ── Rows and fields ────────────────────────────────────────────────────────


def _validate_record(
    value: Any,
    schema: Mapping[str, Any],
    *,
    path: str,
    keep_extra: bool = False,
) -> tuple[dict[str, Any] | None, tuple[ValidationIssue, ...]]:
    """Check a row against `fields`, `required`, `defaults` and the matching `variants`.
    Returns (cleaned row, ()) or (None, problems). Undeclared fields are dropped unless
    `keep_extra` (nested objects keep them)."""
    if not isinstance(value, Mapping):
        return None, (issue("expected an object", path=path, code="not_a_dict"),)
    fields = _field_map(schema.get("fields"))
    required = set(_as_str_list(schema.get("required")))
    defaults = dict(schema.get("defaults") or {})
    for variant in _matching_variants(value, schema):
        fields.update(_field_map(variant.get("fields")))
        required.update(_as_str_list(variant.get("required")))
        defaults.update(dict(variant.get("defaults") or {}))

    issues: list[ValidationIssue] = []
    for name in required:
        if name not in value and name not in defaults:
            issues.append(issue(f"{name!r} is required", path=f"{path}.{name}", code=f"missing_{name}"))
    out: dict[str, Any] = {}
    for name, spec in fields.items():
        if name not in value:
            if name in defaults:
                out[name] = defaults[name]
            continue
        field_value, field_issues = _validate_value(value[name], spec, path=f"{path}.{name}")
        if not field_issues:
            out[name] = field_value
        issues.extend(field_issues)
    if keep_extra:
        for name, field_value in value.items():
            out.setdefault(str(name), field_value)
    return (None, tuple(issues)) if issues else (out, ())


def _validate_value(value: Any, spec: Mapping[str, Any], *, path: str) -> tuple[Any, tuple[ValidationIssue, ...]]:
    """Check one field value: its type first, then `enum`, `clamp`, `min` and `max`.
    Returns (cleaned value, ()) or (None, problems). Booleans never count as numbers."""
    if value is None and spec.get("nullable"):
        return None, ()

    def fail(message: str, code: str):
        return None, (issue(message, path=path, code=code),)

    kind = str(spec.get("type") or "any").lower()
    if kind == "any":
        out = value
    elif kind == "string":
        if not isinstance(value, str):
            return fail("expected string", "type_error")
        out = _normalize_string(value, str(spec.get("normalize") or ""))
        if spec.get("non_empty", False) and not out:
            return fail("expected non-empty string", "empty_string")
    elif kind == "integer":
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if not isinstance(value, int) or isinstance(value, bool):
            return fail("expected integer", "type_error")
        out = value
    elif kind == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return fail("expected number", "type_error")
        out = float(value)
        # NaN passes every min/max comparison, so a bounded or `finite` field rejects it outright.
        if (spec.get("finite") or spec.get("min") is not None or spec.get("max") is not None) \
                and not math.isfinite(out):
            return fail(f"expected a finite number, got {value!r}", "non_finite")
    elif kind == "boolean":
        if not isinstance(value, bool):
            return fail("expected boolean", "type_error")
        out = value
    elif kind == "object":
        if not isinstance(value, Mapping):
            return fail("expected object", "type_error")
        if spec.get("fields") or spec.get("required") or spec.get("variants"):
            return _validate_record(value, spec, path=path, keep_extra=True)
        out = dict(value)
    elif kind == "list":
        if not isinstance(value, list):
            return fail("expected list", "type_error")
        if spec.get("min_items") is not None and len(value) < int(spec["min_items"]):
            return fail(f"expected at least {spec['min_items']} items", "too_few_items")
        item_spec = _coerce_field_spec(spec.get("items") or {"type": "any"})
        out, issues = [], []
        for idx, entry in enumerate(value):
            item, item_issues = _validate_value(entry, item_spec, path=f"{path}[{idx}]")
            if not item_issues:
                out.append(item)
            issues.extend(item_issues)
        if issues:
            return None, tuple(issues)
    else:
        return fail(f"unknown type {kind!r}", "unknown_type")

    allowed = spec.get("enum") or spec.get("values")
    if allowed is not None and out not in tuple(allowed):
        return fail(f"expected one of {list(allowed)!r}", "enum_error")
    lo, hi = spec.get("min"), spec.get("max")
    if spec.get("clamp") and isinstance(out, (int, float)):
        out = out if lo is None else max(lo, out)
        out = out if hi is None else min(hi, out)
    if lo is not None and isinstance(out, (int, float)) and out < lo:
        return fail(f"{out!r} below min {lo!r}", "range_error")
    if hi is not None and isinstance(out, (int, float)) and out > hi:
        return fail(f"{out!r} above max {hi!r}", "range_error")
    return out, ()


def _matching_variants(value: Mapping[str, Any], schema: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Variants whose `when` holds for the row (strings compared after the field's `normalize`)."""
    fields = _field_map(schema.get("fields"))

    def current(field: Any) -> Any:
        raw = value.get(field)
        mode = str(fields.get(str(field), {}).get("normalize") or "")
        return _normalize_string(raw, mode) if isinstance(raw, str) else raw

    out = []
    for variant in schema.get("variants") or []:
        when = variant.get("when") if isinstance(variant, Mapping) else None
        if isinstance(when, Mapping) and all(current(f) in _as_tuple(v) for f, v in when.items()):
            out.append(variant)
    return out


# ── JSON schema for the response format ────────────────────────────────────

_JSON_TYPES = {"integer": "integer", "number": "number", "boolean": "boolean",
               "string": "string", "object": "object", "list": "array"}


def _record_to_json_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """A row schema as a JSON object schema; each variant becomes an if/then rule."""
    base: dict[str, Any] = {
        "type": "object",
        "properties": {name: _field_to_json_schema(spec) for name, spec in _field_map(schema.get("fields")).items()},
        "required": _as_str_list(schema.get("required")),
    }
    conditionals = []
    for variant in schema.get("variants") or []:
        if not isinstance(variant, Mapping):
            continue
        then: dict[str, Any] = {"required": _as_str_list(variant.get("required"))}
        variant_fields = {name: _field_to_json_schema(spec) for name, spec in _field_map(variant.get("fields")).items()}
        if variant_fields:
            then["properties"] = variant_fields
        when = {name: {"enum": list(_as_tuple(expected))} for name, expected in (variant.get("when") or {}).items()}
        if when:
            conditionals.append({"if": {"properties": when, "required": list(when)}, "then": then})
    if conditionals:
        base["allOf"] = conditionals
    return base


def _field_to_json_schema(spec: Mapping[str, Any]) -> dict[str, Any]:
    """One field's rules as JSON schema (type, nullability, enum, bounds, items, nested fields)."""
    kind = str(spec.get("type") or "any").lower()
    out: dict[str, Any] = {}
    if kind in _JSON_TYPES:
        out["type"] = [_JSON_TYPES[kind], "null"] if spec.get("nullable") else _JSON_TYPES[kind]
    if spec.get("enum") is not None or spec.get("values") is not None:
        out["enum"] = list(spec.get("enum") or spec.get("values") or [])
        if spec.get("nullable"):
            out["enum"].append(None)
    if spec.get("min") is not None:
        out["minimum"] = spec["min"]
    if spec.get("max") is not None:
        out["maximum"] = spec["max"]
    if kind == "string" and spec.get("non_empty"):
        out["minLength"] = 1
    if kind == "list":
        out["items"] = _field_to_json_schema(_coerce_field_spec(spec.get("items") or {"type": "any"}))
        if spec.get("min_items") is not None:
            out["minItems"] = spec["min_items"]
    if kind == "object" and spec.get("fields"):
        out.update(_record_to_json_schema(spec))
    return out


# ── Small helpers ──────────────────────────────────────────────────────────


def _field_map(value: Any) -> dict[str, dict[str, Any]]:
    """A `fields` section as {name: rules}; a bare type name such as "integer" becomes {"type": ...}."""
    if not isinstance(value, Mapping):
        return {}
    return {str(name): _coerce_field_spec(spec) for name, spec in value.items()}


def _coerce_field_spec(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {"type": str(value)}


def _normalize_string(value: str, mode: str) -> str:
    """`strip` trims spaces; `lower_strip` also lowercases; any other mode leaves the text as is."""
    if mode == "lower_strip":
        return value.strip().lower()
    if mode == "strip":
        return value.strip()
    return value


def _as_str_list(value: Any) -> list[str]:
    return [str(item) for item in value] if isinstance(value, (list, tuple)) else []


def _as_tuple(value: Any) -> tuple[Any, ...]:
    return tuple(value) if isinstance(value, (list, tuple, set, frozenset)) else (value,)


def _hashable(value: Any) -> Any:
    """`value` if it can be a dict key, else its repr (for example, a list)."""
    try:
        hash(value)
        return value
    except TypeError:
        return repr(value)
