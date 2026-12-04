"""Generic deterministic checks for authored calibration outputs."""

from __future__ import annotations

from typing import Any, Mapping

from fuzzy_bench.runtime.state import StateSchema
from fuzzy_bench.runtime.state import Owner, UpdateMode


def preflight_case(env: Any, row: Mapping[str, Any]) -> dict[str, Any]:
    """Return deterministic issues for one calibration row."""
    schema = StateSchema.from_dict(env.state_cfg)
    issues: list[str] = []
    warnings: list[str] = []

    if row.get("kind") == "counterfactual":
        _extend_state_issues(issues, "before", schema, row.get("before"))
        for arm in row.get("arms") or []:
            _check_transition(env, schema, arm, f"arm:{arm.get('name', '?')}", issues, warnings)
    elif row.get("kind") == "trajectory":
        _extend_state_issues(issues, "initial_state", schema, row.get("initial_state"))
        for idx, step in enumerate(row.get("steps") or []):
            _check_transition(env, schema, step, f"step:{idx + 1}", issues, warnings)
    else:
        _check_transition(env, schema, row, "case", issues, warnings)

    return {
        "passed": not issues,
        "issues": issues,
        "warnings": warnings,
    }


def _extend_state_issues(
    out: list[str],
    label: str,
    schema: StateSchema,
    state: Any,
) -> None:
    if not isinstance(state, Mapping):
        return
    public_state = {key: value for key, value in state.items() if not str(key).startswith("_")}
    out.extend(
        f"{label}: {item}"
        for item in schema.validate_state(public_state)
        if item.is_error
    )


def _check_transition(
    env: Any,
    schema: StateSchema,
    transition: Mapping[str, Any],
    label: str,
    issues: list[str],
    warnings: list[str],
) -> None:
    _extend_state_issues(
        issues,
        f"{label}.before",
        schema,
        transition.get("before", transition.get("state")),
    )
    _extend_state_issues(
        issues,
        f"{label}.after",
        schema,
        transition.get("after", transition.get("next_state")),
    )
    warnings.extend(str(item) for item in ((transition.get("info") or {}).get("warnings") or []))
    for phase in (transition.get("info") or {}).get("phases") or []:
        phase_name = phase.get("name", "<unnamed>")
        # The finalize record covers engine bookkeeping after the phases; the final
        # state itself is schema-checked above, so only real phases are checked here.
        if phase_name != "finalize":
            issues.extend(
                f"{label}.{phase_name}: {item}"
                for item in _phase_write_issues(
                    phase.get("before") or {},
                    phase.get("after") or {},
                    schema,
                    phase.get("owner") or "llm",
                )
            )
        raw_output = phase.get("model_output")
        output_contract = (
            getattr(env, "output_contract", None)
            or getattr(getattr(env, "dynamics", None), "_output_contract", None)
        )
        if output_contract is not None and isinstance(raw_output, Mapping):
            contract_result = output_contract.normalize_payload(raw_output)
            issues.extend(
                f"{label}.{phase_name}: {item}"
                for item in contract_result.issues
                if item.is_error
            )


def _phase_write_issues(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    schema: StateSchema,
    owner: str,
) -> list[str]:
    """Check every factor a phase changed against its rules in `state.yaml`.

    A change is an error if the factor is not declared, if it is a `fixed` or
    `derived` factor, if a `delta` factor stops being a number, if the phase's
    owner may not write the factor, or if the new value breaks the factor's type
    or range (after clamping, for factors that allow it).
    """
    try:
        source = Owner(str(owner).lower())
    except ValueError:
        source = Owner.LLM
    out: list[str] = []
    for factor_id, new in after.items():
        old = before.get(factor_id)
        if new == old:
            continue
        spec = schema.factors.get(factor_id)
        if spec is None:
            out.append(f"unknown factor {factor_id!r}")
            continue
        problems = []
        if spec.update_mode in {UpdateMode.FIXED, UpdateMode.DERIVED}:
            problems.append(f"{factor_id}: a {spec.update_mode.value} factor changed")
        elif spec.update_mode == UpdateMode.DELTA and not (_is_number(old if old is not None else spec.default) and _is_number(new)):
            problems.append(f"{factor_id}: a delta factor changed to or from a non-number")
        if spec.owner not in {Owner.ANY, source}:
            problems.append(f"{factor_id}: {source.value!r} cannot write owner {spec.owner.value!r}")
        if problems:
            out.extend(problems)
            continue
        value = new
        if spec.range is not None and spec.clamp and _is_number(value):
            lo, hi = spec.range
            value = value if lo is None else max(lo, value)
            value = value if hi is None else min(hi, value)
        out.extend(str(item) for item in schema.validate_value(spec, value, path=factor_id) if item.is_error)
    return out


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
