"""Run authored calibration cases against an environment factory."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable, Mapping

from fuzzy_bench.calibration.preflight import preflight_case
from fuzzy_bench.calibration.suite import _SINGLE_STEP_KINDS, CalibrationSuite
from fuzzy_bench.runtime.env import InvalidActionError

EnvFactory = Callable[[], Any]


def run_calibration_suite(
    env_factory: EnvFactory,
    suite: CalibrationSuite,
    *,
    kinds: set[str] | None = None,
) -> dict[str, Any]:
    errors = [item for item in suite.issues if item.is_error]
    if errors:
        raise ValueError("\n".join(str(item) for item in errors))
    enabled = kinds or {*_SINGLE_STEP_KINDS, "counterfactual", "trajectories"}
    results: dict[str, Any] = {"cases": [], "split": suite.split}
    unchecked = [str(item) for item in suite.issues if not item.is_error]
    if unchecked:
        results["unchecked_expectations"] = unchecked
    for kind in _SINGLE_STEP_KINDS:
        if kind in enabled:
            results["cases"].extend(_run_single_step(env_factory, kind, suite.cases(kind)))
    if "counterfactual" in enabled:
        results["cases"].extend(_run_counterfactuals(env_factory, suite.cases("counterfactual")))
    if "trajectories" in enabled:
        results["cases"].extend(_run_trajectories(env_factory, suite.cases("trajectories")))
    for case in results["cases"]:
        env = env_factory()
        case["preflight"] = preflight_case(env, case)
    results["summary"] = {
        "total": len(results["cases"]),
        "passed_lightweight_checks": sum(case.get("checks_passed", False) for case in results["cases"]),
        "passed_preflight": sum((case.get("preflight") or {}).get("passed", False) for case in results["cases"]),
    }
    return results


def _run_single_step(env_factory: EnvFactory, kind: str, cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for case in cases:
        env = env_factory()
        reset_state = env.reset()
        before = deepcopy(case.get("state", reset_state))
        _set_step(env, case.get("step"))
        validation_error = None
        try:
            after, reward, done, info = env.preview_step(case["action"], state_override=before)
        except InvalidActionError as exc:
            after, reward, done, info = before, 0.0, False, {"validation_errors": exc.errors}
            validation_error = "; ".join(exc.errors)
        expected_error = (case.get("expected") or {}).get("validation_error")
        checks = _check_expected_directions(case, before, after)
        if expected_error:
            checks["validation_error"] = expected_error in (validation_error or "")
        elif validation_error:
            checks["valid_action"] = False
        rows.append({
            "id": case["id"],
            "kind": kind,
            "purpose": case.get("purpose", ""),
            "before": before,
            "action": deepcopy(case["action"]),
            "after": after,
            "reward": reward,
            "done": done,
            "info": info,
            "validation_error": validation_error,
            "expected": deepcopy(case.get("expected") or {}),
            "checks": checks,
        })
        rows[-1]["checks_passed"] = all(rows[-1]["checks"].values()) if rows[-1]["checks"] else True
    return rows


def _run_counterfactuals(env_factory: EnvFactory, cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for case in cases:
        baseline_env = env_factory()
        reset_state = baseline_env.reset()
        before = deepcopy(case.get("state", reset_state))
        arms = []
        for arm in case["arms"]:
            env = env_factory()
            env.reset()
            _set_step(env, case.get("step"))
            after, reward, done, info = env.preview_step(arm["action"], state_override=before)
            arms.append({
                "name": arm.get("name", f"arm_{len(arms)}"),
                "action": deepcopy(arm["action"]),
                "after": after,
                "reward": reward,
                "done": done,
                "info": info,
            })
        checks = _check_expected_contrasts(case, arms)
        rows.append({
            "id": case["id"],
            "kind": "counterfactual",
            "purpose": case.get("purpose", ""),
            "before": before,
            "arms": arms,
            "expected_contrast": deepcopy(case.get("expected_contrast") or {}),
            "checks": checks,
            "checks_passed": all(checks.values()) if checks else True,
        })
    return rows


def _run_trajectories(env_factory: EnvFactory, cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for case in cases:
        env = env_factory()
        reset_state = env.reset()
        initial_state = deepcopy(case.get("initial_state", reset_state))
        env.state = deepcopy(initial_state)
        env.step_count = 0
        _set_step(env, case.get("start_step"))
        env.trajectory = []
        steps = []
        for action in case["actions"]:
            before = deepcopy(env.state)
            after, reward, done, info = env.step(action)
            steps.append({
                "before": before,
                "action": deepcopy(action),
                "after": after,
                "reward": reward,
                "done": done,
                "info": info,
            })
            if done:
                break
        checks = check_expected_trajectory(case, initial_state, steps)
        rows.append({
            "id": case["id"],
            "kind": "trajectory",
            "purpose": case.get("purpose", ""),
            "initial_state": initial_state,
            "steps": steps,
            "expected": deepcopy(case.get("expected") or {}),
            "expected_arc": deepcopy(case.get("expected_arc") or []),
            "checks": checks,
            "checks_passed": all(checks.values()) if checks else True,
        })
    return rows


def _set_step(env: Any, step: Any) -> None:
    """Place the env at 1-indexed ``step`` so step-dependent rules apply."""
    if step is not None:
        env.step_count = int(step) - 1


def _check_expected_directions(case: dict[str, Any], before: dict[str, Any], after: dict[str, Any]) -> dict[str, bool]:
    expected = case.get("expected") or {}
    checks = _check_delta_expectations(expected.get("deltas") or {}, before, after)
    checks.update(_check_value_expectations(expected.get("values") or {}, after))
    return checks


def _check_expected_contrasts(case: dict[str, Any], arms: list[dict[str, Any]]) -> dict[str, bool]:
    checks = {}
    by_name = {arm["name"]: arm for arm in arms}
    for factor, relation in (case.get("expected_contrast") or {}).items():
        lhs, _, rhs = str(relation).partition("_gt_")
        if lhs in by_name and rhs in by_name:
            checks[f"{factor}:{relation}"] = by_name[lhs]["after"].get(factor) > by_name[rhs]["after"].get(factor)
    return checks


def check_expected_trajectory(
    case: dict[str, Any],
    initial_state: dict[str, Any],
    steps: list[dict[str, Any]],
) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    final_state = steps[-1]["after"] if steps else initial_state
    expected = case.get("expected") or {}
    final_expected = expected.get("final") or {}
    checks.update(_check_delta_expectations(
        final_expected.get("deltas") or {},
        initial_state,
        final_state,
        prefix="final.",
    ))
    checks.update(_check_value_expectations(
        final_expected.get("values") or {},
        final_state,
        prefix="final.",
    ))

    checkpoints = list(expected.get("checkpoints") or [])
    checkpoints.extend(item for item in (case.get("expected_arc") or []) if isinstance(item, Mapping))
    for idx, checkpoint in enumerate(checkpoints):
        try:
            step_num = int(checkpoint.get("step"))
        except (TypeError, ValueError):
            checks[f"checkpoint[{idx}].step_exists"] = False
            continue
        if step_num < 1 or step_num > len(steps):
            checks[f"checkpoint[{step_num}].step_exists"] = False
            continue
        after = steps[step_num - 1]["after"]
        if checkpoint.get("from") == "previous":
            before = steps[step_num - 2]["after"] if step_num > 1 else initial_state
        else:
            before = initial_state
        prefix = f"checkpoint[{step_num}]."
        checks.update(_check_delta_expectations(
            checkpoint.get("deltas") or {},
            before,
            after,
            prefix=prefix,
        ))
        checks.update(_check_value_expectations(
            checkpoint.get("values") or {},
            after,
            prefix=prefix,
        ))
    return checks


def _check_delta_expectations(
    expectations: Mapping[str, Any],
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    prefix: str = "",
) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    for factor, raw_expectation in expectations.items():
        expectation = _expectation_mapping(raw_expectation)
        old = before.get(factor, 0)
        new = after.get(factor, old)
        if not _is_number(old) or not _is_number(new):
            checks[f"{prefix}{factor}:numeric_delta"] = False
            continue
        delta = float(new) - float(old)
        direction = expectation.get("direction")
        if direction:
            checks[f"{prefix}{factor}:{direction}"] = _direction_ok(delta, str(direction))
        if "min_delta" in expectation:
            checks[f"{prefix}{factor}:min_delta"] = delta >= float(expectation["min_delta"])
        if "max_delta" in expectation:
            checks[f"{prefix}{factor}:max_delta"] = delta <= float(expectation["max_delta"])
        if "abs_max_delta" in expectation:
            checks[f"{prefix}{factor}:abs_max_delta"] = abs(delta) <= float(expectation["abs_max_delta"])
    return checks


def _check_value_expectations(
    expectations: Mapping[str, Any],
    state: Mapping[str, Any],
    *,
    prefix: str = "",
) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    for factor, raw_expectation in expectations.items():
        expectation = _expectation_mapping(raw_expectation)
        value = state.get(factor)
        if "equals" in expectation:
            checks[f"{prefix}{factor}:equals"] = value == expectation["equals"]
        elif "one_of" in expectation:
            checks[f"{prefix}{factor}:one_of"] = value in set(expectation["one_of"] or [])
        if "min" in expectation:
            checks[f"{prefix}{factor}:min"] = _is_number(value) and float(value) >= float(expectation["min"])
        if "max" in expectation:
            checks[f"{prefix}{factor}:max"] = _is_number(value) and float(value) <= float(expectation["max"])
        if expectation.get("present"):
            checks[f"{prefix}{factor}:present"] = factor in state and state.get(factor) is not None
        if expectation.get("nonempty"):
            checks[f"{prefix}{factor}:nonempty"] = bool(value)
    return checks


def _expectation_mapping(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    return {"equals": raw}


def _direction_ok(delta: float, direction: str) -> bool:
    return (
        delta > 0 if direction == "positive"
        else delta < 0 if direction == "negative"
        else abs(delta) < 1e-9 if direction == "zero"
        else abs(delta) > 1e-9 if direction == "nonzero"
        else True
    )


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
