"""Small generic loader for authored calibration cases."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from fuzzy_bench.runtime.issues import ValidationIssue, issue

_SINGLE_STEP_KINDS = ("smoke", "adversarial", "trigger_coverage", "handcrafted", "real_agent")


@dataclass(frozen=True)
class CalibrationSuite:
    raw: dict[str, Any]
    split: str = "all"
    issues: tuple[ValidationIssue, ...] = ()

    @classmethod
    def from_path(cls, path: str | Path, *, split: str | None = None) -> "CalibrationSuite":
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f) or {}, split=split)

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        split: str | None = None,
    ) -> "CalibrationSuite":
        selected_split = split or "all"
        data = _select_split(raw, selected_split)
        issues: list[ValidationIssue] = []
        seen: set[str] = set()
        for kind in _SINGLE_STEP_KINDS:
            for idx, case in enumerate(data.get(kind, []) or []):
                _validate_case(case, f"{kind}[{idx}]", seen, issues, required=("action",))
                if isinstance(case, Mapping):
                    _check_step_expected(case.get("expected"), f"{kind}[{idx}].expected", issues)
        for idx, case in enumerate(data.get("counterfactual", []) or []):
            _validate_case(case, f"counterfactual[{idx}]", seen, issues, required=("arms",))
            arms = case.get("arms") or []
            if len(arms) < 2:
                issues.append(issue("counterfactual requires at least two arms", path=f"counterfactual[{idx}].arms"))
            for arm_idx, arm in enumerate(arms):
                if not isinstance(arm, Mapping) or "action" not in arm:
                    issues.append(issue("arm requires action", path=f"counterfactual[{idx}].arms[{arm_idx}]"))
            if isinstance(case, Mapping):
                _check_contrasts(case, f"counterfactual[{idx}]", issues)
        for idx, case in enumerate(data.get("trajectories", []) or []):
            _validate_case(case, f"trajectories[{idx}]", seen, issues, required=("actions",))
            if not case.get("actions"):
                issues.append(issue("trajectory requires actions", path=f"trajectories[{idx}].actions"))
            if isinstance(case, Mapping):
                _check_trajectory_expected(case, f"trajectories[{idx}]", issues)
        return cls(raw=data, split=selected_split, issues=tuple(issues))

    def cases(self, kind: str) -> list[dict[str, Any]]:
        return list(self.raw.get(kind, []) or [])


def _select_split(raw: Mapping[str, Any], split: str) -> dict[str, Any]:
    data = dict(raw)
    declared = {
        name: data.get(name)
        for name in ("dev", "heldout", "test")
        if isinstance(data.get(name), Mapping)
    }
    if not declared:
        return data
    if split == "all":
        merged = {k: v for k, v in data.items() if k not in declared}
        for section in declared.values():
            for key, value in dict(section).items():
                if isinstance(value, list):
                    merged.setdefault(key, []).extend(value)
                else:
                    merged[key] = value
        return merged
    if split not in declared:
        raise ValueError(f"unknown calibration split {split!r}; available: {sorted(declared)}")
    return {
        key: value
        for key, value in {
            **{k: v for k, v in data.items() if k not in declared},
            **dict(declared[split]),
        }.items()
    }


def _validate_case(
    case: Any,
    path: str,
    seen: set[str],
    issues: list[ValidationIssue],
    *,
    required: tuple[str, ...],
) -> None:
    if not isinstance(case, Mapping):
        issues.append(issue("case must be a mapping", path=path))
        return
    case_id = str(case.get("id") or "")
    if not case_id:
        issues.append(issue("case missing id", path=path))
    elif case_id in seen:
        issues.append(issue(f"duplicate case id {case_id!r}", path=path))
    seen.add(case_id)
    for key in required:
        if key not in case:
            issues.append(issue(f"case missing {key}", path=f"{path}.{key}"))


# What the runner (calibration/runner.py) actually checks. Anything else in an
# expectation is reported as a warning, because the runner would ignore it and the
# case would pass without testing it.
_STEP_EXPECTED_KEYS = {"deltas", "values", "validation_error"}
_DELTA_KEYS = {"direction", "min_delta", "max_delta", "abs_max_delta"}
_DIRECTIONS = {"positive", "negative", "zero", "nonzero"}
_VALUE_KEYS = {"equals", "one_of", "min", "max", "present", "nonempty"}
_TRAJECTORY_EXPECTED_KEYS = {"final", "checkpoints"}
_CHECKPOINT_KEYS = {"step", "from", "deltas", "values"}


def _unchecked(message: str, path: str) -> ValidationIssue:
    return issue(f"{message}; the calibration runner does not check it", path=path,
                 code="unchecked_expectation", severity="warning")


def _check_step_expected(expected: Any, path: str, issues: list[ValidationIssue]) -> None:
    if not isinstance(expected, Mapping):
        return
    for key in expected:
        if key not in _STEP_EXPECTED_KEYS:
            issues.append(_unchecked(f"unknown expectation {key!r}", f"{path}.{key}"))
    _check_deltas(expected.get("deltas"), f"{path}.deltas", issues)
    _check_values(expected.get("values"), f"{path}.values", issues)


def _check_deltas(deltas: Any, path: str, issues: list[ValidationIssue]) -> None:
    if not isinstance(deltas, Mapping):
        return
    for factor, spec in deltas.items():
        if not isinstance(spec, Mapping):
            issues.append(_unchecked(f"delta expectation {spec!r} is not a mapping", f"{path}.{factor}"))
            continue
        for key in spec:
            if key not in _DELTA_KEYS:
                issues.append(_unchecked(f"unknown delta expectation {key!r}", f"{path}.{factor}.{key}"))
        direction = spec.get("direction")
        if direction is not None and direction not in _DIRECTIONS:
            issues.append(_unchecked(f"unknown direction {direction!r} (use {sorted(_DIRECTIONS)})",
                                     f"{path}.{factor}.direction"))


def _check_values(values: Any, path: str, issues: list[ValidationIssue]) -> None:
    if not isinstance(values, Mapping):
        return
    for factor, spec in values.items():
        if isinstance(spec, Mapping):
            for key in spec:
                if key not in _VALUE_KEYS:
                    issues.append(_unchecked(f"unknown value expectation {key!r}", f"{path}.{factor}.{key}"))


def _check_contrasts(case: Mapping[str, Any], path: str, issues: list[ValidationIssue]) -> None:
    names = {str(arm.get("name")) for arm in case.get("arms") or [] if isinstance(arm, Mapping)}
    for key in case:
        if key == "expected":
            issues.append(_unchecked("counterfactual cases use expected_contrast, not expected", f"{path}.expected"))
    for factor, relation in (case.get("expected_contrast") or {}).items():
        lhs, sep, rhs = str(relation).partition("_gt_")
        if not sep or lhs not in names or rhs not in names:
            issues.append(_unchecked(
                f"contrast {relation!r} must be <arm>_gt_<arm> with arm names {sorted(names)}",
                f"{path}.expected_contrast.{factor}",
            ))


def _check_trajectory_expected(case: Mapping[str, Any], path: str, issues: list[ValidationIssue]) -> None:
    expected = case.get("expected")
    if isinstance(expected, Mapping):
        for key in expected:
            if key not in _TRAJECTORY_EXPECTED_KEYS:
                issues.append(_unchecked(f"unknown trajectory expectation {key!r}", f"{path}.expected.{key}"))
        final = expected.get("final")
        if isinstance(final, Mapping):
            for key in final:
                if key not in {"deltas", "values"}:
                    issues.append(_unchecked(f"unknown final expectation {key!r}", f"{path}.expected.final.{key}"))
            _check_deltas(final.get("deltas"), f"{path}.expected.final.deltas", issues)
            _check_values(final.get("values"), f"{path}.expected.final.values", issues)
        checkpoints = list(expected.get("checkpoints") or [])
    else:
        checkpoints = []
    checkpoints += [item for item in case.get("expected_arc") or [] if isinstance(item, Mapping)]
    for cp_idx, checkpoint in enumerate(checkpoints):
        if not isinstance(checkpoint, Mapping):
            continue
        cp_path = f"{path}.checkpoints[{cp_idx}]"
        for key in checkpoint:
            if key not in _CHECKPOINT_KEYS:
                issues.append(_unchecked(f"unknown checkpoint key {key!r}", f"{cp_path}.{key}"))
        _check_deltas(checkpoint.get("deltas"), f"{cp_path}.deltas", issues)
        _check_values(checkpoint.get("values"), f"{cp_path}.values", issues)
