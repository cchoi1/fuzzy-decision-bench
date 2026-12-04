"""Generic LLM-as-judge adapter for calibration cases."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Mapping, Sequence

from fuzzy_bench.runtime.output_contract import extract_json_object
from fuzzy_bench.llm import create_llm_client

_SYSTEM = """\
You judge whether one decision-environment calibration result is semantically plausible.
Return JSON only with:
{"passed": bool, "severity": "none|minor|major", "issues": [str], "rationale": str}
Judge the environment dynamics, not the policy quality. Prefer concrete causal failures.
Use the factor context as calibration guidance, not as a rigid lookup table.
"""

_KIND_INSTRUCTIONS = {
    "counterfactual": (
        "Focus on whether the two arms diverge in the intended direction, whether "
        "the contrast is large enough to matter, and whether either arm has "
        "spurious side effects."
    ),
    "trajectory": (
        "Focus on temporal coherence: checkpoint degradation or improvement, "
        "compounding effects, action sensitivity, and endpoint realism."
    ),
}


def judge_calibration_result(
    result: dict[str, Any],
    *,
    model: str | None = None,
    models: Sequence[str] | None = None,
    client: Any | None = None,
    judge_clients: Mapping[str, Any] | None = None,
    state_cfg: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Annotate each case with one or more judge ratings.

    ``model`` is kept for backward compatibility. Prefer ``models`` for a panel.
    When multiple models are used, ``case["judge"]`` is the majority aggregate
    and ``case["judges"]`` stores per-model ratings.
    """
    judge_models = list(models or ([model] if model else []))
    if not judge_models:
        raise ValueError("judge_calibration_result requires model or models")
    clients_by_model = {
        judge_model: (
            judge_clients[judge_model] if judge_clients is not None and judge_model in judge_clients
            else client if client is not None and len(judge_models) == 1
            else create_llm_client(model=judge_model, temperature=0.0)
        )
        for judge_model in judge_models
    }

    judged_cases = 0
    passed_cases = 0
    for case in result.get("cases") or []:
        payload = _case_payload(case, state_cfg=state_cfg)
        ratings = []
        for judge_model in judge_models:
            response = clients_by_model[judge_model].chat([
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": json.dumps(payload, indent=2, default=str)},
            ])
            parsed = extract_json_object(response.content)
            ratings.append({
                "model": judge_model,
                "passed": bool(parsed.get("passed", False)),
                "severity": str(parsed.get("severity") or "major"),
                "issues": list(parsed.get("issues") or []),
                "rationale": str(parsed.get("rationale") or ""),
            })
        aggregate = _aggregate_ratings(ratings)
        case["judges"] = ratings
        case["judge"] = aggregate
        judged_cases += 1
        passed_cases += int(bool(aggregate.get("passed")))
    result.setdefault("summary", {})["judged"] = judged_cases
    result["summary"]["judge_passed"] = passed_cases
    result["summary"]["judge_models"] = judge_models
    return result


def _aggregate_ratings(ratings: list[dict[str, Any]]) -> dict[str, Any]:
    passed_votes = sum(1 for item in ratings if item.get("passed"))
    severities = [str(item.get("severity") or "none") for item in ratings]
    severity_order = {"none": 0, "minor": 1, "major": 2}
    issues = []
    for item in ratings:
        issues.extend(str(issue) for issue in item.get("issues") or [])
    issue_counts = Counter(issues)
    return {
        "model": "panel:" + ",".join(str(item.get("model")) for item in ratings),
        "passed": passed_votes >= ((len(ratings) // 2) + 1),
        "severity": max(severities, key=lambda value: severity_order.get(value, 2), default="none"),
        "issues": [issue for issue, _ in issue_counts.most_common(8)],
        "rationale": " | ".join(
            str(item.get("rationale") or "").strip()
            for item in ratings
            if item.get("rationale")
        )[:2000],
        "votes_passed": passed_votes,
        "votes_total": len(ratings),
    }


def _case_payload(
    case: Mapping[str, Any],
    *,
    state_cfg: Mapping[str, Any] | None,
) -> dict[str, Any]:
    keep = {
        "id",
        "kind",
        "purpose",
        "before",
        "action",
        "after",
        "arms",
        "initial_state",
        "steps",
        "expected",
        "expected_arc",
        "expected_contrast",
        "checks",
        "preflight",
    }
    payload = {key: value for key, value in case.items() if key in keep}
    payload["judge_instructions"] = _KIND_INSTRUCTIONS.get(
        str(case.get("kind") or ""),
        "Focus on causal direction, magnitude, missing factors, spurious factors, and audit consistency.",
    )
    payload["factor_context"] = _factor_context(
        state_cfg,
        _relevant_factors(case),
    )
    return payload


def _relevant_factors(case: Mapping[str, Any]) -> list[str]:
    factors: set[str] = set()
    for check in (case.get("checks") or {}):
        factors.add(str(check).split(":", 1)[0].split(".", 1)[-1])
    for item in _walk_expected(case.get("expected") or {}):
        factors.add(item)
    factors.update((case.get("expected_contrast") or {}).keys())
    factors.update(_numeric_delta_factors(case.get("before") or {}, case.get("after") or {}))
    for arm in case.get("arms") or []:
        factors.update(_numeric_delta_factors(case.get("before") or {}, arm.get("after") or {}))
    previous = case.get("initial_state") or {}
    for step in case.get("steps") or []:
        after = step.get("after") or step.get("next_state") or {}
        factors.update(_numeric_delta_factors(previous, after))
        previous = after
    return sorted(f for f in factors if f)


def _walk_expected(value: Any) -> set[str]:
    factors: set[str] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key in {"deltas", "values"} and isinstance(child, Mapping):
                factors.update(str(factor) for factor in child)
            else:
                factors.update(_walk_expected(child))
    elif isinstance(value, list):
        for item in value:
            factors.update(_walk_expected(item))
    return factors


def _numeric_delta_factors(before: Mapping[str, Any], after: Mapping[str, Any]) -> set[str]:
    factors = set()
    for key, value in after.items():
        old = before.get(key)
        if (
            isinstance(old, (int, float))
            and not isinstance(old, bool)
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and abs(float(value) - float(old)) > 1e-9
        ):
            factors.add(str(key))
    return factors


def _factor_context(
    state_cfg: Mapping[str, Any] | None,
    factors: Sequence[str],
) -> dict[str, Any]:
    if not state_cfg:
        return {}
    by_name = {}
    for factor in state_cfg.get("factors", []) or []:
        if not isinstance(factor, Mapping):
            continue
        factor_id = str(factor.get("id") or factor.get("name") or "")
        factor_name = str(factor.get("name") or factor_id)
        for key in {factor_id, factor_name}:
            if key:
                by_name[key] = factor
    context = {}
    for name in factors[:24]:
        raw = by_name.get(name)
        if not raw:
            continue
        context[name] = {
            "type": raw.get("type"),
            "range": raw.get("range"),
            "values": raw.get("values"),
            "group": raw.get("group"),
            "description": raw.get("description", "")[:500],
            "calibration": _compact_calibration(raw),
        }
    return context


def _compact_calibration(raw: Mapping[str, Any]) -> Any:
    calibration = (
        raw.get("calibration")
        or raw.get("proficiency_calibration")
        or raw.get("anchors")
        or raw.get("rubric")
    )
    if isinstance(calibration, list):
        return [
            (
                f"{item[0]}: {item[1]}" if isinstance(item, list) and len(item) >= 2
                else str(item)
            )[:240]
            for item in calibration[:8]
        ]
    if isinstance(calibration, Mapping):
        return {
            str(key): str(value)[:240]
            for key, value in list(calibration.items())[:8]
        }
    return calibration
