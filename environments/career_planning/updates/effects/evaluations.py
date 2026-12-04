"""Materialize resolved competition and evaluation rows (events, accomplishments, test scores)."""

from __future__ import annotations

import math
from typing import Any, Dict, List

from fuzzy_bench.runtime.issues import ValidationIssue, issue

from ..common import list_bucket, norm
from ..evidence.rows import (
    DIRECT_RELEASE_TIER,
    append_direct_accomplishment,
    append_publication_result_accomplishment,
)
from ..schema_config import action_resolution_specs
from ._meta import (
    drop_resolver_events,
    record_events,
    rejected_event,
    rejected_row_event,
    store_meta,
    transition_meta,
)


def apply_competitions(
    env: Any,
    transition: Any,
    resolved: List[Dict[str, Any]],
) -> tuple[ValidationIssue, ...]:
    if not resolved:
        return ()

    meta = transition_meta(transition)
    drop_resolver_events(meta, {"enter_competition"})

    for row in resolved:
        outcome = str(row.get("outcome") or "").lower()
        if outcome != "offered":
            meta["selection_events"].append(rejected_event(
                "enter_competition",
                row.get("reason", "") or "resolver gate failed",
                action_index=row.get("action_index"),
            ))
            continue
        meta["selection_events"].append({
            "action": "enter_competition",
            "action_index": row.get("action_index"),
            "outcome": outcome,
            "reason": (
                row.get("reason", "")
                or f"resolver placement at prestige={row.get('prestige_realized')}"
            ),
            "prestige_realized": row.get("prestige_realized"),
        })

    store_meta(transition, meta)
    return ()


_DIRECT_ONLY_EVALUATIONS = frozenset({
    "take_standardized_test",
    "launch_startup",
    "found_organization",
    "form_team",
})


def apply_evaluations(
    env: Any,
    transition: Any,
    resolved: List[Dict[str, Any]],
) -> tuple[ValidationIssue, ...]:
    if not resolved:
        return ()

    state = env.state
    current_step = env.step_count + 1
    issues: list[ValidationIssue] = []
    eval_actions = {
        name
        for name, spec in action_resolution_specs(getattr(env, "action_cfg", None)).items()
        if spec.get("group") == "evaluations"
    }
    invariant_warnings: List[str] = []

    meta = transition_meta(transition)
    invariant_warnings.extend(
        f"resolver invariant: dropped phantom selection_event "
        f"(action={event.get('action')!r}, outcome={event.get('outcome')!r})."
        for event in drop_resolver_events(meta, eval_actions)
    )

    new_events: List[Dict[str, Any]] = []
    for row in resolved:
        outcome = str(row.get("outcome") or "").lower()
        action_name = row.get("name", "")
        tier = row.get("tier")
        if outcome == "offered" and action_name in _DIRECT_ONLY_EVALUATIONS:
            invariant_warnings.append(
                f"resolver invariant: coerced {action_name} outcome 'offered' to "
                "'direct'; only publish and submit_creative_work can be offered."
            )
            outcome = "direct"
            row["outcome"] = "direct"
        if (
            outcome == "offered"
            and action_name == "publish"
            and norm((row.get("args") or {}).get("review_process")) == "self_published"
        ):
            invariant_warnings.append(
                "resolver invariant: coerced publish(review_process=self_published) "
                "outcome 'offered' to 'direct'; self-published work has no "
                "external selection."
            )
            outcome = "direct"
            row["outcome"] = "direct"

        if outcome == "rejected":
            new_events.append(rejected_row_event(row, row.get("reason", "") or "resolver gate failed"))
            continue

        if action_name in ("launch_startup", "found_organization") and outcome == "direct":
            issues.extend(append_direct_accomplishment(state, action_name, row, current_step))
            new_events.append({
                "action": action_name,
                "action_index": row.get("action_index"),
                "outcome": "direct",
                "tier": tier,
                "reason": row.get("reason", "") or f"resolver direct at tier={tier}",
            })
            continue

        if action_name == "form_team":
            new_events.append({
                "action": action_name,
                "action_index": row.get("action_index"),
                "outcome": outcome,
                "tier": tier,
                "reason": row.get("reason", "") or f"resolver outcome={outcome}",
            })
            continue

        if action_name == "take_standardized_test":
            score_row = _test_score_row(row, current_step)
            if score_row is None:
                issues.append(issue(
                    "missing required test-score fields (test_type/score/tier_label) "
                    f"for action={action_name}",
                    path="evaluations.test_score",
                    code="bad_test_score",
                ))
                new_events.append(rejected_row_event(row, "engine could not build test_score row"))
                continue
            list_bucket(state, "standardized_test_scores").append(score_row)
            new_events.append({
                "action": action_name,
                "action_index": row.get("action_index"),
                "outcome": "direct",
                "tier": tier,
                "reason": row.get("reason", "") or f"resolver scored at tier={tier}",
            })
            continue

        if action_name in ("publish", "submit_creative_work") and outcome == "offered":
            issues.extend(
                append_publication_result_accomplishment(
                    state,
                    action_name,
                    row,
                    current_step,
                )
            )
            new_events.append({
                "action": action_name,
                "action_index": row.get("action_index"),
                "outcome": "offered",
                "tier": tier,
                "reason": row.get("reason", "") or f"resolver acceptance at tier={tier}",
            })
            continue

        if outcome == "direct":
            # A direct publish / creative result is an unselected release: the
            # engine records it as a limited public artifact (work_product).
            new_events.append({
                "action": action_name,
                "action_index": row.get("action_index"),
                "outcome": "direct",
                "tier": DIRECT_RELEASE_TIER if tier else tier,
                "reason": row.get("reason", "") or "resolver direct release (recorded at tier=limited)",
            })
            continue

    store_meta(transition, meta)
    record_events(transition, new_events, invariant_warnings)
    return tuple(issues)


# Canonical casing of take_standardized_test.type (action.yaml enum).
_CANONICAL_TEST_TYPES = {
    name.lower(): name
    for name in (
        "MCAT", "LSAT", "GRE", "GMAT", "FSOT", "patent_bar",
        "language_proficiency", "CFA_L1", "CFA_L2",
        "EMT_certification", "CNA_certification",
    )
}


_TEST_TIERS = frozenset({"pass", "mid", "top", "exceptional"})


def canonical_test_type(value: Any) -> str:
    raw = str(value or "").strip()
    return _CANONICAL_TEST_TYPES.get(raw.lower(), raw)


def _test_score_row(row: Dict[str, Any], current_step: int) -> Dict[str, Any] | None:
    args = row.get("args") or {}
    test_type = canonical_test_type(args.get("type"))
    tier = norm(row.get("tier"))
    tier_label = row.get("tier_label")
    if (
        not test_type
        or tier not in _TEST_TIERS
        or not isinstance(tier_label, str)
        or not tier_label.strip()
    ):
        return None
    score_row = {
        "test_type": test_type,
        "score": _finite_or_none(row.get("score")),
        "percentile": _finite_or_none(row.get("percentile")),
        "tier": tier,
        "tier_label": tier_label.strip(),
        "step_taken": current_step,
    }
    if test_type == "language_proficiency":
        score_row["language"] = args.get("language")
    return score_row


def _finite_or_none(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None
