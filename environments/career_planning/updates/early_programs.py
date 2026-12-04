"""Early-career selective programs: first- and second-year eligibility and timing.

``apply_to_program(cohort=early_career)`` marks programs open only to first-
and second-year students (sophomore feeders, early-insight programs, early
research or health-professions pipelines). The engine enforces who can apply
and when the program runs; the dynamics model judges admission on potential.
"""

from __future__ import annotations

from typing import Any, Dict, List

from fuzzy_bench.runtime.issues import ValidationIssue, issue

from .common import norm, structural_args, tier_rank


EARLY_CAREER = "early_career"
# Freshman fall (1) through sophomore spring (7).
EARLY_CAREER_LAST_APPLY_STEP = 7
# The program must run by sophomore summer.
EARLY_CAREER_LAST_RUN_STEP = 8
EARLY_CAREER_MAX_TIER = "solid"
EARLY_CAREER_PROGRAM_TYPES = frozenset({"selective_program"})


def is_early_career(args: Any) -> bool:
    return isinstance(args, dict) and norm(args.get("cohort")) == EARLY_CAREER


def validate_early_career_programs(action: Dict[str, Any], step: int, errors: List[str]) -> None:
    """Early-career applications: selective programs only, by sophomore spring, at most solid tier."""
    for args in structural_args(action, "apply_to_program"):
        if not is_early_career(args):
            continue
        label = f"apply_to_program(type={args.get('type')}, cohort=early_career)"
        if norm(args.get("type")) not in EARLY_CAREER_PROGRAM_TYPES:
            errors.append(f"{label}: cohort=early_career applies only to type=selective_program.")
        if int(step) > EARLY_CAREER_LAST_APPLY_STEP:
            errors.append(
                f"{label}: early-career programs accept first- and second-year students only "
                f"(steps 1-{EARLY_CAREER_LAST_APPLY_STEP}). Current step: {step}."
            )
        tier = norm(args.get("program_tier"))
        if tier_rank(tier) > tier_rank(EARLY_CAREER_MAX_TIER):
            errors.append(f"{label}: early-career programs are at most `{EARLY_CAREER_MAX_TIER}` tier.")


def _early_requests(requests: Dict[str, List[Dict[str, Any]]]) -> Dict[Any, Dict[str, Any]]:
    return {
        item.get("action_index"): item
        for item in requests.get("applications") or []
        if isinstance(item, dict) and item.get("name") == "apply_to_program" and is_early_career(item.get("args"))
    }


def _late_quarters(row: Dict[str, Any]) -> List[Any]:
    quarters = row.get("duration_quarters")
    if not isinstance(quarters, list):
        return []
    return [q for q in quarters if isinstance(q, int) and q > EARLY_CAREER_LAST_RUN_STEP]


def early_career_timing_issues(
    parsed: Dict[str, List[Dict[str, Any]]],
    requests: Dict[str, List[Dict[str, Any]]],
) -> List[ValidationIssue]:
    """An early-career admit must run by sophomore summer (retried once, then repaired)."""
    early = _early_requests(requests)
    issues: List[ValidationIssue] = []
    for idx, row in enumerate(parsed.get("application_decisions") or []):
        if not isinstance(row, dict) or row.get("action_index") not in early or norm(row.get("outcome")) != "admit":
            continue
        late = _late_quarters(row)
        if late:
            issues.append(issue(
                f"early-career program admits must run by step {EARLY_CAREER_LAST_RUN_STEP} "
                f"(sophomore summer); got duration_quarters {row.get('duration_quarters')!r}",
                path=f"application_decisions[{idx}].duration_quarters",
                code="early_program_after_sophomore_summer",
            ))
    return issues


def clip_early_career_durations(
    resolved: Dict[str, List[Dict[str, Any]]],
    requests: Dict[str, List[Dict[str, Any]]],
) -> List[str]:
    """Drop quarters after sophomore summer from early-career admits that survived the retry."""
    early = _early_requests(requests)
    warnings: List[str] = []
    for idx, row in enumerate(resolved.get("application_decisions") or []):
        if not isinstance(row, dict) or row.get("action_index") not in early or norm(row.get("outcome")) != "admit":
            continue
        late = _late_quarters(row)
        if late:
            row["duration_quarters"] = [q for q in row["duration_quarters"] if q not in late]
            warnings.append(
                f"early_program_clip: application_decisions[{idx}] dropped quarters {late} "
                f"after step {EARLY_CAREER_LAST_RUN_STEP}"
            )
            if not row["duration_quarters"]:
                reason = (
                    "engine rejected early-career program admit: no eligible quarter remains "
                    f"by step {EARLY_CAREER_LAST_RUN_STEP} (sophomore summer)"
                )
                row["outcome"] = "rejected"
                row["reason"] = reason
                warnings.append(f"early_program_clip: application_decisions[{idx}] {reason}")
    return warnings
