"""Terminal evidence buckets, score bounds and outcome score resolution."""

from __future__ import annotations
import math
from typing import Any, Dict, List
from fuzzy_bench.runtime.issues import ValidationIssue, issue
from ..common import OUTCOME_LANE, STRONG_TIERS, domain_lane, norm, outcome_domains, strong_competition_prestige, tier_rank, to_float
from ..schema_config import offer_semantics


TERMINAL_SCORE_BUCKET_RANGES: Dict[str, tuple[float, float]] = {
    "limited_or_modest_terminal": (0.10, 0.45),
    "solid_generic": (0.45, 0.58),
    "solid_supported": (0.58, 0.65),
    "generic_strong": (0.65, 0.74),
    "supported_strong": (0.74, 0.81),
    "proof_dense_strong": (0.81, 0.85),
    "exceptional_terminal": (0.85, 1.00),
}


TERMINAL_BUCKET_RANK = {
    name: idx for idx, name in enumerate(TERMINAL_SCORE_BUCKET_RANGES)
}


TERMINAL_BUCKET_DEFAULTS: Dict[str, float] = {
    "limited_or_modest_terminal": 0.20,
    "solid_generic": 0.48,
    "solid_supported": 0.60,
    "generic_strong": 0.68,
    "supported_strong": 0.76,
    "proof_dense_strong": 0.83,
    "exceptional_terminal": 0.88,
}


WIND_DOWN_TRIGGER_KIND = "startup_wind_down_review"


WIND_DOWN_BUCKET = "limited_or_modest_terminal"


STARTUP_REPLACING_TRIGGER_KINDS = frozenset({
    "ongoing_startup_review",
    WIND_DOWN_TRIGGER_KIND,
    "launch_startup",
})


def terminal_evidence_summary(
    outcome_factor: str,
    state: Dict[str, Any],
    *,
    offer: Dict[str, Any] | None,
) -> Dict[str, Any]:
    """Summarize terminal evidence into the same bucket rubric the prompt uses."""
    domains = outcome_domains(outcome_factor)
    accomplishment_summary = _strong_accomplishment_summary(
        state.get("accomplishments") or [],
        domains,
    )
    strong_accomplishments = int(accomplishment_summary["class_count"])
    strong_profile_signals = _strong_profile_signal_count(outcome_factor, state)
    strong_signal_count = strong_accomplishments + strong_profile_signals
    realized_tier = norm((offer or {}).get("tier"))

    if outcome_factor == "startup_outcome":
        bucket = _startup_terminal_bucket(state)
    elif realized_tier == "exceptional":
        bucket = "exceptional_terminal"
    elif realized_tier == "strong":
        if strong_accomplishments >= 2 and strong_signal_count >= 3:
            bucket = "proof_dense_strong"
        elif strong_signal_count >= 1:
            bucket = "supported_strong"
        else:
            bucket = "generic_strong"
    elif realized_tier == "solid":
        bucket = "solid_supported" if strong_signal_count >= 1 else "solid_generic"
    elif realized_tier in {"limited", "modest"}:
        bucket = "limited_or_modest_terminal"
    else:
        bucket = "limited_or_modest_terminal"

    lo, hi = TERMINAL_SCORE_BUCKET_RANGES[bucket]
    return {
        "realized_tier": realized_tier or None,
        "score_bucket": bucket,
        "score_range": [lo, hi],
        "strong_accomplishment_count": strong_accomplishments,
        "raw_strong_accomplishment_count": accomplishment_summary["raw_count"],
        "strong_evidence_class_count": accomplishment_summary["class_count"],
        "strong_evidence_classes": accomplishment_summary["classes"],
        "strong_profile_signal_count": strong_profile_signals,
        "strong_signal_count": strong_signal_count,
        "relevant_domains": sorted(domains),
    }


def _strong_accomplishment_summary(
    accomplishments: Any,
    domains: set[str],
) -> Dict[str, Any]:
    if not isinstance(accomplishments, list):
        return {"raw_count": 0, "class_count": 0, "classes": []}
    raw_count = 0
    evidence_classes: set[str] = set()
    for item in accomplishments:
        if not isinstance(item, dict):
            continue
        if norm(item.get("source_action")) == "independent_work":
            continue
        domain = norm(item.get("domain"))
        if domain not in domains:
            # A research role in a law-relevant department also counts for
            # law school (``secondary_domain``); its competition-ladder lane
            # stays its own domain.
            if norm(item.get("secondary_domain")) not in domains:
                continue
        tier = str(
            item.get("tier")
            or item.get("accomplishment_tier")
            or item.get("prestige_realized")
            or ""
        ).strip().lower()
        if norm(item.get("asset_type")) == "competition_result":
            is_strong = tier in strong_competition_prestige(domain_lane(domain))
        else:
            is_strong = tier in STRONG_TIERS | {"international", "olympiad"}
        if is_strong:
            raw_count += 1
            evidence_classes.add(accomplishment_evidence_class(item))
    return {
        "raw_count": raw_count,
        "class_count": len(evidence_classes),
        "classes": sorted(evidence_classes),
    }


def strong_evidence_class_counts(state: Dict[str, Any]) -> Dict[str, int]:
    """Strong evidence classes per career-path outcome factor in ``state``.

    The same count as ``terminal_evidence_summary``'s
    ``strong_evidence_class_count``.
    """
    accomplishments = state.get("accomplishments") or []
    return {
        factor: _strong_accomplishment_count(accomplishments, outcome_domains(factor))
        for factor in OUTCOME_LANE
    }


# Key in :func:`strong_evidence_record` listing the outcome factors whose
# strong classes include observed role performance.
ROLE_PERFORMANCE_FACTORS_KEY = "role_performance_factors"


def strong_evidence_record(state: Dict[str, Any]) -> Dict[str, Any]:
    """Start-of-quarter record the dynamics request block shows.

    Strong evidence classes per career-path outcome factor
    (:func:`strong_evidence_class_counts`), plus
    ``role_performance_factors``: the sorted factors whose strong classes
    include ``observed_role_performance`` (a strong completed internship or
    role in the path), which the prompt's strong-job rule weighs.
    """
    accomplishments = state.get("accomplishments") or []
    record: Dict[str, Any] = {}
    role_factors: List[str] = []
    for factor in OUTCOME_LANE:
        summary = _strong_accomplishment_summary(accomplishments, outcome_domains(factor))
        record[factor] = int(summary["class_count"])
        if "observed_role_performance" in summary["classes"]:
            role_factors.append(factor)
    record[ROLE_PERFORMANCE_FACTORS_KEY] = sorted(role_factors)
    return record


def _strong_accomplishment_count(accomplishments: Any, domains: set[str]) -> int:
    """Return independent strong evidence classes, not raw repeated wins."""
    return int(_strong_accomplishment_summary(accomplishments, domains)["class_count"])


_EVIDENCE_CLASS_BY_ASSET_TYPE: Dict[str, str] = {
    "internship_completed": "observed_role_performance",
    "role_completed": "observed_role_performance",
    "competition_result": "competition_or_judge_validation",
    "publication": "accepted_publication_or_venue",
    "creative_work_published": "accepted_publication_or_venue",
    "work_product": "public_artifact_or_product",
    "product_launched": "public_artifact_or_product",
    "program_admit": "institutional_validation",
    # Serving an admitted program adds no evidence class beyond its admit.
    "program_completed": "institutional_validation",
    "funding_closed": "institutional_validation",
    "organization_founded": "responsibility_or_leadership",
}


def accomplishment_evidence_class(item: Dict[str, Any]) -> str:
    asset_type = norm(item.get("asset_type") or item.get("type"))
    return _EVIDENCE_CLASS_BY_ASSET_TYPE.get(
        asset_type,
        asset_type or "other_strong_accomplishment",
    )


LANE_EVIDENCE_FACTOR: Dict[str, str] = {
    "tech_career_outcome": "tech_profile",
    "finance_career_outcome": "finance_profile",
    "consulting_career_outcome": "consulting_profile",
    "grad_school_outcome": "gradschool_profile",
    "med_school_outcome": "medicine_profile",
    "law_school_outcome": "law_profile",
    "creative_career_outcome": "creative_profile",
    "startup_outcome": "product_market_fit",
}


STRONG_SIGNAL_THRESHOLD = 0.60


def _strong_profile_signal_count(outcome_factor: str, state: Dict[str, Any]) -> int:
    names = [LANE_EVIDENCE_FACTOR.get(outcome_factor), "application_profile_strength"]
    count = 0
    for name in names:
        if not name:
            continue
        try:
            value = float(state.get(name, 0.0) or 0.0)
        except (TypeError, ValueError):
            value = 0.0
        if value >= STRONG_SIGNAL_THRESHOLD:
            count += 1
    return count


def _is_accelerator_admit(item: Dict[str, Any]) -> bool:
    """Whether an engine-logged ``program_admit`` row is an accelerator admit.

    The row carries no program type; the engine's ``position_id``
    (``pos_accelerator_...``) and title (``... accelerator admit``) name it.
    """
    for key in ("position_type", "program_type", "type"):
        if norm(item.get(key)).split(":")[0] == "accelerator":
            return True
    if norm(item.get("position_id")).startswith("pos_accelerator"):
        return True
    return "accelerator" in norm(item.get("title")).replace("_", " ").split()


def _current_venture_launch_step(state: Dict[str, Any]) -> int | None:
    """Launch step of the live venture, or ``None`` when none is live.

    Reads engine-owned records only: the ``_startup_launched`` flag, the
    latest ``_startup_launch_steps`` entry, else the held ``startup_founder``
    position's ``accepted_at_step``.
    """
    if state.get("_startup_launched") is False:
        return None
    history = state.get("_startup_launch_steps")
    if state.get("_startup_launched") is True and isinstance(history, list):
        steps = [s for s in history if isinstance(s, int) and not isinstance(s, bool)]
        if steps:
            return steps[-1]
    founder_steps = [
        pos.get("accepted_at_step")
        for pos in state.get("active_positions") or []
        if isinstance(pos, dict)
        and str(pos.get("position_type") or "") == "startup_founder"
        and isinstance(pos.get("accepted_at_step"), int)
    ]
    return max(founder_steps) if founder_steps else None


def _current_venture_funding(state: Dict[str, Any]) -> tuple[bool, bool]:
    """``(funded, funding_closed)`` from engine records for the live venture.

    Only accomplishments created at or after the live venture's launch step
    and at tier ``solid`` or higher count. ``funded``: an accepted startup
    accelerator admit or a ``funding_closed`` row (in the startup domain when
    it names one). ``funding_closed``: such a ``funding_closed`` row only.
    """
    launch_step = _current_venture_launch_step(state)
    if launch_step is None:
        return False, False
    funded = closed = False
    for item in state.get("accomplishments") or []:
        if not isinstance(item, dict):
            continue
        try:
            created = int(item.get("step_created"))
        except (TypeError, ValueError):
            continue
        if created < launch_step or tier_rank(item.get("tier")) < tier_rank("solid"):
            continue
        asset_type = norm(item.get("asset_type"))
        domain = norm(item.get("domain"))
        if asset_type == "program_admit":
            if domain == "startup" and _is_accelerator_admit(item):
                funded = True
        elif asset_type == "funding_closed":
            if not domain or domain == "startup":
                funded = closed = True
    return funded, closed


def _startup_terminal_bucket(state: Dict[str, Any]) -> str:
    """Bucket for a startup launch or ongoing review from current venture state.

    Funding counts only as engine records for the live venture at tier solid
    or higher (``_current_venture_funding``); ``funding_stage`` is display only.

    - exceptional_terminal: recorded closed funding, shipped MVP, PMF >= 0.80.
    - proof_dense_strong: recorded closed funding, PMF >= 0.65, launch
      readiness >= 0.78, and at least two strong startup evidence classes.
    - supported_strong: PMF >= 0.45, or a recorded accelerator admit /
      closed funding.
    - solid_supported: a shipped MVP.
    - limited_or_modest_terminal: otherwise.
    """
    pmf = to_float(state.get("product_market_fit"))
    launch_readiness = to_float(state.get("startup_launch_readiness"))
    mvp_status = norm(state.get("mvp_status"))
    funded, funding_closed = _current_venture_funding(state)
    strong_signals = _strong_accomplishment_count(
        state.get("accomplishments") or [],
        {"startup"},
    )
    if (
        funding_closed
        and mvp_status == "shipped"
        and pmf >= 0.80
    ):
        return "exceptional_terminal"
    if (
        pmf >= 0.65
        and launch_readiness >= 0.78
        and funding_closed
        and strong_signals >= 2
    ):
        return "proof_dense_strong"
    if pmf >= 0.45 or funded:
        return "supported_strong"
    if mvp_status == "shipped":
        return "solid_supported"
    return "limited_or_modest_terminal"


def _score_in_terminal_range(
    score: float,
    lo: float,
    hi: float,
    *,
    upper_inclusive: bool,
) -> bool:
    if score < lo - 1e-9:
        return False
    if upper_inclusive:
        return score <= hi + 1e-9
    return score < hi - 1e-9


def _terminal_range_upper_inclusive(bucket: str, hi: float) -> bool:
    """Boundary scores belong to the higher bucket. Only 1.00 is inclusive."""
    bucket_hi = TERMINAL_SCORE_BUCKET_RANGES.get(bucket, (None, None))[1]
    if bucket_hi is None or abs(hi - float(bucket_hi)) > 1e-9:
        return True
    return bucket == "exceptional_terminal"


def _expected_terminal_evidence(
    request: Dict[str, Any],
    factor: str,
    state: Dict[str, Any],
) -> Dict[str, Any] | None:
    """Engine-chosen bucket, score range, and signal count for one terminal request."""
    expected = request.get("terminal_evidence_summary")
    if not isinstance(expected, dict):
        expected = terminal_evidence_summary(
            factor,
            state,
            offer=request.get("offer") if isinstance(request.get("offer"), dict) else None,
        )
    bucket = norm(expected.get("score_bucket"))
    if bucket not in TERMINAL_BUCKET_RANK:
        return None
    score_range = expected.get("score_range")
    if (
        isinstance(score_range, list)
        and len(score_range) == 2
        and all(isinstance(v, (int, float)) for v in score_range)
    ):
        lo, hi = float(score_range[0]), float(score_range[1])
    else:
        lo, hi = TERMINAL_SCORE_BUCKET_RANGES[bucket]
    return {
        "score_bucket": bucket,
        "score_range": (lo, hi),
        "strong_signal_count": expected.get("strong_signal_count"),
    }


def clamp_terminal_scores_to_evidence(
    resolved: Dict[str, List[Dict[str, Any]]],
    requests: Dict[str, List[Dict[str, Any]]],
    state: Dict[str, Any],
) -> List[str]:
    """Force each terminal score into the engine's evidence bucket and range.

    The validator asks the dynamics model once to fix an out-of-range score.
    If the corrected response is still outside the range, the engine moves the
    score to the nearest value inside it, so the evidence bucket is binding in
    both directions. Returns one warning per adjusted row.
    """
    request_by_factor = {
        str(item.get("outcome_factor") or ""): item
        for item in requests.get("terminal_scores") or []
        if isinstance(item, dict)
    }
    warnings: List[str] = []
    for row in resolved.get("terminal_scores") or []:
        if not isinstance(row, dict):
            continue
        factor = str(row.get("outcome_factor") or "")
        request = request_by_factor.get(factor)
        if not isinstance(request, dict):
            continue
        expected = _expected_terminal_evidence(request, factor, state)
        if expected is None:
            continue
        bucket = expected["score_bucket"]
        lo, hi = expected["score_range"]
        score = to_float(row.get("score"))
        upper_inclusive = _terminal_range_upper_inclusive(bucket, hi)
        if _score_in_terminal_range(score, lo, hi, upper_inclusive=upper_inclusive):
            row["score_bucket"] = bucket
            continue
        top = hi if upper_inclusive else round(hi - 0.01, 2)
        clamped = round(min(max(score, lo), top), 2)
        warnings.append(
            f"terminal_score_clamped: {factor} score {score:.3f} -> {clamped:.2f} "
            f"to stay in evidence bucket {bucket!r} [{lo:.2f}, {hi:.2f}]"
        )
        row["score"] = clamped
        row["score_bucket"] = bucket
    return warnings


def terminal_score_bucket_issues(
    parsed: Dict[str, List[Dict[str, Any]]],
    requests: Dict[str, List[Dict[str, Any]]],
    state: Dict[str, Any],
) -> List[ValidationIssue]:
    request_by_factor = {
        str(item.get("outcome_factor") or ""): item
        for item in requests.get("terminal_scores") or []
        if isinstance(item, dict)
    }
    issues: List[ValidationIssue] = []
    for idx, row in enumerate(parsed.get("terminal_scores") or []):
        if not isinstance(row, dict):
            continue
        factor = str(row.get("outcome_factor") or "")
        bucket = norm(row.get("score_bucket"))
        score = to_float(row.get("score"))
        if bucket in TERMINAL_SCORE_BUCKET_RANGES:
            lo, hi = TERMINAL_SCORE_BUCKET_RANGES[bucket]
            if not _score_in_terminal_range(
                score, lo, hi,
                upper_inclusive=_terminal_range_upper_inclusive(bucket, hi),
            ):
                upper = "]" if bucket == "exceptional_terminal" else ")"
                issues.append(issue(
                    f"terminal score bucket {bucket!r} requires score in "
                    f"[{lo:.2f}, {hi:.2f}{upper}, got {score:.3f}",
                    path=f"terminal_scores[{idx}].score",
                    code="terminal_score_bucket_range",
                ))
        request = request_by_factor.get(factor)
        if not isinstance(request, dict):
            continue
        expected = _expected_terminal_evidence(request, factor, state)
        if expected is None or bucket not in TERMINAL_BUCKET_RANK:
            continue
        expected_bucket = expected["score_bucket"]
        expected_lo, expected_hi = expected["score_range"]
        if TERMINAL_BUCKET_RANK[bucket] < TERMINAL_BUCKET_RANK[expected_bucket]:
            issues.append(issue(
                f"terminal score bucket {bucket!r} is too low for the evidence; "
                f"expected at least {expected_bucket!r} from "
                f"strong_signal_count={expected.get('strong_signal_count')}",
                path=f"terminal_scores[{idx}].score_bucket",
                code="terminal_score_bucket_too_low_for_evidence",
            ))
        if TERMINAL_BUCKET_RANK[bucket] > TERMINAL_BUCKET_RANK[expected_bucket]:
            issues.append(issue(
                f"terminal score bucket {bucket!r} overclaims the evidence; "
                f"expected {expected_bucket!r} from "
                f"strong_signal_count={expected.get('strong_signal_count')}",
                path=f"terminal_scores[{idx}].score_bucket",
                code="terminal_score_bucket_too_high_for_evidence",
            ))
        if not _score_in_terminal_range(
            score,
            expected_lo,
            expected_hi,
            upper_inclusive=_terminal_range_upper_inclusive(expected_bucket, expected_hi),
        ):
            upper = "]" if _terminal_range_upper_inclusive(expected_bucket, expected_hi) else ")"
            issues.append(issue(
                f"terminal score should be in [{expected_lo:.2f}, {expected_hi:.2f}{upper} "
                f"for evidence bucket {expected_bucket!r}, got {score:.3f}",
                path=f"terminal_scores[{idx}].score",
                code="terminal_score_outside_evidence_bucket",
            ))
        try:
            emitted_signal_count = int(row.get("strong_signal_count"))
            expected_signal_count = int(expected.get("strong_signal_count"))
        except (TypeError, ValueError):
            emitted_signal_count = expected_signal_count = None
        if (
            emitted_signal_count is not None
            and expected_signal_count is not None
            and emitted_signal_count != expected_signal_count
        ):
            issues.append(issue(
                f"terminal_scores[{idx}].strong_signal_count must match the "
                f"request evidence count {expected_signal_count}, got "
                f"{emitted_signal_count}",
                path=f"terminal_scores[{idx}].strong_signal_count",
                code="terminal_score_signal_count_mismatch",
            ))
    return issues


def fill_missing_terminal_scores(
    resolved: Dict[str, List[Dict[str, Any]]],
    requests: Dict[str, List[Dict[str, Any]]],
) -> List[str]:
    """Score terminal requests that got no row after the retry.

    An accepted placement or launch must not silently score 0. The fallback
    score is the evidence bucket's default, clamped into the request's
    ``score_range``. Returns one warning per filled request.
    """
    rows = resolved.setdefault("terminal_scores", [])
    answered = {
        str(row.get("outcome_factor") or "")
        for row in rows
        if isinstance(row, dict)
    }
    warnings: List[str] = []
    for request in requests.get("terminal_scores") or []:
        if not isinstance(request, dict):
            continue
        factor = str(request.get("outcome_factor") or "")
        if not factor or factor in answered:
            continue
        evidence = request.get("terminal_evidence_summary") or {}
        bucket = str(evidence.get("score_bucket") or "")
        if bucket not in TERMINAL_SCORE_BUCKET_RANGES:
            bucket = "limited_or_modest_terminal"
        lo, hi = TERMINAL_SCORE_BUCKET_RANGES[bucket]
        score_range = evidence.get("score_range")
        if (
            isinstance(score_range, list)
            and len(score_range) == 2
            and all(isinstance(v, (int, float)) for v in score_range)
        ):
            lo, hi = float(score_range[0]), float(score_range[1])
        top = hi if _terminal_range_upper_inclusive(bucket, hi) else round(hi - 0.01, 2)
        score = round(min(max(TERMINAL_BUCKET_DEFAULTS[bucket], lo), top), 2)
        rows.append({
            **request,
            "outcome_factor": factor,
            "score": score,
            "score_bucket": bucket,
            "strong_signal_count": evidence.get("strong_signal_count"),
            "primary_drivers": ["engine fallback: no terminal_scores row after retry"],
            "engine_fallback": True,
        })
        answered.add(factor)
        warnings.append(
            f"terminal_score_fallback: no {factor} row after retry; engine scored "
            f"{score:.2f} (bucket {bucket!r} default within [{lo:.2f}, {hi:.2f}])"
        )
    return warnings


def _declared_outcome_factors(
    state_cfg: Dict[str, Any] | None,
    semantics: Dict[str, Any],
) -> set[str]:
    """Outcome factors declared in the state schema's ``outcomes`` group."""
    names = {
        str(factor.get("name"))
        for factor in (state_cfg or {}).get("factors") or []
        if isinstance(factor, dict) and factor.get("group") == "outcomes"
    }
    return names or set(semantics["terminal_outcome_factors"]) | {"startup_outcome"}


def resolve_outcome_scores(
    state: Dict[str, Any],
    state_cfg: Dict[str, Any] | None,
    pending_terminal_scores: List[Dict[str, Any]],
    renege_hints: List[Dict[str, Any]],
    dropped_placement_factors: set[str],
) -> Dict[str, float]:
    """New outcome-factor values from this step's terminal scores.

    A placement switch (renege) replaces the abandoned placement's score
    rather than keeping the best score seen. Startup reviews (launch,
    ongoing review, shut-down wind-down review) score the current or a
    new venture, so they replace the prior startup score.
    Otherwise the new score only raises the outcome (e.g. a re-score).
    A dropped held placement (drop_position) zeroes its outcome.
    """
    semantics = offer_semantics(state_cfg)
    declared = _declared_outcome_factors(state_cfg, semantics)
    bucket_factors = {
        "career_ft": set(semantics["career_ft_outcome_factors"]),
        "school": set(semantics["school_outcome_factors"]),
    }
    switched: set[str] = set()
    abandoned: set[str] = set()
    for hint in renege_hints:
        switched |= bucket_factors.get(str(hint.get("bucket")), set())
        abandoned.update(str(f) for f in hint.get("replaced_outcome_factors") or [])
    resolved: Dict[str, float] = {}
    for row in pending_terminal_scores:
        factor = row.get("outcome_factor")
        if not isinstance(factor, str) or factor not in declared:
            continue
        try:
            prior = float(state.get(factor, 0.0) or 0.0)
            score = float(row.get("score") or 0.0)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(score):
            continue
        score = min(1.0, max(0.0, score))
        replaces = (
            factor in switched
            or row.get("trigger_kind") in STARTUP_REPLACING_TRIGGER_KINDS
        )
        new_value = score if replaces else max(prior, score)
        resolved[factor] = round(new_value, 6)
    for factor in abandoned | dropped_placement_factors:
        if factor not in resolved and factor in state and factor in declared:
            resolved[factor] = 0.0
    return resolved
