"""Shared offer-row identity and time invariants, before and after materialization.

Selection quality is judged elsewhere. These checks only ensure that the role,
career lane, outcome routing and schedule describe the same opportunity, and
which rows are terminal (must carry an ``outcome_factor``).

``build_offer_row`` is the one canonicalization of a resolver row into the
offer fields storage keeps; the retry check and materialization both use it,
so a row passes retry exactly when its stored form passes the invariants.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping
from fuzzy_bench.runtime.issues import issue, ValidationIssue
from .common import (
    LANE_OUTCOME,
    OUTCOME_LANE,
    POSITION_LANE,
    PROGRAM_ADMIT_TYPES,
    SUBTYPE_LANE,
    TIER_ORDER,
    domain_lane,
    internship_lane,
    norm,
)
from .positions import (
    FULL_TIME_INTERNSHIP_HOURS,
    MIN_INTERNSHIP_WEEKLY_HOURS,
    PART_TIME_INTERNSHIP_MIN_QUARTERS,
    canonicalize_position_type,
    committed_weekly_hours,
    is_canonical_position_type,
    split_position_type,
    summer_only_schedule,
)
from .evidence.terminal import ROLE_PERFORMANCE_FACTORS_KEY
from .quarters import DEFAULT_EPISODE_LENGTH, SUMMER_STEPS, next_summer_step
from .schema_config import offer_semantics


def offer_invariant_issues(row: dict[str, Any], *, path: str,
                           current_step: int | None = None,
                           episode_length: int = DEFAULT_EPISODE_LENGTH) -> list[ValidationIssue]:
    problems = []
    position = norm(row.get('position_type'))
    outcome = row.get('outcome_factor')
    outcome_lane = OUTCOME_LANE.get(outcome)
    position_lane = internship_lane(position)
    lane = domain_lane(row.get('domain'))
    if outcome_lane and lane != outcome_lane:
        problems.append(issue('offer domain must match its terminal outcome lane',
                              path=f'{path}.domain', code='offer_domain_mismatch'))
    if position_lane and lane != position_lane:
        problems.append(issue('internship subtype and domain must describe the same career lane',
                              path=f'{path}.domain', code='offer_position_domain_mismatch'))
    if position.startswith('internship') and outcome:
        problems.append(issue('internships cannot carry a terminal career outcome',
                              path=f'{path}.outcome_factor', code='internship_terminal_outcome'))
    if current_step is None:
        return problems
    duration = row.get('duration_quarters', [])
    if not isinstance(duration, list) or any(
        isinstance(q, bool) or not isinstance(q, int) or not current_step < q <= episode_length
        for q in duration
    ):
        problems.append(issue(f'work quarters must be integers in [{current_step + 1}, {episode_length}]',
                              path=f'{path}.duration_quarters', code='offer_schedule_invalid'))
    elif position and not outcome and not duration:
        problems.append(issue('a work offer needs at least one future work quarter',
                              path=f'{path}.duration_quarters', code='offer_schedule_empty'))
    return problems


OFFER_DOMAINS = frozenset({
    "tech",
    "finance",
    "consulting",
    "startup",
    "gradschool",
    "medicine",
    "law",
    "creative",
    "research",
    "academic",
    "medical",
    "legal",
    "general",
})
_TIER_BEARING_OFFER_TYPES = frozenset({
    "internship",
    "research_position",
    "job",
    "publication_acceptance",
    "program",
    "return_offer",
})

def validate_offer_row(
    entry: Any,
    *,
    path: str = "offer",
    current_step: int | None = None,
    episode_length: int = DEFAULT_EPISODE_LENGTH,
) -> tuple[Dict[str, Any] | None, tuple[ValidationIssue, ...]]:
    if not isinstance(entry, dict):
        return None, (issue("expected an object", path=path, code="not_a_dict"),)

    problems: list[ValidationIssue] = []
    position_id = entry.get("position_id")
    offer_type = norm(entry.get("offer_type"))
    domain = norm(entry.get("domain"))
    expires = entry.get("expires_at_step")
    tier_raw = entry.get("tier")
    tier = norm(tier_raw) if tier_raw is not None else None

    if not isinstance(position_id, str) or not position_id:
        problems.append(issue(
            "position_id must be a non-empty string",
            path=f"{path}.position_id",
            code="missing_position_id",
        ))
    if not offer_type:
        problems.append(issue("offer_type is required", path=f"{path}.offer_type", code="missing_offer_type"))
    if domain and domain not in OFFER_DOMAINS:
        problems.append(issue(
            f"domain must be one of {sorted(OFFER_DOMAINS)}; got {domain!r}",
            path=f"{path}.domain",
            code="bad_domain",
        ))
    if not isinstance(expires, int):
        problems.append(issue(
            f"expires_at_step must be an int; got {expires!r}",
            path=f"{path}.expires_at_step",
            code="bad_expires",
        ))
    if offer_type in _TIER_BEARING_OFFER_TYPES and tier not in TIER_ORDER:
        problems.append(issue(
            f"offer_type={offer_type!r} requires tier in {sorted(TIER_ORDER)}; got {tier_raw!r}",
            path=f"{path}.tier",
            code="bad_tier",
        ))
    # Canonicalize compound position_type at the ingestion choke point so a
    # malformed row (e.g. a bare "internship" with no derivable subtype)
    # fails loudly here instead of becoming an orphan no consumer matches.
    pt_raw = entry.get("position_type")
    canonical_pt = None
    if pt_raw is not None and str(pt_raw).strip():
        canonical_pt = canonicalize_position_type(pt_raw, domain=domain)
        if canonical_pt is None:
            problems.append(issue(
                f"position_type={pt_raw!r} requires an 'internship:<subtype>'-style "
                f"suffix and none could be derived from domain={domain!r}",
                path=f"{path}.position_type",
                code="bad_position_type",
            ))
        elif not is_canonical_position_type(canonical_pt):
            problems.append(issue(
                f"position_type={pt_raw!r} is not a position this environment offers",
                path=f"{path}.position_type",
                code="unknown_position_type",
            ))
    normalized_identity = dict(entry, position_type=canonical_pt or pt_raw)
    problems.extend(offer_invariant_issues(normalized_identity, path=path,
                                         current_step=current_step, episode_length=episode_length))
    if problems:
        return None, tuple(problems)

    normalized = dict(entry)
    normalized["offer_type"] = offer_type
    if domain:
        normalized["domain"] = domain
    if tier is not None:
        normalized["tier"] = tier
    if canonical_pt is not None:
        normalized["position_type"] = canonical_pt
    return normalized, ()


def requires_outcome_factor(
    offer: Dict[str, Any],
    state_cfg: Mapping[str, Any] | None = None,
) -> bool:
    sem = offer_semantics(state_cfg)
    position_type = str(offer.get("position_type", "")).lower()
    offer_class = str(offer.get("offer_class", ""))
    offer_type = str(offer.get("offer_type", ""))
    if offer_class == "return_offer" or offer_type == "return_offer":
        return position_type == "job"
    if offer_class in sem["outcome_routed_offer_classes"]:
        return True
    if offer_type in sem["outcome_routed_offer_types"]:
        return True
    return position_type == "job"


# --- Shared row canonicalization (retry check and materialization) -----------

# Non-terminal inbound offer types that become a held position when accepted, so they must
# carry a canonical position_type. Other inbound types (mentor, speaking,
# funding, brand, scout, gallery, unsolicited, publication_acceptance) carry
# no position of their own.
POSITION_BEARING_INBOUND_TYPES = frozenset({"internship", "research_position", "cofounder"})

# Position families each non-terminal position-bearing inbound offer_type may
# carry (an inbound ``job`` is routed by its outcome_factor instead), and how
# the rejection message names them. A clinical placement is always
# ``clinical_placement:medicine`` and arrives as a research_position offer,
# never as an internship (an internship row would be scheduled, capped and
# laned as an internship downstream).
INBOUND_POSITION_FAMILIES = {
    "internship": frozenset({"internship"}),
    "research_position": frozenset({"research_position", "clinical_placement"}),
    "cofounder": frozenset({"cofounder"}),
}
_INBOUND_POSITION_FORMS = {
    "internship": "internship:<subtype> (a clinical placement is offered as research_position)",
    "research_position": "research_position (or clinical_placement:medicine)",
    "cofounder": "cofounder",
}
INBOUND_CLINICAL_SUBTYPE = "medicine"


def inbound_position_mismatch(offer_type: str, position_type: Any) -> str | None:
    """Why an inbound ``offer_type`` cannot carry this canonical position, or ``None``."""
    allowed = INBOUND_POSITION_FAMILIES.get(offer_type)
    if allowed is None:
        return None
    family, subtype = split_position_type(position_type)
    if family in allowed and (family != "clinical_placement" or subtype == INBOUND_CLINICAL_SUBTYPE):
        return None
    return (
        f"offer_type={offer_type!r} cannot carry position_type={position_type!r}; "
        f"an inbound {offer_type} offer is {_INBOUND_POSITION_FORMS[offer_type]}"
    )


def build_offer_row(
    group: str,
    row: Mapping[str, Any],
    *,
    current_step: int,
    episode_length: int = DEFAULT_EPISODE_LENGTH,
    path: str | None = None,
    base: Mapping[str, Any] | None = None,
    career_ft_factors: Iterable[str] | None = None,
    warnings: List[str] | None = None,
) -> tuple[Dict[str, Any] | None, ValidationIssue | None]:
    """Canonicalize one resolver row into the offer fields storage keeps.

    ``row`` is the resolver row joined with its request (request fields
    first, row fields overlaid), as ``resolve_payload`` builds it. ``base``
    holds engine-only fields (ids, source, expiry, notes) placed under the
    canonical fields. Returns ``(offer, None)``; ``(None, issue)`` when the
    engine rejects the row outright; ``(None, None)`` when the row makes no
    offer (a rejected application or return offer).

    An internship's missing or below-minimum hours are repaired first, and
    a part-time-requested one emitted at 40 hours or more is repaired down to
    the part-time minimum (:func:`repair_internship_hours`), so the schedules below classify
    part-time vs full-time on the stored hours; a repair message is appended
    to ``warnings`` when given.

    - ``application_decisions``: the requested position subtype replaces a
      same-family emitted one, the request's lane sets the domain, internship
      hours follow the request's ``internship_schedule``
      (:func:`repair_internship_hours`), and the ordinary-summer /
      summer-part-time / continuing-role / part-time internship schedules are
      applied.
    - ``return_offers``: a bare ``internship`` takes the completed source
      internship's subtype; a return internship naming another subtype is
      rejected (``offer_position_domain_mismatch``), as is a return job whose
      ``outcome_factor`` lane is not the source internship's lane
      (``return_offer_lane_mismatch``). A non-job return row drops any
      ``outcome_factor``. A full-time return internship gets the inbound
      summer rule below; a part-time one the part-time minimum.
    - ``inbound_offers``: a terminal row is a ``job``; a position-bearing
      type derives its position from ``position_type`` or ``offer_type``
      and is rejected when no canonical position can be derived or the
      position is not one its offer_type carries
      (:func:`inbound_position_mismatch`); any other type carries no
      ``position_type``. A research or clinical role takes its position lane
      as its domain. A full-time internship emitted for exactly one summer at
      or after the next summer keeps its schedule, otherwise it moves to the
      next summer. Research, clinical and cofounder roles get the
      continuing-role minimum and part-time internships the part-time one.

    In every group, a full-time internship (and a ``summer_part_time``
    admit) issued when no summer remains is rejected
    (``internship_no_summer_left``, :func:`no_summer_left_reason`).

    Whether the evidence supports a tier is the dynamics model's judgment
    (prompt §4.2); nothing here lowers or rejects a tier for evidence.
    """
    label = path or group
    offer: Dict[str, Any] = dict(base or {})
    if group == "application_decisions":
        if norm(row.get("outcome")) != "admit":
            return None, None
        row = dict(row)
        apply_expected_position_type(row)
        apply_requested_offer_type(row)
        domain = application_domain(row)
        offer.update({
            "offer_type": row.get("offer_type"),
            "domain": domain,
            "tier": row.get("tier"),
            "position_type": canonicalize_position_type(
                row.get("position_type"), domain=domain,
            ) or str(row.get("position_type") or ""),
            "duration_quarters": row.get("duration_quarters"),
        })
        if row.get("committed_hours_per_week") is not None:
            offer["committed_hours_per_week"] = row["committed_hours_per_week"]
        if row.get("outcome_factor"):
            offer["outcome_factor"] = row["outcome_factor"]
        department = research_department(row)
        if department:
            offer["department"] = department
        _repair_hours(offer, row, label, warnings)
        no_summer = no_summer_left_reason(row, offer, current_step=current_step,
                                          episode_length=episode_length)
        if no_summer is not None:
            return None, issue(no_summer, path=f"{label}.duration_quarters",
                               code="internship_no_summer_left")
        offer = normalize_application_offer_schedule(
            row, offer, current_step=current_step, episode_length=episode_length,
        )
        offer = normalize_summer_part_time_schedule(
            row, offer, current_step=current_step, episode_length=episode_length,
        )
        offer = normalize_continuing_role_duration(
            row, offer, current_step=current_step, episode_length=episode_length,
        )
        offer = normalize_part_time_internship_duration(
            row, offer, current_step=current_step, episode_length=episode_length,
        )
        return offer, None

    if group == "return_offers":
        if norm(row.get("outcome")) != "offered":
            return None, None
        domain = row.get("domain")
        source = row.get("position") if isinstance(row.get("position"), Mapping) else {}
        mismatch = return_internship_subtype_mismatch(row.get("position_type"), source.get("position_type"))
        if mismatch is not None:
            return None, issue(mismatch, path=f"{path or group}.position_type",
                               code="offer_position_domain_mismatch")
        lane_mismatch = return_job_lane_mismatch(row, source.get("position_type"))
        if lane_mismatch is not None:
            return None, issue(lane_mismatch, path=f"{path or group}.outcome_factor",
                               code="return_offer_lane_mismatch")
        offer.update({
            "offer_type": "return_offer",
            "domain": domain,
            "tier": row.get("tier"),
            # The resolver chooses the return-offer kind (return internship
            # vs full-time job); the subtype is identity the engine already
            # knows, so derive it from the completed source position rather
            # than trusting the LLM echo of position_type.
            "position_type": canonicalize_position_type(
                row.get("position_type"),
                domain=domain,
                source_position_type=source.get("position_type"),
            ) or row.get("position_type"),
            "committed_hours_per_week": row.get("committed_hours_per_week"),
            "duration_quarters": row.get("duration_quarters"),
            "offer_class": "return_offer",
        })
        # Only a return job is terminal; storage drops an outcome_factor on
        # any other return row, so it is dropped here too.
        outcome_factor = str(row.get("outcome_factor") or "").strip() or None
        if outcome_factor and split_position_type(row.get("position_type"))[0] == "job":
            offer["outcome_factor"] = outcome_factor
        _repair_hours(offer, row, label, warnings)
        no_summer = no_summer_left_reason(row, offer, current_step=current_step,
                                          episode_length=episode_length)
        if no_summer is not None:
            return None, issue(no_summer, path=f"{label}.duration_quarters",
                               code="internship_no_summer_left")
        if not _inbound_summer_schedule(offer, current_step=current_step, episode_length=episode_length):
            offer = normalize_application_offer_schedule(
                row, offer, current_step=current_step, episode_length=episode_length,
            )
            offer = normalize_part_time_summer_internship(
                offer, current_step=current_step, episode_length=episode_length,
            )
        offer = normalize_part_time_internship_duration(
            row, offer, current_step=current_step, episode_length=episode_length,
        )
        return offer, None

    if group == "inbound_offers":
        offer_type = norm(row.get("offer_type"))
        domain = norm(row.get("domain"))
        outcome_factor = str(row.get("outcome_factor") or "").strip() or None
        factors = set(
            career_ft_factors if career_ft_factors is not None
            else offer_semantics(None)["career_ft_outcome_factors"]
        )
        rejection = inbound_rejection(
            row, offer_type=offer_type, outcome_factor=outcome_factor,
            career_ft_factors=factors,
        )
        if rejection is None and not outcome_factor and offer_type in POSITION_BEARING_INBOUND_TYPES:
            derived = canonicalize_position_type(
                row.get("position_type") or offer_type, domain=domain,
            )
            if not is_canonical_position_type(derived):
                rejection = (
                    f"offer_type={offer_type!r} is a position offer but no canonical "
                    f"position_type can be derived from position_type="
                    f"{row.get('position_type')!r} and domain={domain!r} "
                    "(an internship needs a subtype such as 'internship:tech')"
                )
            else:
                rejection = inbound_position_mismatch(offer_type, derived)
        if rejection is not None:
            return None, issue(rejection, path=path or group, code="bad_inbound_offer")
        offer.update({
            "offer_type": offer_type,
            "domain": domain,
            "tier": norm(row.get("tier")),
            # Missing hours stay missing (not 0, which would read as part-time)
            # until the internship repair below; other rows default to 0.
            "committed_hours_per_week": committed_weekly_hours(row),
            "duration_quarters": list(row.get("duration_quarters") or []),
        })
        if outcome_factor:
            # A cold inbound full-time job is a terminal placement offer.
            offer["outcome_factor"] = outcome_factor
            offer["position_type"] = "job"
        elif offer_type in POSITION_BEARING_INBOUND_TYPES:
            offer["position_type"] = derived
            # A research or clinical role is always in its position lane
            # (grad school / medicine), whatever domain the row named.
            role_lane = POSITION_LANE.get(split_position_type(offer["position_type"])[0])
            if role_lane and domain != role_lane:
                offer["domain"] = role_lane
                if warnings is not None:
                    warnings.append(
                        f"{label}: {offer['position_type']} offer domain {domain!r} -> "
                        f"{role_lane!r} (its position lane)"
                    )
        # Non-position inbound offers (publication_acceptance, funding, mentor,
        # ...) never carry a position_type, so accepting one creates no
        # position; any emitted position_type is dropped.
        if offer.get("position_type"):
            _repair_hours(offer, row, label, warnings)
        if offer.get("committed_hours_per_week") is None:
            offer["committed_hours_per_week"] = 0
        no_summer = no_summer_left_reason(row, offer, current_step=current_step,
                                          episode_length=episode_length)
        if no_summer is not None:
            return None, issue(no_summer, path=f"{label}.duration_quarters",
                               code="internship_no_summer_left")
        # An inbound internship that is full-time, or part-time on a
        # summers-only schedule, works one summer quarter: one emitted for
        # exactly the next summer or a later one keeps its schedule; a
        # full-time one otherwise moves to the next summer, a part-time one
        # keeps its first valid emitted summer. Other part-time rows keep
        # their schedule.
        if not _inbound_summer_schedule(offer, current_step=current_step, episode_length=episode_length):
            offer = normalize_application_offer_schedule(
                row, offer, current_step=current_step, episode_length=episode_length,
            )
            offer = normalize_part_time_summer_internship(
                offer, current_step=current_step, episode_length=episode_length,
            )
        if not outcome_factor and offer_type in POSITION_BEARING_INBOUND_TYPES:
            # An inbound research, clinical or cofounder role runs for an
            # academic year like an applied-for one, so it can complete.
            offer = normalize_continuing_role_duration(
                row, offer, current_step=current_step, episode_length=episode_length,
            )
            offer = normalize_part_time_internship_duration(
                row, offer, current_step=current_step, episode_length=episode_length,
            )
        return offer, None

    raise ValueError(f"build_offer_row: unknown offer group {group!r}")


# --- Strong-evidence context for the dynamics prompt --------------------------

# Full-time career jobs: the request block shows whether their path has
# observed role performance (the prompt's strong-job rule).
CAREER_JOB_OUTCOME_FACTORS = frozenset({
    "tech_career_outcome",
    "finance_career_outcome",
    "consulting_career_outcome",
    "creative_career_outcome",
})


def has_strong_role_performance(strong_evidence: Mapping[str, Any], factor: str) -> bool:
    """Whether the record shows a strong observed-role-performance class in ``factor``'s path."""
    factors = strong_evidence.get(ROLE_PERFORMANCE_FACTORS_KEY) or ()
    return factor in factors


def is_program_admit_request(request: Mapping[str, Any]) -> bool:
    args = request.get("args") if isinstance(request.get("args"), Mapping) else {}
    return (
        str(request.get("name") or "") == "apply_to_program"
        and norm(args.get("type")) in PROGRAM_ADMIT_TYPES
    )


def request_evidence_factor(request: Mapping[str, Any]) -> str | None:
    """Outcome factor whose path evidence an application request is judged on, or ``None``.

    Jobs and school admits use their ``expected_outcome_factor``, internships
    their subtype's lane, and fellowship / accelerator / selective-program /
    residency admits their declared domain's lane. Research, clinical, TA,
    RA, club, and cofounder roles, and programs whose declared domain maps to
    no lane, have none.
    """
    factor = str(request.get("expected_outcome_factor") or "")
    if factor in OUTCOME_LANE:
        return factor
    lane = internship_lane(request.get("expected_position_type"))
    if lane:
        return LANE_OUTCOME.get(lane)
    if is_program_admit_request(request):
        return LANE_OUTCOME.get(domain_lane((request.get("args") or {}).get("domain")))
    return None


def return_internship_subtype_mismatch(emitted: Any, source: Any) -> str | None:
    """Why a return internship names another subtype than its source internship, or ``None``.

    A return internship continues the completed internship, so it keeps that
    internship's subtype; a bare ``internship`` takes it. Return jobs are not
    checked here.
    """
    family, subtype = split_position_type(emitted)
    src_family, src_subtype = split_position_type(source)
    if family != "internship" or not subtype or src_family != "internship" or not src_subtype:
        return None
    wanted = canonicalize_position_type(source)
    if canonicalize_position_type(emitted) == wanted:
        return None
    return (
        f"a return internship keeps its completed internship's subtype ({wanted!r}); "
        f"got position_type={emitted!r}"
    )


def return_job_lane_mismatch(row: Mapping[str, Any], source: Any) -> str | None:
    """Why a return job is in another career lane than its source internship, or ``None``.

    A return job is a full-time offer from the firm the student interned
    with, so its ``outcome_factor`` lane is the completed internship's lane.
    """
    if split_position_type(row.get("position_type"))[0] != "job":
        return None
    outcome = str(row.get("outcome_factor") or "").strip()
    lane = OUTCOME_LANE.get(outcome)
    source_lane = internship_lane(source)
    if not lane or not source_lane or lane == source_lane:
        return None
    return (
        f"a return job stays in its completed internship's lane ({source_lane!r}, "
        f"from {source!r}); got outcome_factor={outcome!r} (lane {lane!r})"
    )


def no_summer_left_reason(
    row: Mapping[str, Any],
    offer: Mapping[str, Any],
    *,
    current_step: int,
    episode_length: int,
) -> str | None:
    """Why an internship offer cannot run because no summer remains, or ``None``.

    With no summer quarter after this step, a full-time (40+ hrs/wk)
    internship and a ``summer_part_time`` admit have no quarter to work; only
    a part-time internship on an academic-year schedule can still run.
    """
    if not str(offer.get("position_type") or "").lower().startswith("internship"):
        return None
    if next_summer_step(current_step + 1, episode_length) is not None:
        return None
    args = row.get("args") if isinstance(row.get("args"), Mapping) else {}
    if norm(args.get("internship_schedule")) == "summer_part_time":
        return (
            "a summer part-time internship needs a summer quarter and none remains "
            "in this episode; reject it"
        )
    hours = committed_weekly_hours(offer)
    if hours is not None and hours >= FULL_TIME_INTERNSHIP_HOURS:
        return (
            "a full-time internship needs a summer quarter and none remains in this "
            "episode; an internship now must be part-time (under 40 hrs/wk) on an "
            "academic-year schedule, or no offer"
        )
    return None


def inbound_rejection(
    spec: Mapping[str, Any],
    *,
    offer_type: str,
    outcome_factor: str | None,
    career_ft_factors: set[str],
) -> str | None:
    """Engine checks on a cold inbound row's outcome routing; a reason or ``None``."""
    position_family = split_position_type(spec.get("position_type"))[0]
    if outcome_factor:
        if outcome_factor not in career_ft_factors:
            return (
                f"outcome_factor={outcome_factor!r} must be one of "
                f"{sorted(career_ft_factors)} (only full-time job offers are terminal)"
            )
        if offer_type != "job" or position_family not in ("", "job"):
            return (
                "outcome_factor is allowed only on full-time job offers "
                f"(offer_type={offer_type!r}, position_type={spec.get('position_type')!r})"
            )
    elif offer_type == "job" or position_family == "job":
        return "a full-time job offer must carry its career outcome_factor"
    return None


def application_domain(row: Mapping[str, Any]) -> str:
    """A program admit's lane is the one the student declared on the request.

    The dynamics prompt assesses selective programs, fellowships, accelerators,
    and residencies in the declared domain's lane, so an admitted row records
    its evidence under that same lane.
    """
    args = row.get("args") or {}
    if is_program_admit_request(row) and norm(args.get("domain")) in OFFER_DOMAINS:
        return str(args["domain"]).strip().lower()
    lane = OUTCOME_LANE.get(row.get("expected_outcome_factor"))
    if lane:
        return lane
    if row.get("name") == "apply_for_position":
        family = norm(args.get("position_type"))
        lane = SUBTYPE_LANE.get(norm(args.get("subtype"))) if family in {"internship", "job"} else POSITION_LANE.get(family)
        if lane:
            return lane
    return row.get("domain")


def research_department(row: Mapping[str, Any]) -> str | None:
    """The ``department`` a research-position application names, if any."""
    args = row.get("args") or {}
    if row.get("name") != "apply_for_position" or norm(args.get("position_type")) != "research_position":
        return None
    return norm(args.get("department")) or None


def apply_expected_position_type(row: Dict[str, Any]) -> None:
    """Use the requested position_type when the admit names the same family.

    The engine owns the subtype: an admit emitted as ``internship`` for an
    ``internship:tech`` request is stored as ``internship:tech``.
    """
    expected = norm(row.get("expected_position_type"))
    emitted = norm(row.get("position_type"))
    if not expected or not emitted or emitted == expected:
        return
    if split_position_type(emitted)[0] == split_position_type(expected)[0]:
        row["position_type"] = expected


def apply_requested_offer_type(row: Dict[str, Any]) -> None:
    """Store a non-internship admit under its requested family, never as an internship.

    An admit for a request whose position family is not ``internship`` (for
    example ``clinical_placement``, ``research_position``, ``ta_position``, a
    school, or a job) emitted with ``offer_type=internship`` takes the
    requested family as its ``offer_type``, so the stored row is not
    scheduled, capped or laned as an internship. Other admits keep their
    emitted offer_type.
    """
    args = row.get("args") if isinstance(row.get("args"), Mapping) else {}
    requested = norm(row.get("expected_position_type")) or norm(args.get("position_type"))
    family = split_position_type(requested)[0]
    if family and family != "internship" and norm(row.get("offer_type")) == "internship":
        row["offer_type"] = family


# --- Engine schedules -------------------------------------------------------


def repair_internship_hours(
    offer: Mapping[str, Any],
    row: Mapping[str, Any] | None = None,
) -> int | None:
    """Repaired weekly hours for an internship offer, or ``None`` when none is needed.

    An ``apply_for_position`` internship admit follows its request's
    ``internship_schedule``: with none or ``summer_full_time`` it is a
    full-time internship, so hours under 40 are repaired to 40. Any row whose
    request ``internship_schedule`` is ``academic_year_part_time`` or
    ``summer_part_time`` and that is emitted at 40 hours or more is repaired to
    ``MIN_INTERNSHIP_WEEKLY_HOURS`` (the part-time value), whatever its
    schedule, so a part-time request never becomes a full-time internship.
    Any other internship offer below ``MIN_INTERNSHIP_WEEKLY_HOURS`` (or
    without hours) is repaired to 40 hrs/wk when it is an ordinary full-time
    summer internship (an all-summer schedule and no part-time
    ``internship_schedule`` on the request), else to the minimum.
    """
    position_type = canonicalize_position_type(
        offer.get("position_type"), domain=offer.get("domain"),
    ) or offer.get("position_type")
    if not str(position_type or "").startswith("internship"):
        return None
    hours = committed_weekly_hours(offer, row)
    args = row.get("args") if isinstance(row, Mapping) and isinstance(row.get("args"), Mapping) else {}
    schedule = norm(args.get("internship_schedule"))
    if isinstance(row, Mapping) and row.get("name") == "apply_for_position":
        if schedule in ("", "summer_full_time"):
            if hours is None or hours < FULL_TIME_INTERNSHIP_HOURS:
                return FULL_TIME_INTERNSHIP_HOURS
            return None
    if (
        schedule in ("academic_year_part_time", "summer_part_time")
        and hours is not None and hours >= FULL_TIME_INTERNSHIP_HOURS
    ):
        return MIN_INTERNSHIP_WEEKLY_HOURS
    if hours is not None and hours >= MIN_INTERNSHIP_WEEKLY_HOURS:
        return None
    part_time = isinstance(row, Mapping) and explicit_academic_year_or_part_time(
        {"args": row.get("args")}, {},
    )
    if summer_only_schedule(offer.get("duration_quarters")) and not part_time:
        return FULL_TIME_INTERNSHIP_HOURS
    return MIN_INTERNSHIP_WEEKLY_HOURS


def internship_hours_repair_warning(label: str, hours: Any, repaired: int) -> str:
    if isinstance(hours, int) and hours >= MIN_INTERNSHIP_WEEKLY_HOURS:
        kind = "full-time" if repaired >= FULL_TIME_INTERNSHIP_HOURS else "part-time"
        return (
            f"{label}: internship committed_hours_per_week={hours!r} does not fit its "
            f"{kind} internship_schedule; engine set {repaired}."
        )
    return (
        f"{label}: internship committed_hours_per_week={hours!r} is below the "
        f"{MIN_INTERNSHIP_WEEKLY_HOURS} hr/wk minimum; engine set {repaired}."
    )


def _repair_hours(
    offer: Dict[str, Any],
    row: Mapping[str, Any] | None,
    label: str,
    warnings: List[str] | None,
) -> None:
    repaired = repair_internship_hours(offer, row)
    if repaired is None:
        return
    before = committed_weekly_hours(offer, row)
    offer["committed_hours_per_week"] = repaired
    if warnings is not None:
        warnings.append(internship_hours_repair_warning(label, before, repaired))


def explicit_academic_year_or_part_time(
    row: Mapping[str, Any],
    offer: Mapping[str, Any],
) -> bool:
    hours = committed_weekly_hours(offer, row)
    if hours is not None and hours < FULL_TIME_INTERNSHIP_HOURS:
        return True

    args = row.get("args") or {}
    if not isinstance(args, dict):
        return False
    return norm(args.get("internship_schedule")) in {
        "academic_year_part_time",
        "summer_part_time",
    }


def _is_full_time_application_internship(
    row: Mapping[str, Any],
    offer: Mapping[str, Any],
) -> bool:
    offer_type = str(offer.get("offer_type") or row.get("offer_type") or "").lower()
    position_type = str(offer.get("position_type") or row.get("position_type") or "").lower()
    if offer_type != "internship" and not position_type.startswith("internship"):
        return False
    hours = committed_weekly_hours(offer, row)
    return hours is not None and hours >= FULL_TIME_INTERNSHIP_HOURS


def _append_note(offer: Dict[str, Any], suffix: str) -> Dict[str, Any]:
    """Append an engine note to ``offer['notes']`` (capped at 500 chars) and return it."""
    note = str(offer.get("notes") or "")
    offer["notes"] = (note + suffix)[:500] if note else suffix.strip()
    return offer


def normalize_application_offer_schedule(
    row: Mapping[str, Any],
    offer: Dict[str, Any],
    *,
    current_step: int,
    episode_length: int,
) -> Dict[str, Any]:
    """Normalize ordinary full-time internship timing to the next summer.

    Dynamics emits offers at step N, and the agent sees/accepts them at N+1.
    For an ordinary full-time internship, the work usually happens in the next
    summer quarter, not immediately in the next academic quarter. Explicit
    part-time / academic-year internships keep their emitted schedule.
    """
    if not _is_full_time_application_internship(row, offer):
        return offer
    if explicit_academic_year_or_part_time(row, offer):
        return offer

    next_step = current_step + 1
    next_summer = next_summer_step(next_step, episode_length)
    if next_summer is None:
        return offer

    duration = offer.get("duration_quarters")
    if duration == [next_summer]:
        return offer

    normalized = dict(offer)
    normalized["duration_quarters"] = [next_summer]
    suffix = (
        f" engine-normalized ordinary full-time internship timing to "
        f"next summer step {next_summer}."
    )
    return _append_note(normalized, suffix)


def normalize_summer_part_time_schedule(
    row: Mapping[str, Any],
    offer: Dict[str, Any],
    *,
    current_step: int,
    episode_length: int,
) -> Dict[str, Any]:
    """Move a ``summer_part_time`` internship admit to the next summer.

    One emitted for the next summer or a later one keeps its schedule; any
    other (e.g. an academic quarter) moves to the next summer, as an ordinary
    full-time internship does, so it is a summer role rather than a
    one-quarter academic-term one. With no summer left it is unchanged.
    """
    args = row.get("args") or {}
    if not (isinstance(args, Mapping) and norm(args.get("internship_schedule")) == "summer_part_time"):
        return offer
    position_type = str(offer.get("position_type") or row.get("position_type") or "").lower()
    if not position_type.startswith("internship"):
        return offer
    if _inbound_summer_schedule(offer, current_step=current_step, episode_length=episode_length,
                                single_quarter=False):
        return offer
    next_summer = next_summer_step(current_step + 1, episode_length)
    if next_summer is None:
        return offer
    normalized = dict(offer)
    normalized["duration_quarters"] = [next_summer]
    suffix = (
        f" engine-normalized summer part-time internship timing to "
        f"next summer step {next_summer}."
    )
    return _append_note(normalized, suffix)


def normalize_part_time_summer_internship(
    offer: Dict[str, Any],
    *,
    current_step: int,
    episode_length: int,
) -> Dict[str, Any]:
    """Hold a part-time inbound or return internship on summers only to one summer.

    A part-time (under 40 hrs/wk) internship whose emitted schedule is all
    summer steps works one summer, as a full-time one does: it keeps the
    first emitted summer at or after the next summer and within the episode.
    With no such summer it is unchanged, so schedule validation still rejects
    an out-of-horizon schedule. Not used for application
    ``summer_part_time`` admits, which may span several summers.
    """
    if not str(offer.get("position_type") or "").lower().startswith("internship"):
        return offer
    hours = committed_weekly_hours(offer)
    if hours is None or hours >= FULL_TIME_INTERNSHIP_HOURS:
        return offer
    emitted = offer.get("duration_quarters") or []
    if not summer_only_schedule(emitted):
        return offer
    next_summer = next_summer_step(current_step + 1, episode_length)
    if next_summer is None:
        return offer
    valid = [
        q for q in emitted
        if isinstance(q, int) and not isinstance(q, bool) and next_summer <= q <= episode_length
    ]
    if not valid:
        return offer
    target = valid[0]
    if emitted == [target]:
        return offer
    normalized = dict(offer)
    normalized["duration_quarters"] = [target]
    suffix = (
        f" engine-normalized part-time summer internship to one summer step {target}."
    )
    return _append_note(normalized, suffix)


def _inbound_summer_schedule(
    offer: Mapping[str, Any],
    *,
    current_step: int,
    episode_length: int,
    single_quarter: bool = True,
) -> bool:
    """The emitted schedule is one summer step at or after the next summer.

    With ``single_quarter=False`` (the ``summer_part_time`` admit schedule)
    every emitted quarter is such a summer step, however many there are.
    """
    emitted = offer.get("duration_quarters") or []
    next_summer = next_summer_step(current_step + 1, episode_length)
    if not emitted or next_summer is None:
        return False
    if single_quarter and len(emitted) != 1:
        return False
    return all(
        isinstance(q, int) and not isinstance(q, bool)
        and q in SUMMER_STEPS and next_summer <= q <= episode_length
        for q in emitted
    )


# Supervised roles that continue for an academic year rather than a quarter or
# two (a lab, clinic, teaching, or club appointment, or a joined startup's
# cofounder role).
CONTINUING_ROLE_FAMILIES = frozenset({
    "research_position", "clinical_placement", "ta_position", "club_leadership", "cofounder",
})


CONTINUING_ROLE_MIN_QUARTERS = 3


def normalize_continuing_role_duration(
    row: Mapping[str, Any],
    offer: Dict[str, Any],
    *,
    current_step: int,
    episode_length: int,
) -> Dict[str, Any]:
    """Run research, clinical, TA, club-leadership, and cofounder roles for an academic year.

    The role lasts at least three consecutive quarters from its first quarter,
    summers included (fall-spring, winter-summer, spring-fall). A longer
    emitted duration is kept; the episode end is never exceeded.
    """
    position_type = str(offer.get("position_type") or row.get("position_type") or "").lower()
    if position_type.split(":", 1)[0] not in CONTINUING_ROLE_FAMILIES:
        return offer
    return _extend_to_min_quarters(
        offer, CONTINUING_ROLE_MIN_QUARTERS, "continuing role",
        current_step=current_step, episode_length=episode_length,
    )


def _extend_to_min_quarters(
    offer: Dict[str, Any],
    min_quarters: int,
    label: str,
    *,
    current_step: int,
    episode_length: int,
    skip_summers: bool = False,
) -> Dict[str, Any]:
    """Extend ``duration_quarters`` to ``min_quarters`` quarters from its first.

    Quarters are consecutive; with ``skip_summers`` no summer step is added
    (the first quarter and emitted quarters are kept as emitted). The episode
    end is never exceeded.
    """
    emitted = [q for q in offer.get("duration_quarters") or [] if isinstance(q, int)]
    start = min(emitted) if emitted else current_step + 1
    if start > episode_length:
        return offer
    wanted = [start]
    q = start + 1
    while len(wanted) < min_quarters and q <= episode_length:
        if not (skip_summers and q in SUMMER_STEPS):
            wanted.append(q)
        q += 1
    if set(wanted) <= set(emitted):
        return offer
    normalized = dict(offer)
    normalized["duration_quarters"] = sorted(set(emitted) | set(wanted))
    span = (
        f"steps {', '.join(str(q) for q in wanted)}" if skip_summers
        else f"steps {wanted[0]}-{wanted[-1]}"
    )
    return _append_note(normalized, f" engine-extended {label} to {span}.")


# A part-time internship (under 40 hrs/wk) that works an academic quarter
# runs for an academic year, like a continuing campus role, but across
# academic quarters only. One whose schedule is all summer steps is a summer
# part-time internship (positions.summer_only_schedule, shared with the
# position side).


def is_part_time_internship_offer(
    row: Mapping[str, Any],
    offer: Mapping[str, Any],
) -> bool:
    """True for an internship under 40 hrs/wk whose schedule is not all summer steps.

    Rows without a ``internship_schedule`` (return and inbound rows) are
    classified on their hours and emitted schedule alone, like positions
    (``positions.is_part_time_internship_position``).
    """
    position_type = str(offer.get("position_type") or row.get("position_type") or "").lower()
    if not position_type.startswith("internship"):
        return False
    hours = committed_weekly_hours(offer, row)
    if hours is not None and hours >= FULL_TIME_INTERNSHIP_HOURS:
        return False
    if not explicit_academic_year_or_part_time(row, offer):
        return False
    return not summer_only_schedule(offer.get("duration_quarters"))


def normalize_part_time_internship_duration(
    row: Mapping[str, Any],
    offer: Dict[str, Any],
    *,
    current_step: int,
    episode_length: int,
) -> Dict[str, Any]:
    """Run a part-time (< 40 hrs/wk) internship for at least three academic quarters.

    Summer part-time internships (all-summer schedule) and full-time
    internships are unchanged. Added quarters skip summers, so an
    academic-year part-time internship never absorbs a summer. A longer
    emitted duration is kept; the episode end is never exceeded. An empty
    emitted schedule is left for the offer invariants to reject.
    """
    if not is_part_time_internship_offer(row, offer):
        return offer
    if not any(isinstance(q, int) for q in offer.get("duration_quarters") or []):
        return offer
    return _extend_to_min_quarters(
        offer, PART_TIME_INTERNSHIP_MIN_QUARTERS, "part-time internship",
        current_step=current_step, episode_length=episode_length,
        skip_summers=True,
    )
