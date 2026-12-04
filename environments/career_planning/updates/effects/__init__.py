"""Apply validated resolution payloads to durable career-planning state.

Each resolution array has its own module; ``positions`` and
``offer_consistency`` hold the position lifecycle and the offer/event
reconciliation that run around them.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from fuzzy_bench.runtime.issues import ValidationIssue

from ..positions import position_type_invariant_warnings
from ._meta import record_events
from .applications import apply_applications
from .evaluations import apply_competitions, apply_evaluations
from .offers import apply_inbound, apply_return_offers

logger = logging.getLogger(__name__)


def apply_resolution_effects(
    env: Any,
    transition: Any,
    resolved_payload: Dict[str, List[Dict[str, Any]]],
) -> tuple[ValidationIssue, ...]:
    """Materialize resolved payload rows into durable state factors.

    Offer buffers and accomplishments are engine-owned (``dynamics:
    postprocess``), so every row added here is built from the resolver arrays.
    """
    all_issues: list[ValidationIssue] = []
    all_issues.extend(apply_applications(
        env,
        transition,
        resolved_payload.get("application_decisions") or [],
    ))
    all_issues.extend(apply_competitions(
        env,
        transition,
        resolved_payload.get("competition_results") or [],
    ))
    all_issues.extend(apply_evaluations(
        env,
        transition,
        resolved_payload.get("evaluations") or [],
    ))
    all_issues.extend(apply_inbound(
        env,
        transition,
        resolved_payload.get("inbound_offers") or [],
    ))
    all_issues.extend(apply_return_offers(
        env,
        transition,
        resolved_payload.get("return_offers") or [],
        env.step_count + 1,
    ))
    pt_warnings = position_type_invariant_warnings(env.state)
    record_events(transition, warnings=pt_warnings)
    if pt_warnings:
        for warning in pt_warnings:
            logger.warning("career-planning state effects: %s", warning)
    for item in all_issues:
        logger.warning("career-planning state effects: %s", item)
    return tuple(all_issues)

