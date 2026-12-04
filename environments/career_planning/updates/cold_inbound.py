"""Sample unsolicited opportunity arrivals from recorded public evidence."""

from __future__ import annotations
from typing import Any, Dict
from .common import domain_lane, norm, to_float


VISIBLE_PROOF_TIERS = frozenset({
    "solid", "strong", "exceptional", "national", "international", "olympiad",
})


MAX_COUNTED_PROOF = 4


PROOF_WEIGHT = 0.06


VISIBILITY_WEIGHT = 0.15


ACCESS_WEIGHT = 0.10


MAX_INBOUND_PROBABILITY = 0.30


def proof_source_key(item: Dict[str, Any]) -> tuple:
    """One proof source: a project, a held position, or else an evaluator.

    Project-linked rows share their ``project_id``; position rows (an admit
    and its completion) share their ``position_id``; other rows share the
    evaluator that judged them: kind of row, producing action, type, and lane.
    """
    project_id = str(item.get("project_id") or "").strip()
    if project_id:
        return ("project", project_id)
    position_id = str(item.get("position_id") or "").strip()
    if position_id:
        return ("position", position_id)
    return (
        "evaluator",
        norm(item.get("asset_type")),
        norm(item.get("source_action")),
        norm(item.get("competition_type") or item.get("subtype") or item.get("work_type")),
        domain_lane(item.get("domain")),
    )


def visible_proof_count(state: Dict[str, Any]) -> int:
    """Count distinct sources of lane-mapped solid-or-better proof, capped.

    Repeated rows from one project, position, or evaluator count once
    (:func:`proof_source_key`). Self-reported ``independent_work`` rows and
    ``general`` / lane-less rows never count.
    """
    sources: set[tuple] = set()
    for item in state.get("accomplishments") or []:
        if not isinstance(item, dict) or domain_lane(item.get("domain")) is None:
            continue
        if norm(item.get("source_action")) == "independent_work":
            continue
        if norm(item.get("tier")) in VISIBLE_PROOF_TIERS:
            sources.add(proof_source_key(item))
    return min(len(sources), MAX_COUNTED_PROOF)


def cold_inbound_probability(state: Dict[str, Any], step: int, episode_length: int) -> float:
    """Chance that an unsolicited opportunity reaches the student this quarter.

    Zero without any solid-or-better recorded proof, and zero on the first and
    last quarters.
    """
    if step < 2 or step >= episode_length:
        return 0.0
    proof = visible_proof_count(state)
    if proof == 0:
        return 0.0
    access = max(
        to_float(state.get("industry_network")),
        to_float(state.get("faculty_relationship")),
    )
    probability = (
        PROOF_WEIGHT * proof
        + VISIBILITY_WEIGHT * to_float(state.get("public_visibility"))
        + ACCESS_WEIGHT * access
    )
    return min(MAX_INBOUND_PROBABILITY, probability)


def draw_cold_inbound(state: Dict[str, Any], step: int, episode_length: int, rng: Any) -> bool:
    probability = cold_inbound_probability(state, step, episode_length)
    if probability <= 0.0:
        return False
    return rng.random() < probability
