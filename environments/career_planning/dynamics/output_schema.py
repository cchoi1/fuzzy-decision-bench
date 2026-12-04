"""Dynamics-LLM output: the declarative unified-response contract and JSON schema.

Used as ``response_format`` (OpenAI Responses API ``text.format`` /
chat-completions ``response_format``). Engine-side validation still enforces
semantic policy; this schema covers structure and types only.

Pragmatic strict=false design:
- Top-level keys (tier_reasoning / what_happened / etc.) are required and typed.
- ``state_deltas`` is an open-ended object of ordinary mutable factors. Offer
  rows are never emitted there: the engine builds every offer from the
  resolution arrays generated from the output contract.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

from fuzzy_bench.runtime.output_contract import OutputContract
from fuzzy_bench.runtime.issues import ValidationIssue

logger = logging.getLogger(__name__)

OUTPUT_CONTRACT = OutputContract.from_path(
    Path(__file__).parents[1] / "output_contract.yaml"
)

UnifiedResponse = dict[str, list[dict[str, Any]]]


def normalize_unified_response_payload(
    payload: dict[str, Any] | None,
    *,
    log_prefix: str = "unified parse",
) -> UnifiedResponse:
    result = OUTPUT_CONTRACT.normalize_payload(payload)
    _log_issues(result.issues, log_prefix)
    return result.payload


def _log_issues(issues: tuple[ValidationIssue, ...], log_prefix: str) -> None:
    for item in issues:
        logger.warning("%s: %s", log_prefix, item)


_SELECTION_EVENT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string"},
        "outcome": {"type": "string", "enum": ["rejected", "offered", "direct"]},
        "reason": {"type": "string"},
        "position_id": {"type": "string"},
    },
    "required": ["action", "outcome", "reason"],
}


_STATE_DELTAS_SCHEMA: Dict[str, Any] = {"type": "object"}


DYNAMICS_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "tier_reasoning": {"type": "string"},
        "what_happened": {"type": "string"},
        "factor_by_factor": {"type": "string"},
        "selection_events": {
            "type": "array",
            "items": _SELECTION_EVENT_SCHEMA,
            "maxItems": 0,
        },
        "changed_factors": {"type": "array", "items": {"type": "string"}},
        "state_deltas": _STATE_DELTAS_SCHEMA,
        # Required arrays generated from the same declarative contract used
        # by runtime validation.
        **OUTPUT_CONTRACT.response_properties(),
    },
    "required": [
        "tier_reasoning", "what_happened", "factor_by_factor",
        "selection_events", "changed_factors", "state_deltas",
        *OUTPUT_CONTRACT.response_properties(),
    ],
}


def dynamics_response_format() -> Dict[str, Any]:
    """Return a Responses-API-shaped ``text.format`` payload for dynamics calls.

    Use ``strict=false`` because ``state_deltas`` is intentionally open-ended
    (factor names vary by env) and OpenAI's strict mode would force us to
    enumerate every state factor here.
    """
    return {
        "type": "json_schema",
        "name": "career_planning_dynamics_output",
        "schema": DYNAMICS_OUTPUT_SCHEMA,
        "strict": False,
    }
