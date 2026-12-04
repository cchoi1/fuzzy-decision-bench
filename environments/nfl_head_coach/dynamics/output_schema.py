"""JSON schema for the nfl_head_coach dynamics LLM output.

Wired into the dynamics call via plugin.py's `dynamics_response_format()`
so the OpenAI API rejects responses missing the required top-level
fields. Without this enforcement the dynamics LLM was observed to
occasionally drift off-contract — emitting a flat `{factor: delta}` dict
instead of the structured shape — which the engine's auto-flatten fallback
then silently absorbed, losing `season_result` / `firing_decision`.

Pragmatic strict=false design:
- Top-level keys are required and typed.
- `state_deltas` is an open-ended object — factor names vary per step.
- season_result and firing_decision are typed records with required inner fields.
- Semantic enforcement (regular_season_wins in [0,17], playoff_result enum)
  stays in the prompt + engine validation.

The offseason (free agency, trades, draft, emergent stars) is resolved by the
ENGINE in `plugin.py:pre_dynamics` BEFORE this call, so the LLM no longer emits
acquisition arrays — it reads the engine's offseason report and resolves the
season only.
"""

from __future__ import annotations

from typing import Any, Dict


_STATE_DELTAS_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "description": "Map of LLM-owned factor id to delta or new enum value.",
    "additionalProperties": True,
}

_SEASON_RESULT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "regular_season_wins": {"type": "integer", "minimum": 0, "maximum": 17},
        # The LLM emits the deepest round REACHED. It does NOT emit sb_win/sb_loss
        # directly — for a Super Bowl appearance it emits `reached_sb` plus a
        # `sb_win_probability`, and the engine samples the title game (plugin.py).
        "playoff_result": {
            "type": "string",
            "enum": ["missed", "wc_loss", "div_loss", "conf_loss", "reached_sb"],
        },
        "sb_win_probability": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "season_summary_text": {"type": "string"},
    },
    "required": ["regular_season_wins", "playoff_result"],
}

_FIRING_DECISION_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "fire": {"type": "boolean"},
        "dominant_pressure": {
            "type": ["string", "null"],
            "enum": [None, "personal_trust", "brand_pressure", "tank_legibility"],
        },
        "rationale_text": {"type": "string"},
    },
    "required": ["fire", "rationale_text"],
}

DYNAMICS_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "reasoning_summary": {"type": "string"},
        "changed_factors": {"type": "array", "items": {"type": "string"}},
        "state_deltas": _STATE_DELTAS_SCHEMA,
        "season_result": _SEASON_RESULT_SCHEMA,
        "firing_decision": _FIRING_DECISION_SCHEMA,
    },
    "required": [
        "reasoning_summary",
        "changed_factors",
        "state_deltas",
        "season_result",
        "firing_decision",
    ],
}


def dynamics_response_format() -> Dict[str, Any]:
    """Return a Responses-API ``response_format`` payload.

    `strict=False` because `state_deltas` is intentionally an open-ended
    object (LLM-owned factor names vary by step, and strict mode would
    require us to enumerate every factor here, including ones the LLM
    legitimately omits when no change occurred).
    """
    return {
        "type": "json_schema",
        "name": "nfl_head_coach_dynamics_output",
        "schema": DYNAMICS_OUTPUT_SCHEMA,
        "strict": False,
    }
