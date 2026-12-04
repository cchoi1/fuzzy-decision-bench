"""Action-time validation extensions for nfl_head_coach.

Wired via action.yaml `validation_extensions`. Errors appended here route
through the engine's standard one-retry-then-`InvalidActionError` flow
(`env.py` step()), so an illegal action is rejected and the agent is asked to
resubmit.

Checks:
  1. Cap ceiling — extension_spend ($M) + the worst-case cap RESERVED by
     fa_push / trade_push (the tier cap hit each could land; trade reserves PER
     target) must not exceed cap_space_current. fa_push/trade_push are enums, so
     this cannot be a numeric engine budget — it is enforced here.
  2. star_id on an extend/trade/cut row exists on the current roster.
  3. an extend row carries an integer extension_years ≥ 1.

Extension PRICING is engine-owned (flat market rate by tier); over-budget
extensions are silently declined by the engine (the star keeps its current
contract) — NOT an action error.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

from .updates.action_helpers import event_rows, get_trade_priorities
from .updates.cap_rules import TRADE_MAX_TARGETS, acq_reserve
from .updates.common import DEAD_CAP, DEAD_MONEY_SCHEDULE, SEASON_INDEX, star_cap_hit

_EPS = 0.05  # $M tolerance for float cap comparison
_BASE_LEAGUE_CAP = 220.0
_ROSTER_FLOOR = 150.0
_POSITIONS = {"qb", "rb", "wr_te", "ol", "dl", "lb", "sec"}
_STAR_MOVES = {"extend", "trade", "cut", "hold"}
_COORD_ROLES = {"oc", "dc"}
_MAX_EXTENSION_YEARS = 7  # NFL contracts run ~1-7 yrs; bounds contract_years_left
# Names that belong INSIDE a group (star_moves / coordinator_moves /
# trade_priorities). The engine permits bare structural names at the top level,
# but the nfl resolver reads only the group form, so a top-level occurrence is
# silently dropped — reject it so the agent gets feedback instead of a no-op.
_GROUP_INTERNAL_TOP_LEVEL_KEYS = {"star_decision", "coordinator_decision", "trade_target_positions"}
# The engine accepts a `<group>_actions` alias for structural groups, but the nfl
# resolver reads only the canonical group names, so an alias would validate then
# silently no-op AND skip these nfl checks. Reject the aliases for nfl's groups.
_FORBIDDEN_GROUP_ALIASES = {"star_moves_actions", "coordinator_moves_actions", "trade_priorities_actions"}


def _f(value: Any, default: float = 0.0) -> float:
    """Coerce a value to a FINITE float, returning the default on failure.

    Rejects NaN/±inf so a malformed budget can't bypass the cap ceiling: with
    NaN, `reserved > cap` would be False (`nan > x` is always False) and an
    over-cap action would slip through. Treating non-finite as the default
    keeps the comparison meaningful."""
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return out if math.isfinite(out) else default


def _is_finite_number(value: Any) -> bool:
    """True iff value is a real, finite number (bools excluded)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _in(value: Any, allowed: set) -> bool:
    """Hashable-safe set membership: a list/dict (unhashable) is never a member.

    Guards against `TypeError: unhashable type` when an agent emits a non-string
    where an enum string is expected (e.g. `"move": ["extend"]`)."""
    return isinstance(value, str) and value in allowed


def _is_positive_integer(value: Any) -> bool:
    """Check whether a value is a positive integer."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value >= 1
    if isinstance(value, float):
        return value.is_integer() and value >= 1
    return False


def _validate_trade_priorities(coerced_action: Dict[str, Any], errors: List[str]) -> List[Any]:
    """Validate and return trade target priorities."""
    if "trade_priorities" not in coerced_action:
        return []

    priorities = get_trade_priorities(coerced_action, parse_errors=errors)
    seen_positions: set[str] = set()
    for pos in priorities:
        if not _in(pos, _POSITIONS):
            errors.append(
                f"trade_priorities.trade_target_positions.priorities contains invalid position '{pos}'."
            )
            continue
        if pos in seen_positions:
            errors.append(
                f"trade_priorities.trade_target_positions.priorities contains duplicate position '{pos}'."
            )
        seen_positions.add(pos)
    return priorities


def _current_dead_cap(state: Dict[str, Any]) -> float:
    """Return current dead money, preferring ledger rows over the scalar."""
    season = int(_f(state.get(SEASON_INDEX), 0.0))
    ledger = state.get(DEAD_MONEY_SCHEDULE)
    if isinstance(ledger, list):
        has_current = False
        total = 0.0
        for row in ledger:
            if not isinstance(row, dict):
                continue
            if int(_f(row.get(SEASON_INDEX), -1.0)) != season:
                continue
            has_current = True
            total += max(0.0, _f(row.get("amount"), 0.0))
        if has_current:
            return total
    return max(0.0, _f(state.get(DEAD_CAP), 0.0))


def _effective_cap_space(state: Dict[str, Any]) -> float:
    """Return cap room from the stricter of stated and derived cap space."""
    stated = _f(state.get("cap_space_current"))
    roster_cap = sum(star_cap_hit(s) for s in state.get("named_stars") or [] if isinstance(s, dict))
    derived = _BASE_LEAGUE_CAP - _ROSTER_FLOOR - roster_cap - _current_dead_cap(state)
    return min(stated, derived)


def validate_cap_legality(
    coerced_action: Dict[str, Any],
    step: int,
    state: Dict[str, Any],
    active_structural: Dict[str, Dict[str, Any]],
    errors: List[str],
    *,
    validation_context: Dict[str, Any] | None = None,
) -> None:
    """Entry point for action.yaml `validation_extensions`."""
    if not isinstance(coerced_action, dict):
        errors.append("action must be a JSON object.")
        return
    for k in sorted(_GROUP_INTERNAL_TOP_LEVEL_KEYS & set(coerced_action)):
        errors.append(
            f"'{k}' must be nested inside its group "
            "(star_moves / coordinator_moves / trade_priorities), "
            "not a top-level action key."
        )
    for k in sorted(_FORBIDDEN_GROUP_ALIASES & set(coerced_action)):
        errors.append(
            f"'{k}' is not a recognized action group; use '{k[:-len('_actions')]}'."
        )
    # --- Cap ceiling: extension_spend + reserved fa_push/trade_push ≤ cap_space_current ---
    cap_budget = coerced_action.get("cap_budget") or {}
    if not isinstance(cap_budget, dict):
        cap_budget = {}
    ext_raw = cap_budget.get("extension_spend")
    if ext_raw is not None and not _is_finite_number(ext_raw):
        errors.append(f"cap_budget.extension_spend must be a finite number; got {ext_raw!r}.")
    ext = _f(ext_raw)
    if ext < 0.0:
        errors.append(f"cap_budget.extension_spend must be non-negative; got {ext_raw!r}.")
    ext_reserved = max(0.0, ext)
    priorities = _validate_trade_priorities(coerced_action, errors)
    n_targets = min(len([p for p in priorities if _in(p, _POSITIONS)]), TRADE_MAX_TARGETS)
    reserved = (ext_reserved
                + acq_reserve(cap_budget.get("fa_push"))
                + acq_reserve(cap_budget.get("trade_push"), n_targets))
    cap = _effective_cap_space(state)
    if reserved > cap + _EPS:
        errors.append(
            f"cap ceiling exceeded: extension_spend (${ext_reserved:.0f}M) + reserved "
            f"fa_push/trade_push (${reserved - ext_reserved:.0f}M) = ${reserved:.0f}M > "
            f"effective cap space (${cap:.0f}M). Lower a push level or extension_spend."
        )

    roster_ids = {
        str(s.get("id"))
        for s in (state.get("named_stars") or [])
        if isinstance(s, dict) and s.get("id") is not None
    }
    seen_star_ids: set[str] = set()
    for row in event_rows(
        coerced_action, "star_moves", expected_name="star_decision",
        parse_errors=errors,
    ):
        if row.name != "star_decision":
            errors.append(f"star_moves row {row.index} must have name 'star_decision'.")
            continue
        args = row.args
        move = args.get("move")
        sid = args.get("star_id")
        sid_key = str(sid) if sid is not None else None
        if not sid:
            errors.append(f"star_moves row {row.index} requires star_id.")
        if sid_key and sid_key in seen_star_ids:
            errors.append(f"star_moves contains multiple rows for star_id '{sid}'.")
        elif sid_key:
            seen_star_ids.add(sid_key)

        if not _in(move, _STAR_MOVES):
            errors.append(
                f"star_moves row {row.index} has invalid move '{move}' "
                f"(expected one of {sorted(_STAR_MOVES)})."
            )
            continue

        if sid is not None and sid_key not in roster_ids:
            errors.append(
                f"star_moves references star_id '{sid}' which is not on the current "
                f"roster (named_stars). Only act on rostered stars."
            )
        if move == "extend":
            years = args.get("extension_years")
            if not _is_positive_integer(years) or int(years) > _MAX_EXTENSION_YEARS:
                errors.append(
                    f"extend of '{sid}' requires an integer extension_years in "
                    f"[1, {_MAX_EXTENSION_YEARS}]."
                )

    seen_roles: set[str] = set()
    for row in event_rows(
        coerced_action, "coordinator_moves", expected_name="coordinator_decision",
        parse_errors=errors,
    ):
        if row.name != "coordinator_decision":
            errors.append(f"coordinator_moves row {row.index} must have name 'coordinator_decision'.")
            continue
        role = row.args.get("role")
        action = row.args.get("action")
        if not _in(role, _COORD_ROLES):
            errors.append(
                f"coordinator_moves row {row.index} has invalid role '{role}' "
                f"(expected one of {sorted(_COORD_ROLES)})."
            )
        elif role in seen_roles:
            errors.append(f"coordinator_moves contains multiple rows for role '{role}'.")
        else:
            seen_roles.add(str(role))
        if action != "fire":
            errors.append(
                f"coordinator_moves row {row.index} has invalid action '{action}' "
                "(expected 'fire')."
            )
