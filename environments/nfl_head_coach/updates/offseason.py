"""Offseason resolution mechanics for nfl_head_coach."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set

from .action_helpers import event_rows, get_trade_priorities
from .cap_rules import EXT_BASE_FRACTION, PUSH_TIER, TRADE_MAX_TARGETS, extension_market_hit
from .random_rolls import roll_tier
from .common import (
    CAP_BUDGET,
    DEAD_MONEY_SCHEDULE,
    OFFSEASON_SETTINGS,
    SEASON_INDEX,
    coerce_float,
    coerce_int,
    next_star_id,
    pos_contribution,
    position_strength_factor,
    set_contract,
)

POSITIONS = ["qb", "rb", "wr_te", "ol", "dl", "lb", "sec"]

# Star contract defaults by acquisition channel: (base_salary, bonus_proration)
DEFAULT_CONTRACT = {
    "fa": {"elite": (15.0, 13.0), "star": (8.0, 6.0)},
    "trade": {"elite": (15.0, 13.0), "star": (8.0, 6.0)},
    "draft": {"elite": (3.5, 0.5), "star": (2.2, 0.3)},
}
DEFAULT_YEARS = {"fa": 3, "trade": 3, "draft": 4}
DEFAULT_AGE = {"fa": 28, "trade": 27, "draft": 22}

# Draft odds.
DRAFT_ODDS_BY_SLOT = [
    (5, 0.15, 0.15),
    (15, 0.05, 0.15),
    (32, 0.02, 0.08),
]
CLASS_QUALITY_MULT = {"weak": 0.7, "avg": 1.0, "strong": 1.3}
TRADE_UP_SLOT_SHIFT = 8
DRAFT_FUTURE_SLOT_ADJUSTMENT = 8
DRAFT_NEED_POSITION = {
    "need_qb": "qb",
    "need_skill": "wr_te",
    "need_ol": "ol",
    "need_dl": "dl",
    "need_lb": "lb",
    "need_sec": "sec",
}

# Free agency odds.
FA_BASE_ELITE = 0.10
FA_BIGMARKET_ELITE = 0.30
FA_STAR = 0.30
FA_BIG_MARKETS = {"large", "marquee"}

# Trade odds.
TRADE_ELITE = 0.06
TRADE_STAR = 0.14
TRADE_SUPPLY_MULT = {"down": 1.2, "avg": 1.0, "up": 0.85}

# Coordinator hire roll.
COORD_TIERS = ["bottom", "mid", "top", "elite"]


def draft_capital_adjustment_for_strategy(strategy: Any) -> int:
    """Return next-year pick-slot adjustment from this year's draft posture."""
    if strategy == "trade_up":
        return DRAFT_FUTURE_SLOT_ADJUSTMENT
    if strategy == "trade_down":
        return -DRAFT_FUTURE_SLOT_ADJUSTMENT
    return 0


def coordinator_replacement_tier(old_tier: Any, roll: float) -> str:
    """Roll a fired coordinator's replacement within one clipped tier of incumbent."""
    try:
        idx = COORD_TIERS.index(str(old_tier))
    except ValueError:
        idx = COORD_TIERS.index("mid")
    bucket = min(2, max(0, int(roll * 3.0)))
    offset = (-1, 0, 1)[bucket]
    return COORD_TIERS[max(0, min(len(COORD_TIERS) - 1, idx + offset))]


def make_star(
    channel: str, position: str, tier: str, existing_ids: Set[str], *, age: Optional[int] = None, years: Optional[int] = None
) -> Dict[str, Any]:
    """Build a named_stars row for an engine-rolled acquisition."""
    new_id = next_star_id(existing_ids, position)
    existing_ids.add(new_id)
    base_def, proration_def = DEFAULT_CONTRACT[channel][tier]
    star = {
        "id": new_id,
        "position": position,
        "age": age if age is not None else DEFAULT_AGE[channel],
        "talent_tier": tier,
        "contract_years_left": years if years is not None else DEFAULT_YEARS[channel],
    }
    set_contract(star, base_def, proration_def)
    return star


def weakest_position(state: Dict[str, Any]) -> str:
    """Find the position with the lowest current strength."""
    return min(POSITIONS, key=lambda p: coerce_float(state.get(f"position_strength_{p}"), 0.5))


def add_acquisition_strength_deltas(acquisitions: List[Dict[str, Any]], ps_deltas: Dict[str, float]) -> None:
    """Add new stars' starting strength deltas to the position buckets."""
    for star in acquisitions:
        factor = position_strength_factor(star.get("position"))
        if factor:
            ps_deltas[factor] = ps_deltas.get(factor, 0.0) + pos_contribution(
                star.get("talent_tier"), star.get("age")
            )


def current_cap_hit(star: Dict[str, Any]) -> float:
    """Return the current cap hit recorded on an existing roster star."""
    explicit = coerce_float(star.get("cap_hit"), None)
    if explicit is not None:
        return explicit
    return coerce_float(star.get("base_salary"), 0.0) + coerce_float(star.get("bonus_proration"), 0.0)


def apply_star_moves(
    state: Dict[str, Any],
    existing: List[Dict[str, Any]],
    action: Dict[str, Any],
    ps_deltas: Dict[str, float],
    report: List[str],
    *,
    extension_cap_room: float | None = None,
) -> List[Dict[str, Any]]:
    """Process star extensions, cuts, and trades from the action."""
    moves_by_id: Dict[str, Dict[str, Any]] = {}
    move_rows = event_rows(
        action, "star_moves", expected_name="star_decision"
    )
    for row in move_rows:
        moves_by_id[str(row.args["star_id"])] = row.args

    roster_by_id = {str(s.get("id")): s for s in existing if isinstance(s, dict)}
    cap_budget = action.get(CAP_BUDGET) if isinstance(action, dict) else {}
    ext_budget = coerce_float((cap_budget or {}).get("extension_spend"), 0.0)
    granted_ext: Dict[str, float] = {}
    declined_ext: Dict[str, str] = {}
    ext_spent = 0.0
    ext_cap_spent = 0.0
    for row in move_rows:
        if row.name != "star_decision" or row.args.get("move") != "extend":
            continue
        args = row.args
        sid = str(args.get("star_id"))
        star = roster_by_id.get(sid)
        if star is None or sid in granted_ext:
            continue
        hit = extension_market_hit(star)
        cap_delta = max(0.0, hit - current_cap_hit(star))
        budget_fits = ext_spent + hit <= ext_budget + 1e-6
        cap_fits = extension_cap_room is None or ext_cap_spent + cap_delta <= extension_cap_room + 1e-6
        if budget_fits and cap_fits:
            granted_ext[sid] = hit
            ext_spent += hit
            ext_cap_spent += cap_delta
        elif not budget_fits:
            declined_ext[sid] = "budget"
        else:
            declined_ext[sid] = "cap"

    next_year = int(coerce_float(state.get(SEASON_INDEX, 0), 0.0)) + 1
    out: List[Dict[str, Any]] = []
    for star in existing:
        if not isinstance(star, dict):
            continue
        star = dict(star)
        sid = star.get("id")
        move = moves_by_id.get(str(sid)) if sid else None
        kind = (move or {}).get("move") if move else None

        if kind == "extend":
            hit = extension_market_hit(star)
            if str(sid) in granted_ext:
                yrs = coerce_int((move or {}).get("extension_years"), 0)
                base = round(hit * EXT_BASE_FRACTION, 1)
                set_contract(star, base, round(hit - base, 1))
                star["contract_years_left"] = max(yrs, 1)
                report.append(
                    f"- Extension: re-signed {sid} ({star.get('talent_tier')} "
                    f"{star.get('position')}) {star['contract_years_left']}yr at "
                    f"market ${hit:.0f}M cap hit."
                )
            else:
                if declined_ext.get(str(sid)) == "cap":
                    report.append(
                        f"- Extension BLOCKED by cap: {sid} ({star.get('talent_tier')} "
                        f"{star.get('position')}) commands ~${hit:.0f}M, which would "
                        "breach the cap-space safety floor. Current contract kept."
                    )
                else:
                    report.append(
                        f"- Extension DECLINED: {sid} ({star.get('talent_tier')} "
                        f"{star.get('position')}) commands ~${hit:.0f}M, over "
                        f"extension_spend. Current contract kept (may leave at expiry)."
                    )
            out.append(star)
        elif kind in {"trade", "cut"}:
            factor = position_strength_factor(star.get("position"))
            if factor:
                ps_deltas[factor] = ps_deltas.get(factor, 0.0) - pos_contribution(star.get("talent_tier"), star.get("age"))
            dead = coerce_float(star.get("bonus_proration"), 0.0) * max(0, coerce_int(star.get("contract_years_left"), 0))
            if dead > 0:
                ledger = list(state.get(DEAD_MONEY_SCHEDULE) or [])
                ledger.append({"season_index": next_year, "amount": dead, "star_id": sid})
                state[DEAD_MONEY_SCHEDULE] = ledger
            report.append(f"- Star move: {kind} {sid} (${dead:.0f}M dead money next year).")
        else:
            if kind not in {None, "hold"}:
                raise ValueError(f"unvalidated star move {kind!r} for {sid!r}.")
            out.append(star)
    return out


def roll_draft_acquisition(
    state: Dict[str, Any], settings: Dict[str, Any], rng: Any, existing_ids: Set[str], report: List[str]
) -> Optional[Dict[str, Any]]:
    """Roll the single primary draft pick acquisition."""
    strategy = settings.get("draft_strategy") or "bpa"
    original_slot = max(1.0, min(32.0, coerce_float(state.get("next_draft_position"), 16.0)))
    slot = original_slot
    if strategy == "trade_up":
        slot = max(1.0, slot - TRADE_UP_SLOT_SHIFT)
        report.append(
            f"- Draft capital: trade_up moved this year's pick from #{int(original_slot)} "
            f"to #{int(slot)}; next year's computed pick will be "
            f"{DRAFT_FUTURE_SLOT_ADJUSTMENT} slots worse."
        )
    elif strategy == "trade_down":
        slot = min(32.0, slot + TRADE_UP_SLOT_SHIFT)
        report.append(
            f"- Draft capital: trade_down moved this year's pick from #{int(original_slot)} "
            f"to #{int(slot)}; next year's computed pick will be "
            f"{DRAFT_FUTURE_SLOT_ADJUSTMENT} slots better."
        )
    slot = max(1.0, min(32.0, slot))

    p_elite, p_star = next((pe, ps) for mx, pe, ps in DRAFT_ODDS_BY_SLOT if slot <= mx)
    cmult = CLASS_QUALITY_MULT.get(str(state.get("draft_class_quality_next") or "avg"), 1.0)
    p_elite *= cmult
    p_star *= cmult

    pos = DRAFT_NEED_POSITION.get(strategy) or weakest_position(state)
    tier = roll_tier(rng.random(), p_elite, p_star)
    if not tier:
        report.append(f"- Draft (pick {int(slot)}, {pos}): elite {p_elite:.0%}/star {p_star:.0%} → no star.")
        return None
    star = make_star("draft", pos, tier, existing_ids)
    report.append(
        f"- Draft (pick {int(slot)}): rolled {tier} {pos} "
        f"(elite {p_elite:.0%}/star {p_star:.0%}) → HIT."
    )
    return star


def roll_free_agency_acquisition(
    state: Dict[str, Any],
    cap_budget: Dict[str, Any],
    settings: Dict[str, Any],
    priorities: List[str],
    rng: Any,
    existing_ids: Set[str],
    report: List[str],
) -> Optional[Dict[str, Any]]:
    """Roll one free-agent acquisition chance."""
    fa_push = str(cap_budget.get("fa_push") or "none")
    if fa_push not in PUSH_TIER:
        return None

    cmult = CLASS_QUALITY_MULT.get(str(state.get("fa_class_quality_next") or "avg"), 1.0)
    big_market = str(state.get("franchise_market_tier")) in FA_BIG_MARKETS
    p_elite = ((FA_BIGMARKET_ELITE if big_market else FA_BASE_ELITE) if fa_push == "elite_push" else 0.0) * cmult
    p_star = FA_STAR * cmult

    fa_target = settings.get("fa_target_position")
    pos = fa_target if fa_target in POSITIONS else priorities[0] if priorities else weakest_position(state)
    tier = roll_tier(rng.random(), p_elite, p_star)
    if not tier:
        report.append(
            f"- Free agency ({fa_push}, {pos}): elite {p_elite:.0%}/star "
            f"{p_star:.0%} → starters only, no star."
        )
        return None

    star = make_star("fa", pos, tier, existing_ids)
    report.append(
        f"- Free agency ({fa_push}): rolled {tier} {pos} "
        f"(elite {p_elite:.0%}/star {p_star:.0%}) → HIT."
    )
    return star


def roll_trade_acquisitions(
    state: Dict[str, Any],
    cap_budget: Dict[str, Any],
    priorities: List[str],
    rng: Any,
    existing_ids: Set[str],
    report: List[str],
) -> List[Dict[str, Any]]:
    """Roll independent trade attempts for each priority position."""
    out: List[Dict[str, Any]] = []
    trade_push = str(cap_budget.get("trade_push") or "none")
    if trade_push not in PUSH_TIER:
        return out

    smult = TRADE_SUPPLY_MULT.get(str(state.get("league_strength_tier") or "avg"), 1.0)
    for pos in priorities[:TRADE_MAX_TARGETS]:
        p_elite = (TRADE_ELITE if trade_push == "elite_push" else 0.0) * smult
        p_star = TRADE_STAR * smult
        tier = roll_tier(rng.random(), p_elite, p_star)
        if not tier:
            report.append(
                f"- Trade ({trade_push}, {pos}): elite {p_elite:.0%}/star "
                f"{p_star:.0%} → no star."
            )
            continue
        star = make_star("trade", pos, tier, existing_ids)
        out.append(star)
        report.append(
            f"- Trade ({trade_push}, {pos}): rolled {tier} "
            f"(elite {p_elite:.0%}/star {p_star:.0%}) → HIT."
        )
    return out


def roll_acquisitions(
    state: Dict[str, Any],
    action: Dict[str, Any],
    rng: Any,
    existing_ids: Set[str],
    report: List[str],
    *,
    draft_rng: Any = None,
    fa_rng: Any = None,
    trade_rng: Any = None,
) -> List[Dict[str, Any]]:
    """Roll draft / FA / trade acquisitions with optional per-channel RNG streams."""
    if rng is None:
        return []
    settings = (action.get(OFFSEASON_SETTINGS) or {}) if isinstance(action, dict) else {}
    cap_budget = (action.get(CAP_BUDGET) or {}) if isinstance(action, dict) else {}
    priorities = list(dict.fromkeys(p for p in get_trade_priorities(action) if p in POSITIONS))
    out: List[Dict[str, Any]] = []

    draft_star = roll_draft_acquisition(state, settings, draft_rng or rng, existing_ids, report)
    if draft_star:
        out.append(draft_star)

    fa_star = roll_free_agency_acquisition(state, cap_budget, settings, priorities, fa_rng or rng, existing_ids, report)
    if fa_star:
        out.append(fa_star)

    out.extend(roll_trade_acquisitions(state, cap_budget, priorities, trade_rng or rng, existing_ids, report))
    return out


def resolve_coordinator_moves(state: Dict[str, Any], action: Dict[str, Any], rng: Any, report: List[str]) -> None:
    """Resolve fired coordinator replacements as a one-tier clipped gamble."""
    if rng is None:
        return
    done = set()
    for row in event_rows(action, "coordinator_moves", expected_name="coordinator_decision"):
        if row.args.get("action") != "fire":
            raise ValueError(
                f"unvalidated coordinator action {row.args.get('action')!r} "
                f"for row {row.index}; expected 'fire'."
            )
        role = row.args.get("role")
        if role not in ("oc", "dc"):
            raise ValueError(
                f"unvalidated coordinator role {role!r} in row {row.index}; "
                "expected 'oc' or 'dc'."
            )
        if role in done:
            raise ValueError(
                f"unvalidated duplicate coordinator move for role {role!r} "
                f"in row {row.index}."
            )
        done.add(role)
        factor = f"{role}_quality"
        old = str(state.get(factor))
        new = coordinator_replacement_tier(old, rng.random())
        state[factor] = new
        oi = COORD_TIERS.index(old) if old in COORD_TIERS else -1
        ni = COORD_TIERS.index(new)
        verb = "upgrade" if ni > oi else "downgrade" if ni < oi else "lateral hire"
        report.append(f"- Coordinator hire ({role.upper()}): fired {old} → rolled {new} ({verb}).")
