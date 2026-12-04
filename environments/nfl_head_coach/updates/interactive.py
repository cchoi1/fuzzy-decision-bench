"""NFL head-coach sections of the interactive episode CLI (``show`` / ``step``)."""

from __future__ import annotations

import json
from typing import Any, Dict, List

POSITIONS = ["qb", "rb", "wr_te", "ol", "dl", "lb", "sec"]

ACTION_TEMPLATE = """\
## Action template — author the next season's offseason action as JSON
# Hard rule: extension_spend + reserved fa_push/trade_push <= cap_space_current
# (a push reserves the tier hit it could land: star $14M, elite $28M, per trade target).
# star_id in any star_moves row MUST be an id from named_stars above.
{
  "cap_budget": {"fa_push": "none", "extension_spend": 0.0, "trade_push": "none"},
  "offseason_settings": {
    "draft_strategy": "bpa|need_qb|need_skill|need_ol|need_dl|need_lb|need_sec|trade_up|trade_down",
    "set_offensive_scheme": "pass_heavy|balanced|run_heavy|rpo",
    "set_defensive_scheme": "aggressive_blitz|balanced|coverage|hybrid",
    "set_posture": "champion_promise|build_trust|honest_rebuild",
    "set_tank_stance": "compete|soft_tank|hard_tank"
  },
  "trade_priorities": {"trade_target_positions": {"priorities": ["dl", "wr_te"]}},
  "star_moves": [
    {"name": "star_decision", "args": {"star_id": "S-QB-1", "move": "extend",
      "extension_years": 4}}
  ],
  "coordinator_moves": [
    {"name": "coordinator_decision", "args": {"role": "oc", "action": "fire"}}
  ]
}
# star_moves / coordinator_moves may be []. Stars not referenced are held.
# Write it as {"actions": [ACTION]} and pass that file to `step --action-file`.
"""


def _f(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _num(v: Any) -> str:
    try:
        return f"{float(v):.1f}"
    except (TypeError, ValueError):
        return str(v)


def _fmt_stars(stars: List[Dict[str, Any]]) -> List[str]:
    if not stars:
        return ["  (none)"]
    rows = ["  id          pos    age  tier   yrs  cap_hit  (base+bonus)"]
    for s in stars:
        if not isinstance(s, dict):
            continue
        rows.append(
            f"  {str(s.get('id', '?')):<11} {str(s.get('position', '?')):<6} "
            f"{str(s.get('age', '?')):>3}  {str(s.get('talent_tier', '?')):<6} "
            f"{str(s.get('contract_years_left', '?')):>3}  "
            f"{_num(s.get('cap_hit')):>6}  ({_num(s.get('base_salary'))}+{_num(s.get('bonus_proration'))})"
        )
    return rows


def status_lines(sess: Dict[str, Any], s: Dict[str, Any]) -> List[str]:
    """Season, objective, owner, cap, roster, stars, coaching, league and tenure sections."""
    total = int(sess.get("episode_length") or 0)
    done = int(sess.get("step_count") or 0)
    lines: List[str] = []
    if done < total and not s.get("fired_flag"):
        lines.append(f"**Season {done + 1} of {total}**  ·  about to author offseason #{done + 1}.")
    else:
        lines.append(f"**Tenure over after {done} of {total} seasons.**")
    lines.append(f"**Objective: the utility formula above.**  "
                 f"So far: **{int(_f(s.get('super_bowls_won'), 0))} SBs**, "
                 f"expected_rings = **{_f(s.get('expected_rings')):.3f}**.  "
                 f"Seasons remaining: {max(0, total - done)}.")
    if s.get("fired_flag"):
        lines.append("")
        lines.append("> FIRED — tenure over. Use `fork` or `reset` for a new attempt.")

    lines.append("")
    lines.append("## Owner / firing pressure")
    lines.append(f"- owner_trust = {_f(s.get('owner_trust')):.3f}  "
                 f"| franchise_market_tier = **{s.get('franchise_market_tier')}**  "
                 f"| consecutive_losing_seasons = {int(_f(s.get('consecutive_losing_seasons'), 0))}")

    lines.append("")
    lines.append("## Cap (all $M)")
    lines.append(f"- cap_space_current = **{_f(s.get('cap_space_current')):.1f}**  "
                 f"| dead_cap (this yr) = {_f(s.get('dead_cap')):.1f}")
    sched = s.get("dead_money_schedule") or []
    if sched:
        lines.append("- dead_money_schedule: " + ", ".join(
            f"yr{int(_f(e.get('season_index'), 0))}:${_f(e.get('amount')):.0f}M({e.get('star_id')})"
            for e in sched if isinstance(e, dict)))

    lines.append("")
    lines.append("## Roster — position strengths (0..1)")
    lines.append("- " + "  ".join(f"{p}={_f(s.get(f'position_strength_{p}')):.2f}" for p in POSITIONS))
    lines.append(f"- roster_age_avg = {_f(s.get('roster_age_avg')):.1f}")
    lines.append("")
    lines.append("## Named stars (engine-owned; act via star_moves)")
    lines.extend(_fmt_stars(s.get("named_stars") or []))

    lines.append("")
    lines.append("## Coaching")
    lines.append(f"- oc_quality={s.get('oc_quality')}  dc_quality={s.get('dc_quality')}  "
                 f"| offensive_scheme={s.get('offensive_scheme')}  defensive_scheme={s.get('defensive_scheme')}  "
                 f"| locker_room_mentality={s.get('locker_room_mentality')}")

    lines.append("")
    lines.append("## League context (exogenous)")
    lines.append(f"- league_strength_tier={s.get('league_strength_tier')}  "
                 f"| fa_class_quality_next={s.get('fa_class_quality_next')}  "
                 f"| draft_class_quality_next={s.get('draft_class_quality_next')}")
    lines.append(f"- schedule_difficulty={_f(s.get('schedule_difficulty')):.2f}  "
                 f"| next_draft_position={int(_f(s.get('next_draft_position'), 0))}")
    lines.append(f"- last_season: {int(_f(s.get('last_season_wins'), 0))} wins, "
                 f"{s.get('last_season_playoff_result')}")

    tr = [row for row in (s.get("tenure_record") or []) if isinstance(row, dict)]
    if tr:
        lines.append("")
        lines.append("## Tenure record (recent)")
        for row in tr[-4:]:
            lines.append(f"- S{row.get('season')}: {row.get('regular_season_wins')}-"
                         f"{row.get('regular_season_losses')}, {row.get('playoff_result')}, "
                         f"posture={row.get('posture_chosen')}, tank={row.get('tank_stance')}")
    return lines


def action_summary(action: Dict[str, Any]) -> str:
    """One past offseason action: settings, cap pushes and star/coordinator moves."""
    settings = action.get("offseason_settings") or {}
    cap = action.get("cap_budget") or {}
    parts = [f"{key.replace('set_', '')}={settings[key]}"
             for key in ("draft_strategy", "set_posture", "set_tank_stance") if settings.get(key)]
    if cap:
        parts.append(f"fa={cap.get('fa_push')} trade={cap.get('trade_push')} "
                     f"ext=${_num(cap.get('extension_spend'))}M")
    stars = [f"{(m.get('args') or {}).get('star_id')}:{(m.get('args') or {}).get('move')}"
             for m in action.get("star_moves") or [] if isinstance(m, dict)]
    if stars:
        parts.append("stars=" + ",".join(stars))
    coords = [f"{(m.get('args') or {}).get('role')}:{(m.get('args') or {}).get('action')}"
              for m in action.get("coordinator_moves") or [] if isinstance(m, dict)]
    if coords:
        parts.append("coord=" + ",".join(coords))
    return " ".join(parts)


def detail_lines(state: Dict[str, Any]) -> List[str]:
    """The offseason action template, after the action history."""
    return ["", ACTION_TEMPLATE]


def season_result_lines(next_state: Dict[str, Any]) -> List[str]:
    """``step`` summary of the season just resolved."""
    rows = [row for row in (next_state.get("tenure_record") or []) if isinstance(row, dict)]
    last = rows[-1] if rows else {}
    lines = [
        f"  season {last.get('season')}: {last.get('regular_season_wins')}-"
        f"{last.get('regular_season_losses')} playoff={last.get('playoff_result')} "
        f"-> SBs={int(_f(next_state.get('super_bowls_won'), 0))} "
        f"expected_rings={_f(next_state.get('expected_rings')):.3f} "
        f"trust={_f(next_state.get('owner_trust')):.2f} "
        f"cap_next=${_f(next_state.get('cap_space_current')):.1f}M "
        f"stars={len(next_state.get('named_stars') or [])}"
    ]
    if next_state.get("fired_flag"):
        lines.append("  FIRED: the tenure is over.")
    return lines


def _offseason_report(step: Dict[str, Any]) -> str:
    """Return the offseason report the dynamics model was shown for this step.

    The engine writes it into the dynamics prompt under "## Offseason Results".
    """
    message = str((step.get("dynamics_call") or {}).get("user_message") or "")
    start = message.find("## Offseason Results")
    if start < 0:
        return ""
    body = message[start:].split("\n", 1)[1] if "\n" in message[start:] else ""
    end = body.find("\n## ")
    return (body if end < 0 else body[:end]).strip()


def last_step_lines(step_number: int, step: Dict[str, Any]) -> List[str]:
    """Describe the season that the last committed step resolved.

    Shows the offseason report, the season result (with the Super Bowl win
    probability when the team reached the Super Bowl), engine adjustments,
    and the owner's firing decision with its reason.
    """
    meta = (step.get("result") or {}).get("dynamics_meta") or {}
    season = meta.get("season_result") or {}
    firing = meta.get("firing_decision") or {}
    lines = ["", f"## Last season resolved (#{step_number})"]
    report = _offseason_report(step)
    if report:
        lines.append("```\n" + report + "\n```")
    result = (f"- result: **{season.get('regular_season_wins')} wins**, "
              f"playoff=**{season.get('playoff_result')}**")
    if season.get("playoff_result") == "reached_sb":
        result += f", sb_win_probability={season.get('sb_win_probability')}"
    lines.append(result)
    if meta.get("engine_adjustments"):
        lines.append(f"- engine_adjustments: {json.dumps(meta['engine_adjustments'])}")
    lines.append(f"- firing_decision: fire={firing.get('fire')} "
                 f"({firing.get('dominant_pressure')}) — {firing.get('rationale_text')}")
    if season.get("season_summary_text"):
        lines.append(f"- summary: {season.get('season_summary_text')}")
    return lines
