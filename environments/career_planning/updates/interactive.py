"""Career-planning sections of the interactive episode CLI (``show`` / ``step``)."""

from __future__ import annotations

from typing import Any, Dict, List

from . import academic_lifecycle


def graduation_pace_lines(sess: Dict[str, Any], state: Dict[str, Any]) -> List[str]:
    """Graduation-pace check from the engine-owned ``degree_progress``."""
    from fuzzy_bench.runtime.loader import load_environment

    progress = state.get("degree_progress")
    if not isinstance(progress, (int, float)):
        return []
    try:
        env_data = load_environment(sess["env"])
    except (ImportError, AttributeError, KeyError, FileNotFoundError):
        return []
    degree_units = float(academic_lifecycle.DEGREE_UNITS)
    max_units = float(academic_lifecycle.MAX_UNITS_PER_QUARTER)
    hours_per_unit = float(academic_lifecycle.HOURS_PER_UNIT)
    state_cfg = env_data.get("state") or {}
    threshold = (state_cfg.get("academic_lifecycle") or {}).get(
        "graduation_degree_progress_threshold")
    labels = (state_cfg.get("domain") or {}).get("step_labels") or []
    if threshold is None or not labels:
        return []
    done = int(sess.get("step_count") or 0)
    remaining = [label for label in labels[done:] if "summer" not in label.lower()]
    units_needed = max(0.0, (float(threshold) - float(progress)) * degree_units)
    # degree_progress is a rounded float (171/180 vs 0.95); treat noise as met.
    if units_needed < 1e-6:
        units_needed = 0.0
    lines = [
        "## Graduation pace",
        f"- degree_progress {progress:.3f}; graduating at step {len(labels)} needs "
        f">= {threshold} ({threshold * degree_units:.0f} of {degree_units:.0f} units), "
        "a declared major, and active enrollment. Otherwise graduation-dependent "
        "career/school outcomes are cleared.",
    ]
    major = state.get("major_type")
    if isinstance(major, str) and major.upper() == "UNDECLARED":
        lines.append("- WARNING: no major is declared (`major_type` is UNDECLARED). "
                     "`declare_major` only takes effect on steps where it is available; "
                     "graduation requires a declared major.")
    if units_needed <= 0:
        lines.append("- On track: the unit requirement is already met.")
        return lines
    if not remaining:
        lines.append(f"- WARNING: {units_needed:.1f} units short with no academic quarters left; "
                     "the student will not graduate.")
        return lines
    per_quarter = units_needed / len(remaining)
    lines.append(
        f"- {units_needed:.1f} units still needed over {len(remaining)} academic quarter(s): "
        f"{per_quarter:.1f} units = about {per_quarter * hours_per_unit:.0f} coursework hrs/wk "
        f"per quarter (max {max_units:.0f} units = {max_units * hours_per_unit:.0f} hrs/wk; "
        "summers add nothing; each course earns units on at most 15 hrs/wk, so list one entry per course).")
    if per_quarter > max_units:
        lines.append("- WARNING: graduation is no longer reachable even at the maximum load.")
    elif per_quarter > 15:
        lines.append("- WARNING: behind graduation pace; this needs more than a standard "
                     f"15-unit ({15 * hours_per_unit:.0f} hrs/wk) load every remaining "
                     "academic quarter.")
    return lines


def action_hours_summary(action: Dict[str, Any]) -> str:
    """Top five ``time_allocation`` activities by weekly hours (``name:Nh``)."""
    ta = action.get("time_allocation") or {}
    top = []
    for k, v in ta.items():
        if isinstance(v, list):
            hrs = sum(int(e.get("hours", 0) or 0) for e in v if isinstance(e, dict))
            if hrs:
                top.append((k, hrs))
        elif isinstance(v, dict):
            h = int(v.get("hours", 0) or 0)
            if h:
                top.append((k, h))
        elif isinstance(v, (int, float)) and v > 0:
            top.append((k, int(v)))
    top.sort(key=lambda x: -x[1])
    return ", ".join(f"{k}:{h}h" for k, h in top[:5])


def offer_and_position_lines(state: Dict[str, Any]) -> List[str]:
    """``Pending offers`` and ``Active positions`` sections of ``show``."""
    lines: List[str] = []
    pipeline_offers = state.get("pipeline_offers") or []
    lines.append("")
    lines.append("## Pending offers")
    if not pipeline_offers:
        lines.append("(none)")
    else:
        for i, off in enumerate(pipeline_offers):
            if isinstance(off, dict):
                lines.append(
                    f"- pipeline_offers[{i}]: {off.get('offer_type')} tier={off.get('tier')} "
                    f"pos_id={off.get('position_id')} expires=step{off.get('expires_at_step')} "
                    f"source={str(off.get('source') or '?')[:60]}"
                )

    active = state.get("active_positions") or []
    lines.append("")
    lines.append("## Active positions")
    if not active:
        lines.append("(none)")
    else:
        for i, p in enumerate(active):
            if isinstance(p, dict):
                lines.append(
                    f"- {p.get('position_type')} tier={p.get('tier')} valid_steps={p.get('valid_steps')} hrs={p.get('committed_hours_per_week')}"
                )
    return lines


def new_offer_lines(next_state: Dict[str, Any]) -> List[str]:
    """``step`` summary of the pipeline offers after the step."""
    new_offers = next_state.get("pipeline_offers") or []
    if not new_offers:
        return []
    lines = [f"  pipeline_offers ({len(new_offers)}):"]
    for off in new_offers[:5]:
        if isinstance(off, dict):
            lines.append(f"    - {off.get('offer_type')} tier={off.get('tier')} pos_id={off.get('position_id')} expires=step{off.get('expires_at_step')}")
    return lines
