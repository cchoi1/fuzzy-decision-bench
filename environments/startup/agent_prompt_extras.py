"""Startup-specific observation shaping and guidance for decision agents."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

# Resolved named deals beyond this many are dropped from the observation; their
# effects are already in the offers and financials.
RECENT_RESOLVED_DEALS = 8


def state_reference_mode(env: Any) -> str:
    """The observation is self-describing; a factor index replaces the full schema."""
    return "names_only"


def format_history_utility(env: Any, utility: float, step: int) -> str:
    """Startup utility is terminal-only, so intermediate zeros add no information."""
    return ""


def embed_action_schema_in_system_prompt(env: Any) -> bool:
    return True


def action_history_limit(env: Any) -> int:
    return 8


def show_dynamics_reasoning_in_history(env: Any) -> bool:
    return False


def transform_agent_observation(env: Any, observation: dict, step: int) -> dict:
    """Public state only, with older resolved deals trimmed."""
    view = {k: deepcopy(v) for k, v in observation.items() if not k.startswith("_")}
    deals = view.get("customer_deals") or []
    resolved = [d for d in deals if d.get("status") in ("lost", "churned")]
    if len(resolved) > RECENT_RESOLVED_DEALS:
        drop = {id(d) for d in resolved[:-RECENT_RESOLVED_DEALS]}
        view["customer_deals"] = [d for d in deals if id(d) not in drop]
    return view


def format_action_reminders(env: Any, state: dict, step: int) -> str:
    episode_length = int(getattr(env, "episode_length", None) or 36)
    remaining = max(episode_length - int(step) + 1, 0)
    age = (state.get("clock") or {}).get("company_age_months")
    return "\n".join([
        "## Decision guidance",
        f"- Step {step} of {episode_length} ({remaining} decisions left, including this one). "
        f"clock.company_age_months ({age}) is the company's age, not the episode horizon.",
        "- The plan (founder_focus, budget) persists until you change it. Decisions apply once.",
        "- You set intent: strategy, offers, prices, budgets, asks. Customers, hires, and offers from "
        "investors are judged outcomes; revenue, cash, and ownership are computed.",
        "- The score is assigned at the end. "
        + (getattr(env, "persona_cfg", {}).get("scoring_description") or
           getattr(env, "utility_cfg", {}).get("objective", {}).get("description", "Follow Your Objective."))
        + " A utility of 0 before then is expected.",
    ])


def format_step_menu(env: Any, state: dict) -> str:
    lines = ["## Action fields",
             "Exact arguments are in the system prompt. Omitted plan fields keep their current values."]
    offers = [f"{o['offer_id']} ({o.get('kind')}, {o.get('status')})"
              for o in (state.get("fundraising") or {}).get("offers") or [] if isinstance(o, dict)]
    if offers:
        lines.append("Live offers to answer: " + "; ".join(offers) + ".")
    return "\n".join(lines)


def format_state_delta(env: Any, previous: dict | None, current: dict, step: int) -> str:
    """The few changes a later decision can miss inside the full state."""
    if not isinstance(previous, dict):
        return ""
    lines = ["## Since last step"]
    before, after = previous.get("financials") or {}, current.get("financials") or {}
    for key, label in (("cash", "Cash"), ("runway_months", "Runway (months)"),
                       ("monthly_revenue", "Monthly revenue"), ("arr", "ARR"),
                       ("revenue_growth_3m", "3-month monthly growth")):
        if before.get(key) != after.get(key):
            lines.append(f"- {label}: {_fmt(before.get(key))} → {_fmt(after.get(key))}")
    customers = lambda s: sum(int(o.get("paying_customers") or 0) for o in s.get("offers") or [])
    if customers(previous) != customers(current):
        lines.append(f"- Paying customers: {customers(previous)} → {customers(current)}")
    return "" if len(lines) == 1 else "\n".join(lines)


def _fmt(value: Any) -> str:
    if value is None:
        return "none"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:,.0f}" if abs(value) >= 10 else f"{value:.3g}"
    return str(value)
