"""Shared constants and small helpers. No behavior lives here."""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List

FUNCTIONS = ["engineering_and_product", "go_to_market", "operations_and_admin"]
FOCUS_KEYS = ["build", "sell", "raise", "recruit"]   # the remainder runs the company
STAGES = ["pre_seed", "seed", "series_a", "series_b", "series_c", "series_d"]
RECURRING_BASES = {"recurring"}
SKILLS = ["engineering", "research", "product_design", "sales", "marketing", "fundraising",
          "recruiting_leadership", "operations"]
COMPETENT = 0.5                        # a skill or strength of 0.5 counts one hour as one competent hour

# Accounting conventions. These are bookkeeping, not judgments about the company.
LOADED_COST_MULTIPLIER = 1.2          # payroll taxes and benefits on top of salary
OVERHEAD_PER_EMPLOYEE_MONTHLY = 1_500.0  # software, office, travel per employee; founders' costs sit in product_spend
SEVERANCE_MONTHS = 1                   # laid-off employees and departing executives
SEVERANCE_MONTHS_PER_YEAR = 0.5        # laid-off employees also get two weeks' pay per year of tenure
UNTRACKED_TENURE_MONTHS = 12           # tenure assumed for staff already on hand at the opening
RECRUITING_COST_SHARE = 0.15           # one-time cost of an ordinary hire (recruiter fees, interview time), share of salary
EMPLOYEE_GRANT_SALARY_SHARE = 0.5      # an ordinary hire's option grant, valued at the company's last price, as a share
                                       # of salary (startup offers typically grant about half a year's pay over four years)
LARGE_LAYOFF_SHARE = 0.10              # a layoff above this share of staff is flagged to the world model
FULL_PIVOT_MEMORY_MONTHS = 12          # a strategy change this soon after a full pivot is flagged as a repeat
VESTING_MONTHS = 48
VESTING_CLIFF_MONTHS = 12
PROCESS_MONTHS = 3                     # a raise or sale lapses after this many months
EXIT_CLOSE_MONTHS = 1                  # an accepted acquisition closes the following month
HISTORY_MONTHS = 12
HOURS_PER_PERSON_MONTH = 173.0         # 40 hours a week x 4.33 weeks
TERMINAL_MARKS = 3                     # independent valuations at the horizon; the score uses the median

# Guards on how much a company can do in a month. Each value is set from how real companies operate (not fitted to
# replays) and binds only for an implausibly run company, where judged rates would otherwise compound unbounded.
ONBOARDING_SHARE = 0.25                # hypergrowth companies rarely sustain over 10-20% headcount growth a month
ONBOARDING_FLOOR = 10                  # however small the team, it can absorb a handful of hires a month
ONBOARDING_MAX = 250                   # recruiting and onboarding throughput tops out at a few hundred a month
MAX_LIVE_OFFERS = 8                    # a startup's price book is a few tiers across a couple of segments
MAX_CUSTOMER_GROUPS = 8                # an early company targets a handful of customer segments
FOUNDER_DECISIONS_PER_MONTH = 8        # a founding team makes about 5-10 material decisions a month
DECISIONS_PER_EXECUTIVE = 4            # each executive takes decisions off the founders, so a larger team does more
FOUNDER_PURSUITS_PER_MONTH = 10        # founder-led sales opens about 10 named opportunities a month
PURSUITS_PER_SELLER = 10               # a full-time seller opens about 8-15 named opportunities a month

# Plausibility bounds on management's money inputs, far past anything a startup pays: they keep the accounting
# finite (a 1e308 salary overflowed payroll to inf, which `num` then read as free).
MAX_ANNUAL_SALARY = 5_000_000.0        # no startup pays an ordinary hire or executive more than a few $M in cash
MAX_MONTHLY_SPEND = 1_000_000_000.0    # $12B a year of marketing or product spend

# The opening tapes are authored as labels; the state carries the numbers.
TIGHT_CLIMATE = 0.3                    # at or below (constrained, closed), the world model is told that money is
                                       # scarce; the real-company replays never go below 0.5 (selective)
CLIMATE_LEVELS = {"closed": 0.1, "constrained": 0.3, "selective": 0.5, "active": 0.65, "hot": 0.8,
                  "exuberant": 0.95}
HEAT_LEVELS = {"out_of_favor": 0.15, "neutral": 0.4, "in_favor": 0.6, "hot": 0.8, "frenzy": 0.95}


def num(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def month(state: Dict[str, Any]) -> int:
    return int(num((state.get("clock") or {}).get("company_age_months")))


def private(state: Dict[str, Any]) -> Dict[str, Any]:
    """Engine memory that never reaches the agent. Defaults are created on first use."""
    priv = state.setdefault("_private", {})
    priv.setdefault("terminal", {}).setdefault("company_equity_value", 0.0)
    priv.setdefault("requests", [])
    priv.setdefault("holdings", {})
    priv.setdefault("pool_fraction", 0.0)
    priv.setdefault("pool_granted", 0.0)
    priv.setdefault("pending_closes", [])
    priv.setdefault("pending_exit", None)
    priv.setdefault("one_time_costs", [])
    priv.setdefault("changed_offers", [])
    priv.setdefault("tape", {})
    priv.setdefault("next_id", 1)
    return priv


def record(state: Dict[str, Any], decision: str, **facts: Any) -> None:
    """Log what management did this month so the world model judges every request."""
    private(state)["requests"].append({"decision": decision, **facts})


def new_id(state: Dict[str, Any], prefix: str) -> str:
    priv = private(state)
    value = f"{prefix}_{priv['next_id']}"
    priv["next_id"] += 1
    return value


def find(rows: Iterable[Dict[str, Any]] | None, key: str, value: Any) -> Dict[str, Any] | None:
    return next((row for row in rows or [] if isinstance(row, dict) and row.get(key) == value), None)


def active_people(state: Dict[str, Any], kind: str | None = None) -> List[Dict[str, Any]]:
    return [p for p in state.get("people") or []
            if p.get("status") == "active" and (kind is None or p.get("kind") == kind)]


def executives_in(state: Dict[str, Any], function: str) -> int:
    return sum(1 for p in active_people(state, "executive") if p.get("function") == function)


def ordinary_headcount(state: Dict[str, Any], function: str) -> int:
    """Employees in a function who are not tracked by name."""
    total = int(num(((state.get("team") or {}).get("headcount") or {}).get(function)))
    return max(0, total - executives_in(state, function))


def vested_fraction(state: Dict[str, Any], person: Dict[str, Any]) -> float:
    joined = person.get("joined_month")
    if joined is None:
        return 0.0
    tenure = month(state) - int(num(joined))
    if tenure < VESTING_CLIFF_MONTHS:
        return 0.0
    return min(1.0, tenure / VESTING_MONTHS)


def skill(person: Dict[str, Any], *names: str) -> float:
    """A person's best skill among `names`; competent until judged."""
    skills = person.get("skills") or {}
    return max((num(skills.get(n), COMPETENT) for n in names), default=COMPETENT) if skills else COMPETENT


def seller_ftes(state: Dict[str, Any]) -> float:
    """Competent full-time sellers: the go-to-market team plus founders' selling time, skill-weighted."""
    team = state.get("team") or {}
    staff = num((team.get("headcount") or {}).get("go_to_market")) * \
        num((team.get("strength") or {}).get("go_to_market"), COMPETENT) / COMPETENT
    share = num(((state.get("plan") or {}).get("founder_focus") or {}).get("sell"))
    return staff + sum(share * skill(p, "sales") / COMPETENT for p in active_people(state, "founder"))


def stage(state: Dict[str, Any]) -> str:
    return (state.get("cap_table") or {}).get("stage") or "pre_seed"


def next_stage(current: str) -> str:
    index = STAGES.index(current) if current in STAGES else 0
    return STAGES[min(index + 1, len(STAGES) - 1)]


def decision_limit(state: Dict[str, Any]) -> int:
    """Discrete decisions management can take in a month (named pursuits are counted by `pursuit_limit`)."""
    return FOUNDER_DECISIONS_PER_MONTH + DECISIONS_PER_EXECUTIVE * len(active_people(state, "executive"))


def pursuit_limit(state: Dict[str, Any]) -> int:
    """Named customers or partners newly pursued in a month: the founders' own plus the sales team's."""
    return FOUNDER_PURSUITS_PER_MONTH + int(PURSUITS_PER_SELLER * num((state.get("team") or {}).get("seller_ftes")))
