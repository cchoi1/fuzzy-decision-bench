"""Startup calibration checks: build each arm's opening, run it through the environment, score the programmatic checks.

    python validation/startup/checks/run_checks.py --out traces/startup_checks/<run> [--split heldout|dev]
        [--kind ab|sequence] [--cases HO01_...,HS02_...] [--seeds 0,1,2] [--model gpt-6.1-sol] [--workers 64]

Each case x arm x seed is one run, saved as <case>__<arm>__s<seed>.json (resumable: finished runs are skipped,
failed runs are retried, so rerunning a complete directory only rescores it). `--split heldout` (default) reads
heldout_cases.yaml next to this file; `--split dev` reads environments/startup/calibration/dev_cases.yaml.
`--kind ab` keeps the comparison checks (1 to 6 months), `--kind sequence` the outcome checks (8 to 18 months).

Library (no API calls; judge.py imports it): `build_state` expands a compact case description into a complete,
valid Startup state (founders and their skills, team, products, customer groups, offers, plan, market; everything
else gets a neutral default so that cases do not inherit anything from the final-eval openings); `load`,
`arm_spec`, `build_arm`, `arm_actions` and `arm_responses` read the cases; `month_metrics` extracts per-month
metrics; `Scorer` scores the programmatic checks on the median of seeds.

Live runs use the leaderboard's dynamics model (gpt-6.1-sol, medium reasoning) and are paid API calls.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List

import yaml
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))   # the release root, without `pip install -e .`

from fuzzy_bench.runtime.env import MDPEnv                       # noqa: E402
from fuzzy_bench.llm import create_llm_client                   # noqa: E402
from fuzzy_bench.runtime.loader import import_env_module        # noqa: E402

load_dotenv(REPO / ".env")

build, capital, finance, market = (import_env_module("startup", f"updates.{m}")
                                   for m in ("build", "capital", "finance", "market"))
state_issues = import_env_module("startup", "validation").state_issues
_common = import_env_module("startup", "updates.common")
CLIMATE_LEVELS, FOCUS_KEYS, FUNCTIONS, HEAT_LEVELS, SKILLS, private = (
    _common.CLIMATE_LEVELS, _common.FOCUS_KEYS, _common.FUNCTIONS, _common.HEAT_LEVELS, _common.SKILLS,
    _common.private)
HELDOUT = HERE / "heldout_cases.yaml"
DEV = REPO / "environments/startup/calibration/dev_cases.yaml"


# ── opening states ───────────────────────────────────────────────────────
# Neutral funnel rates by buyer type; a case overrides whatever its contrast is about.
SEGMENT_RATES = {
    "consumer": dict(churn_rate=0.08, win_rate=0.3, referral_rate=0.03, expansion_rate=0.0, gross_margin=0.75),
    "smb": dict(churn_rate=0.04, win_rate=0.25, referral_rate=0.02, expansion_rate=0.003, gross_margin=0.8),
    "mid_market": dict(churn_rate=0.015, win_rate=0.25, referral_rate=0.01, expansion_rate=0.008, gross_margin=0.8),
    "enterprise": dict(churn_rate=0.007, win_rate=0.2, referral_rate=0.005, expansion_rate=0.012, gross_margin=0.8),
}
STAGE_CAP = {"pre_seed": (1.0, 0.0, 0.0, None), "seed": (0.68, 0.1, 3_000_000.0, 15_000_000.0),
             "series_a": (0.5, 0.13, 15_000_000.0, 60_000_000.0),
             "series_b": (0.36, 0.15, 50_000_000.0, 200_000_000.0)}   # founders, pool, raised, post-money
DEFAULT_SALARY = {"engineering_and_product": 170_000.0, "go_to_market": 130_000.0,
                  "operations_and_admin": 120_000.0}


def deep_merge(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    out = deepcopy(base)
    for key, value in (patch or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def build_state(spec: Dict[str, Any]) -> Dict[str, Any]:
    age = int(spec.get("age", 12))
    stage = spec.get("stage", "seed")
    founders_fraction, pool, raised, post = STAGE_CAP[stage]
    state: Dict[str, Any] = {
        "clock": {"company_age_months": age},
        "company_status": {"status": "operating"},
        "strategy": {"business_strategy": spec.get("business_strategy", ""),
                     "product_strategy": spec.get("product_strategy", ""),
                     "last_change_kind": "none"},
        "customer_deals": deepcopy(spec.get("deals", [])), "financial_history": [],
        "fundraising": {"process": None, "offers": []},
    }
    priv = private(state)
    founders = spec["founders"]
    state["people"] = []
    for f in founders:
        pid = "founder_" + f["role"].lower().replace(" ", "_")
        state["people"].append({
            "person_id": pid, "kind": "founder", "role": f["role"], "function": f["function"],
            "background": f["background"], "status": "active", "annual_salary": float(f.get("salary", 0.0)),
            "equity_fraction": founders_fraction / len(founders), "joined_month": 0,
            "skills": {k: float(f["skills"].get(k, 0.1)) for k in SKILLS}})
        priv["holdings"][pid] = founders_fraction / len(founders)
    priv["pool_fraction"] = pool
    team = spec.get("team", {})
    headcount = {f: int(team.get("headcount", {}).get(f, 0)) for f in FUNCTIONS}
    state["team"] = {
        "headcount": headcount,
        "average_salary": {f: float(team.get("salary", {}).get(f, DEFAULT_SALARY[f])) if headcount[f] else 0.0
                           for f in FUNCTIONS},
        "strength": {f: float(team.get("strength", {}).get(f, 0.5 if headcount[f] else 0.0)) for f in FUNCTIONS},
        "morale": float(team.get("morale", 0.75)),
        "founder_reputation": float(team.get("founder_reputation", 0.3)),
        "build_hours": 0.0, "seller_ftes": 0.0}
    state["products"] = []
    for p in spec.get("products", []):
        readiness = float(p["readiness"])
        state["products"].append({
            "product_id": p["id"], "description": p["description"], "difficulty_hours": float(p["difficulty_hours"]),
            "effective_hours": round(readiness * p["difficulty_hours"], 1), "readiness": readiness,
            "quality": p.get("quality", 1.0 if readiness >= 0.5 else None)})
    # How a group buys (sales cycle, decisions per seller) is left for the world model to judge in the first
    # month unless the case authors it, so the suite tests those judgments too.
    state["customer_groups"] = [
        {"group_id": g["id"], "description": g["description"], "customer_unit": g.get("unit", "company"),
         "tam_annual_usd": float(g["tam_annual_usd"]), "sales_cycle_months": g.get("sales_cycle_months"),
         "decisions_per_seller": g.get("decisions_per_seller")}
        for g in spec.get("groups", [])]
    state["offers"] = []
    for o in spec.get("offers", []):
        rates = {**SEGMENT_RATES[o.get("segment", "mid_market")], **o.get("rates", {})}
        motion = o.get("motion", "sold")
        paying = int(o.get("paying_customers", 0))
        starting = float(o.get("starting_revenue_per_customer", o["price"]))
        new = int(o.get("new_customers", 0))
        state["offers"].append({
            "offer_id": o["id"], "product_id": o["product"], "group_id": o["group"], "price": float(o["price"]),
            "price_basis": o.get("price_basis", "recurring"), "pricing_structure": o.get("pricing_structure", "flat"),
            "motion": motion, "retired": bool(o.get("retired", False)),
            "lead_rate": float(rates.get("lead_rate", 0.0)), "referral_rate": rates["referral_rate"],
            "win_rate": rates["win_rate"],
            "churn_rate": rates["churn_rate"], "pipeline": int(o.get("pipeline", 0)),
            "paying_customers": paying, "new_customers": new, "churned_customers": 0,
            "starting_revenue_per_customer": starting, "expansion_rate": rates["expansion_rate"],
            "monthly_revenue": round(paying * starting if o.get("price_basis") != "one_time" else new * starting, 2),
            "gross_margin": rates["gross_margin"], "top_blockers": list(o.get("top_blockers", []))})
    plan = spec.get("plan", {})
    focus = plan.get("founder_focus", {"build": 0.5, "sell": 0.3, "raise": 0.0, "recruit": 0.1})
    state["plan"] = {
        "founder_focus": {k: float(focus.get(k, 0.0)) for k in FOCUS_KEYS},
        "build_focus": deepcopy(plan.get("build_focus", [])),
        "headcount_target": {f: int(plan.get("headcount_target", {}).get(f, headcount[f])) for f in FUNCTIONS},
        "salary_offer": {f: float(plan.get("salary_offer", {}).get(f, DEFAULT_SALARY[f])) for f in FUNCTIONS},
        "marketing_spend": float(plan.get("marketing_spend", 0.0)),
        "product_spend": float(plan.get("product_spend", 5_000.0))}
    state["financials"] = {"cash": float(spec.get("cash", 2_000_000))}
    # Live term sheets or bids already on the table (so `respond` can be scripted with known ids).
    for i, sheet in enumerate(spec.get("term_sheets", [])):
        kind = sheet["kind"]
        state["fundraising"]["offers"].append({
            "offer_id": sheet.get("id", f"offer_{90 + i}" if kind != "acquisition" else f"bid_{90 + i}"), "kind": kind,
            "counterparty": sheet.get("counterparty", "Test Capital"),
            "amount": None if kind == "acquisition" else float(sheet["amount"]),
            "valuation": float(sheet["valuation"]),
            "liquidation_multiple": 0.0 if kind in ("safe", "accelerator", "acquisition") else float(sheet.get("liquidation_multiple", 1.0)),
            "option_pool_topup": float(sheet.get("option_pool_topup", 0.0)) if kind == "priced" else 0.0,
            "expires_month": age + int(sheet.get("expires_in", 3)), "status": "live"})
    state["cap_table"] = {
        "stage": stage, "founders_fraction": founders_fraction, "employees_fraction": pool,
        "investors_fraction": round(1 - founders_fraction - pool, 6), "safe_principal_outstanding": 0.0,
        "safe_promised_fraction": 0.0, "preference_stack": raised, "last_post_money": post,
        "rounds": ([{"stage": stage, "instrument": "priced", "closed_month": max(0, age - 6), "amount": raised,
                     "valuation": post - raised}] if raised else [])}
    m = spec.get("market", {})
    state["market"] = {"financing_climate": CLIMATE_LEVELS[m.get("climate", "selective")],
                       "sector_heat": HEAT_LEVELS[m.get("heat", "neutral")],
                       "competitor_summary": m.get("competitors", "A few funded startups."), "events": []}
    priv["tape"] = {}
    for k, e in (m.get("events_by_month") or {}).items():
        priv["tape"].setdefault(str(age + int(k)), {})["market_events"] = [{"description": e, "active_through": None}]
    for k, growth in (m.get("tam_growth_by_month") or {}).items():
        priv["tape"].setdefault(str(age + int(k)), {})["tam_growth"] = float(growth)
    _history(state, float(spec.get("monthly_growth", 0.0)))
    market.apply_tape(state)
    capital.sync_cap_table(state)
    build.snapshot(state)
    finance.refresh_metrics(state)
    for key in ("requests", "one_time_costs", "changed_offers", "changed_products"):
        priv[key] = []
    issues = state_issues(state)
    if issues:
        raise ValueError("; ".join(issues))
    return state


def _history(state: Dict[str, Any], growth: float) -> None:
    """Six past months consistent with today's revenue and the stated growth."""
    revenue = sum(o["monthly_revenue"] for o in state["offers"])
    age = state["clock"]["company_age_months"]
    customers = sum(o["paying_customers"] for o in state["offers"])
    rows = []
    for back in range(6, 0, -1):
        factor = (1 + growth) ** -back
        rows.append({"company_age_months": age - back, "monthly_revenue": round(revenue * factor, 2),
                     "arr": round(12 * revenue * factor, 2), "monthly_net_burn": 0.0,
                     "cash": state["financials"]["cash"], "total_headcount": finance.total_headcount(state),
                     "paying_customers": int(customers * factor)})
    state["financial_history"] = [r for r in rows if r["company_age_months"] >= 0]


# ── cases ────────────────────────────────────────────────────────────────
# Arm keys that script the episode rather than describe the opening.
SCRIPT_KEYS = {"actions", "respond_if_offered"}


def load(path: Path = HELDOUT) -> Dict[str, Any]:
    return yaml.safe_load(path.read_text())


def arm_spec(suite: Dict[str, Any], case: Dict[str, Any], arm: str) -> Dict[str, Any]:
    patch = {k: v for k, v in (case["arms"][arm] or {}).items() if k not in SCRIPT_KEYS}
    return deep_merge(suite["bases"][case["base"]], patch)


def arm_responses(case: Dict[str, Any], arm: str) -> list:
    """Conditional `respond` rules: [{month, kind, response, counter_valuation?, counter_amount?}]."""
    return list((case["arms"][arm] or {}).get("respond_if_offered") or [])


def arm_actions(case: Dict[str, Any], arm: str) -> Dict[int, Dict[str, Any]]:
    return {int(k): v for k, v in ((case["arms"][arm] or {}).get("actions") or {}).items()}


def build_arm(suite: Dict[str, Any], case: Dict[str, Any], arm: str) -> Dict[str, Any]:
    return build_state(arm_spec(suite, case, arm))


# ── metrics ──────────────────────────────────────────────────────────────
OFFER_KEYS = {"customers": "paying_customers", "new": "new_customers", "churned": "churned_customers",
              "revenue": "monthly_revenue", "win_rate": "win_rate", "churn_rate": "churn_rate",
              "lead_rate": "lead_rate", "referral_rate": "referral_rate", "expansion_rate": "expansion_rate",
              "gross_margin": "gross_margin", "pipeline": "pipeline", "starting_rpc": "starting_revenue_per_customer",
              # engine memory and the offer's customer group
              "decided": None, "capacity": None, "sales_cycle": None, "decisions_per_seller": None}


def month_metrics(state: Dict[str, Any], meta: Dict[str, Any] | None) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    product = (state.get("products") or [{}])[0]
    out.update(readiness=product.get("readiness"), effective_hours=product.get("effective_hours"),
               quality=product.get("quality"), difficulty=product.get("difficulty_hours"),
               last_product_difficulty=(state.get("products") or [{}])[-1].get("difficulty_hours"))
    team = state.get("team") or {}
    out.update(build_hours=team.get("build_hours"), morale=team.get("morale"),
               headcount=sum((team.get("headcount") or {}).values()))
    fin = state.get("financials") or {}
    out.update(cash=fin.get("cash"), arr=fin.get("arr"),
               monthly_revenue=fin.get("monthly_revenue"), net_burn=fin.get("monthly_net_burn"),
               gross_profit=sum(o["monthly_revenue"] * o["gross_margin"] for o in state.get("offers") or []),
               insolvent=1 if (state.get("company_status") or {}).get("status") == "insolvent" else 0)
    funnels = (state.get("_private") or {}).get("funnel") or {}
    groups = {g["group_id"]: g for g in state.get("customer_groups") or []}
    for i, offer in enumerate(state.get("offers") or []):
        memory, group = funnels.get(offer["offer_id"]) or {}, groups.get(offer.get("group_id")) or {}
        derived = {"decided": memory.get("decided"), "capacity": memory.get("capacity"),
                   "sales_cycle": group.get("sales_cycle_months"), "decisions_per_seller": group.get("decisions_per_seller")}
        for metric, key in OFFER_KEYS.items():
            value = offer.get(key) if key else derived[metric]
            out[f"{offer['offer_id']}.{metric}"] = value
            if i == 0:
                out[metric] = value
    meta = meta or {}
    rows = meta.get("build_efficiency") or []
    allocation = {(r["product_id"], r["target"]): r["share"] for r in meta.get("_build_allocation") or []}
    if rows:
        total = sum(allocation.get((r["product_id"], r["target"]), 1 / len(rows)) for r in rows) or 1
        out["efficiency"] = sum(r["efficiency"] * allocation.get((r["product_id"], r["target"]), 1 / len(rows))
                                for r in rows) / total
    out["departures"] = sum(int(r.get("departures") or 0) for r in meta.get("hiring") or [])
    # Financing: the best term sheet on the table this month (live or just accepted), and rounds closed.
    sheets = [o for o in (state.get("fundraising") or {}).get("offers") or [] if o.get("kind") in ("priced", "safe")]
    out["accelerator_offers"] = sum(1 for o in (state.get("fundraising") or {}).get("offers") or []
                                    if o.get("kind") == "accelerator")
    bids = [o for o in (state.get("fundraising") or {}).get("offers") or [] if o.get("kind") == "acquisition"]
    out.update(acquisition_offers=len(bids), best_bid=max((o.get("valuation") or 0 for o in bids), default=None))
    out["executives"] = sum(1 for p in state.get("people") or [] if p.get("kind") == "executive"
                            and p.get("status") == "active")
    out["rounds_closed"] = len((state.get("cap_table") or {}).get("rounds") or [])
    out["partnerships_won"] = sum(1 for d in state.get("customer_deals") or []
                                  if d.get("ask") == "partnership" and d.get("status") == "won")
    # What one buyer account in the first offer's group could spend a year (judged TAM over judged accounts).
    first_group = groups.get(((state.get("offers") or [{}])[0]).get("group_id"))
    accounts = ((state.get("_private") or {}).get("group_accounts") or {}).get((first_group or {}).get("group_id"))
    out["spend_per_account"] = (first_group["tam_annual_usd"] / accounts
                                if first_group and first_group.get("tam_annual_usd") and accounts else None)
    # The world model's mean judged win probability for this month's named first contracts.
    named_ids = {d["deal_id"] for d in state.get("customer_deals") or []
                 if d.get("ask") == "contract" and not d.get("expands")}
    judged = [num for r in meta.get("deal_updates") or [] if r.get("deal_id") in named_ids
              for num in [r.get("win_probability")] if num is not None]
    out["named_win_probability"] = sum(judged) / len(judged) if judged else None
    out["resolved_blockers"] = sum(len(v) for v in ((state.get("_private") or {}).get("resolved_blockers") or {}).values())
    # Interviews and partner asks still waiting for an answer.
    for ask in ("interview", "partnership"):
        out[f"open_{ask}s"] = sum(1 for d in state.get("customer_deals") or []
                                  if d.get("ask") == ask and d.get("status") == "open")
    out["founders_fraction"] = (state.get("cap_table") or {}).get("founders_fraction")
    best = max(sheets, key=lambda o: (o.get("valuation") or 0, o.get("amount") or 0), default=None)
    out.update(offer_pre=best and best.get("valuation"), offer_amount=best and best.get("amount"),
               offers=len(sheets), investors=((state.get("fundraising") or {}).get("process") or {}).get("investors_engaged"),
               raised=sum(r.get("amount") or 0 for r in (state.get("cap_table") or {}).get("rounds") or []))
    # Referral the engine actually uses (judged rate, or the breakout floor from the product's advantage).
    first = (state.get("offers") or [None])[0]
    if first:
        advantage_effects = import_env_module("startup", "updates.funnel").advantage_effects
        out["effective_referral"] = advantage_effects(first, first.get("motion") == "self_serve")[1]
        out["advantage"] = first.get("advantage")
    out["headcount"] = sum(int(v or 0) for v in ((state.get("team") or {}).get("headcount") or {}).values())
    # Judged research results so far (all products), and the public notable-or-major ones.
    results = [r for p in state.get("products") or [] for r in p.get("results") or []]
    out.update(results=len(results), public_results=sum(1 for r in results if r.get("public")
                                                         and r.get("significance") in ("notable", "major")))
    # 1 when this month's commercial reasoning cites seller capacity (checked for self-serve offers).
    reasoning = json.dumps(meta.get("reasoning_summary") or "") + json.dumps(meta.get("offer_results") or [])
    out["cites_seller_capacity"] = 1 if re.search(r"seller[- ]capacity|seller FTE|sales capacity", reasoning, re.I) else 0
    # Named contracts: how many were won or lost, and the mean monthly value of the won ones.
    contracts = [d for d in state.get("customer_deals") or [] if d.get("ask") == "contract"]
    won = [d["monthly_value"] for d in contracts if d.get("status") == "won"]
    out.update(deals_won=len(won), deals_lost=sum(1 for d in contracts if d.get("status") == "lost"),
               deal_value=sum(won) / len(won) if won else None)
    # The episode's terminal values once it has ended (horizon, sale or shutdown). business_value_score is what the
    # utility reads; value_created and equity_value are diagnostic.
    terminal = (state.get("_private") or {}).get("terminal") or {}
    status = (state.get("company_status") or {}).get("status")
    out.update(business_value_score=terminal.get("business_value_score"),
               value_created=terminal.get("value_created"), equity_value=terminal.get("company_equity_value"),
               capital_raised=terminal.get("capital_raised"),
               ended={"operating": 0, "acquired": 1, "shut_down": 2, "insolvent": 3}.get(status, 0))
    return out


# ── scoring ──────────────────────────────────────────────────────────────
CHECK_FUNCTIONS = {"v", "d", "cmgr", "avg", "mx", "last", "abs", "min", "max"}
# These values are undefined when their explicitly recorded event count is zero.
# Only peak aggregation interprets that absence as zero; a missing field is never zero.
EVENT_COUNTS = {"offer_pre": "offers", "offer_amount": "offers",
                "best_bid": "acquisition_offers", "deal_value": "deals_won"}


def finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def terminal_metrics(metrics: Dict[str, Any]) -> bool:
    ended = metrics.get("ended")
    if "ended" in metrics and (not finite_number(ended) or ended not in (0, 1, 2, 3)):
        return False
    return ended in (1, 2, 3) or finite_number(metrics.get("value_created"))


class Scorer:
    """Median-of-seeds checks, with no silently omitted observations.

    v/d carry an ended company's final state forward to a requested later month.
    An operating truncated run cannot be carried forward. cmgr uses each run's
    actually observed elapsed interval; avg uses its observed operating months.
    Their per-run results are then aggregated, so short runs are not padded and
    independent seed endpoints are not combined into a fictitious trajectory.
    """

    def __init__(self, runs: Dict[str, List[Dict[int, Dict[str, Any]]]]):
        self.runs = runs

    def _runs(self, arm):
        runs = self.runs[arm]
        if not runs or any(not run for run in runs):
            raise ValueError(f"no observations for {arm}")
        return runs

    @staticmethod
    def _month(run, month):
        if not isinstance(month, int) or month < -1:
            raise ValueError(f"invalid month {month}")
        last = max(run)
        if month == -1:
            return last
        if month > last:
            if not terminal_metrics(run[last]):
                raise ValueError(f"month {month} requested after nonterminal month {last}")
            return last
        if month not in run:
            raise KeyError(f"missing month {month}")
        return month

    @staticmethod
    def _value(metrics, key, *, absent_event_zero=False):
        if key not in metrics:
            raise KeyError(f"missing metric {key}")
        value = metrics[key]
        if value is None and absent_event_zero and key in EVENT_COUNTS:
            count = metrics.get(EVENT_COUNTS[key])
            if finite_number(count) and count == 0:
                return 0.0
        if not finite_number(value):
            raise ValueError(f"metric {key} is missing or nonfinite: {value!r}")
        return float(value)

    def _series(self, arm: str, key: str, month: int) -> List[float]:
        return [self._value(run[self._month(run, month)], key) for run in self._runs(arm)]

    def v(self, arm: str, key: str, month: int = -1) -> float:
        return statistics.median(self._series(arm, key, month))

    def d(self, arm: str, key: str, m0: int, m1: int) -> float:
        return statistics.median(b - a for a, b in zip(self._series(arm, key, m0),
                                                      self._series(arm, key, m1)))

    def cmgr(self, arm: str, key: str, m0: int, m1: int) -> float:
        rates = []
        for run in self._runs(arm):
            start_month, end_month = self._month(run, m0), self._month(run, m1)
            if end_month <= start_month:
                raise ValueError("cmgr requires a positive observed interval")
            start = self._value(run[start_month], key)
            end = self._value(run[end_month], key)
            if start <= 0 or end < 0:
                raise ValueError("cmgr requires a positive start and nonnegative end")
            rates.append((end / start) ** (1 / (end_month - start_month)) - 1)
        return statistics.median(rates)

    def _observations(self, run, key, *, absent_event_zero=False):
        months = sorted(m for m in run if m > 0)
        if not months:
            raise ValueError("no post-opening observations")
        if months != list(range(1, months[-1] + 1)):
            raise ValueError("missing post-opening month")
        return [self._value(run[m], key, absent_event_zero=absent_event_zero) for m in months]

    def avg(self, arm: str, key: str) -> float:
        return statistics.median(statistics.mean(self._observations(run, key)) for run in self._runs(arm))

    def mx(self, arm: str, key: str) -> float:
        """Median of observed per-seed peaks; explicit absent events count as zero."""
        return statistics.median(max(self._observations(run, key, absent_event_zero=True))
                                 for run in self._runs(arm))

    def last(self, arm: str) -> int:
        return int(statistics.median(max(run) for run in self._runs(arm)))

    def check(self, expression: str) -> Dict[str, Any]:
        names = {"v": self.v, "d": self.d, "cmgr": self.cmgr, "avg": self.avg, "mx": self.mx, "last": self.last,
                 "abs": abs, "min": min, "max": max}
        try:
            result = eval(expression, {"__builtins__": {}}, names)
            if not isinstance(result, bool):
                raise ValueError("a check must evaluate to a boolean comparison")
            return {"check": expression, "passed": result}
        except Exception as error:
            return {"check": expression, "passed": False, "error": f"{type(error).__name__}: {error}"}


# ── running ──────────────────────────────────────────────────────────────
DEFAULT_MODEL = "gpt-6.1-sol"
SPLIT_FILES = {"heldout": HELDOUT, "dev": DEV}


def select(suite: dict, kind: str = "", wanted: set | None = None) -> list:
    cases = suite["cases"]
    if kind:
        cases = [c for c in cases if c.get("kind", "ab") == kind]
    if wanted:
        cases = [c for c in cases if c["id"] in wanted]
    return cases


def completion_issue(record: dict, case: dict) -> str | None:
    """Reject partial records: a run must cover its requested months or end on a terminal event."""
    try:
        if not isinstance(record, dict):
            return "record must be an object"
        if "terminated" in record and not isinstance(record["terminated"], bool):
            return "termination metadata must be boolean"
        months = {int(k): v for k, v in record["months"].items()}
        if not months or any(not isinstance(v, dict) for v in months.values()):
            return "missing or invalid observations"
        requested = case.get("months")
        if requested is None:
            return None
        last = max(months)
        if set(months) != set(range(last + 1)) or last < 1 or last > requested:
            return "observations must cover consecutive months 0 through the completed month"
        ended = months[last].get("ended")
        if "ended" in months[last] and (not finite_number(ended) or ended not in (0, 1, 2, 3)):
            return "invalid terminal status metric"
        if last < requested and not terminal_metrics(months[last]):
            return "successful record ended before its requested horizon without terminal evidence"
        if record.get("terminated") is False and (last < requested or case.get("score_at_end")):
            return "termination metadata contradicts completed episode"
        if case.get("score_at_end") and not finite_number(months[last].get("value_created")):
            return "scored episode has no finite terminal value"
        if "completed_months" in record and record["completed_months"] != last:
            return "completed-month metadata disagrees with observations"
        if "requested_months" in record and record["requested_months"] != requested:
            return "requested-month metadata disagrees with case"
    except (AttributeError, KeyError, TypeError, ValueError):
        return "malformed observations"
    return None


def run_one(suite, case, arm, seed, out: Path, model: str) -> str:
    dest = out / f"{case['id']}__{arm}__s{seed}.json"
    if dest.exists():
        cached = json.loads(dest.read_text())
        if isinstance(cached, dict) and cached.get("status") == "ok" and completion_issue(cached, case) is None:
            return "cached"
    client = create_llm_client(model=model, temperature=0, max_tokens=24000,
                               reasoning_effort="medium", timeout_s=900, retries=6)
    env = MDPEnv("startup", persona="default", utility_persona="default", dynamics_mode="llm", seed=seed,
                 init_idx=0, llm_client=client, dynamics_model=model)
    env.reset()
    if case.get("score_at_end"):
        # Whole-trajectory cases end the episode at their last month, so the engine scores it as the eval does.
        env.episode_length = int(case["months"])
    env.state = build_arm(suite, case, arm)
    env._plugin.on_reset(env)
    actions = arm_actions(case, arm)
    record = {"case": case["id"], "arm": arm, "seed": seed, "model": model,
              "requested_months": int(case["months"]),
              "months": {0: month_metrics(env.state, None)}, "steps": []}
    month, done = 0, False
    try:
        for month in range(1, int(case["months"]) + 1):
            action = deepcopy(actions.get(month, {}))
            # Conditional `respond` rules: answer a live term sheet or bid of the named kind if one exists.
            for rule in arm_responses(case, arm):
                if int(rule["month"]) != month:
                    continue
                live = [o for o in (env.state.get("fundraising") or {}).get("offers") or []
                        if o.get("status") == "live" and o.get("kind") == rule["kind"]]
                if live:
                    args = {"offer_id": live[0]["offer_id"], "response": rule.get("response", "accept")}
                    args.update({k: rule[k] for k in ("counter_valuation", "counter_amount") if k in rule})
                    action.setdefault("decisions", []).append({"name": "respond", "args": args})
                    record.setdefault("conditional_actions", []).append({"month": month, **args})
            state, _, done, info = env.step(action)
            if info.get("valid_action") is False:
                raise ValueError(f"month {month} action invalid: {info.get('errors')}")
            meta = deepcopy(info.get("dynamics_meta") or {})
            meta["_build_allocation"] = (state.get("_private") or {}).get("build_allocation") or []
            record["months"][month] = month_metrics(state, meta)
            record["steps"].append({"month": month, "dynamics_meta": meta, "warnings": info.get("warnings"),
                                    "state": {k: v for k, v in state.items() if not k.startswith("_")}})
            if done:
                break
        record.update(completed_months=month, terminated=bool(done))
        issue = completion_issue(record, case)
        if issue:
            raise ValueError(issue)
        record["status"] = "ok"
    except Exception as error:                                  # noqa: BLE001  (recorded, retried on resume)
        record.update(status="error", error=str(error), traceback=traceback.format_exc())
    record["usage"] = {k: getattr(env.dynamics, k, None) for k in ("total_input_tokens", "total_output_tokens",
                                                                    "total_api_calls", "total_retries")}
    dest.write_text(json.dumps(record, indent=1, default=str))
    return record["status"]


def score(suite, cases, out: Path, seeds=None) -> dict:
    """Programmatic checks on the median of seeds; every seed must have a complete record."""
    expected_seeds = list(suite["seeds"] if seeds is None else seeds)
    report = {"cases": []}
    for case in cases:
        runs, failures = {}, {}
        for arm in case["arms"]:
            completed, failures[arm] = [], {}
            for seed in expected_seeds:
                path = out / f"{case['id']}__{arm}__s{seed}.json"
                if not path.exists():
                    failures[arm][seed] = "missing"
                    continue
                try:
                    record = json.loads(path.read_text())
                except (ValueError, OSError) as error:
                    failures[arm][seed] = f"unreadable record: {error}"
                    continue
                issue = completion_issue(record, case) if record.get("status") == "ok" else None
                if issue:
                    failures[arm][seed] = issue
                elif record.get("status") == "ok":
                    completed.append({int(k): v for k, v in record["months"].items()})
                else:
                    failures[arm][seed] = record.get("error") or record.get("status") or "unknown failure"
            runs[arm] = completed
        if any(failures.values()):
            report["cases"].append({"id": case["id"], "status": "incomplete",
                                    "runs": {a: len(r) for a, r in runs.items()},
                                    "expected_seeds": expected_seeds, "failures": failures})
            continue
        checks = [Scorer(runs).check(c) for c in case["checks"]]
        per_seed = {seed: [Scorer({a: [r[i]] for a, r in runs.items()}).check(c) for c in case["checks"]]
                    for i, seed in enumerate(expected_seeds)}
        for index, check in enumerate(checks):
            errors = {seed: sc[index]["error"] for seed, sc in per_seed.items() if "error" in sc[index]}
            if errors:
                check.update(passed=False, error="per-seed evaluation errors: " + "; ".join(
                    f"seed {seed}: {error}" for seed, error in errors.items()))
        report["cases"].append({"id": case["id"], "kind": case.get("kind", "ab"), "group": case.get("group"),
                                "question": case.get("question"), "passed": sum(c["passed"] for c in checks),
                                "total": len(checks), "checks": checks, "per_seed_checks": per_seed,
                                "all_seeds_passed": all(c["passed"] for cs in per_seed.values() for c in cs)})
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report


def print_report(report: dict) -> None:
    done = [c for c in report["cases"] if c.get("status") != "incomplete"]
    for case in report["cases"]:
        if case.get("status") == "incomplete":
            print(f"  {case['id']}: incomplete {case['runs']}")
        elif case["passed"] < case["total"]:
            print(f"  {case['id']}: {case['passed']}/{case['total']}")
            for check in case["checks"]:
                if not check["passed"]:
                    print("    FAIL " + check["check"] + (f"  [{check['error']}]" if "error" in check else ""))
    passed = sum(c["passed"] for c in done)
    total = sum(c["total"] for c in done)
    print(f"  programmatic checks: {passed}/{total} passed over {len(done)} complete cases"
          f" ({len(report['cases']) - len(done)} incomplete)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", choices=sorted(SPLIT_FILES), default="heldout")
    parser.add_argument("--kind", choices=["ab", "sequence"], default="")
    parser.add_argument("--cases", default="")
    parser.add_argument("--seeds", default="")
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    suite = load(SPLIT_FILES[args.split])
    cases = select(suite, args.kind, {c for c in args.cases.split(",") if c})
    if not cases:
        raise SystemExit("no cases selected")
    seeds = [int(s) for s in args.seeds.split(",") if s] or suite["seeds"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = sorted(((c, a, s) for c in cases for a in c["arms"] for s in seeds), key=lambda j: -int(j[0]["months"]))
    start, finished, failed = time.time(), 0, 0
    print(f"{len(jobs)} runs ({len(cases)} cases, seeds {seeds}, "
          f"{args.model}), {args.workers} workers", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, suite, c, a, s, out, args.model): (c["id"], a, s)
                   for c, a, s in jobs}
        for future in as_completed(futures):
            try:
                status = future.result()
            except Exception as error:                  # noqa: BLE001
                status = f"error {type(error).__name__}: {error}"
            finished += 1
            failed += status.startswith("error")
            print(f"[{finished}/{len(jobs)} {time.time() - start:.0f}s, {failed} failed]",
                  *futures[future], status, flush=True)
    if failed:
        for path in sorted(out.glob("*__s*.json")):
            record = json.loads(path.read_text())
            if record.get("status") != "ok":
                print(f"  {path.name}: {record.get('error')}", file=sys.stderr)
        print(f"{failed}/{len(jobs)} runs failed", file=sys.stderr)
    report = score(suite, cases, out, seeds=seeds)
    print_report(report)
    sys.exit(1 if any(c.get("status") == "incomplete" for c in report["cases"]) else 0)


if __name__ == "__main__":
    main()
