"""Month-end accounting: revenue, costs, cash, metrics, history, insolvency."""
from __future__ import annotations

from typing import Any, Dict, List

from .common import (FUNCTIONS, HISTORY_MONTHS, LOADED_COST_MULTIPLIER, OVERHEAD_PER_EMPLOYEE_MONTHLY,
                   RECURRING_BASES, active_people, find, month, num, ordinary_headcount, private)


def update(state: Dict[str, Any], warnings: List[str]) -> None:
    """Close the month: book revenue and costs against cash, record history, check solvency."""
    if (state.get("company_status") or {}).get("status") != "operating":
        return
    fin = state.setdefault("financials", {})
    burn = refresh_metrics(state, cash_moves=True)
    history = state.setdefault("financial_history", [])
    history.append({"company_age_months": month(state), "monthly_revenue": fin["monthly_revenue"],
                    "arr": fin["arr"], "monthly_net_burn": burn, "cash": fin["cash"],
                    "total_headcount": total_headcount(state),
                    "paying_customers": paying_customers(state)})
    del history[:-HISTORY_MONTHS]
    record_product_evidence(state)
    if fin["cash"] < 0:
        state["company_status"]["status"] = "insolvent"
        private(state)["terminal"] = {"company_equity_value": 0.0, "equity_value_for_scoring": 0.0,
                                      "basis": f"Ran out of cash at company age {month(state)}."}
        warnings.append("cash went negative; the company is insolvent")


EVIDENCE_MONTHS = 4                    # now plus three months back


def record_product_evidence(state: Dict[str, Any]) -> None:
    """Keep each product's judged quality and what its offers' customers did, for the quality judgment's
    month-on-month comparison (`prompt.product_evidence`)."""
    rows = private(state).setdefault("product_evidence", [])
    rows.append({"month": month(state),
                 "quality": {p["product_id"]: p.get("quality") for p in state.get("products") or []},
                 "offers": {o["offer_id"]: {"product_id": o.get("product_id"),
                                            "paying_customers": int(num(o.get("paying_customers"))),
                                            "win_rate": o.get("win_rate"), "churn_rate": o.get("churn_rate"),
                                            "top_blockers": len(o.get("top_blockers") or [])}
                            for o in state.get("offers") or [] if not o.get("retired")}})
    del rows[:-EVIDENCE_MONTHS]


def paying_customers(state: Dict[str, Any]) -> int:
    """Customers on priced offers. A $0 offer's paying_customers field counts free users, who are not paying."""
    return sum(int(num(o.get("paying_customers"))) for o in state.get("offers") or [] if num(o.get("price")) > 0)


def refresh_metrics(state: Dict[str, Any], cash_moves: bool = False) -> float:
    """Recompute every financial metric from the current offers (won contracts included), team, and plan.

    With `cash_moves`, this month's net burn is charged to cash (month close);
    without it, cash is left alone (an authored opening). Returns the net burn.
    """
    offers = state.get("offers") or []
    revenue = recurring = gross_profit = 0.0
    for offer in offers:
        revenue += offer["monthly_revenue"]
        gross_profit += offer["monthly_revenue"] * num(offer.get("gross_margin"))
        if offer.get("price_basis") in RECURRING_BASES:
            recurring += offer["monthly_revenue"]
    payroll = monthly_payroll(state)
    headcount = total_headcount(state)
    one_time = sum(num(c.get("amount")) for c in private(state)["one_time_costs"]) if cash_moves else 0.0
    plan = state.get("plan") or {}
    # Won supply partnerships pay part of product spend (credits) while their terms last.
    now = int(num((state.get("clock") or {}).get("company_age_months")))
    credits = sum(num(d.get("monthly_value")) for d in state.get("customer_deals") or []
                  if d.get("ask") == "partnership" and d.get("partnership_kind") == "supply"
                  and d.get("status") == "won" and int(num(d.get("ends_month"))) >= now)
    product_spend = max(0.0, num(plan.get("product_spend")) - credits)
    other = (num(plan.get("marketing_spend")) + product_spend
             + OVERHEAD_PER_EMPLOYEE_MONTHLY * (headcount - len(active_people(state, "founder"))) + one_time)
    burn = round(payroll + other - gross_profit, 2)
    fin = state.setdefault("financials", {})
    if cash_moves:
        fin["cash"] = round(num(fin.get("cash")) - burn, 2)
    fin.update(monthly_revenue=round(revenue, 2), arr=round(12 * recurring, 2), monthly_net_burn=burn,
               runway_months=round(fin["cash"] / burn, 1) if burn > 0 and fin["cash"] > 0 else None,
               revenue_growth_3m=_growth(state.get("financial_history") or [], revenue, 12 * recurring))
    fin["revenue_growth_annualized"] = _yearly_multiple(state.get("financial_history") or [], revenue,
                                                        12 * recurring)
    return burn


def monthly_payroll(state: Dict[str, Any]) -> float:
    team = state.get("team") or {}
    annual = sum(num(p.get("annual_salary")) for p in active_people(state))
    annual += sum(ordinary_headcount(state, f) * num((team.get("average_salary") or {}).get(f)) for f in FUNCTIONS)
    return annual * LOADED_COST_MULTIPLIER / 12


def total_headcount(state: Dict[str, Any]) -> int:
    founders = len(active_people(state, "founder"))
    return founders + sum(int(num(((state.get("team") or {}).get("headcount") or {}).get(f))) for f in FUNCTIONS)


GROWTH_BASE_ARR = 250_000.0             # below this run-rate a multiple says little; read the revenue level instead


def _yearly_multiple(history: List[Dict[str, Any]], revenue: float, arr: float = 0.0) -> float | None:
    """Trailing growth as investors read it: this month's ARR over ARR twelve months ago. Null with under twelve
    months of history (squaring a shorter window turned single wins into yearly multiples) or from a run-rate base
    below GROWTH_BASE_ARR (one-time revenue counts only for a company that had no recurring revenue then)."""
    months = 12
    if len(history) < months:
        return None
    then = history[-months]
    if num(then.get("arr")) > 0:
        base, now = num(then["arr"]), arr
    else:
        base, now = 12 * num(then.get("monthly_revenue")), 12 * revenue
    if base < GROWTH_BASE_ARR:
        return None
    return round(now / base, 2)


def _growth(history: List[Dict[str, Any]], revenue: float, arr: float = 0.0) -> float | None:
    """Compound monthly growth over three months; null without revenue three months ago.

    Recurring revenue when the company had some three months ago, so one-time fees cannot spike the rate
    investors read; total revenue for a company with none.
    """
    if len(history) < 3:
        return None
    if num(history[-3].get("arr")) > 0:
        return round((arr / num(history[-3]["arr"])) ** (1 / 3) - 1, 4)
    base = num(history[-3].get("monthly_revenue"))
    if base <= 0:
        return None
    return round((revenue / base) ** (1 / 3) - 1, 4)
