"""Reject what the engine cannot apply or what would fabricate an outcome.

Three gates: management's action (`validate_action`), each dynamics stage's rows
(`judged_issues`), and an authored or resumed state (`state_issues`).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List

from .updates.common import (FOCUS_KEYS, FUNCTIONS, MAX_ANNUAL_SALARY, MAX_MONTHLY_SPEND, active_people, find, month, num,
                   ordinary_headcount, private)
from .updates.market import tape_issues

SHARE_TOLERANCE = 0.01
DECISION_NAMES = frozenset({"set_strategy", "set_offer", "pursue_customer", "hire_key_person", "part_ways",
                            "start_process", "respond", "shut_down"})   # actions.HANDLERS
QUALITY_FROM_READINESS = 0.5   # quality is judged once the product is usable
WIN_RATE_FREE_MOVE = 0.05      # the most win rate may move in a month without an observable cause
PRODUCT_MOVE = 0.1             # a readiness or quality change this large counts as an observable cause


# ── management's action ──────────────────────────────────────────────────
def validate_action(coerced: Dict[str, Any], step: int, state: Dict[str, Any],
                    active_structural: Dict[str, Any], errors: List[str],
                    validation_context: Dict[str, Any] | None = None) -> List[str]:
    plan = coerced.get("plan")
    if plan is not None:
        if not isinstance(plan, dict):
            errors.append("plan must be an object")
        else:
            errors.extend(_plan_issues(state, plan))
    raw = coerced.get("decisions")
    if raw is not None and not isinstance(raw, list):
        errors.append("decisions must be a list of {name, args}")
        raw = []
    # One shape only: a flat, one-key or bare-string item would pass the generic parser but reach the handlers
    # with no args (a crash or a silently skipped decision), so it is rejected here.
    for i, d in enumerate(raw or []):
        if not isinstance(d, dict) or not isinstance(d.get("name"), str) or set(d) - {"name", "args"} \
                or not isinstance(d.get("args", {}) or {}, dict):
            errors.append(f"decisions[{i}] must be {{\"name\": DECISION, \"args\": {{...}}}} (got {d!r:.120})")
        elif d["name"] not in DECISION_NAMES:
            errors.append(f"decisions[{i}]: unknown decision {d['name']!r}")
    decisions = [d for d in raw or [] if isinstance(d, dict)]
    starts =sum(1 for d in decisions if d.get("name") == "start_process")
    if starts > 1 or (starts and (state.get("fundraising") or {}).get("process")):
        errors.append("start_process: only one raise or sale process can be open at a time")
    responded = set()
    retiring = {(d.get("args") or {}).get("offer_id") for d in decisions
                if d.get("name") == "set_offer" and (d.get("args") or {}).get("retired") is True}
    offers = (state.get("fundraising") or {}).get("offers") or []
    priced_accepts = [d for d in decisions if d.get("name") == "respond" and (d.get("args") or {}).get("response") == "accept"
                      and (find(offers, "offer_id", (d.get("args") or {}).get("offer_id")) or {}).get("kind") == "priced"]
    if len(priced_accepts) > 1:
        errors.append("respond: a priced round sets one price; accept only one priced term sheet")
    # Departures are checked as a batch: one at a time, each looked legal against the original roster.
    leaving = {(d.get("args") or {}).get("person_id") for d in decisions if d.get("name") == "part_ways"}
    founders = {p["person_id"] for p in active_people(state, "founder")}
    if founders and founders <= leaving:
        errors.append("part_ways: these departures would leave no active founder; use shut_down")
    for d in decisions:
        args = d.get("args") or {}
        name = d.get("name")
        if name == "set_strategy" and not any(isinstance(args.get(k), str) and args[k].strip()
                                              for k in ("business_strategy", "product_strategy")):
            errors.append("set_strategy needs business_strategy or product_strategy")
        elif name == "set_offer":
            errors.extend(_offer_issues(state, args))
        elif name == "pursue_customer" and args.get("ask") == "partnership":
            kind = args.get("partnership_kind")
            if kind not in ("distribution", "supply", "data", "co_development"):
                errors.append("pursue_customer: a partnership needs partnership_kind (distribution, supply, data, "
                              "co_development)")
            elif args.get("expands"):
                errors.append("pursue_customer: only a contract can expand existing customers")
            elif kind == "distribution" and find(state.get("offers"), "offer_id", args.get("offer_id")) is None:
                errors.append(f"pursue_customer: a distribution partnership needs an existing offer_id "
                              f"(got {args.get('offer_id')!r})")
        elif name == "pursue_customer":
            offer = find(state.get("offers"), "offer_id", args.get("offer_id"))
            if offer is None:
                # New offers get their ID from the engine, so pursue them the month after creating them.
                errors.append(f"pursue_customer: unknown offer_id {args.get('offer_id')!r}")
            elif offer.get("retired") or args.get("offer_id") in retiring:
                errors.append(f"pursue_customer: offer {args.get('offer_id')} is retired")
            elif args.get("expands") and args.get("ask") != "contract":
                errors.append("pursue_customer: only a contract can expand existing customers")
            elif args.get("expands") and int(num(offer.get("paying_customers"))) < 1:
                errors.append(f"pursue_customer: offer {args.get('offer_id')} has no paying customers to expand")
        elif name == "part_ways":
            errors.extend(_part_ways_issues(state, args))
        elif name == "shut_down" and private(state).get("pending_exit"):
            errors.append(f"shut_down: a sale ({private(state)['pending_exit']['offer_id']}) is signed and binds the "
                          "company until it closes")
        elif name == "hire_key_person":
            if not _nonnegative_number(args.get("salary")) or args["salary"] > MAX_ANNUAL_SALARY:
                errors.append(f"hire_key_person: salary must be a finite number from 0 to {MAX_ANNUAL_SALARY:,.0f}")
        elif name == "start_process":
            if args.get("kind") in ("safe", "priced") and num(args.get("amount")) <= 0:
                errors.append("start_process: a safe or priced raise needs an amount above 0")
        elif name == "respond":
            offer = find((state.get("fundraising") or {}).get("offers"), "offer_id", args.get("offer_id"))
            if offer is None or offer.get("status") != "live":
                errors.append(f"respond: {args.get('offer_id')!r} is not a live offer")
            elif args.get("offer_id") in responded:
                errors.append(f"respond: {args.get('offer_id')} answered twice")
            elif offer.get("kind") == "acquisition" and private(state).get("pending_exit"):
                errors.append(f"respond: an acquisition ({private(state)['pending_exit']['offer_id']}) is already "
                              "signed; it binds the company until it closes")
            elif args.get("response") == "counter" and args.get("counter_valuation") is None \
                    and args.get("counter_amount") is None:
                errors.append("respond: a counter needs counter_valuation or counter_amount")
            elif args.get("response") == "counter":
                # The counterparty may accept management's terms as they stand, so they must be closable.
                errors.extend(financing_terms_issues(
                    offer.get("kind"),
                    args["counter_amount"] if args.get("counter_amount") is not None else offer.get("amount"),
                    args["counter_valuation"] if args.get("counter_valuation") is not None else offer.get("valuation"),
                    f"respond: counter on {offer['offer_id']}", state))
            responded.add(args.get("offer_id"))
    return []


def _plan_issues(state, plan) -> List[str]:
    issues = []
    for key in set(plan) - {"founder_focus", "build_focus", "budget"}:
        issues.append(f"plan: unknown field {key!r}")
    if "build_focus" in plan:
        issues += _build_focus_issues(state, plan["build_focus"])
    focus = plan.get("founder_focus")
    if focus is not None:
        if not isinstance(focus, dict) or set(focus) != set(FOCUS_KEYS):
            issues.append(f"plan.founder_focus must give exactly {FOCUS_KEYS}")
        elif any(not 0 <= num(v, -1) <= 1 for v in focus.values()):
            issues.append("plan.founder_focus shares must be between 0 and 1")
        elif sum(num(v) for v in focus.values()) > 1 + SHARE_TOLERANCE:
            issues.append("plan.founder_focus shares must sum to at most 1 (the rest runs the company)")
    budget = plan.get("budget")
    if budget is None:
        return issues
    if not isinstance(budget, dict):
        return issues + ["plan.budget must be an object"]
    for key in set(budget) - {"headcount_target", "salary_offer", "marketing_spend", "product_spend"}:
        issues.append(f"plan.budget: unknown field {key!r}")
    for key in ("headcount_target", "salary_offer"):
        row = budget.get(key)
        if row is None:
            continue
        if not isinstance(row, dict) or set(row) - set(FUNCTIONS):
            issues.append(f"plan.budget.{key} must be keyed by {FUNCTIONS}")
            continue
        for function, value in row.items():
            if not _nonnegative_number(value):
                issues.append(f"plan.budget.{key}.{function} must be a finite number >= 0")
            elif key == "headcount_target" and value != int(value):
                issues.append(f"plan.budget.headcount_target.{function} must be a whole number")
            elif key == "salary_offer" and value > MAX_ANNUAL_SALARY:
                issues.append(f"plan.budget.salary_offer.{function} must be at most {MAX_ANNUAL_SALARY:,.0f} a year")
    for key in ("marketing_spend", "product_spend"):
        spend = budget.get(key)
        if spend is not None and not _nonnegative_number(spend):
            issues.append(f"plan.budget.{key} must be a finite number >= 0")
        elif spend is not None and spend > MAX_MONTHLY_SPEND:
            issues.append(f"plan.budget.{key} must be at most {MAX_MONTHLY_SPEND:,.0f} a month")
    if issues:
        return issues
    current = state.get("plan") or {}
    targets = {**(current.get("headcount_target") or {}), **(budget.get("headcount_target") or {})}
    salaries = {**(current.get("salary_offer") or {}), **(budget.get("salary_offer") or {})}
    headcount = (state.get("team") or {}).get("headcount") or {}
    for function in FUNCTIONS:
        if num(targets.get(function)) > num(headcount.get(function)) and num(salaries.get(function)) <= 0:
            issues.append(f"plan.budget: opening {function} roles needs a salary_offer above 0")
    return issues


def _nonnegative_number(value: Any) -> bool:
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and value >= 0)


def _offer_issues(state, args) -> List[str]:
    issues = []
    if args.get("product_id") and find(state.get("products"), "product_id", args["product_id"]) is None:
        issues.append(f"set_offer: unknown product_id {args['product_id']!r}")
    if args.get("group_id") and find(state.get("customer_groups"), "group_id", args["group_id"]) is None:
        issues.append(f"set_offer: unknown group_id {args['group_id']!r}")
    if _bare_product(args):
        return issues
    if args.get("offer_id"):
        if find(state.get("offers"), "offer_id", args["offer_id"]) is None:
            issues.append(f"set_offer: unknown offer_id {args['offer_id']!r}")
        if args.get("group_id") or args.get("customer"):
            issues.append("set_offer: an offer's customer group is fixed; create a new offer for another group")
        offer = find(state.get("offers"), "offer_id", args["offer_id"]) or {}
        if args.get("product_id") and offer and args["product_id"] != offer.get("product_id"):
            issues.append(f"set_offer: {args['offer_id']} sells {offer.get('product_id')}; an offer's product is fixed "
                          "(give product alone to revise it, or create a new offer for another product)")
        if args.get("price_basis") not in (None, offer.get("price_basis")) and num(offer.get("paying_customers")) > 0:
            issues.append("set_offer: price_basis is fixed once an offer has paying customers (what they bought "
                          "does not change); create a new offer to sell on another basis")
        return issues
    if not (args.get("product_id") or args.get("product")):
        issues.append("set_offer: creating an offer needs product_id or a new product description")
    if not (args.get("group_id") or (args.get("customer") and args.get("customer_unit"))):
        issues.append("set_offer: creating an offer needs group_id or a new customer and customer_unit")
    missing = [k for k in ("price", "price_basis", "motion") if args.get(k) in (None, "")]
    if missing:
        issues.append(f"set_offer: creating an offer requires {missing}")
    return issues


def _bare_product(args) -> bool:
    """set_offer with only a product description creates a product and nothing on sale."""
    return bool(args.get("product")) and not any(args.get(k) for k in (
        "offer_id", "group_id", "customer", "customer_unit", "price", "price_basis", "pricing_structure", "motion",
        "retired"))


def _build_focus_issues(state, rows) -> List[str]:
    if not isinstance(rows, list):
        return ["plan.build_focus must be a list of {product_id, target, share}"]
    issues = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"product_id", "target", "share"}:
            issues.append("plan.build_focus rows need exactly product_id, target, share")
            continue
        if find(state.get("products"), "product_id", row["product_id"]) is None:
            issues.append(f"plan.build_focus: unknown product_id {row['product_id']!r}")
        if not isinstance(row["target"], str) or not row["target"].strip():
            issues.append("plan.build_focus: each row needs a target")
        if isinstance(row["share"], bool) or not isinstance(row["share"], (int, float)) or not 0 <= row["share"] <= 1:
            issues.append("plan.build_focus: shares must be between 0 and 1")
    if issues:
        return issues
    pairs = [(r.get("product_id"), r.get("target")) for r in rows if isinstance(r, dict)]
    if len(pairs) != len(set(pairs)):
        issues.append("plan.build_focus: each (product_id, target) pair may appear once")
    if rows and not issues and abs(sum(num(r["share"]) for r in rows) - 1) > SHARE_TOLERANCE:
        issues.append("plan.build_focus shares must sum to 1")
    return issues


def _part_ways_issues(state, args) -> List[str]:
    person = find(state.get("people"), "person_id", args.get("person_id"))
    if person is None or person.get("status") not in ("searching", "active"):
        return [f"part_ways: {args.get('person_id')!r} is not searching or active"]
    if person.get("kind") == "founder" and person.get("status") == "active" \
            and len(active_people(state, "founder")) <= 1:
        return ["part_ways: the last active founder cannot leave; use shut_down"]
    return []


# ── judged rows, per stage ───────────────────────────────────────────────
def judged_issues(state: Dict[str, Any], rows: Dict[str, Any], stage: str) -> List[str]:
    return {"execution": _execution, "commercial": _commercial, "capital": _capital,
            "valuation": _valuation}[stage](state, rows)


def _unique(rows, key, family) -> List[str]:
    seen, issues = set(), []
    for row in rows:
        if row.get(key) in seen:
            issues.append(f"{family}: {row.get(key)} appears twice")
        seen.add(row.get(key))
    return issues


def _execution(state, rows) -> List[str]:
    issues = []
    products = {p["product_id"]: p for p in state.get("products") or []}
    changed = set(private(state).get("changed_products") or [])
    judged = rows.get("product_judgments") or []
    issues += _unique(judged, "product_id", "product_judgments")
    for row in judged:
        product = products.get(row.get("product_id"))
        if product is None:
            issues.append(f"product_judgments: unknown product {row.get('product_id')}")
            continue
        needs_difficulty = product["product_id"] in changed or product.get("difficulty_hours") is None
        if needs_difficulty and row.get("difficulty_hours") is None:
            issues.append(f"product_judgments: {product['product_id']} is new, revised, or unsized; judge difficulty_hours")
        usable = num(product.get("readiness")) >= QUALITY_FROM_READINESS
        if usable and row.get("quality") is None:
            issues.append(f"product_judgments: {product['product_id']} has readiness of 0.5 or more; judge quality")
        if not usable and row.get("quality") is not None:
            issues.append(f"product_judgments: {product['product_id']} is below 0.5 readiness; quality stays null")
    for product_id in set(products) - {r.get("product_id") for r in judged}:
        issues.append(f"product_judgments: product {product_id} needs a row")
    expected = {(r["product_id"], r["target"]) for r in private(state).get("build_allocation") or []}
    given = [(r.get("product_id"), r.get("target")) for r in rows.get("build_efficiency") or []]
    if set(given) != expected or len(given) != len(set(given)):
        issues.append(f"build_efficiency: give exactly one row per build_focus row: {sorted(expected)}")
    seen_results = set()
    for row in rows.get("research_results") or []:
        key = (row.get("product_id"), row.get("target"))
        if key not in expected:
            issues.append(f"research_results: {key} is not one of this month's build_focus rows {sorted(expected)}")
        if key in seen_results:
            issues.append(f"research_results: at most one result per build_focus row; {key} appears twice")
        seen_results.add(key)
    # The work behind a due result is done; the world model judges what it shows, not whether it happened.
    for due in (private(state).get("research_due") or {}).values():
        key = (due["product_id"], due["target"])
        if key in expected and key not in seen_results:
            issues.append(f"research_results: the work on {key} reached its judged size; report the result "
                          "it produced and judge its significance")
    hiring = rows.get("hiring") or []
    issues += _unique(hiring, "function", "hiring")
    plan_targets = (state.get("plan") or {}).get("headcount_target") or {}
    headcount = (state.get("team") or {}).get("headcount") or {}
    for row in hiring:
        function = row.get("function")
        open_roles = max(0, int(num(plan_targets.get(function))) - int(num(headcount.get(function))))
        if int(num(row.get("hires"))) > open_roles:
            issues.append(f"hiring: {row.get('hires')} {function} hires exceed {open_roles} open roles")
        if int(num(row.get("departures"))) > ordinary_headcount(state, function):
            issues.append(f"hiring: {row.get('departures')} {function} departures exceed current staff")
    updates = rows.get("key_person_updates") or []
    issues += _unique(updates, "person_id", "key_person_updates")
    allowed = {"searching": {"searching", "active", "declined"}, "active": {"active", "departed"}}
    for row in updates:
        person = find(state.get("people"), "person_id", row.get("person_id"))
        if person is None or person.get("status") not in allowed:
            issues.append(f"key_person_updates: {row.get('person_id')} is not searching or active")
        elif row.get("status") not in allowed[person["status"]]:
            issues.append(f"key_person_updates: {row.get('person_id')} cannot go from {person['status']} "
                          f"to {row.get('status')}")
        elif row.get("status") == "active" and person["status"] == "searching" and (
                not str(row.get("background") or "").strip() or not row.get("skills")):
            issues.append(f"key_person_updates: {row.get('person_id')} joins and needs background and skills")
        elif row.get("status") == "departed" and person.get("kind") == "founder" and \
                len(active_people(state, "founder")) <= sum(
                    1 for r in updates if r.get("status") == "departed"
                    and (find(state.get("people"), "person_id", r.get("person_id")) or {}).get("kind") == "founder"):
            issues.append("key_person_updates: these departures would leave no active founder")
    judged_people = {r.get("person_id"): r for r in updates}
    for person in active_people(state):
        row = judged_people.get(person["person_id"]) or {}
        if person.get("skills") is None and not row.get("skills"):
            issues.append(f"key_person_updates: {person['person_id']} has no skills yet; judge them")
    if len(rows.get("team_condition") or []) != 1:
        issues.append("team_condition: exactly one row is required every month")
    changed = bool(private(state).get("strategy_changed"))
    if changed and len(rows.get("strategy_judgments") or []) != 1:
        issues.append("strategy_judgments: management changed the strategy; judge the change")
    if not changed and rows.get("strategy_judgments"):
        issues.append("strategy_judgments: the strategy did not change this month")
    return issues


def _commercial(state, rows) -> List[str]:
    issues = []
    offers = {o["offer_id"]: o for o in state.get("offers") or []}
    results = rows.get("offer_results") or []
    issues += _unique(results, "offer_id", "offer_results")
    by_id = {r.get("offer_id"): r for r in results}
    for offer_id, offer in offers.items():
        selling = not offer.get("retired") or int(num(offer.get("paying_customers"))) > 0
        if selling and offer_id not in by_id:
            issues.append(f"offer_results: offer {offer_id} needs a row")
    for row in results:
        offer = offers.get(row.get("offer_id"))
        if offer is None:
            issues.append(f"offer_results: unknown offer {row.get('offer_id')}")
        elif not offer.get("retired") and row.get("win_rate") is None:
            issues.append(f"offer_results: {offer['offer_id']} is on sale; judge win_rate")
        elif _unexplained_win_rate_jump(state, offer, row):
            issues.append(f"offer_results: {offer['offer_id']} win_rate moves {offer['win_rate']} -> "
                          f"{row['win_rate']} with no product, offer, or market change this month; move it at "
                          f"most {WIN_RATE_FREE_MOVE}")
    groups = {g["group_id"]: g for g in state.get("customer_groups") or []}
    sizing = rows.get("group_sizing") or []
    issues += _unique(sizing, "group_id", "group_sizing")
    traits = ("tam_annual_usd", "sales_cycle_months", "decisions_per_seller")
    unsized = {g: grp for g, grp in groups.items() if any(grp.get(t) is None for t in traits)}
    issues += _nesting_issues(groups, unsized, sizing)
    used = {o.get("group_id") for o in offers.values()}
    for group_id in unsized:
        if group_id in used and group_id not in {r.get("group_id") for r in sizing}:
            issues.append(f"group_sizing: group {group_id} is not fully sized yet; judge it once")
    deals = {d["deal_id"]: d for d in state.get("customer_deals") or []}
    updates = rows.get("deal_updates") or []
    issues += _unique(updates, "deal_id", "deal_updates")
    judged = {r.get("deal_id") for r in updates}
    now = month(state)
    for deal_id, deal in deals.items():
        if deal.get("status") == "open" and deal_id not in judged:
            issues.append(f"deal_updates: open deal {deal_id} needs a row")
    for row in updates:
        deal = deals.get(row.get("deal_id"))
        if deal is None:
            issues.append(f"deal_updates: unknown deal {row.get('deal_id')}")
        elif deal["status"] != "open":
            issues.append(f"deal_updates: deal {deal['deal_id']} is {deal['status']}; a won contract is now one "
                          "of its offer's customers and churns with the offer")
        elif row.get("status") not in ("open", "won", "lost"):
            issues.append(f"deal_updates: open deal {deal['deal_id']} can stay open, be won, or be lost")
        elif row.get("status") == "open" and int(num(row.get("decision_month"))) < now:
            issues.append(f"deal_updates: open deal {deal['deal_id']} needs a decision_month of {now} or later")
        elif deal.get("ask") == "contract" and row.get("ends_month") is not None \
                and (deal.get("expands") or int(num(row["ends_month"])) < int(num(row.get("decision_month")))):
            issues.append(f"deal_updates: {deal['deal_id']}: ends_month is only for a fixed-term pilot or trial, the "
                          "last month of its term counted from decision_month (null for an ongoing contract)")
        elif row.get("status") == "won" and deal.get("ask") == "interview" and num(row.get("monthly_value")) > 0:
            issues.append(f"deal_updates: an interview ({deal['deal_id']}) carries no revenue")
        elif row.get("status") == "won" and deal.get("partnership_kind") == "supply" and \
                row.get("ends_month") is None:
            issues.append(f"deal_updates: a won supply partnership ({deal['deal_id']}) needs ends_month, the "
                          "last month its terms apply")
        elif row.get("status") == "won" and deal.get("ask") == "partnership" and \
                deal.get("partnership_kind") != "supply" and num(row.get("monthly_value")) > 0:
            issues.append(f"deal_updates: only a supply partnership ({deal['deal_id']}) carries a monthly value "
                          "(its credit); other partnerships act through leads, build work, and evidence")
    return issues


def _nesting_issues(groups, unsized, sizing) -> List[str]:
    """Each new group nests one way or the other: under a parent sized already or in the same response, or over
    the existing groups it contains, with TAMs that fit (a parent at least as large as what it holds)."""
    issues: List[str] = []
    rows = {r.get("group_id"): r for r in sizing}
    parents = {g: grp.get("parent_group_id") for g, grp in groups.items()}

    def tam(group_id):
        row = rows.get(group_id) if group_id in unsized else None
        return num((row or groups.get(group_id) or {}).get("tam_annual_usd"))

    for row in sizing:
        group_id, parent = row.get("group_id"), row.get("parent_group_id")
        if group_id not in groups:
            issues.append(f"group_sizing: unknown group {group_id}")
            continue
        if group_id not in unsized:
            issues.append(f"group_sizing: {group_id} is already sized; its traits are fixed")
            continue
        if parent is not None and (parent == group_id or parent not in groups
                                   or (parent in unsized and parent not in rows)):
            issues.append(f"group_sizing: parent_group_id {parent!r} must be another group that is sized already "
                          "or in this response, or null")
            continue
        if parents.get(group_id) is None and parent is not None:
            parents[group_id] = parent
            if tam(group_id) > tam(parent):
                issues.append(f"group_sizing: {group_id} is part of {parent} but its TAM {tam(group_id):,.0f} is "
                              f"above the parent's {tam(parent):,.0f}")
        for child in row.get("contains_group_ids") or []:
            if child not in groups or child in (group_id, parents.get(group_id)):
                issues.append(f"group_sizing: {group_id} contains_group_ids names {child!r}; it must be another "
                              "existing group, not its own parent")
            elif parents.get(child) not in (None, parents.get(group_id)):
                issues.append(f"group_sizing: {child} is already part of {parents[child]}; nest {group_id} with "
                              f"that group instead")
            else:
                parents[child] = group_id
                if tam(child) > tam(group_id):
                    issues.append(f"group_sizing: {group_id} contains {child} but its TAM {tam(group_id):,.0f} is "
                                  f"below {child}'s {tam(child):,.0f}")
    for group_id in parents:
        seen = []
        while group_id is not None and group_id not in seen:
            seen.append(group_id)
            group_id = parents.get(group_id)
        if group_id is not None:
            issues.append(f"group_sizing: parent_group_id and contains_group_ids make a cycle through {group_id}")
            break
    return issues


def _capital(state, rows) -> List[str]:
    issues = []
    fundraising = state.get("fundraising") or {}
    process = fundraising.get("process")
    updates = rows.get("process_updates") or []
    if process and len(updates) != 1:
        issues.append("process_updates: a process is open; exactly one row is required")
    if not process and updates:
        issues.append("process_updates: no process is open")
    now = month(state)
    for row in rows.get("new_offers") or []:
        kind = row.get("kind")
        issues += financing_terms_issues(kind, row.get("amount"), row.get("valuation"), "new_offers", state)
        if kind == "accelerator" and (process or {}).get("kind") != "accelerator":
            issues.append("new_offers: accelerator offers answer an accelerator application only")
        if int(num(row.get("expires_month"))) < now + 1:
            issues.append(f"new_offers: expires_month must be {now + 1} or later")
    countered = {o["offer_id"] for o in fundraising.get("offers") or [] if o.get("status") == "countered"}
    replies = rows.get("counter_replies") or []
    issues += _unique(replies, "offer_id", "counter_replies")
    replied = {r.get("offer_id") for r in replies}
    for offer_id in countered - replied:
        issues.append(f"counter_replies: management countered {offer_id}; reply to it")
    for offer_id in replied - countered:
        issues.append(f"counter_replies: {offer_id} was not countered")
    for row in replies:
        offer = find(fundraising.get("offers"), "offer_id", row.get("offer_id"))
        if offer is not None and row.get("reply") == "revise":
            # A revision is a new offer on the same deal: the same terms must hold.
            issues += financing_terms_issues(
                offer.get("kind"), row["amount"] if row.get("amount") is not None else offer.get("amount"),
                row["valuation"] if row.get("valuation") is not None else offer.get("valuation"),
                f"counter_replies: {offer['offer_id']} revised", state)
    return issues


# A sheet that hands investors more than this share of the company is not a real offer (priced or SAFE alike).
MAX_INVESTOR_SHARE = 0.8


def financing_terms_issues(kind: Any, amount: Any, valuation: Any, label: str,
                           state: Dict[str, Any] | None = None) -> List[str]:
    """The terms any offer must have to close, whoever proposed them: a new sheet, management's counter, or a
    counterparty's revision. With `state`, the share of the company the deal hands over includes the SAFEs it
    stacks on or converts, so ownership is never clipped after the money is booked."""
    issues = []
    if kind != "acquisition" and num(amount) <= 0:
        issues.append(f"{label}: a {kind} offer needs an amount above 0")
    if num(valuation) <= 0:
        issues.append(f"{label}: a {kind} offer needs a valuation above 0 (pre-money, post-money cap, or price)")
    if kind in ("priced", "safe") and 0 < num(amount) < max(1_000.0, 1e-4 * num(valuation)):
        issues.append(f"{label}: a {kind} offer of {num(amount):,.2f} against a valuation of "
                      f"{num(valuation):,.0f} looks like the wrong unit; give amounts and valuations in dollars")
    if kind == "priced" and num(amount) / max(1.0, num(valuation) + num(amount)) > MAX_INVESTOR_SHARE:
        issues.append(f"{label}: a priced round selling more than 80% of the company is not a real offer")
    if kind in ("safe", "accelerator") and num(amount) / max(1.0, num(valuation)) > MAX_INVESTOR_SHARE:
        issues.append(f"{label}: a {kind} promising more than 80% of the company (amount / cap) is not a real offer")
    if state is not None and not issues and kind in ("safe", "accelerator", "priced"):
        from .updates.capital import unconverted_safes
        safes = unconverted_safes(state)
        if kind == "priced":
            pre = num(valuation)
            share = sum(s["principal"] / min(s["cap"], pre) if s.get("cap") else s["fraction"] for s in safes)
            share += num(amount) / (pre + num(amount))
            what = "its converting SAFEs and new money hand"
        else:
            share = sum(s["fraction"] for s in safes) + num(amount) / num(valuation)
            what = "it and the SAFEs already outstanding promise"
        if share > MAX_INVESTOR_SHARE:
            issues.append(f"{label}: {what} investors {share:.0%} of the company; above 80% is not a real offer")
    return issues


def _valuation(state, rows) -> List[str]:
    return [] if len(rows.get("terminal_marks") or []) == 1 else ["terminal_marks: exactly one row is required"]


def _unexplained_win_rate_jump(state, offer, row) -> bool:
    """A large win-rate move needs a change the engine can see, not just persuasive text.

    Accepted causes: the offer is new or its price, motion, or retirement changed; its product's readiness or
    quality moved by PRODUCT_MOVE this month; or the market tape brought a new event or market change.
    """
    before, after = offer.get("win_rate"), row.get("win_rate")
    if before is None or after is None or abs(float(after) - float(before)) <= WIN_RATE_FREE_MOVE + 1e-9:
        return False
    priv = private(state)
    if offer["offer_id"] in (priv.get("changed_offers") or []) or priv.get("market_changed_month") == month(state):
        return False
    if num((priv.get("blocker_resolved_month") or {}).get(offer.get("product_id")), -9) >= month(state) - 1:
        return False      # a customer blocker was resolved this month or last
    start = (priv.get("products_at_start") or {}).get(offer.get("product_id")) or {}
    product = find(state.get("products"), "product_id", offer.get("product_id")) or {}
    for key in ("readiness", "quality"):
        if abs(num(product.get(key)) - num(start.get(key))) >= PRODUCT_MOVE:
            return False
    return True


# ── authored or resumed state ────────────────────────────────────────────
def state_issues(state: Dict[str, Any]) -> List[str]:
    issues = []
    cap = state.get("cap_table") or {}
    total = sum(num(cap.get(k)) for k in ("founders_fraction", "employees_fraction", "investors_fraction"))
    if abs(total - 1) > 1e-4:
        issues.append(f"cap_table: founder, employee, and investor fractions sum to {total:.6f}, not 1")
    priv = state.get("_private") or {}
    holdings = priv.get("holdings") or {}
    people = {p.get("person_id"): p for p in state.get("people") or []}
    for pid in holdings:
        if pid not in people:
            issues.append(f"_private.holdings: {pid} is not in people")
    founders = sum(v for pid, v in holdings.items() if (people.get(pid) or {}).get("kind") == "founder")
    if abs(founders - num(cap.get("founders_fraction"))) > 1e-4:
        issues.append("cap_table.founders_fraction does not match the founders' holdings")
    if not active_people(state, "founder") and (state.get("company_status") or {}).get("status") == "operating":
        issues.append("people: an operating company needs an active founder")
    focus = (state.get("plan") or {}).get("founder_focus") or {}
    if sum(num(v) for v in focus.values()) > 1 + SHARE_TOLERANCE:
        issues.append("plan.founder_focus must sum to at most 1")
    headcount = (state.get("team") or {}).get("headcount") or {}
    for function in FUNCTIONS:
        executives = sum(1 for p in active_people(state, "executive") if p.get("function") == function)
        if int(num(headcount.get(function))) < executives:
            issues.append(f"team.headcount.{function} is below its active executives")
    products = {p.get("product_id") for p in state.get("products") or []}
    groups = {g.get("group_id") for g in state.get("customer_groups") or []}
    for offer in state.get("offers") or []:
        if offer.get("product_id") not in products or offer.get("group_id") not in groups:
            issues.append(f"offers: {offer.get('offer_id')} names a missing product or customer group")
    if "tape" in priv:
        issues += tape_issues(priv["tape"])
    return issues
