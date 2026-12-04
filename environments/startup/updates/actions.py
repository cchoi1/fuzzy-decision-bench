"""Apply management's plan and decisions at the start of a month.

Management writes intent only. Every decision is also logged to
`_private.requests` so the world model judges each one (see `prompt`).
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List

from . import build
from .capital import founder_payout, issue_grant, return_pool_grants, return_unvested, untracked_tenure
from .common import (DECISIONS_PER_EXECUTIVE, FOCUS_KEYS, FUNCTIONS, LOADED_COST_MULTIPLIER, MAX_CUSTOMER_GROUPS,
                   MAX_LIVE_OFFERS, PROCESS_MONTHS, PURSUITS_PER_SELLER, SEVERANCE_MONTHS, SEVERANCE_MONTHS_PER_YEAR,
                   decision_limit, find, month, new_id, num, ordinary_headcount, private, pursuit_limit, record)


def apply_month_start(state: Dict[str, Any], action: Dict[str, Any], warnings: List[str]) -> None:
    priv = private(state)
    priv["requests"] = []
    priv["one_time_costs"] = []
    priv["changed_offers"] = []
    priv["changed_products"] = []
    priv.pop("strategy_changed", None)
    _apply_plan(state, (action or {}).get("plan") or {}, warnings)
    # Positions in the action's own list, so `plugin` can show the world model exactly the decisions applied.
    items = [(i, item) for i, item in enumerate((action or {}).get("decisions") or []) if isinstance(item, dict)]
    # Management's bandwidth: decisions past the month's limit are not taken. Named pursuits have their own limit,
    # set by who sells (`pursuit_limit`), so they do not use it up.
    limit, counted, kept, dropped = decision_limit(state), 0, [], []
    for i, item in items:
        if item.get("name") != "pursue_customer":
            counted += 1
            if counted > limit:
                dropped.append(item.get("name"))
                continue
        kept.append((i, item))
    if dropped:
        warnings.append(f"decisions: management can act on at most {limit} decisions a month (8 for the founders "
                        f"plus {DECISIONS_PER_EXECUTIVE} per executive); the last {len(dropped)} "
                        f"({', '.join(map(str, dropped))}) were not taken")
    # What the engine actually did: the world model is shown only these (`plugin`), not decisions dropped past a
    # limit or refused by a handler (a refusal always leaves a warning).
    applied = []
    for n, (index, item) in enumerate(kept):
        handler = HANDLERS.get(item.get("name"))
        if handler is None:
            warnings.append(f"unknown decision {item.get('name')!r} ignored")
            continue
        before = len(warnings)
        handler(state, dict(item.get("args") or {}), warnings)
        if len(warnings) == before:
            applied.append(index)
        if (state.get("company_status") or {}).get("status") == "shut_down":
            rest = [i.get("name") for _, i in kept[n + 1:]]
            if rest:
                warnings.append(f"decisions after shut_down were not taken: {', '.join(map(str, rest))}")
            break
    priv["applied_decisions"] = applied
    build.snapshot(state)


# ── plan ──────────────────────────────────────────────────────────────────
def _apply_plan(state: Dict[str, Any], plan: Dict[str, Any], warnings: List[str]) -> None:
    """Apply plan changes and log each as {from, to}, so the world model sees what actually moved."""
    current = state.setdefault("plan", {})
    if isinstance(plan.get("founder_focus"), dict):
        new = {k: float(num(plan["founder_focus"].get(k))) for k in FOCUS_KEYS}
        if new != current.get("founder_focus"):
            record(state, "set_focus", founder_focus={"from": current.get("founder_focus"), "to": new})
        current["founder_focus"] = new
    if isinstance(plan.get("build_focus"), list):
        new = [{"product_id": r["product_id"], "target": r["target"], "share": float(r["share"])}
               for r in plan["build_focus"]]
        if new != current.get("build_focus"):
            record(state, "set_build_focus", build_focus={"from": current.get("build_focus"), "to": new})
        current["build_focus"] = new
    budget = plan.get("budget") if isinstance(plan.get("budget"), dict) else {}
    changes: Dict[str, Any] = {}
    for key in ("headcount_target", "salary_offer"):
        if isinstance(budget.get(key), dict):
            row = current.setdefault(key, {})
            for function in FUNCTIONS:
                if function in budget[key]:
                    value = budget[key][function]
                    value = int(num(value)) if key == "headcount_target" else float(num(value))
                    if value != row.get(function):
                        changes[f"{key}.{function}"] = {"from": row.get(function), "to": value}
                    row[function] = value
    for key in ("marketing_spend", "product_spend"):
        if key in budget:
            value = float(num(budget[key]))
            if value != current.get(key):
                changes[key] = {"from": current.get(key), "to": value}
            current[key] = value
    if changes:
        record(state, "set_budget", changes=changes)
    if budget:
        _lay_off(state, warnings)


def _lay_off(state: Dict[str, Any], warnings: List[str]) -> None:
    """Lowering a headcount target below current headcount lays people off now, with severance."""
    team = state.setdefault("team", {})
    for function in FUNCTIONS:
        target = int(num(state["plan"]["headcount_target"].get(function)))
        current = int(num(team["headcount"].get(function)))
        if target >= current:
            continue
        cut = min(current - target, ordinary_headcount(state, function))
        if cut < current - target:
            warnings.append(f"{function}: executives are not laid off by headcount targets; use part_ways")
        if cut <= 0:
            continue
        ordinary = ordinary_headcount(state, function)
        average = num(team["average_salary"].get(function))
        leavers = _cut_newest(state, function, cut, average, ordinary)
        team["headcount"][function] = current - cut
        # Those who stay keep their own pay: the average drops the leavers' actual salaries, not the blend.
        paid = sum(count * salary for count, _, salary, _ in leavers)
        return_pool_grants(state, [(count, tenure, grant) for count, tenure, _, grant in leavers])
        team["average_salary"][function] = (max(0.0, average * ordinary - paid) / (ordinary - cut)
                                            if ordinary > cut else 0.0)
        private(state)["one_time_costs"].append(
            {"reason": f"severance for {cut} {function} layoffs",
             "amount": sum(salary * LOADED_COST_MULTIPLIER / 12 * count
                           * (SEVERANCE_MONTHS + SEVERANCE_MONTHS_PER_YEAR * tenure / 12)
                           for count, tenure, salary, _ in leavers)})
        record(state, "layoff", function=function, count=cut)


def _cut_newest(state: Dict[str, Any], function: str, cut: int, average: float, ordinary: int) -> list:
    """Lay off the most recent hires first. Returns (count, tenure in months, annual salary, grant per head) per
    group laid off.
    Cohorts carry the salary they were hired at; staff with no tracked cohort are paid what the rest of the
    function's payroll leaves."""
    cohorts = private(state).get("hire_cohorts", {}).get(function) or []
    tracked = sum(int(c[1]) for c in cohorts)
    tracked_pay = sum(int(c[1]) * (num(c[2]) if len(c) > 2 else average) for c in cohorts)
    untracked = max(0, ordinary - tracked)
    untracked_salary = max(0.0, average * ordinary - tracked_pay) / untracked if untracked else average
    leavers, left = [], cut
    while left and cohorts:
        cohort = cohorts[-1]
        take = min(left, int(cohort[1]))
        leavers.append((take, max(0, month(state) - int(cohort[0])), num(cohort[2]) if len(cohort) > 2 else average,
                        num(cohort[3]) if len(cohort) > 3 else 0.0))
        left -= take
        if take == int(cohort[1]):
            cohorts.pop()
        else:
            cohort[1] = int(cohort[1]) - take
    if left:
        leavers.append((left, untracked_tenure(state), untracked_salary,
                        num((private(state).get("untracked_grant_each") or {}).get(function))))
    return leavers


# ── decisions ─────────────────────────────────────────────────────────────
def _set_strategy(state, args, warnings):
    strategy = state.setdefault("strategy", {})
    changed = {k: args[k] for k in ("business_strategy", "product_strategy")
               if isinstance(args.get(k), str) and args[k].strip() and args[k] != strategy.get(k)}
    if not changed:
        return
    strategy.update(changed)
    private(state)["strategy_changed"] = True
    record(state, "set_strategy", **changed)


OFFER_FIELDS = ("price", "price_basis", "pricing_structure", "motion", "retired")
# Rates a new offer starts with until the world model judges them.
NEW_OFFER_FUNNEL = {"lead_rate": 0.0, "referral_rate": 0.0, "win_rate": None, "churn_rate": 0.0, "pipeline": 0,
                    "paying_customers": 0, "new_customers": 0, "churned_customers": 0,
                    "starting_revenue_per_customer": 0.0, "expansion_rate": 0.0,
                    "monthly_revenue": 0.0, "gross_margin": 0.0, "top_blockers": []}


def _set_offer(state, args, warnings):
    # Every check comes before any change, so a rejected set_offer leaves no product, revision, or group behind.
    if args.get("offer_id"):
        offer = find(state.get("offers"), "offer_id", args["offer_id"])
        if offer is None:
            warnings.append(f"set_offer: unknown offer {args['offer_id']!r}")
            return
        # A null argument means "not given", as the action validator reads it, never "clear this field".
        changes = {k: args[k] for k in OFFER_FIELDS if args.get(k) is not None and args[k] != offer.get(k)}
        if offer.get("retired") and changes.get("retired") is False and _live_offers(state) >= MAX_LIVE_OFFERS:
            warnings.append(f"set_offer: {MAX_LIVE_OFFERS} offers are already on sale; retire one first")
            return
        # `product` on an existing offer revises the product that offer sells.
        _product(state, {**args, "product_id": offer.get("product_id")} if args.get("product") else args)
        # Logged as from/to: the world model reads a bare new value as no change.
        logged = {k: {"from": offer.get(k), "to": v} for k, v in changes.items()}
        offer.update(changes)
        if "motion" in changes:
            # A new way of reaching buyers starts its inflow from nothing, like a new offer; the customers it
            # already has stay.
            # Open named contracts are still in negotiation and stay in the pipeline.
            named = _open_contracts(state, offer["offer_id"])
            offer.update(lead_rate=0.0, referral_rate=0.0, pipeline=len(named))
            ((private(state).get("funnel") or {}).get(offer["offer_id"]) or {})["pipeline"] = float(len(named))
        if "price" in changes and num(logged["price"]["from"]) <= 0 < num(changes["price"]) \
                and not changes.get("retired"):
            # Free users of a free offer pay nothing; charging them makes them prospects who must convert, not
            # paying customers. Customers on won named contracts already pay their contract and stay.
            memory = (private(state).get("funnel") or {}).get(offer["offer_id"]) or {}
            if "contracts" in memory:
                named = int(round(num(memory["contracts"])))
            else:                                # a state from before contract customers were tracked
                named = sum(1 for d in state.get("customer_deals") or [] if d.get("offer_id") == offer["offer_id"]
                            and d.get("ask") == "contract" and d.get("status") == "won" and not d.get("expands"))
            contracted = min(int(num(offer.get("paying_customers"))), named)
            users = int(num(offer.get("paying_customers"))) - contracted
            if users > 0:
                offer.update(paying_customers=contracted, pipeline=int(num(offer.get("pipeline"))) + users)
                memory = private(state).setdefault("funnel", {}).setdefault(
                    offer["offer_id"], {"pipeline": 0.0, "new": 0.0, "churn": 0.0})
                memory["pipeline"] = num(memory.get("pipeline")) + users
                logged["paying_customers"] = {"from": users + contracted, "to": contracted,
                                              "note": f"{users} free users moved to the pipeline"}
        elif "price" in changes and num(changes["price"]) <= 0 < num(logged["price"]["from"]):
            # Made free: its customers stop paying and stay on as free users; named contracts keep their terms.
            memory = (private(state).get("funnel") or {}).get(offer["offer_id"]) or {}
            if "contract_revenue" in memory:
                contract = num(memory["contract_revenue"])
            else:                                # a state from before contract revenue was tracked
                contract = sum(num(d.get("monthly_value")) for d in state.get("customer_deals") or []
                               if d.get("offer_id") == offer["offer_id"] and d.get("ask") == "contract"
                               and d.get("status") == "won" and not d.get("expands"))
            kept = round(min(num(offer.get("monthly_revenue")), contract), 2)
            logged["monthly_revenue"] = {"from": offer.get("monthly_revenue"), "to": kept,
                                         "note": "customers are now free users; named contracts keep paying"}
            offer["monthly_revenue"] = kept
        if changes.get("retired"):
            # Retired offers stop selling, so their open prospects lapse rather than wait for a reopening: named
            # contracts still open are lost, and wins still waiting for sellers or market room never sign.
            offer["pipeline"] = 0
            ((private(state).get("funnel") or {}).get(offer["offer_id"]) or {})["pipeline"] = 0.0
            for deal in _open_contracts(state, offer["offer_id"]):
                deal.update(status="lost", learning="Lost: the offer was retired before the customer decided.")
                record(state, "deal_lost", deal_id=deal["deal_id"], monthly_value=0.0, reason="offer retired")
            from .funnel import drop_waiting_wins
            drop_waiting_wins(state, offer["offer_id"], "offer retired")
        if changes:
            private(state)["changed_offers"].append(offer["offer_id"])
        record(state, "set_offer", offer_id=offer["offer_id"], changes=logged)
        return
    if not (args.get("group_id") or args.get("customer")):
        _product(state, args)                    # a product built before anything is put on sale
        return
    if not args.get("retired") and _live_offers(state) >= MAX_LIVE_OFFERS:
        warnings.append(f"set_offer: {MAX_LIVE_OFFERS} offers are already on sale; retire one first")
        return
    if not args.get("group_id") and len(state.get("customer_groups") or []) >= MAX_CUSTOMER_GROUPS:
        warnings.append(f"set_offer: {MAX_CUSTOMER_GROUPS} customer groups are already defined; sell to one of them")
        return
    product_id = _product(state, args)
    offer = {"offer_id": new_id(state, "offer"), "product_id": product_id, "group_id": _group(state, args),
             "price": float(num(args["price"])), "price_basis": args["price_basis"],
             "pricing_structure": args.get("pricing_structure") or "flat",
             "motion": args["motion"], "retired": bool(args.get("retired", False)),
             **NEW_OFFER_FUNNEL}
    state.setdefault("offers", []).append(offer)
    private(state)["changed_offers"].append(offer["offer_id"])
    record(state, "set_offer", created=True, **{k: offer[k] for k in ("offer_id", "product_id", "group_id")},
           **{k: offer[k] for k in OFFER_FIELDS})


def _product(state, args) -> str | None:
    """Create a product from a description, revise one, or pass an existing ID through."""
    products = state.setdefault("products", [])
    if args.get("product_id"):
        product = find(products, "product_id", args["product_id"])
        if args.get("product") and args["product"] != product["description"]:
            product["description"] = args["product"]
            private(state)["changed_products"].append(product["product_id"])
            record(state, "revise_product", product_id=product["product_id"], description=args["product"])
        return product["product_id"]
    if not args.get("product"):
        return None
    product = {"product_id": new_id(state, "product"), "description": args["product"], "difficulty_hours": None,
               "effective_hours": 0.0, "readiness": 0.0, "quality": None}
    products.append(product)
    private(state)["changed_products"].append(product["product_id"])
    record(state, "create_product", product_id=product["product_id"], description=product["description"])
    return product["product_id"]


def _open_contracts(state, offer_id) -> List[Dict[str, Any]]:
    """Open named contracts for new customers on an offer (expansions of existing customers are not prospects)."""
    return [d for d in state.get("customer_deals") or [] if d.get("offer_id") == offer_id
            and d.get("ask") == "contract" and d.get("status") == "open" and not d.get("expands")]


def _live_offers(state) -> int:
    return sum(1 for o in state.get("offers") or [] if not o.get("retired"))


def _group(state, args) -> str:
    if args.get("group_id"):
        return args["group_id"]
    group = {"group_id": new_id(state, "group"), "description": args["customer"],
             "customer_unit": args["customer_unit"], "tam_annual_usd": None, "sales_cycle_months": None,
             "decisions_per_seller": None}
    state.setdefault("customer_groups", []).append(group)
    record(state, "create_customer_group", group_id=group["group_id"], description=group["description"],
           customer_unit=group["customer_unit"])
    return group["group_id"]


def _pursue_customer(state, args, warnings):
    limit = pursuit_limit(state)
    if sum(1 for r in private(state)["requests"] if r.get("decision") == "pursue_customer") >= limit:
        warnings.append(f"pursue_customer: at most {limit} new pursuits a month (10 for the founders plus "
                        f"{PURSUITS_PER_SELLER} per seller FTE); "
                        f"{args.get('customer')!r} not started")
        return
    deal = {"deal_id": new_id(state, "deal"), "offer_id": args.get("offer_id"), "customer": args["customer"],
            "ask": args["ask"], "terms": args.get("terms") or "", "status": "open",
            "decision_month": month(state), "monthly_value": 0.0,
            "learning": "Not yet judged.", "expands": bool(args.get("expands"))}
    if deal["ask"] == "partnership":
        deal.update(partnership_kind=args["partnership_kind"], ends_month=None)
    state.setdefault("customer_deals", []).append(deal)
    if deal["ask"] == "contract" and not deal["expands"]:
        # A named contract is one more prospect in its offer's pipeline (see `funnel`).
        offer = find(state.get("offers"), "offer_id", deal["offer_id"])
        memory = private(state).setdefault("funnel", {}).setdefault(
            deal["offer_id"], {"pipeline": float(offer.get("pipeline") or 0), "new": 0.0, "churn": 0.0})
        memory["pipeline"] += 1
        offer["pipeline"] = int(offer.get("pipeline") or 0) + 1
    record(state, "pursue_customer", deal_id=deal["deal_id"], offer_id=deal["offer_id"],
           customer=deal["customer"], ask=deal["ask"], terms=deal["terms"], expands=deal["expands"])


def _hire_key_person(state, args, warnings):
    person = {"person_id": new_id(state, "person"),
              "kind": "founder" if args.get("cofounder") else "executive",
              "role": args["role"], "function": args["function"], "background": "",
              "status": "searching", "annual_salary": float(num(args["salary"])),
              "equity_fraction": float(num(args["equity"])), "joined_month": None,
              "skills": None}
    state.setdefault("people", []).append(person)
    record(state, "hire_key_person", person_id=person["person_id"], kind=person["kind"], role=person["role"],
           function=person["function"], salary=person["annual_salary"], equity=person["equity_fraction"])


def _part_ways(state, args, warnings):
    person = find(state.get("people"), "person_id", args["person_id"])
    if person is None or person.get("status") not in ("searching", "active"):
        warnings.append(f"part_ways: {args['person_id']!r} is not searching or active")
        return
    if person["status"] == "searching":
        person["status"] = "declined"
        record(state, "search_called_off", person_id=person["person_id"], role=person["role"])
        return
    depart(state, person, reason="management decision")


def depart(state: Dict[str, Any], person: Dict[str, Any], reason: str) -> None:
    """A founder or executive leaves: unvested equity returns; executives get severance."""
    returned = return_unvested(state, person)
    person["status"] = "departed"
    if person.get("kind") == "executive":
        headcount = state["team"]["headcount"]
        headcount[person["function"]] = max(0, int(num(headcount.get(person["function"]))) - 1)
        # Targets count executives: the seat leaves with them, so it is not refilled with an ordinary hire.
        targets = (state.get("plan") or {}).get("headcount_target") or {}
        if person["function"] in targets:
            targets[person["function"]] = max(0, int(num(targets[person["function"]])) - 1)
        private(state)["one_time_costs"].append(
            {"reason": f"severance for {person['role']}",
             "amount": num(person.get("annual_salary")) * LOADED_COST_MULTIPLIER * SEVERANCE_MONTHS / 12})
    record(state, "person_departed", person_id=person["person_id"], role=person["role"],
           kind=person["kind"], reason=reason, unvested_returned=round(returned, 6))


def join(state: Dict[str, Any], person: Dict[str, Any]) -> None:
    """A search fills: the person starts this month and their grant is issued."""
    person["status"] = "active"
    person["joined_month"] = month(state)
    if person.get("kind") == "executive":
        headcount = state["team"]["headcount"]
        headcount[person["function"]] = int(num(headcount.get(person["function"]))) + 1
        # Targets count executives: one who joins fills an open seat or adds one, so a later budget edit does
        # not read the team as over target and lay someone off.
        targets = (state.get("plan") or {}).setdefault("headcount_target", {})
        targets[person["function"]] = max(int(num(targets.get(person["function"]))), headcount[person["function"]])
    issue_grant(state, person)


def _start_process(state, args, warnings):
    fundraising = state.setdefault("fundraising", {"process": None, "offers": []})
    if fundraising.get("process"):
        warnings.append("start_process: a process is already open")
        return
    now = month(state)
    fundraising["process"] = {
        "kind": args["kind"],
        "amount": float(num(args["amount"])) if args.get("amount") is not None else None,
        "ask_valuation": float(num(args["ask_valuation"])) if args.get("ask_valuation") is not None else None,
        "deadline_month": now + PROCESS_MONTHS - 1, "investors_engaged": 0,
        "investment_case": str(args["investment_case"]).strip() or None if args.get("investment_case") else None}
    record(state, "start_process", **{k: v for k, v in fundraising["process"].items() if k != "investors_engaged"})
    # The walk-away price is management's private instruction; investors never see it (see judgments).
    if args.get("accept_at") is not None:
        private(state)["auto_accept"] = float(num(args["accept_at"]))
    else:
        private(state).pop("auto_accept", None)


def _respond(state, args, warnings):
    fundraising = state.setdefault("fundraising", {"process": None, "offers": []})
    offer = find(fundraising.get("offers"), "offer_id", args["offer_id"])
    if offer is None or offer.get("status") != "live":
        warnings.append(f"respond: offer {args['offer_id']!r} is not live")
        return
    response = args["response"]
    if response == "decline":
        fundraising["offers"].remove(offer)
    elif response == "accept":
        accept(state, offer)
    else:
        offer["status"] = "countered"
        private(state).setdefault("counters", {})[offer["offer_id"]] = {
            "valuation": args.get("counter_valuation"), "amount": args.get("counter_amount")}
    record(state, "respond", offer_id=offer["offer_id"], kind=offer.get("kind"), response=response,
           counter_valuation=args.get("counter_valuation"), counter_amount=args.get("counter_amount"))


def accept(state: Dict[str, Any], offer: Dict[str, Any]) -> None:
    """An accepted financing closes this month; an accepted acquisition closes next month."""
    priv = private(state)
    if offer.get("kind") == "acquisition":
        if priv.get("pending_exit"):
            # A signed sale binds the company; a second buyer cannot replace it.
            record(state, "acquisition_accept_ignored", offer_id=offer["offer_id"],
                   signed=priv["pending_exit"]["offer_id"])
            return
        offer["status"] = "accepted"
        priv["pending_exit"] = {"offer_id": offer["offer_id"], "accepted_month": month(state)}
        # Signing with one buyer ends the others' bids.
        fundraising = state.setdefault("fundraising", {"process": None, "offers": []})
        fundraising["offers"] = [o for o in fundraising.get("offers") or []
                                 if o is offer or o.get("kind") != "acquisition"]
        live = {o["offer_id"] for o in fundraising["offers"]}
        priv["counters"] = {k: v for k, v in (priv.get("counters") or {}).items() if k in live}
        return
    offer["status"] = "accepted"
    priv["pending_closes"].append(offer["offer_id"])


def _shut_down(state, args, warnings):
    """Wind down now: this month's costs already incurred (layoff severance, recruiting) are paid, every remaining
    employee and executive is let go on the layoff and departure severance rules, and what is left goes to the
    shareholders. Shutting down is never cheaper than laying the same people off while operating."""
    priv = private(state)
    team = state.get("team") or {}
    owed = sum(num(c.get("amount")) for c in priv.get("one_time_costs") or [])
    winddown = 0.0
    for function in FUNCTIONS:
        ordinary = ordinary_headcount(state, function)
        if ordinary <= 0:
            continue
        cohorts = deepcopy(priv.get("hire_cohorts") or {})
        leavers = _cut_newest({**state, "_private": {**priv, "hire_cohorts": cohorts}}, function, ordinary,
                              num((team.get("average_salary") or {}).get(function)), ordinary)
        winddown += sum(salary * LOADED_COST_MULTIPLIER / 12 * count
                        * (SEVERANCE_MONTHS + SEVERANCE_MONTHS_PER_YEAR * tenure / 12)
                        for count, tenure, salary, _ in leavers)
    winddown += sum(num(p.get("annual_salary")) * LOADED_COST_MULTIPLIER * SEVERANCE_MONTHS / 12
                    for p in state.get("people") or [] if p.get("status") == "active" and p.get("kind") == "executive")
    before = num((state.get("financials") or {}).get("cash"))
    cash = max(0.0, before - owed - winddown)
    payout, waterfall = founder_payout(state, cash)
    state.setdefault("company_status", {})["status"] = "shut_down"
    priv["terminal"] = {"company_equity_value": cash, "equity_value_for_scoring": payout,
                        "basis": (f"Shut down with {cash:,.0f} of cash ({before:,.0f} less {owed:,.0f} of this "
                                  f"month's costs and {winddown:,.0f} of wind-down severance). {waterfall}")}
    record(state, "shut_down", cash=cash, costs_paid=round(owed, 2), winddown_severance=round(winddown, 2))


HANDLERS = {"set_strategy": _set_strategy, "set_offer": _set_offer, "pursue_customer": _pursue_customer,
            "hire_key_person": _hire_key_person, "part_ways": _part_ways, "start_process": _start_process,
            "respond": _respond, "shut_down": _shut_down}
