"""Land the world model's judged rows in state.

Judgments set levels (quality, skills, function strength, morale), rates (the commercial funnel,
build efficiency), and flows (hires, departures). The engine turns them into
stocks (`build`, `funnel`), so a judgment can never set readiness, a customer
count, a headcount, or a dollar balance directly. `validation` has
already rejected rows that break these rules; this module only applies them.
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List

from . import build, funnel
from .actions import accept, depart, join
from .capital import grant_hires, return_pool_grants, untracked_tenure
from .common import (FUNCTIONS, ONBOARDING_FLOOR, ONBOARDING_MAX, ONBOARDING_SHARE, RECRUITING_COST_SHARE, SKILLS, find,
                   month, new_id, num, ordinary_headcount, private, record)

STAGE_FAMILIES = {
    "execution": ("strategy_judgments", "product_judgments", "build_efficiency", "research_results", "hiring",
                  "key_person_updates", "team_condition"),
    "commercial": ("group_sizing", "offer_results", "deal_updates", "competition"),
    "capital": ("process_updates", "new_offers", "counter_replies"),
}


def apply(state: Dict[str, Any], rows: Dict[str, Any], stage: str | None = None) -> None:
    """Apply one stage's rows (or all stages, in order), then the engine arithmetic that follows them."""
    for name in [stage] if stage else list(STAGE_FAMILIES):
        if name == "execution" and rows.get("hiring"):
            rows = {**rows, "hiring": cap_hiring(state, rows["hiring"])}
        for family in STAGE_FAMILIES[name]:
            for row in rows.get(family) or []:
                HANDLERS[family](state, row)
        if name == "execution":
            build.apply_hours(state, rows.get("build_efficiency") or [])
        elif name == "commercial":
            funnel.run(state)
            end_pilots(state)
        elif name == "capital":
            auto_accept(state)


# ── execution ─────────────────────────────────────────────────────────────
def _strategy(state, row):
    state["strategy"]["last_change_kind"] = row["change_kind"]
    if row["change_kind"] == "full_pivot":
        private(state).setdefault("full_pivots", []).append(month(state))


def _product(state, row):
    product = find(state.get("products"), "product_id", row["product_id"])
    if row.get("difficulty_hours") is not None:
        product["difficulty_hours"] = float(row["difficulty_hours"])
    product["quality"] = None if row.get("quality") is None else float(row["quality"])


def _efficiency(state, row):
    """Read by `build.apply_hours` after the stage's rows land."""


def _research(state, row):
    """A judged, dated result of this month's work on a build row (a benchmark, proof, paper, release)."""
    product = find(state.get("products"), "product_id", row["product_id"])
    product.setdefault("results", []).append({
        "month": month(state), "target": row["target"], "result": row["result"],
        "public": bool(row["public"]), "significance": row["significance"]})
    record(state, "research_result", product_id=row["product_id"], significance=row["significance"],
           public=bool(row["public"]))
    (private(state).get("research_due") or {}).pop(f"{row['product_id']}::{row['target']}", None)


def onboarding_limit(state: Dict[str, Any]) -> int:
    """The most people the team can bring on in a month, whatever the open roles (see `common.ONBOARDING_*`)."""
    staff = sum(int(num(v)) for v in ((state.get("team") or {}).get("headcount") or {}).values())
    return int(max(ONBOARDING_FLOOR, min(ONBOARDING_SHARE * staff, ONBOARDING_MAX)))


def cap_hiring(state: Dict[str, Any], rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Scale judged hires down pro rata when together they exceed the onboarding limit; departures are kept."""
    limit = onboarding_limit(state)
    wanted = [int(num(r.get("hires"))) for r in rows]
    if sum(wanted) <= limit:
        return rows
    exact = [w * limit / sum(wanted) for w in wanted]
    allowed = [int(x) for x in exact]
    for i in sorted(range(len(rows)), key=lambda i: allowed[i] - exact[i])[:limit - sum(allowed)]:
        allowed[i] += 1
    record(state, "hiring_capped", limit=limit, judged=sum(wanted),
           by_function={r["function"]: a for r, a in zip(rows, allowed)})
    return [{**r, "hires": a} for r, a in zip(rows, allowed)]


def _hiring(state, row):
    """Hires join at the plan's salary offer; departures leave the ordinary staff."""
    function = row["function"]
    team = state["team"]
    current = int(num(team["headcount"].get(function)))
    hires, departures = int(row["hires"]), int(row["departures"])
    ordinary = ordinary_headcount(state, function)
    average = num(team["average_salary"].get(function))
    if departures:
        # Those who stay keep their own pay: the average drops what the leavers were actually paid.
        paid = _leave_cohorts(state, function, departures, average, ordinary)
        ordinary = max(0, ordinary - departures)
        average = max(0.0, average * (ordinary + departures) - paid) / ordinary if ordinary else 0.0
        team["average_salary"][function] = average
    if hires:
        offer = num(state["plan"]["salary_offer"].get(function))
        team["average_salary"][function] = (average * ordinary + offer * hires) / (ordinary + hires)
        # A hire costs recruiting up front; cohorts let layoffs cut the newest hires first.
        private(state)["one_time_costs"].append(
            {"reason": f"recruiting {hires} {function} hires", "amount": hires * offer * RECRUITING_COST_SHARE})
        granted = grant_hires(state, hires, offer)
        private(state).setdefault("hire_cohorts", {}).setdefault(function, []).append(
            [month(state), hires, offer, granted / hires])
    team["headcount"][function] = current + hires - departures
    if hires or departures:
        record(state, "hiring", function=function, hires=hires, departures=departures)


def _leave_cohorts(state: Dict[str, Any], function: str, departures: int, average: float, ordinary: int) -> float:
    """Voluntary departures leave every cohort in proportion (staff with no tracked hire month counts as one
    more cohort), so later layoffs never cut, or pay severance for, people who already left. Returns the leavers'
    total annual salary: each cohort's hire salary, and for untracked staff what the rest of payroll leaves."""
    cohorts = private(state).setdefault("hire_cohorts", {}).setdefault(function, [])
    tracked = sum(int(c[1]) for c in cohorts)
    tracked_pay = sum(int(c[1]) * (num(c[2]) if len(c) > 2 else average) for c in cohorts)
    untracked = max(0, ordinary - tracked)
    untracked_salary = max(0.0, average * ordinary - tracked_pay) / untracked if untracked else average
    sizes = [untracked] + [int(c[1]) for c in cohorts]
    staff = sum(sizes)
    if staff <= 0:
        return 0.0
    leaving = min(departures, staff)
    exact = [s * leaving / staff for s in sizes]
    taken = [int(x) for x in exact]
    # Largest remainders first; ties go to the newest cohort, the likeliest to leave.
    order = sorted(range(len(sizes)), key=lambda i: (taken[i] - exact[i], -i))
    for i in order[:leaving - sum(taken)]:
        taken[i] += 1
    paid = taken[0] * untracked_salary
    leavers = [(taken[0], untracked_tenure(state),
                num((private(state).get("untracked_grant_each") or {}).get(function)))]
    for cohort, take in zip(cohorts, taken[1:]):
        paid += take * (num(cohort[2]) if len(cohort) > 2 else average)
        leavers.append((take, max(0, month(state) - int(cohort[0])), num(cohort[3]) if len(cohort) > 3 else 0.0))
        cohort[1] = int(cohort[1]) - take
    cohorts[:] = [c for c in cohorts if c[1] > 0]
    return_pool_grants(state, leavers)
    return paid


def _key_person(state, row):
    person = find(state.get("people"), "person_id", row["person_id"])
    if row.get("skills"):
        person["skills"] = {k: float(row["skills"][k]) for k in SKILLS}
    status = row["status"]
    if status == person["status"]:
        return
    if status == "active":
        person["background"] = row.get("background") or person.get("background") or ""
        join(state, person)
    elif status == "declined":
        person["status"] = "declined"
    elif status == "departed":
        depart(state, person, reason=row["note"])


def _team_condition(state, row):
    team = state["team"]
    team["strength"] = {f: float(row[f"strength_{f}"]) for f in FUNCTIONS}
    for key in ("morale", "founder_reputation"):
        team[key] = float(row[key])


# ── commercial ────────────────────────────────────────────────────────────
GROUP_TRAITS = ("tam_annual_usd", "sales_cycle_months", "decisions_per_seller")
RATE_FIELDS = ("lead_rate", "referral_rate", "win_rate", "churn_rate",
               "starting_revenue_per_customer", "expansion_rate", "gross_margin")


def _offer_result(state, row):
    """Rates only; `funnel.run` turns them into pipeline and customers."""
    offer = find(state.get("offers"), "offer_id", row["offer_id"])
    for key in RATE_FIELDS:
        offer[key] = None if row.get(key) is None else float(row[key])
    offer["top_blockers"] = list(row.get("top_blockers") or [])[:3]
    if offer.get("product_id"):
        build.note_reported(state, offer["product_id"], offer["top_blockers"])


def _group_sizing(state, row):
    """Fill only what is still unset: an authored or earlier value is never overwritten."""
    group = find(state.get("customer_groups"), "group_id", row["group_id"])
    for key in GROUP_TRAITS:
        if group.get(key) is None:
            group[key] = float(row[key])
    if group.get("parent_group_id") is None and row.get("parent_group_id"):
        group["parent_group_id"] = row["parent_group_id"]
    # A broader group takes in the groups it contains, so one TAM caps the shared buyers.
    for child_id in row.get("contains_group_ids") or []:
        child = find(state.get("customer_groups"), "group_id", child_id)
        if child is not None and child_id != group.get("parent_group_id"):
            child["parent_group_id"] = row["group_id"]
    if row.get("buyer_accounts") is not None:
        private(state).setdefault("group_accounts", {}).setdefault(row["group_id"], float(row["buyer_accounts"]))
    record(state, "group_sized", group_id=row["group_id"], tam_annual_usd=group["tam_annual_usd"],
           parent_group_id=group.get("parent_group_id"))


def _deal(state, row):
    """A decided contract leaves its offer's pipeline; `funnel.run` books a win as an offer customer, or, for an
    expansion of existing customers, as added revenue on the offer."""
    deal = find(state.get("customer_deals"), "deal_id", row["deal_id"])
    deal["decision_month"] = int(row["decision_month"])
    deal["learning"] = row["learning"]
    deal["monthly_value"] = float(row["monthly_value"])
    if deal.get("ask") == "partnership" and row.get("ends_month") is not None:
        deal["ends_month"] = int(row["ends_month"])
    if deal.get("partnership_kind") == "distribution" and \
            row.get("monthly_leads") is not None:
        _deal_extra(state, deal)["monthly_leads"] = float(row["monthly_leads"])
    if deal["ask"] == "contract" and not deal.get("expands") and \
            deal["status"] == "open":
        # The term of a fixed-term pilot, judged as its last month if signed at the decision month (`end_pilots`).
        extra = _deal_extra(state, deal)
        extra.pop("term_months", None)
        if row.get("ends_month") is not None:
            extra["term_months"] = max(1, int(row["ends_month"]) - deal["decision_month"] + 1)
    # Interviews and partnerships are drawn too once judged with a probability; without one, the row decides.
    drawn = deal["ask"] == "contract" or (row.get("win_probability") is not None)
    if drawn and deal["status"] == "open":
        row = {**row, "status": _drawn_status(state, deal, row)}
        if row["status"] == "won" and deal["monthly_value"] <= 0:
            deal["monthly_value"] = num(_deal_extra(state, deal).get("proposed_value"))
        if deal["ask"] == "interview" or (deal["ask"] == "partnership" and deal.get("partnership_kind") != "supply"):
            deal["monthly_value"] = 0.0
    if row["status"] != deal["status"]:
        if deal.get("ask") == "partnership" and row["status"] == "won":
            _deal_extra(state, deal)["won_month"] = month(state)
            if deal.get("partnership_kind") == "supply" and deal.get("ends_month") is None:
                deal["ends_month"] = month(state) + funnel.PARTNER_TERM_MONTHS - 1
        deal["status"] = row["status"]
        term = _deal_extra(state, deal).get("term_months")
        if row["status"] == "won" and term and not deal.get("expands"):
            deal["ends_month"] = month(state) + int(term) - 1
        pilot = find(state.get("customer_deals"), "deal_id", _deal_extra(state, deal).get("converts"))
        if pilot is not None:
            if row["status"] == "won":
                _deal_extra(state, pilot)["converted"] = month(state)
            else:
                end_pilot(state, pilot)
        if deal["ask"] == "contract" and deal.get("expands"):
            if row["status"] == "won":
                # Carries its deal, so the engine can write back what it actually booked (`funnel`).
                private(state).setdefault("named_expansions", {}).setdefault(deal["offer_id"], []).append(
                    {"deal_id": deal["deal_id"], "value": deal["monthly_value"]})
        elif deal["ask"] == "contract":
            decisions = private(state).setdefault("named_decisions", {}).setdefault(deal["offer_id"], [])
            decisions.append({"deal_id": deal["deal_id"], "value": deal["monthly_value"], "since": month(state)}
                             if row["status"] == "won" else None)
        record(state, "deal_" + row["status"], deal_id=deal["deal_id"], monthly_value=deal["monthly_value"])


def _deal_extra(state: Dict[str, Any], deal: Dict[str, Any]) -> Dict[str, Any]:
    """Engine memory about a deal that the public deal row has no field for."""
    return private(state).setdefault("deal_extra", {}).setdefault(deal["deal_id"], {})


def end_pilots(state: Dict[str, Any]) -> None:
    """In a won pilot's last month (its ends_month), the buyer's decision to convert opens as an expansion contract
    with the same buyer, decided next month: won, the pilot carries on as an ongoing customer (plus what the
    conversion adds); lost, it leaves (`end_pilot`) without counting as the offer's churn."""
    now = month(state)
    for pilot in list(state.get("customer_deals") or []):
        extra = _deal_extra(state, pilot) if pilot.get("ask") == "contract" else {}
        # Only a contract signed as a pilot converts; partnerships and interviews end without a sale to decide.
        if pilot.get("ask") != "contract" or pilot.get("status") != "won" or pilot.get("expands") or \
                pilot.get("ends_month") is None or \
                int(pilot["ends_month"]) > now or extra.get("conversion") or extra.get("ended"):
            continue
        deal = {"deal_id": new_id(state, "deal"), "offer_id": pilot["offer_id"], "customer": pilot["customer"],
                "ask": "contract", "terms": f"Convert the pilot ({pilot['deal_id']}, ended month {pilot['ends_month']})"
                                            " to an ongoing contract.",
                "status": "open", "decision_month": now + 1, "monthly_value": 0.0,
                "learning": "The pilot's term is over; the buyer decides whether to convert.", "expands": True}
        state["customer_deals"].append(deal)
        extra["conversion"] = deal["deal_id"]
        _deal_extra(state, deal)["converts"] = pilot["deal_id"]
        record(state, "pilot_term_ended", deal_id=pilot["deal_id"], conversion_deal_id=deal["deal_id"])


def end_pilot(state: Dict[str, Any], pilot: Dict[str, Any]) -> None:
    """A pilot that did not convert: its customer and the revenue it still brings leave the offer."""
    extra = _deal_extra(state, pilot)
    if extra.get("ended"):
        return
    extra["ended"] = month(state)
    offer = find(state.get("offers"), "offer_id", pilot.get("offer_id"))
    if offer is None or int(num(offer.get("paying_customers"))) <= 0:
        return
    memory = (private(state).get("funnel") or {}).get(offer["offer_id"]) or {}
    contracts = num(memory.get("contracts"))
    # What it still pays: its signed value, scaled by how much of the contract revenue survived since.
    value = num(pilot.get("monthly_value"))
    if contracts > 0 and num(memory.get("contract_revenue")) > 0:
        value = min(value, num(memory["contract_revenue"]) / contracts)
    value = min(value, num(offer.get("monthly_revenue")))
    offer["paying_customers"] = int(num(offer["paying_customers"])) - 1
    # The last customer leaving takes all the offer's revenue, including expansion since it signed.
    offer["monthly_revenue"] = round(num(offer.get("monthly_revenue")) - value, 2) if offer["paying_customers"] else 0.0
    if contracts > 0:
        memory["contracts"] = max(0.0, contracts - 1)
        memory["contract_revenue"] = max(0.0, num(memory.get("contract_revenue")) - value)
    record(state, "pilot_not_converted", deal_id=pilot["deal_id"], offer_id=offer["offer_id"],
           monthly_value=round(value, 2))


def _drawn_status(state: Dict[str, Any], deal: Dict[str, Any], row: Dict[str, Any]) -> str:
    """A named buyer decides at its decision month, not before: the engine draws the outcome from the judged
    win probability (the offer's win rate when none is given), fixed by the episode seed and the deal."""
    extra = _deal_extra(state, deal)
    if num(row.get("monthly_value")) > 0:
        extra["proposed_value"] = float(row["monthly_value"])
    if month(state) < int(deal["decision_month"]):
        return "open"
    offer = find(state.get("offers"), "offer_id", deal.get("offer_id")) or {}
    buyer = funnel._name(deal.get("customer"))
    if deal.get("ask") == "contract" and not deal.get("expands") and any(
            d is not deal and d.get("ask") == "contract" and not d.get("expands") and d.get("status") == "won"
            and d.get("offer_id") == deal.get("offer_id") and funnel._name(d.get("customer")) == buyer
            and not _deal_extra(state, d).get("ended") for d in state.get("customer_deals") or []):
        extra["drawn"] = {"probability": 0.0, "month": month(state), "won": False, "reason": "already a customer"}
        return "lost"
    p = row.get("win_probability")
    p = num(offer.get("win_rate")) if p is None else float(p)
    # Keyed on the buyer and the kind of ask, not the deal: asking the same buyer the same thing again, or moving its
    # decision month, draws the same answer, so re-asking cannot fish for a better roll. A first contract keeps its
    # original key; an interview, a partnership, or (with pilot_terms) an expansion of a buyer who already said yes
    # draws apart from it, so one lucky draw does not decide every later ask.
    keys = [deal.get("offer_id"), buyer]
    if deal.get("ask") != "contract":
        keys += [deal.get("ask"), deal.get("partnership_kind") or ""]
    elif deal.get("expands"):
        keys.append("converts" if extra.get("converts") else "expands")
    won = draw(private(state).get("episode_seed", 0), *keys) < p
    extra["drawn"] = {"probability": round(p, 3), "month": month(state), "won": won}
    return "won" if won else "lost"


def _competition(state, row):
    state["market"]["competitor_summary"] = row["competitor_summary"]


# ── capital ───────────────────────────────────────────────────────────────
def _process(state, row):
    process = state["fundraising"].get("process")
    if not process:
        return
    process["investors_engaged"] = int(row["investors_engaged"])
    if row["outcome"] == "no_interest":
        state["fundraising"]["process"] = None
        record(state, "process_ended", kind=process.get("kind"), note=row["note"])


def _new_offer(state, row):
    kind = row["kind"]
    offer = {"offer_id": new_id(state, "offer" if kind != "acquisition" else "bid"), "kind": kind,
             "counterparty": row["counterparty"],
             "amount": None if kind == "acquisition" else float(num(row.get("amount"))),
             "valuation": float(row["valuation"]),
             "liquidation_multiple": 0.0 if kind in ("safe", "accelerator", "acquisition")
             else float(row["liquidation_multiple"]),
             "option_pool_topup": float(row["option_pool_topup"]) if kind == "priced" else 0.0,
             # Every offer stays open at least through management's next decision.
             "expires_month": max(int(row["expires_month"]), month(state) + 1),
             "status": "live"}
    state["fundraising"]["offers"].append(offer)
    if kind == "acquisition":
        private(state).setdefault("acquisition_bids", []).append(
            {"month": month(state), "counterparty": offer["counterparty"], "valuation": offer["valuation"]})
    record(state, "offer_received", offer_id=offer["offer_id"], kind=kind, counterparty=offer["counterparty"],
           amount=offer["amount"], valuation=offer["valuation"])


def _counter_reply(state, row):
    offers = state["fundraising"]["offers"]
    offer = find(offers, "offer_id", row["offer_id"])
    counter = private(state).get("counters", {}).pop(row["offer_id"], {})
    if offer is None:
        return      # a bid that lapsed this month when management signed with another buyer
    reply = row["reply"]
    # The counterparty sees every earlier round of this negotiation, so a counter cannot reset its position.
    offer.setdefault("counter_history", []).append({
        "month": month(state), "asked_valuation": counter.get("valuation"), "asked_amount": counter.get("amount"),
        "reply": reply, "valuation": row.get("valuation"), "amount": row.get("amount")})
    if reply == "withdraw":
        offers.remove(offer)
    elif reply == "accept":
        # The counterparty agreed to management's own terms, so the deal is done.
        if counter.get("valuation") is not None:
            offer["valuation"] = float(counter["valuation"])
        if counter.get("amount") is not None and offer.get("kind") != "acquisition":
            offer["amount"] = float(counter["amount"])
        accept(state, offer)
    else:
        if row.get("valuation") is not None:
            offer["valuation"] = float(row["valuation"])
        if row.get("amount") is not None and offer.get("kind") != "acquisition":
            offer["amount"] = float(row["amount"])
        offer["status"] = "live"
        # Revised terms keep the original deadline; only the first revision may extend it, by one month, so
        # management can answer. Otherwise countering would keep an offer open forever.
        expires = int(num(offer.get("expires_month")))
        if len(offer["counter_history"]) == 1:
            expires = max(expires, month(state) + 1)
        offer["expires_month"] = expires
    record(state, "counter_reply", offer_id=row["offer_id"], reply=reply, note=row["note"])


def walk_away_price(offer: Dict[str, Any]) -> float:
    """The price a walk-away compares, as existing holders feel it. A priced round's pre-money less what its pool
    top-up takes from them (the top-up is issued before the new money, so it comes out of their share)."""
    if offer.get("kind") == "priced":
        post = num(offer.get("valuation")) + num(offer.get("amount"))
        return num(offer.get("valuation")) - num(offer.get("option_pool_topup")) * post
    return num(offer.get("valuation"))


def standard_terms(offer: Dict[str, Any], process: Dict[str, Any]) -> bool:
    """What a walk-away price can sign without management reading the sheet: a financing at a 1x (or no)
    liquidation preference. A sheet with a senior multiple waits for `respond`. (A smaller cheque than asked still
    signs, as angels sign when they commit; among qualifying sheets the best price wins, then the larger amount.)"""
    if offer.get("kind") == "acquisition":
        return True
    return num(offer.get("liquidation_multiple"), 1.0) <= 1.0 + 1e-9


def auto_accept(state: Dict[str, Any]) -> None:
    """Sign the best offer for the open process that meets management's walk-away price (`accept_at`), in
    the month it arrives, on standard terms (`standard_terms`), compared on `walk_away_price`. Offers below it, or
    on other terms, stay live for management to answer next month."""
    priv = private(state)
    floor = priv.get("auto_accept")
    fundraising = state.get("fundraising") or {}
    process = fundraising.get("process")
    if floor is None:
        return
    if not process:
        priv.pop("auto_accept", None)
        return
    wanted = ("acquisition",) if process["kind"] == "sale" else (
        ("safe", "accelerator") if process["kind"] in ("safe", "accelerator") else (process["kind"],))
    qualifying = [o for o in fundraising.get("offers") or []
                  if o.get("status") == "live" and o.get("kind") in wanted and walk_away_price(o) >= floor
                  and standard_terms(o, process)]
    if qualifying:
        best = max(qualifying, key=lambda o: (walk_away_price(o), num(o.get("amount"))))
        accept(state, best)
        if best.get("status") == "accepted":
            # Only a signing ends the instruction; a bid a signed sale blocked leaves it standing.
            priv.pop("auto_accept", None)
            record(state, "auto_accept", offer_id=best["offer_id"], kind=best.get("kind"))


HANDLERS = {"strategy_judgments": _strategy, "product_judgments": _product, "build_efficiency": _efficiency,
            "research_results": _research, "hiring": _hiring, "group_sizing": _group_sizing,
            "key_person_updates": _key_person, "team_condition": _team_condition,
            "offer_results": _offer_result, "deal_updates": _deal, "competition": _competition,
            "process_updates": _process, "new_offers": _new_offer, "counter_replies": _counter_reply}


def draw(seed: object, *keys: object) -> float:
    """A uniform number in [0, 1) fixed by the episode seed and the keys, so a rerun draws the same outcome."""
    digest = hashlib.sha256(":".join(map(str, (seed, *keys))).encode()).hexdigest()
    return int(digest[:12], 16) / float(16 ** 12)
