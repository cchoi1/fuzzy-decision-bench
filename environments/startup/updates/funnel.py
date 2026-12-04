"""Commercial growth: judged funnel rates, compounded by the engine.

Each month, per offer:
    leads    = lead_rate x demand index (self-serve only) + referral_rate x paying customers
    decided  = min((pipeline + leads) x min(1, 1 / sales_cycle_months), selling capacity)
    selling capacity = seller FTEs x this offer's share of sales demand x decisions_per_seller
                       (none for self-serve; demand = pipeline + leads across sold offers)
The sales cycle and decisions per seller belong to the customer group (how that buyer buys) and
are judged once with the group's size.
    new      = decided x win_rate
    churned  = churn_rate x paying customers
    pipeline = pipeline + leads - decided
    revenue  = (revenue - churned x revenue per customer) x (1 + expansion_rate)
               + new x starting_revenue_per_customer          (one-time offers: new x starting revenue)
    ceiling  = growth sold to a group stays within TAM / 12 a month, shared across its offers at once;
               what surviving customers already pay is never cut (`book_within_tam`)

A won expansion contract (`pursue_customer` with `expands`) adds its value to the offer's revenue: the same
customers buy more, so no customer is added and nothing enters the pipeline.
Named contracts (`pursue_customer`) are prospects in this same funnel, not a second pipeline: an open one
sits in the offer's pipeline, the world model decides it by name, and that decision uses one of the
month's decisions. Only the rest of the month's decisions are settled by win_rate. A won contract joins
the offer's paying customers at its judged value, then churns and expands like any other customer. Named
decisions use the offer's selling capacity like any other: wins beyond it (at least one a month) are booked in
a later month, when the sellers can close them. Everything sold to a group, named contracts and expansions
included, stays within its TAM.

The world model judges the rates, which carry over unless something changes; it
never re-judges the customer count. Re-judging counts every month drifted toward
conservative numbers and lost momentum (v9 replays ran 5-10x low on revenue).
Fractions carry to the next month so a slow funnel is not rounded to zero.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List

from .common import find, month, num, private, record


def run(state: Dict[str, Any]) -> None:
    funnels = private(state).setdefault("funnel", {})
    plans = []
    for offer in state.get("offers") or []:
        memory = funnels.setdefault(offer["offer_id"], {"pipeline": float(offer.get("pipeline") or 0),
                                                        "new": 0.0, "churn": 0.0})
        paying = int(offer.get("paying_customers") or 0)
        selling = not offer.get("retired")
        # Self-serve inflow scales with category demand (tape TAM growth); the judged lead_rate is at index 1.
        self_serve = offer.get("motion") == "self_serve"
        product = find(state.get("products"), "product_id", offer.get("product_id")) or {}
        offer["advantage"] = advantage(product.get("quality"))
        demand = num(private(state).get("demand_index", {}).get(offer.get("group_id")), 1.0) if self_serve else 1.0
        lead_lift, referral = advantage_effects(offer, self_serve)
        inflow = num(offer.get("lead_rate")) * demand * lead_lift
        memory["saturation"] = saturation(state, offer, memory, paying)
        inflow = (inflow + partner_leads(state, offer)) * memory["saturation"]
        leads = (inflow + referral * paying) if selling else 0.0
        plans.append((offer, memory, paying, selling, leads))
    # Sellers work the sold offers in proportion to how many prospects each has.
    sold = [(o, m, m["pipeline"] + leads) for o, m, _, selling, leads in plans
            if selling and o.get("motion") != "self_serve"]
    demand = sum(d for _, _, d in sold)
    ftes = num((state.get("team") or {}).get("seller_ftes"))
    for offer, memory, paying, selling, leads in plans:
        memory["capacity"] = memory["sellers"] = None
    for offer, memory, offer_demand in sold:
        share = offer_demand / demand if demand > 0 else 1 / len(sold)
        memory["sellers"] = round(ftes * share, 2)
        memory["capacity"] = round(ftes * share * num(_group(state, offer).get("decisions_per_seller")), 2)
    named = private(state).pop("named_decisions", {})
    expansions = private(state).pop("named_expansions", {})
    backlog = private(state).setdefault("named_backlog", {})
    tam_waiting = private(state).setdefault("tam_waiting", {})
    demands = []
    for offer, memory, paying, selling, leads in plans:
        fresh = list(named.get(offer["offer_id"]) or [])
        signing = _within_capacity(state, offer, memory, backlog, fresh)
        new, churned = _month(state, offer, memory, paying, selling, leads, len(fresh), len(signing),
                              _waiting(state, offer))
        won = [v for v in signing if v is not None] + (tam_waiting.pop(offer["offer_id"], None) or [])
        demands.append(_demand(offer, memory, paying, new, churned, won, expansions.get(offer["offer_id"])))
    book_within_tam(state, demands, tam_waiting)
    record_acquisition(state, plans)


# Lead inflow left as a group is worked through, by the share of its buyer accounts already reached (customers plus
# pipeline): the bands the lead_rate anchors describe, applied by the engine so the judged rate stays unsaturated.
SATURATION_BANDS = ((0.05, 1.0), (0.2, 0.45), (0.5, 0.15), (1.0, 0.05))


def saturation(state: Dict[str, Any], offer: Dict[str, Any], memory: Dict[str, Any], paying: int) -> float:
    """Saturation of the buyers this offer draws on. Offers to the same buyers (the same group, or groups nested in
    one family through parent_group_id) work through one pool: duplicate offers and overlapping slices share it."""
    root = _family(state, offer.get("group_id"))[-1] if offer.get("group_id") is not None else None
    group = find(state.get("customer_groups"), "group_id", root) or _group(state, offer)
    accounts = num((private(state).get("group_accounts") or {}).get(group.get("group_id")))
    if accounts <= 0:
        spend = 12 * num(offer.get("starting_revenue_per_customer") or offer.get("price"))
        accounts = num(group.get("tam_annual_usd")) / spend if spend > 0 else 0.0
    if accounts <= 0:
        return 1.0
    funnels = private(state).get("funnel") or {}
    reached = paying + num(memory.get("pipeline"))
    for other in state.get("offers") or []:
        if other["offer_id"] == offer["offer_id"] or other.get("group_id") is None:
            continue
        if _family(state, other["group_id"])[-1] == root:
            reached += int(num(other.get("paying_customers"))) + num((funnels.get(other["offer_id"]) or {}).get("pipeline"))
    reached = min(1.0, reached / accounts)
    level, previous = 1.0, (0.0, 1.0)
    for share, factor in SATURATION_BANDS:
        if reached <= share:
            start, top = previous
            return round(top + (factor - top) * (reached - start) / (share - start), 4) if share > start else factor
        previous = (share, factor)
        level = factor
    return level


PARTNER_TERM_MONTHS = 12      # a distribution agreement with no stated end is renewed or renegotiated after a year


def _name(text: Any) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(text or "").lower()).split())


def partner_leads(state: Dict[str, Any], offer: Dict[str, Any]) -> float:
    """Prospects won distribution partnerships send this offer each month while their terms run. One partner counts
    once however many agreements name it (its best one); an agreement with no end runs PARTNER_TERM_MONTHS."""
    now, extra = month(state), private(state).get("deal_extra") or {}
    best: Dict[str, float] = {}
    for d in state.get("customer_deals") or []:
        if not (d.get("ask") == "partnership" and d.get("partnership_kind") == "distribution"
                and d.get("status") == "won" and d.get("offer_id") == offer["offer_id"]):
            continue
        memo = extra.get(d["deal_id"]) or {}
        ends = d.get("ends_month")
        if ends is None:
            ends = int(num(memo.get("won_month"), now)) + PARTNER_TERM_MONTHS
        if int(ends) < now:
            continue
        partner = _name(d.get("customer"))
        best[partner] = max(best.get(partner, 0.0), num(memo.get("monthly_leads")))
    return sum(best.values())


def _deal(state: Dict[str, Any], entry: Any) -> Dict[str, Any] | None:
    deal_id = entry.get("deal_id") if isinstance(entry, dict) else None
    return find(state.get("customer_deals"), "deal_id", deal_id) if deal_id else None


def _close_unbooked(state: Dict[str, Any], entry: Any, learning: str) -> None:
    """A win the engine could not book (no market room, no customers left, offer retired) is lost, not 'won'."""
    deal = _deal(state, entry)
    if deal is not None and deal.get("status") == "won":
        deal.update(status="lost", monthly_value=0.0, learning=learning)


def drop_waiting_wins(state: Dict[str, Any], offer_id: str, reason: str) -> None:
    """An offer stops selling: wins still waiting for sellers or market room never sign."""
    priv = private(state)
    for store in ("named_backlog", "tam_waiting"):
        for entry in (priv.get(store) or {}).pop(offer_id, None) or []:
            _close_unbooked(state, entry, f"Lost: {reason} before the contract could be booked.")
            record(state, "named_dropped", offer_id=offer_id, reason=reason)


def _waiting(state: Dict[str, Any], offer: Dict[str, Any]) -> int:
    """Named contracts still open on this offer: they sit in its pipeline, but only the world model decides them."""
    return sum(1 for d in state.get("customer_deals") or [] if d.get("offer_id") == offer["offer_id"]
               and d.get("ask") == "contract" and d.get("status") == "open" and not d.get("expands"))


def _within_capacity(state, offer, memory, backlog: Dict[str, list], named: list) -> list:
    """The named decisions sellers close this month: wins still waiting for sellers from earlier months, then this
    month's decisions, up to the offer's selling capacity (at least one a month: founders close their own deals).
    Every one of this month's decisions has left the pipeline already (`_month`); lost ones over capacity are
    simply lost, and only wins wait, outside the pipeline."""
    queue = (backlog.pop(offer["offer_id"], None) or []) + list(named)
    if memory.get("capacity") is None:
        return queue
    allowed = max(1, int(math.ceil(memory["capacity"] - 1e-9)))
    now, later = queue[:allowed], [v for v in queue[allowed:] if v is not None]
    if later:
        backlog[offer["offer_id"]] = later
        record(state, "named_deferred", offer_id=offer["offer_id"], waiting=len(later),
               capacity=memory["capacity"])
    return now


ACQUISITION_MONTHS = 4


def record_acquisition(state: Dict[str, Any], plans: list) -> None:
    """Keep the last ACQUISITION_MONTHS months of acquisition: marketing spend and each live offer's leads and new
    customers, with the seller FTEs working each sold offer (`prompt.acquisition` and `prompt.outbound` show them
    to the commercial stage)."""
    offers = {o["offer_id"]: {"leads": round(leads, 1), "new_customers": int(num(o.get("new_customers"))),
                              **({} if o.get("motion") == "self_serve" else {"sellers": memory.get("sellers")})}
              for o, memory, _, selling, leads in plans if selling}
    if not offers:
        return
    rows = private(state).setdefault("acquisition", [])
    rows.append({"month": month(state), "marketing_spend": num((state.get("plan") or {}).get("marketing_spend")),
                 "offers": offers})
    del rows[:-ACQUISITION_MONTHS]


# An offer's lead over the alternatives (`offers.advantage`) comes from its product's judged quality on the
# quality anchors: 1.5 ("reliably useful and competitive") is on par (0), 2.0 ("best in class") is 1.0.
# It turns into growth here, not in the judged rates: above BREAKOUT_FROM self-serve lead inflow is multiplied
# by up to LEAD_LIFT_AT_FULL. Word of mouth stays the judged referral rate: quality alone does not make users
# invite others, and an engine floor on referral compounded every strong product into a breakout.
QUALITY_AT_PAR = 1.5
QUALITY_AT_BEST = 2.0
BREAKOUT_FROM = 0.5
LEAD_LIFT_AT_FULL = 3.0


def advantage(quality: Any) -> float | None:
    """The product's lead over the alternatives, -1 to 1, from its judged quality (null before quality exists)."""
    if quality is None:
        return None
    return round(max(-1.0, min(1.0, (num(quality) - QUALITY_AT_PAR) / (QUALITY_AT_BEST - QUALITY_AT_PAR))), 3)


def advantage_effects(offer: Dict[str, Any], self_serve: bool) -> tuple:
    """(lead multiplier, referral rate to use) for an offer's judged advantage; referral is the judged rate."""
    referral = num(offer.get("referral_rate"))
    excess = max(0.0, min(1.0, num(offer.get("advantage"))) - BREAKOUT_FROM) / (1 - BREAKOUT_FROM)
    if excess <= 0:
        return 1.0, referral
    lift = 1 + (LEAD_LIFT_AT_FULL - 1) * excess if self_serve else 1.0
    return lift, referral


def _group(state: Dict[str, Any], offer: Dict[str, Any]) -> Dict[str, Any]:
    return find(state.get("customer_groups"), "group_id", offer.get("group_id")) or {}


def _family(state: Dict[str, Any], group_id: Any) -> List[str]:
    """The group and every group it is part of, nearest first (parent_group_id chains, cycles cut)."""
    chain: List[str] = []
    while group_id is not None and group_id not in chain:
        chain.append(group_id)
        group = find(state.get("customer_groups"), "group_id", group_id) or {}
        group_id = group.get("parent_group_id")
    return chain


def _expansions(entries: Any) -> List[Dict[str, Any]]:
    """Named expansions won this month: [{deal_id, value}] (a bare sum from an older state has no deal)."""
    if isinstance(entries, (int, float)):
        return [{"deal_id": None, "value": float(entries)}] if entries else []
    return list(entries or [])


def _demand(offer, memory: Dict[str, Any], paying: int, new: int, churned: int, won: list,
            expansions: Any) -> Dict[str, Any]:
    """What the offer would book this month before the market ceiling: the revenue its surviving customers
    keep, and the growth on top of it (expansion, won contracts, named expansions, new customers)."""
    # A free offer's customers are users: whatever starting revenue was judged, they pay nothing.
    free = offer.get("price") is not None and num(offer["price"]) <= 0
    starting = 0.0 if free else num(offer.get("starting_revenue_per_customer"))
    previous = num(offer.get("monthly_revenue"))
    contracts = num(memory.get("contracts"))
    if offer.get("price_basis") == "one_time":
        kept = 0.0
    elif free and contracts > 0:
        # On a free offer the only revenue is named contracts: they churn as accounts at the offer's churn rate,
        # not averaged over the free users.
        memory["contract_churn"] = num(memory.get("contract_churn")) + contracts * num(offer.get("churn_rate"))
        gone = min(contracts, float(int(memory["contract_churn"])))
        memory["contract_churn"] -= gone
        kept = max(0.0, previous * (1.0 - gone / contracts))
        memory["contracts"] = contracts - gone
    else:
        per_customer = previous / paying if paying else starting
        kept = max(0.0, previous - churned * per_customer)
        if paying and contracts:
            memory["contracts"] = contracts * (paying - churned) / paying
    named = _expansions(expansions)
    # A named expansion is bought by the offer's surviving customers; with none left there is no one to expand.
    survivors = paying - churned > 0 or (free and num(memory.get("contracts")) > 0)
    return {"offer": offer, "memory": memory, "paying": paying, "churned": churned, "kept": kept,
            "previous": previous, "expansion": kept * num(offer.get("expansion_rate")),   # negative for contraction
            "won": list(won), "expanded": sum(num(e.get("value")) for e in named) if survivors else 0.0,
            "expansion_deals": named, "survivors": survivors, "new": new, "starting": starting}


def book_within_tam(state: Dict[str, Any], demands: List[Dict[str, Any]], waiting: Dict[str, list]) -> None:
    """Book every offer at once inside its groups' TAM (a group and every group it is part of).

    Customers who stay keep what they pay: their revenue is reserved first and never cut by another offer's
    sales, so the order of `offers` cannot change any outcome. Growth then fills what each group has left, in
    this order: existing customers' expansion, won named contracts, named expansions, new customers.
    Divisible growth is shared from the leaves up: a segment takes what its own TAM allows, and its parent
    divides its room among what its segments and offers can actually use; whole customers lost to rounding go
    to the largest remainders. Won named contracts sign smallest first: whole if they fit in every group above
    them, for what is left if at least CAPPED_SIGNING_SHARE of them fits, and otherwise they wait (`waiting`,
    outside the pipeline and selling capacity) up to TAM_WAIT_MONTHS, then lapse. When customers already pay
    more than a re-sized TAM allows, nothing is cut and nothing grows.
    """
    chains = {id(d): _family(state, d["offer"].get("group_id")) for d in demands}
    room: Dict[str, float] = {}
    for chain in chains.values():
        for group_id in chain:
            tam = num((find(state.get("customer_groups"), "group_id", group_id) or {}).get("tam_annual_usd"))
            if tam > 0:
                room[group_id] = tam / 12
    for d in demands:
        for group_id in chains[id(d)]:
            if group_id in room:
                room[group_id] -= d["kept"] + min(0.0, d["expansion"])
    room = {g: max(0.0, r) for g, r in room.items()}

    def take(d, amount):
        for group_id in chains[id(d)]:
            if group_id in room:
                room[group_id] = max(0.0, room[group_id] - amount)

    granted = _share(demands, chains, room, lambda d: max(0.0, d["expansion"]))
    for d in demands:
        d["expansion_booked"] = d["expansion"] if d["expansion"] < 0 else granted[id(d)]
        take(d, granted[id(d)])
    now = month(state)
    contracts = sorted(((value, d["offer"]["offer_id"], i, d, since, entry)
                        for d in demands for i, (value, since, entry) in enumerate(_dated(d["won"], now))),
                       key=lambda c: c[:3])
    for d in demands:
        d["signed"] = []
    for value, offer_id, _, d, since, entry in contracts:
        fits = min([room[g] for g in chains[id(d)] if g in room] or [float("inf")])
        if value <= fits + 1e-6 or fits >= CAPPED_SIGNING_SHARE * value:
            # A won contract signs whole when it fits. When most of it fits, the buyer still signs, for what the
            # market has left (the TAM is the ceiling on what this market spends); otherwise it waits.
            signed = min(value, fits)
            if signed < value:
                record(state, "named_capped_by_tam", offer_id=offer_id, monthly_value=value, booked=round(signed, 2))
                deal = _deal(state, entry)
                if deal is not None:
                    deal["monthly_value"] = round(signed, 2)     # the deal shows what was actually signed
            d["signed"].append(signed)
            take(d, signed)
        elif now - since < TAM_WAIT_MONTHS:
            waiting.setdefault(offer_id, []).append(
                {**entry, "value": value, "since": since} if isinstance(entry, dict) else [value, since])
            record(state, "named_waiting_for_tam", offer_id=offer_id, monthly_value=value)
        else:
            _close_unbooked(state, entry, "Lost: the market had no room for the contract within "
                                          f"{TAM_WAIT_MONTHS} months of winning it.")
            record(state, "named_lapsed_for_tam", offer_id=offer_id, monthly_value=value)
    granted = _share(demands, chains, room, lambda d: d["expanded"])
    for d in demands:
        d["expanded_booked"] = granted[id(d)]
        take(d, granted[id(d)])
        # Each expansion deal shows what was booked: scaled to the room it got, or lost with nobody to expand.
        ratio = d["expanded_booked"] / d["expanded"] if d["expanded"] > 0 else 0.0
        for entry in d.get("expansion_deals") or []:
            deal = _deal(state, entry)
            if deal is None:
                continue
            if not d.get("survivors", True):
                _close_unbooked(state, entry, "Lost: the offer's customers churned before the expansion started.")
            elif ratio < 1.0 - 1e-9:
                deal["monthly_value"] = round(num(entry.get("value")) * ratio, 2)
    granted = _share(demands, chains, room, lambda d: d["new"] * d["starting"])
    for d in demands:
        d["new_booked"] = int(granted[id(d)] / d["starting"] + 1e-9) if d["starting"] > 0 else d["new"]
        take(d, d["new_booked"] * d["starting"] if d["starting"] > 0 else 0.0)
    # Whole customers the pro rata shares rounded away go, largest remainder first, to offers they still fit.
    leftovers = sorted((d for d in demands if d["starting"] > 0 and d["new_booked"] < d["new"]),
                       key=lambda d: (-(granted[id(d)] / d["starting"] - d["new_booked"]), d["offer"]["offer_id"]))
    for d in leftovers:
        if all(d["starting"] <= room[g] + 1e-6 for g in chains[id(d)] if g in room):
            d["new_booked"] += 1
            take(d, d["starting"])
    for d in demands:
        _book(d)


# A won contract signs for what its market has left when at least this share of it fits; otherwise it waits
# up to TAM_WAIT_MONTHS for room, then lapses.
CAPPED_SIGNING_SHARE = 0.5
TAM_WAIT_MONTHS = 3


def _dated(won: list, now: int) -> list:
    """Won contracts as (monthly value, month won, entry). Entries are {deal_id, value, since}; older states hold
    [value, since] pairs or bare values."""
    out = []
    for w in won:
        if isinstance(w, dict):
            out.append((float(w["value"]), int(w.get("since", now)), w))
        elif isinstance(w, (list, tuple)):
            out.append((float(w[0]), int(w[1]), None))
        else:
            out.append((float(w), now, None))
    return out


def _share(demands, chains, room: Dict[str, float], ask) -> Dict[int, float]:
    """Divide each group's room among the asks below it, from the leaves up: a group admits at most its room of
    what its own offers and segments admitted, and each offer gets its ask times every admitted fraction above it."""
    asked: Dict[str, float] = {}
    for d in demands:
        if chains[id(d)]:
            asked[chains[id(d)][0]] = asked.get(chains[id(d)][0], 0.0) + ask(d)
    groups = {g for chain in chains.values() for g in chain}
    parent = {}
    for chain in chains.values():
        for child, up in zip(chain, chain[1:]):
            parent[child] = up
    depth = {g: next(len(c) - c.index(g) for c in chains.values() if g in c) for g in groups}
    factor: Dict[str, float] = {}
    for group_id in sorted(groups, key=lambda g: (-depth[g], g)):
        total = asked.get(group_id, 0.0)
        admitted = min(total, room[group_id]) if group_id in room else total
        factor[group_id] = admitted / total if total > 0 else 1.0
        if group_id in parent:
            asked[parent[group_id]] = asked.get(parent[group_id], 0.0) + admitted
    out = {}
    for d in demands:
        share = 1.0
        for group_id in chains[id(d)]:
            share *= factor[group_id]
        out[id(d)] = ask(d) * share
    return out


def _book(d: Dict[str, Any]) -> None:
    offer, memory = d["offer"], d.get("memory", {})
    new = d["new_booked"] + len(d["signed"])
    revenue = (d["kept"] + d["expansion_booked"] + sum(d["signed"]) + d["expanded_booked"]
               + d["new_booked"] * d["starting"])
    # Named-contract customers and what they pay, kept apart so a price change between free and paid leaves them
    # as they are (`actions._set_offer`).
    if d["signed"] or "contracts" in memory:
        free = offer.get("price") is not None and num(offer["price"]) <= 0
        previous = d.get("previous", d["kept"])
        survival = (d["kept"] + d["expansion_booked"]) / previous if previous > 0 else 0.0
        memory["contract_revenue"] = (revenue if free else
                                      num(memory.get("contract_revenue")) * survival + sum(d["signed"]))
        memory["contracts"] = num(memory.get("contracts")) + len(d["signed"])
    if offer.get("price_basis") == "one_time":
        # One-time buyers pay once: this month's buyers are the offer's customers, and none of them churn.
        offer.update(new_customers=new, churned_customers=0, paying_customers=new, monthly_revenue=round(revenue, 2))
        return
    offer.update(new_customers=new, churned_customers=d["churned"],
                 paying_customers=d["paying"] + new - d["churned"], monthly_revenue=round(revenue, 2))


def _month(state, offer, memory, paying, selling, leads, decided_named: int, signing: int, waiting: int) -> tuple:
    """One month of one offer's funnel: pipeline, decisions, and this month's whole new and churned customers
    before the market ceiling. `decided_named` named contracts were decided this month and leave the pipeline;
    `signing` named wins (this month's and earlier ones waiting for sellers) use selling capacity; `waiting`
    counts named contracts still open, which stay in the pipeline but only the world model decides."""
    cycle = num(_group(state, offer).get("sales_cycle_months"), 1.0)
    pool = max(0.0, memory["pipeline"] - decided_named - waiting) + leads
    unnamed = pool * (1.0 if cycle <= 1 else 1.0 / cycle) if selling else 0.0
    if memory.get("capacity") is not None:
        # Named decisions use the month's selling capacity first. Founders can close more named deals
        # than that, so those are never cut back; the unnamed ones get what is left.
        unnamed = min(unnamed, max(0.0, memory["capacity"] - signing))
    memory["decided"] = round(unnamed + signing, 2)
    memory["pipeline"] = max(0.0, memory["pipeline"] + leads - unnamed - decided_named)
    memory["new"] += unnamed * num(offer.get("win_rate"))
    if offer.get("price_basis") != "one_time":
        memory["churn"] += paying * num(offer.get("churn_rate"))
    new, churned = int(memory["new"]), min(paying, int(memory["churn"]))
    memory["new"] -= new
    memory["churn"] -= churned
    offer["pipeline"] = int(round(memory["pipeline"]))
    return new, churned
