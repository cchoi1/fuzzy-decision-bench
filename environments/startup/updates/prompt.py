"""What the engine tells the world model each month.

Only facts the model cannot read off the state: what management did this month,
which rows the engine needs back, and the calibration anchors from `state.yaml`.
Standing guidance lives in the stage prompts under `dynamics/prompts/`.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import yaml

from . import build
from .common import (FULL_PIVOT_MEMORY_MONTHS, FUNCTIONS, LARGE_LAYOFF_SHARE, TIGHT_CLIMATE, active_people, find,
                   month, num, private)

# Which state factors' anchors each stage sees.
STAGE_FACTORS = {
    "execution": ("products", "people", "team", "plan"),
    "commercial": ("offers", "customer_groups", "customer_deals", "plan", "market"),
    "capital": ("financials", "cap_table", "fundraising", "team", "market"),
    "valuation": ("financials", "fundraising", "offers", "products", "customer_groups", "market"),
}
# The valuation stage sees no financing record (see `plugin.valuation_view`); of the fundraising anchors it keeps
# only how revenue and growth price a company.
STAGE_PATHS = {"valuation": lambda path: not path.startswith("fundraising.") or path == "fundraising.offers.valuation"}


def response_format(contract: Any, name: str) -> Dict[str, Any]:
    properties = {"reasoning_summary": {"type": "string"}}
    properties.update(contract.response_properties())
    return {"type": "json_schema", "name": name, "strict": False,
            "schema": {"type": "object", "properties": properties,
                       "required": ["reasoning_summary"], "additionalProperties": False}}


def month_manifest(state: Dict[str, Any], step: int, horizon: int, stage: str | None = None) -> str:
    now = month(state)
    lines = [f"## This month: company age {now} (step {step} of {horizon})"]
    evidence = product_evidence(state) if stage == "execution" else None
    if evidence:
        rule = ("quality moves with customer blockers the engine marks resolved and with what these customers do, "
                "not with hours alone or competitors' news")
        lines.append("- Customer evidence for each judged product's quality, three months ago -> last month (" + rule
                     + "): " + _dump(evidence))
    reach = penetration(state) if stage == "commercial" else None
    if reach:
        lines.append("- Penetration of each sized customer group (paying customers and open pipeline of its offers "
                     "against its buyer accounts, and the share of its TAM already billed): " + _dump(reach))
    paid = acquisition(state) if stage == "commercial" else None
    if paid:
        lines.append("- Paid acquisition by self-serve offer, oldest month first (its share of marketing_spend, leads, "
                     "new customers, spend per lead and per new customer; these rise as spend grows): " + _dump(paid))
    sellers = outbound(state) if stage == "commercial" else None
    if sellers:
        lines.append("- Outbound by sold offer, oldest month first (seller FTEs working it, leads, new customers, "
                     "leads per seller FTE; this falls as sellers are added): " + _dump(sellers))
    contracts = open_contracts(state) if stage == "commercial" else None
    if contracts:
        lines.append("- Open named contracts (the offer's win rate and price, its selling capacity last month, and wins "
                     "already waiting for sellers; for an expansion, the offer's revenue per customer against the "
                     "group's spend per buyer account): "
                     + _dump(contracts))
    priced = price_changes(state) if stage == "commercial" else None
    if priced:
        lines.append("- Price changes this month (judge win_rate and starting_revenue_per_customer from the new price "
                     "against the alternatives): " + _dump(priced))
    requests = private(state).get("requests") or []
    lines.append("- Management did this month: " + (_dump(_labelled(requests)) if requests else "nothing new."))
    targets = (state.get("plan") or {}).get("headcount_target") or {}
    headcount = (state.get("team") or {}).get("headcount") or {}
    open_roles = {f: max(0, int(num(targets.get(f))) - int(num(headcount.get(f)))) for f in FUNCTIONS}
    lines.append("- Open roles (hires this month cannot exceed these): " + _dump(open_roles))
    demand = private(state).get("demand_index") or {}
    if demand:
        lines.append("- Category demand index by customer group (the engine multiplies self-serve lead inflow by it; "
                     "judge lead_rate at index 1): " + _dump(demand))
    laid_off = {r["function"]: r["count"] for r in requests if r.get("decision") == "layoff"}
    if laid_off:
        # The engine already removed them; a judged departure on top would count the same people twice.
        lines.append("- Laid off this month by management's lower headcount target, already removed from headcount "
                     "(do not count them again in `hiring` departures, which are voluntary quits only): "
                     + _dump(laid_off))
        staff = sum(int(num(v)) for v in headcount.values())
        share = sum(laid_off.values()) / max(1, staff + sum(laid_off.values()))
        if share > LARGE_LAYOFF_SHARE:
            lines.append(f"- This layoff cut {share:.0%} of staff. Judge its effect on the people who stay: morale, "
                         "voluntary departures over the coming months, function strength, and how hard recruiting "
                         "becomes while it is recent.")
    pivots = private(state).get("full_pivots") or []
    if private(state).get("strategy_changed"):
        earlier = [m for m in pivots if m < now and now - m <= FULL_PIVOT_MEMORY_MONTHS]
        if earlier:
            lines.append(f"- Management changed strategy again {now - earlier[-1]} months after a full pivot (at company "
                         f"age {earlier[-1]}). If this is another pivot, customers, recruits, and investors read repeated "
                         "pivots as a lack of focus: judge morale, founder reputation, and demand with that.")
        if pivots and pivots[-1] == now:
            lines.append("- This month's strategy change was judged a full pivot. Customers and pipeline on offers that "
                         "no longer fit the new strategy bought or evaluated the old product: judge their churn and win "
                         "rates with that. Demand for the new direction starts from the company's evidence for it, not "
                         "from its old traction.")
    searching = [p["person_id"] for p in state.get("people") or [] if p.get("status") == "searching"]
    if searching:
        lines.append("- Searches in progress: " + _dump(searching))
    hours = num(private(state).get("build_hours"))
    allocation = private(state).get("build_allocation") or []
    # Each line below asks for one stage's own families; another stage that returned them would be rejected.
    if allocation and stage in (None, "execution"):
        lines.append(f"- Raw build hours this month: {hours:,.0f}. Judge build_efficiency for each row "
                     "(product_id, target, share): " + _dump(allocation))
    if stage in (None, "execution"):
        lines += _work_lines(state)
        lines.append(_management_line(state, headcount))
    if stage in (None, "commercial"):
        now = month(state)
        resolved = [{"product_id": pid, **r} for pid, rows in (private(state).get("resolved_blockers") or {}).items()
                    for r in rows if now - int(r["month"]) <= 6]
        if resolved:
            lines.append("- Customer blockers the team fixed in the last six months (company age); the fix shipped to "
                         "the customers who raised them: " + _dump(resolved))
    if stage in (None, "commercial"):
        funnels = private(state).get("funnel") or {}
        sat = {o["offer_id"]: (funnels.get(o["offer_id"]) or {}).get("saturation") for o in state.get("offers") or []
               if (funnels.get(o["offer_id"]) or {}).get("saturation") is not None}
        if sat:
            lines.append("- Saturation the engine applied to each offer's lead inflow last month (1 = untouched; it "
                         "falls as customers plus pipeline reach more of the group's buyers). Judge lead_rate before "
                         "saturation; do not lower it again for penetration: " + _dump(sat))
    need = [p["product_id"] for p in state.get("products") or []
            if p["product_id"] in (private(state).get("changed_products") or []) or p.get("difficulty_hours") is None]
    if need and stage in (None, "execution"):
        lines.append("- Products that need difficulty_hours judged: " + _dump(need))
    unsized = [g["group_id"] for g in state.get("customer_groups") or []
               if any(g.get(t) is None for t in ("tam_annual_usd", "sales_cycle_months", "decisions_per_seller"))]
    if unsized and stage in (None, "commercial"):
        lines.append("- Customer groups not yet sized (judge group_sizing once: TAM, sales cycle, decisions per "
                     "seller, parent_group_id): " + _dump(unsized))
        others = [{"group_id": g["group_id"], "description": g["description"], "tam_annual_usd": g.get("tam_annual_usd"),
                   "parent_group_id": g.get("parent_group_id")} for g in state.get("customer_groups") or []]
        if len(others) > 1:
            lines.append("- Every customer group (a possible parent_group_id, or one a new group contains; a null TAM "
                         "is sized this month): " + _dump(others))
    unrated = [p["person_id"] for p in state.get("people") or []
               if p.get("status") == "active" and p.get("skills") is None]
    if unrated and stage in (None, "execution"):
        lines.append("- Active people with no skills yet (judge them in key_person_updates): " + _dump(unrated))
    team = state.get("team") or {}
    lines.append(f"- Skill-weighted capacity this month: {num(team.get('build_hours')):,.0f} build hours; "
                 f"{num(team.get('seller_ftes')):.2f} seller FTEs.")
    self_serve = [o["offer_id"] for o in state.get("offers") or []
                  if o.get("motion") == "self_serve" and not o.get("retired")]
    if len(self_serve) > 1:
        marketing = num((state.get("plan") or {}).get("marketing_spend"))
        lines.append(f"- Marketing spend of {marketing:,.0f} is shared by {len(self_serve)} self-serve offers "
                     f"(about {marketing / len(self_serve):,.0f} each); judge each one's lead_rate from its share: "
                     + _dump(self_serve))
    climate = (state.get("market") or {}).get("financing_climate")
    if climate is not None and num(climate) <= TIGHT_CLIMATE:
        if num(climate) <= TIGHT_CLIMATE / 2:
            scarcity = ("closed: few investors are making new commitments at all. Most raises find no interest and "
                        "end without an offer; only clearly strong evidence (fast revenue growth with good retention, "
                        "or exceptional founders in a sector still in favor) draws one, and inbound preemptive rounds "
                        "do not happen")
        else:
            scarcity = ("constrained: fewer investors engage and many raises end without an offer unless the "
                        "evidence is strong; inbound preemptive rounds are rare")
        lines.append(f"- The financing climate is {scarcity}. Offers that do come are smaller and priced lower than "
                     "in an open market, and distressed companies may be offered a liquidation multiple above 1.")
    bids = private(state).get("acquisition_bids") or []
    if bids and (((state.get("fundraising") or {}).get("process") or {}).get("kind") == "sale"
                 or any(o.get("kind") == "acquisition" for o in (state.get("fundraising") or {}).get("offers") or [])):
        best = max(bids, key=lambda b: num(b.get("valuation")))
        lines.append(f"- Acquisition bids so far: {_dump(bids)}. These buyers have priced the company already, and a new "
                     "process meets the same ones: a bid above the best "
                     f"({num(best.get('valuation')):,.0f}) needs the company's revenue, growth, or product to have "
                     "moved since, and a buyer who bid before revises from its own earlier price.")
    resized = deal_size_changes(state)
    if resized:
        lines.append("- Offers whose price moved into a different contract size this month (buyers at the new size "
                     "buy like it: judge win_rate for the new size, and sales cycle and decisions per seller for "
                     "these buyers are those of that size, not the group's earlier ones): " + _dump(resized))
    countered = {k: v for k, v in (private(state).get("counters") or {}).items()}
    if countered:
        lines.append("- Management's counters awaiting a reply (offer_id: terms): " + _dump(countered))
    return "\n".join(lines)


def _labelled(requests: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Management's customer descriptions carry the same label and length cap here as in the state
    (`plugin.dynamics_world_view`), so the log cannot pass a claim off as evidence."""
    from ..plugin import label_descriptor
    return [{**r, "customer": label_descriptor(r["customer"])} if isinstance(r.get("customer"), str)
            and r["customer"].strip() else r for r in requests]


def penetration(state: Dict[str, Any]) -> Dict[str, Any]:
    """Per sized group: buyer accounts (judged, else TAM / a year of the offers' starting revenue per customer),
    accounts reached (paying customers + pipeline of its live offers), their share, and TAM share billed."""
    judged = private(state).get("group_accounts") or {}
    out = {}
    for group in state.get("customer_groups") or []:
        tam = num(group.get("tam_annual_usd"))
        if tam <= 0:
            continue
        offers = [o for o in state.get("offers") or [] if o.get("group_id") == group["group_id"]]
        reached = sum(int(num(o.get("paying_customers"))) + int(num(o.get("pipeline"))) for o in offers
                      if not o.get("retired"))
        billed = 12 * sum(num(o.get("monthly_revenue")) for o in offers)
        accounts = num(judged.get(group["group_id"]))
        if accounts <= 0:
            prices = [num(o.get("starting_revenue_per_customer")) for o in offers
                      if num(o.get("starting_revenue_per_customer")) > 0]
            accounts = tam / (12 * sum(prices) / len(prices)) if prices else 0.0
        if accounts <= 0 and billed <= 0:
            continue
        out[group["group_id"]] = {"buyer_accounts": round(accounts), "reached": reached,
                                  "reached_share": round(reached / accounts, 4) if accounts > 0 else None,
                                  "tam_share_billed": round(billed / tam, 4)}
    return out


def acquisition(state: Dict[str, Any]) -> Dict[str, Any]:
    """Per live self-serve offer, its last months of paid acquisition (`funnel.record_acquisition`): its equal share
    of marketing_spend, leads, new customers, and spend per lead and per new customer."""
    rows = private(state).get("acquisition") or []
    out: Dict[str, Any] = {}
    for row in rows:
        live = {k: v for k, v in row["offers"].items() if "sellers" not in v}
        share = num(row.get("marketing_spend")) / max(1, len(live))
        for offer_id, flows in live.items():
            leads, new = num(flows.get("leads")), num(flows.get("new_customers"))
            out.setdefault(offer_id, []).append({
                "month": row["month"], "spend": round(share), "leads": round(leads), "new_customers": int(new),
                "spend_per_lead": round(share / leads, 2) if leads > 0 and share > 0 else None,
                "spend_per_new_customer": round(share / new, 2) if new > 0 and share > 0 else None})
    return {k: v for k, v in out.items() if any(r["spend"] > 0 for r in v)}


def outbound(state: Dict[str, Any]) -> Dict[str, Any]:
    """Per live sold offer, its last months of outbound (`funnel.record_acquisition`): the seller FTEs working it,
    leads, new customers, and leads per seller FTE."""
    out: Dict[str, Any] = {}
    for row in private(state).get("acquisition") or []:
        for offer_id, flows in row["offers"].items():
            if "sellers" not in flows:
                continue
            sellers, leads = num(flows.get("sellers")), num(flows.get("leads"))
            out.setdefault(offer_id, []).append({
                "month": row["month"], "seller_ftes": round(sellers, 1), "leads": round(leads, 1),
                "new_customers": int(num(flows.get("new_customers"))),
                "leads_per_seller_fte": round(leads / sellers, 1) if sellers > 0 else None})
    return {k: v for k, v in out.items() if any(r["seller_ftes"] > 0 for r in v)}


def open_contracts(state: Dict[str, Any]) -> Dict[str, Any]:
    """Per open named contract: its offer's win rate and price, the offer's selling capacity last month and wins
    waiting for sellers; for an expansion, revenue per paying customer against the group's monthly spend per buyer
    account."""
    accounts = private(state).get("group_accounts") or {}
    funnels = private(state).get("funnel") or {}
    backlog = private(state).get("named_backlog") or {}
    tam_waiting = private(state).get("tam_waiting") or {}
    out = {}
    for deal in state.get("customer_deals") or []:
        if deal.get("ask") != "contract" or deal.get("status") != "open":
            continue
        offer = find(state.get("offers"), "offer_id", deal.get("offer_id")) or {}
        group = find(state.get("customer_groups"), "group_id", offer.get("group_id")) or {}
        row = {"offer_id": offer.get("offer_id"), "offer_win_rate": offer.get("win_rate"),
               "offer_price": offer.get("price"),
               "selling_capacity": (funnels.get(offer.get("offer_id")) or {}).get("capacity"),
               "wins_waiting": len(backlog.get(offer.get("offer_id")) or [])
               + len(tam_waiting.get(offer.get("offer_id")) or [])}
        if deal.get("expands"):
            paying = num(offer.get("paying_customers"))
            budget = num(group.get("tam_annual_usd")) / 12 / num(accounts.get(group.get("group_id"))) \
                if num(accounts.get(group.get("group_id"))) > 0 else None
            row.update(revenue_per_customer=round(num(offer.get("monthly_revenue")) / paying) if paying else None,
                       group_monthly_spend_per_account=round(budget) if budget else None)
        pilot = find(state.get("customer_deals"), "deal_id",
                     ((private(state).get("deal_extra") or {}).get(deal["deal_id"]) or {}).get("converts"))
        if pilot is not None:
            row.update(converts_pilot=pilot["deal_id"], pilot_monthly_value=pilot.get("monthly_value"))
        out[deal["deal_id"]] = row
    return out


def price_changes(state: Dict[str, Any]) -> Dict[str, Any]:
    """Offers whose price management changed this month: from, to, the change, and last month's win rate."""
    out = {}
    for r in private(state).get("requests") or []:
        change = (r.get("changes") or {}).get("price") if r.get("decision") == "set_offer" else None
        if change and num(change.get("to")) > 0 and num(change.get("from")) <= 0:
            # Charging for a free offer: its free users are now prospects in its pipeline, and win_rate is the
            # share of them (and of new prospects) who will pay.
            offer = find(state.get("offers"), "offer_id", r.get("offer_id")) or {}
            out[r["offer_id"]] = {"from": change["from"], "to": change["to"],
                                  "change": "from free: its users are now prospects; judge win_rate as the share "
                                            "who will pay this price",
                                  "win_rate_before": offer.get("win_rate")}
        elif change and num(change.get("from")) > 0:
            offer = find(state.get("offers"), "offer_id", r.get("offer_id")) or {}
            out[r["offer_id"]] = {"from": change["from"], "to": change["to"],
                                  "change": f"{num(change['to']) / num(change['from']) - 1:+.0%}",
                                  "win_rate_before": offer.get("win_rate"),
                                  "starting_revenue_per_customer_before": offer.get("starting_revenue_per_customer")}
    return out


# Contract sizes on the `offers.price` anchors (monthly price per customer).
DEAL_SIZES = ((50.0, "consumer or prosumer"), (1_000.0, "small business"), (10_000.0, "mid-market"),
              (float("inf"), "enterprise"))


def deal_size(price: Any) -> str:
    return next(label for top, label in DEAL_SIZES if num(price) < top)


def deal_size_changes(state: Dict[str, Any]) -> Dict[str, Any]:
    """Offers whose logged price change this month crosses a contract-size band."""
    out = {}
    for r in private(state).get("requests") or []:
        change = (r.get("changes") or {}).get("price") if r.get("decision") == "set_offer" else None
        if change and num(change.get("from")) > 0 and deal_size(change["from"]) != deal_size(change["to"]):
            out[r["offer_id"]] = {"from": f"{change['from']:,.0f} ({deal_size(change['from'])})",
                                  "to": f"{change['to']:,.0f} ({deal_size(change['to'])})"}
    return out


def product_evidence(state: Dict[str, Any]) -> Dict[str, Any]:
    """Per product with a judged quality: its quality and its live offers' customers, win rate, churn and open
    blockers, at the oldest and newest month the engine kept (`finance.record_product_evidence`)."""
    rows = private(state).get("product_evidence") or []
    if not rows:
        return {}
    first, last = rows[0], rows[-1]
    out = {}
    for product_id, quality in last["quality"].items():
        if quality is None:
            continue
        offers = {}
        for offer_id, now in last["offers"].items():
            if now["product_id"] != product_id:
                continue
            then = first["offers"].get(offer_id) or {}
            offers[offer_id] = {k: [then.get(k), now[k]] for k in ("paying_customers", "win_rate", "churn_rate",
                                                                   "top_blockers")}
        out[product_id] = {"months": [first["month"], last["month"]],
                           "quality": [first["quality"].get(product_id), quality], "offers": offers}
    return out


def _dump(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), default=str)


# ── anchors ─────────────────────────────────────────────────────────────
@lru_cache(maxsize=1)
def _anchor_rows() -> List[tuple[str, str, Dict[str, Any]]]:
    """(factor, dotted field, anchors) for every numeric field in state.yaml."""
    spec = yaml.safe_load((Path(__file__).parent.parent / "state.yaml").read_text())
    rows: List[tuple[str, str, Dict[str, Any]]] = []

    def walk(node: Any, factor: str, path: str) -> None:
        if not isinstance(node, dict):
            return
        if node.get("anchors"):
            rows.append((factor, path, node["anchors"]))
        for key in ("fields",):
            for name, child in (node.get(key) or {}).items():
                walk(child, factor, f"{path}.{name}")
        if isinstance(node.get("items"), dict):
            walk(node["items"], factor, path)

    for factor in spec["factors"]:
        walk(factor, factor["id"], factor["id"])
    return rows


def anchors_for(stage: str) -> str:
    """The calibration anchors relevant to one stage, as a compact reference table."""
    lines = ["## Calibration anchors",
             "Typical US venture values (2023-2025) and the meaning of levels on judged scales. They are "
             "reference points for judging this company, not defaults, limits, or step sizes.", ""]
    for factor, path, anchors in _anchor_rows():
        if factor not in STAGE_FACTORS[stage] or not STAGE_PATHS.get(stage, bool)(path):
            continue
        parts = []
        if anchors.get("levels"):
            parts.append("; ".join(f"{k}: {v}" for k, v in anchors["levels"].items()))
        if anchors.get("by_stage"):
            parts.append("by stage: " + "; ".join(f"{k} {v}" for k, v in anchors["by_stage"].items()))
        lines.append(f"- `{path}`: " + " | ".join(parts))
    return "\n".join(lines)


def _work_lines(state: Dict[str, Any]) -> List[str]:
    """Engine-tracked targeted work: blockers being fixed and resolved, research results being worked toward and due."""
    priv, lines, now = private(state), [], month(state)
    work = priv.get("work") or {}
    reported = {p["product_id"]: [{"blocker_id": e["blocker_id"], "text": e["text"],
                                   "reported_months": [e["first_month"], e["last_month"]]}
                                  for e in build.open_blockers(state, p["product_id"])]
                for p in state.get("products") or [] if num(p.get("readiness")) >= 0.5}
    reported = {k: v for k, v in reported.items() if v}
    if reported:
        lines.append("- Customer blockers reported, by product (name the ones a build row fixes in its "
                     "blocker_ids): " + _dump(reported))
    open_work = [{"product_id": e["product_id"], "target": e["target"], "hours_spent": e["spent"],
                  "hours_needed": e["needed"]} for e in (work.get("blockers") or {}).values() if not e.get("done")]
    if open_work:
        lines.append("- Customer blockers being fixed (effective hours so far against the size judged when the work "
                     "started; the engine resolves each when they meet): " + _dump(open_work))
    resolved = [{"product_id": pid, **r} for pid, rows in (priv.get("resolved_blockers") or {}).items()
                for r in rows if now - int(r["month"]) <= 6]
    if resolved:
        lines.append("- Customer blockers the engine resolved in the last six months (company age): "
                     + _dump(resolved))
    research = [{"product_id": e["product_id"], "target": e["target"], "hours_spent": e["spent"],
                 "hours_needed": e["needed"]} for e in (work.get("research") or {}).values()]
    if research:
        lines.append("- Research work toward a result (effective hours so far against the size judged when it "
                     "started): " + _dump(research))
    due = list((priv.get("research_due") or {}).values())
    if due:
        lines.append("- Research results now due (the work reached its size; report each in research_results "
                     "this month and judge what it shows): " + _dump(due))
    return lines


def _management_line(state: Dict[str, Any], headcount: Dict[str, Any]) -> str:
    """Founder time left to run the company (what founder_focus does not assign), against who there is to run."""
    focus = (state.get("plan") or {}).get("founder_focus") or {}
    left = max(0.0, 1.0 - sum(num(v) for v in focus.values()))
    founders = len(active_people(state, "founder"))
    executives = [p["role"] for p in active_people(state, "executive")]
    staff = sum(int(num(v)) for v in headcount.values())
    return (f"- Founder time left to run the company (the share founder_focus does not assign): {left:.0%} of "
            f"{founders} founders' time, for {staff} employees; executives who share the management load: "
            + (_dump(executives) if executives else "none") + ".")
