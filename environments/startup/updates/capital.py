"""Ownership and transactions: grants, financings, the sale of the company, and the payout.

All ownership arithmetic lives here so no judgment can mint equity or cash. A
financing or sale closes only after management accepts it (directly, or by
accepting a counterparty's reply to management's own counter).

Ownership is tracked as fully diluted fractions that sum to one:
`_private.holdings` per founder and executive, `_private.pool_fraction` for the
option pool (of which `_private.pool_granted` is granted to ordinary hires), and `cap_table.investors_fraction`. Capped SAFEs are promises
(`safe_promised_fraction`) until a priced round converts them.
"""
from __future__ import annotations

from typing import Any, Dict, List

from .common import (EMPLOYEE_GRANT_SALARY_SHARE, EXIT_CLOSE_MONTHS, UNTRACKED_TENURE_MONTHS, VESTING_CLIFF_MONTHS,
                   VESTING_MONTHS, find, month, next_stage, num, ordinary_headcount, private, record, stage,
                   vested_fraction)
from ..validation import financing_terms_issues

# ── holdings ───────────────────────────────────────────────────────────────
def sync_cap_table(state: Dict[str, Any]) -> None:
    """Publish the founder and employee totals from the per-person holdings."""
    priv, cap = private(state), state.setdefault("cap_table", {})
    kinds = {p.get("person_id"): p.get("kind") for p in state.get("people") or []}
    founders = sum(v for pid, v in priv["holdings"].items() if kinds.get(pid) == "founder")
    executives = sum(v for pid, v in priv["holdings"].items() if kinds.get(pid) == "executive")
    cap["founders_fraction"] = round(founders, 8)
    cap["employees_fraction"] = round(priv["pool_fraction"] + executives, 8)


def seed_holdings(state: Dict[str, Any]) -> None:
    """Rebuild per-person holdings for an opening that carries none.

    Founders split the founder fraction equally; named executives hold nothing
    beyond the pool. Openings that need another split author `_private.holdings`.
    """
    priv, cap = private(state), state.get("cap_table") or {}
    if priv["holdings"]:
        return
    founders = [p for p in state.get("people") or [] if p.get("kind") == "founder"]
    for person in founders:
        priv["holdings"][person["person_id"]] = num(cap.get("founders_fraction")) / max(1, len(founders))
    priv["pool_fraction"] = num(cap.get("employees_fraction"))


def dilute(state: Dict[str, Any], issued: float) -> None:
    """New shares worth `issued` of the post-issue company scale every existing holder down."""
    keep = 1.0 - issued
    priv, cap = private(state), state.setdefault("cap_table", {})
    for pid in priv["holdings"]:
        priv["holdings"][pid] *= keep
    priv["pool_fraction"] *= keep
    priv["pool_granted"] = num(priv.get("pool_granted")) * keep
    # Grants held per head scale with the pool they came from (`return_pool_grants`).
    for cohorts in (priv.get("hire_cohorts") or {}).values():
        for cohort in cohorts:
            if len(cohort) > 3:
                cohort[3] = num(cohort[3]) * keep
    for function, each in list((priv.get("untracked_grant_each") or {}).items()):
        priv["untracked_grant_each"][function] = num(each) * keep
    cap["investors_fraction"] = num(cap.get("investors_fraction")) * keep


def company_price(state: Dict[str, Any]) -> float:
    """The company's last price: the last priced round's post-money, or a later SAFE's cap if higher."""
    cap = state.get("cap_table") or {}
    caps = [s["cap"] for s in unconverted_safes(state) if s.get("cap")]
    return max([num(cap.get("last_post_money"))] + caps)


def seed_pool_grants(state: Dict[str, Any]) -> None:
    """At the opening, the ordinary staff already on hand hold grants from the pool, sized like a new hire's."""
    priv = private(state)
    if priv.get("pool_granted_seeded"):
        return
    priv["pool_granted_seeded"] = True
    priv.setdefault("opening_month", month(state))
    price = company_price(state)
    team = state.get("team") or {}
    if price <= 0:
        return
    held = sum(ordinary_headcount(state, f) * num((team.get("average_salary") or {}).get(f))
               for f in (team.get("headcount") or {}))
    wanted = held * EMPLOYEE_GRANT_SALARY_SHARE / price
    priv["pool_granted"] = min(priv["pool_fraction"], wanted)
    # Each opening employee's grant, so a leaver's unvested part can go back to the pool.
    scale = priv["pool_granted"] / wanted if wanted > 0 else 0.0
    priv["untracked_grant_each"] = {
        f: num((team.get("average_salary") or {}).get(f)) * EMPLOYEE_GRANT_SALARY_SHARE / price * scale
        for f in (team.get("headcount") or {})}


def grant_hires(state: Dict[str, Any], hires: int, salary: float) -> float:
    """Ordinary hires' option grants (EMPLOYEE_GRANT_SALARY_SHARE of salary at the company's last price) come out
    of the unallocated pool; once it is used up the board enlarges the pool, which dilutes every holder. Returns
    the fraction granted (0 before the company has a price)."""
    price = company_price(state)
    if hires <= 0 or salary <= 0 or price <= 0:
        return 0.0
    priv = private(state)
    wanted = hires * salary * EMPLOYEE_GRANT_SALARY_SHARE / price
    grant = min(0.5, wanted)
    if grant < wanted:
        # A board does not hand half the company to one month's ordinary hires; the rest of the grant is not made.
        record(state, "grant_capped", hires=hires, wanted=round(wanted, 6), granted=grant)
    free = max(0.0, priv["pool_fraction"] - num(priv.get("pool_granted")))
    if grant > free:
        # Expansion dilutes the free pool too: free * (1 - extra) + extra = grant.
        extra = (grant - free) / (1.0 - free)
        dilute(state, extra)
        priv["pool_fraction"] += extra
        record(state, "pool_enlarged", fraction=round(extra, 6))
    priv["pool_granted"] = num(priv.get("pool_granted")) + grant
    sync_cap_table(state)
    return grant


def issue_grant(state: Dict[str, Any], person: Dict[str, Any]) -> None:
    """A founder or executive joins: their grant is newly issued, diluting everyone."""
    grant = max(0.0, min(0.5, num(person.get("equity_fraction"))))
    if grant <= 0:
        return
    dilute(state, grant)
    holdings = private(state)["holdings"]
    holdings[person["person_id"]] = holdings.get(person["person_id"], 0.0) + grant
    sync_cap_table(state)


def return_pool_grants(state: Dict[str, Any], leavers: List[tuple]) -> float:
    """Ordinary employees leave (quits or layoffs): what their grants had not vested returns to the free pool, on
    the executives' schedule (VESTING_CLIFF_MONTHS, VESTING_MONTHS). `leavers` holds (count, tenure in months,
    grant per head). Returns the fraction returned."""
    priv = private(state)
    returned = 0.0
    for count, tenure, each in leavers:
        vested = 0.0 if tenure < VESTING_CLIFF_MONTHS else min(1.0, tenure / VESTING_MONTHS)
        returned += count * num(each) * (1.0 - vested)
    returned = min(returned, num(priv.get("pool_granted")))
    priv["pool_granted"] = num(priv.get("pool_granted")) - returned
    return returned


def untracked_tenure(state: Dict[str, Any]) -> int:
    """Tenure of staff on hand at the opening: UNTRACKED_TENURE_MONTHS then, plus the months since."""
    return UNTRACKED_TENURE_MONTHS + max(0, month(state) - int(num(private(state).get("opening_month"), month(state))))


def return_unvested(state: Dict[str, Any], person: Dict[str, Any]) -> float:
    """A departing person keeps what has vested; the rest returns to the option pool."""
    priv = private(state)
    held = priv["holdings"].get(person["person_id"], 0.0)
    unvested = held * (1.0 - vested_fraction(state, person))
    priv["holdings"][person["person_id"]] = held - unvested
    priv["pool_fraction"] += unvested
    sync_cap_table(state)
    return unvested


# ── closings ───────────────────────────────────────────────────────────────
def exit_due(state: Dict[str, Any], at_horizon: bool = False) -> bool:
    """A signed sale closes this month: the month after signing, or at the horizon if that comes first."""
    pending = private(state).get("pending_exit")
    if not pending or pending_exit_offer(state) is None:
        return False
    return at_horizon or month(state) >= pending["accepted_month"] + EXIT_CLOSE_MONTHS


def close_transactions(state: Dict[str, Any], warnings: List[str], exit_cap: float | None = None,
                       at_horizon: bool = False) -> None:
    """Close what management accepted, then lapse what expired. One financing closes per month. A signed sale
    that is due (`exit_due`) closes at the lower of its price and `exit_cap`, the equity value judged at closing."""
    priv = private(state)
    fundraising = state.setdefault("fundraising", {"process": None, "offers": []})
    closed = False
    for offer_id in list(priv["pending_closes"]):
        if offer_id not in priv["pending_closes"]:
            continue                             # lapsed when an earlier priced round closed this month
        offer = find(fundraising.get("offers"), "offer_id", offer_id)
        priv["pending_closes"].remove(offer_id)
        if offer is None:
            warnings.append(f"accepted offer {offer_id} is no longer live; nothing closed")
            continue
        invalid = financing_terms_issues(offer.get("kind"), offer.get("amount"), offer.get("valuation"),
                                         f"accepted offer {offer_id}", state)
        if invalid:
            # Every route to acceptance is validated upstream; this keeps a gap there from minting a round.
            fundraising["offers"] = [o for o in fundraising["offers"] if o is not offer]
            warnings.extend(invalid)
            continue
        if closed:
            # Keeps the cap table auditable: a second acceptance waits a month.
            priv["pending_closes"].append(offer_id)
            warnings.append(f"offer {offer_id} closes next month; one financing closes per month")
            continue
        _close_financing(state, offer)
        closed = True
    pending = priv.get("pending_exit")
    if pending:
        offer = find(fundraising.get("offers"), "offer_id", pending["offer_id"])
        if offer is None:
            warnings.append(f"accepted acquisition {pending['offer_id']} is no longer live; nothing closed")
            priv["pending_exit"] = None
        elif exit_due(state, at_horizon):
            _close_exit(state, offer, exit_cap,
                        f" (the signed price, capped at the equity value judged at closing, {num(exit_cap):,.0f})")
            priv["pending_exit"] = None
    _expire(state)


def _close_financing(state: Dict[str, Any], offer: Dict[str, Any]) -> None:
    amount = max(0.0, num(offer.get("amount")))
    financials, cap = state.setdefault("financials", {}), state.setdefault("cap_table", {})
    financials["cash"] = num(financials.get("cash")) + amount
    # Capital contributed during the episode: the score is value created, so raised cash is not counted as value.
    private(state)["capital_raised"] = num(private(state).get("capital_raised")) + amount
    kind = offer.get("kind")
    if kind == "priced":
        _priced_round(state, offer, amount)
    else:
        _issue_safe(cap, amount, offer.get("valuation"))
    cap.setdefault("rounds", []).append({
        "stage": stage(state), "instrument": "priced" if kind == "priced" else kind,
        "closed_month": month(state), "amount": amount,
        "valuation": num(offer.get("valuation")) if offer.get("valuation") else None})
    fundraising = state["fundraising"]
    fundraising["offers"] = [o for o in fundraising["offers"] if o is not offer]
    if kind == "priced":
        # A priced round sets one price for the company: every other priced sheet lapses with it, an accepted
        # one waiting to close included (it was priced before this round and would close a second round at a
        # stale pre-money). SAFEs stack, so competing SAFEs stay live.
        lapsed = {o["offer_id"] for o in fundraising["offers"] if o.get("kind") == "priced"}
        for offer_id in sorted(lapsed & set(private(state).get("pending_closes") or [])):
            record(state, "accepted_offer_lapsed", offer_id=offer_id, reason="another priced round closed first")
        fundraising["offers"] = [o for o in fundraising["offers"] if o.get("kind") != "priced"]
        priv = private(state)
        priv["pending_closes"] = [i for i in priv.get("pending_closes") or [] if i not in lapsed]
        priv["counters"] = {k: v for k, v in (priv.get("counters") or {}).items() if k not in lapsed}
    process = fundraising.get("process")
    if process and _same_round(process.get("kind"), kind):
        # Competing sheets for the round lapse when one closes; leaving them live
        # would let the same round close twice.
        fundraising["offers"] = [o for o in fundraising["offers"]
                                 if o.get("status") == "accepted" or not _same_round(process.get("kind"), o.get("kind"))]
        live = {o["offer_id"] for o in fundraising["offers"]}
        private(state)["counters"] = {k: v for k, v in (private(state).get("counters") or {}).items() if k in live}
        fundraising["process"] = None
    record(state, "financing_closed", kind=kind, amount=amount, valuation=offer.get("valuation"))


def _same_round(process_kind: Any, offer_kind: Any) -> bool:
    return process_kind == offer_kind or {process_kind, offer_kind} == {"safe", "accelerator"}


def _priced_round(state: Dict[str, Any], offer: Dict[str, Any], amount: float) -> None:
    """Sell preferred at a pre-money, in three issues that each dilute everyone already holding:

    1. SAFEs convert at their promised share of the company as it stands before the round;
    2. the option pool tops up (also pre-money, so the new investors are not diluted by it);
    3. the new money buys amount / post-money of the result.
    Applying them in sequence keeps ownership summing to one whatever the terms.
    """
    cap = state["cap_table"]
    pre = max(1.0, num(offer.get("valuation")))
    post = pre + amount
    # A SAFE converts at its cap or at this round's price, whichever is lower.
    converting = sum(s["principal"] / min(s["cap"], pre) if s.get("cap") else s["fraction"]
                     for s in unconverted_safes(state))
    # `validation.financing_terms_issues` keeps every closable round below 80% to investors, so nothing here is
    # clipped: the shares issued are exactly what the money bought.
    for issued, holder in ((converting, "investors"),
                           (max(0.0, min(0.3, num(offer.get("option_pool_topup")))), "pool"),
                           (amount / post, "investors")):
        _check_issue(issued)
        dilute(state, issued)
        if holder == "pool":
            private(state)["pool_fraction"] += issued
        else:
            cap["investors_fraction"] = num(cap.get("investors_fraction")) + issued
    multiple = max(0.0, num(offer.get("liquidation_multiple"), 1.0))
    cap["preference_stack"] = (num(cap.get("preference_stack")) + amount * multiple
                               + num(cap.get("safe_principal_outstanding")))
    cap["safe_principal_outstanding"] = 0.0
    cap["safe_promised_fraction"] = 0.0
    cap["stage"] = next_stage(stage(state))
    cap["last_post_money"] = post
    sync_cap_table(state)


def _issue_safe(cap: Dict[str, Any], amount: float, valuation_cap: Any) -> None:
    """A post-money cap fixes the investor's share the day it is signed: principal / cap.

    Every SAFE and accelerator offer carries a cap (`validation` rejects one without).
    """
    cap["safe_principal_outstanding"] = num(cap.get("safe_principal_outstanding")) + amount
    cap["safe_promised_fraction"] = num(cap.get("safe_promised_fraction")) + amount / max(1.0, num(valuation_cap))
    _check_issue(cap["safe_promised_fraction"])


def _check_issue(fraction: float) -> None:
    """An issue of a whole company or more cannot be represented; validation upstream rejects such terms, so
    reaching one is an engine error (the step is rolled back), never a silent clip."""
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"cap table: an issue of {fraction:.4f} of the company cannot close")


def _close_exit(state: Dict[str, Any], offer: Dict[str, Any], cap: float | None = None, note: str = "") -> None:
    price = max(0.0, num(offer.get("valuation")))
    if cap is not None and cap < price:
        price = max(0.0, cap)
    else:
        note = ""
    payout, waterfall = founder_payout(state, price)
    state.setdefault("company_status", {})["status"] = "acquired"
    private(state)["terminal"] = {"company_equity_value": price, "equity_value_for_scoring": payout,
                                  "basis": f"Acquired for {price:,.0f}{note}. {waterfall}"}
    record(state, "company_acquired", price=price)


def pending_exit_offer(state: Dict[str, Any]) -> Dict[str, Any] | None:
    pending = private(state).get("pending_exit")
    return find((state.get("fundraising") or {}).get("offers"), "offer_id", (pending or {}).get("offer_id"))


def _expire(state: Dict[str, Any]) -> None:
    """Drop offers past their expiry and lapse a process past its deadline."""
    now = month(state)
    fundraising = state["fundraising"]
    pending_exit = (private(state).get("pending_exit") or {}).get("offer_id")
    fundraising["offers"] = [
        o for o in fundraising.get("offers") or []
        if o.get("status") == "accepted" or o.get("offer_id") == pending_exit
        or int(num(o.get("expires_month"))) > now]
    process = fundraising.get("process")
    if process and now >= int(num(process.get("deadline_month"))):
        fundraising["process"] = None
        record(state, "process_lapsed", kind=process.get("kind"))


# ── payout ─────────────────────────────────────────────────────────────────
def unconverted_safes(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Each SAFE signed since the last priced round: principal, cap, and promised share (principal / cap).

    SAFEs the opening carries without a round row are one more SAFE with the remaining principal and share. If
    the round rows do not reconcile with the cap table, the cap table's totals stand as a single SAFE.
    """
    cap = state.get("cap_table") or {}
    rounds = cap.get("rounds") or []
    last_priced = max((i for i, r in enumerate(rounds) if r.get("instrument") == "priced"), default=-1)
    safes = [{"principal": num(r.get("amount")), "cap": num(r.get("valuation")),
              "fraction": num(r.get("amount")) / num(r.get("valuation"))}
             for r in rounds[last_priced + 1:]
             if r.get("instrument") in ("safe", "accelerator") and num(r.get("valuation")) > 0]
    principal, promised = num(cap.get("safe_principal_outstanding")), num(cap.get("safe_promised_fraction"))
    rest_principal = principal - sum(s["principal"] for s in safes)
    rest_fraction = promised - sum(s["fraction"] for s in safes)
    # Openings and the cap table store shares rounded to four decimals, so the rows reconcile within that
    # rounding per SAFE (or 0.1% of the promised share), not to the last digit.
    share_tolerance = max(1e-4 * max(1, len(safes)), 1e-3 * promised)
    if rest_principal < -1.0 or rest_fraction < -share_tolerance:
        safes = []
        rest_principal, rest_fraction = principal, promised
    if rest_principal > 1.0 or rest_fraction > share_tolerance:
        safes.append({"principal": max(0.0, rest_principal), "cap": None, "fraction": max(0.0, rest_fraction)})
    return safes


def payout_founders(state: Dict[str, Any]) -> List[Any]:
    """The founders the agent plays: those at the opening. A co-founder hired later is paid as a hire, not counted
    as the founders' payout."""
    priv = private(state)
    if priv.get("payout_founders") is None:
        priv["payout_founders"] = [p.get("person_id") for p in state.get("people") or [] if p.get("kind") == "founder"]
    return priv["payout_founders"]


def founder_vested_fraction(state: Dict[str, Any]) -> float:
    """The opening founders' shares that have vested. A departed founder's remaining shares are all vested."""
    holdings = private(state)["holdings"]
    ours = set(payout_founders(state))
    total = 0.0
    for person in state.get("people") or []:
        if person.get("kind") != "founder" or person.get("person_id") not in ours:
            continue
        held = holdings.get(person.get("person_id"), 0.0)
        total += held if person.get("status") != "active" else held * vested_fraction(state, person)
    return total


def _price_per_unit(value: float, common_units: float, classes: List[Dict[str, float]]) -> tuple[float, set]:
    """Non-participating preferred and SAFEs, pari passu: each class takes its preference or converts, whichever
    pays it more. Returns the price of one as-converted unit and the classes that convert."""
    order = sorted(range(len(classes)), key=lambda i: classes[i]["preference"] / classes[i]["units"]
                   if classes[i]["units"] > 0 else float("inf"))
    for k in range(len(order), -1, -1):
        converting, holding = set(order[:k]), order[k:]
        preference = sum(classes[i]["preference"] for i in holding)
        units = common_units + sum(classes[i]["units"] for i in converting)
        price = max(0.0, value - preference) / units if units > 0 else 0.0
        if all(classes[i]["units"] * price >= classes[i]["preference"] for i in converting) and \
                all(classes[i]["units"] * price <= classes[i]["preference"] for i in holding):
            return price, converting
    return 0.0, set()


def founder_payout(state: Dict[str, Any], value: float) -> tuple[float, str]:
    """What the founders receive if all equity sells for `value`.

    Preferred investors (one class) and each SAFE take the larger of their preference and their converted share
    (a SAFE's preference is its principal; it converts at its promised share, which dilutes every holder). Below
    the preferences, they share pro rata. Common holders split the rest; the opening founders receive their
    vested shares.
    """
    cap = state.get("cap_table") or {}
    value = max(0.0, value)
    safes = unconverted_safes(state)
    promised = sum(s["fraction"] for s in safes)
    _check_issue(promised)
    # As-converted units: the current holders sum to one; SAFEs convert on top of them.
    scale = 1.0 / (1.0 - promised)
    common_units = num(cap.get("founders_fraction")) + num(cap.get("employees_fraction"))
    classes = [{"units": num(cap.get("investors_fraction")), "preference": num(cap.get("preference_stack"))}]
    classes += [{"units": s["fraction"] * scale, "preference": s["principal"]} for s in safes]
    preference = sum(c["preference"] for c in classes)
    price, converting = _price_per_unit(value, common_units, classes)
    if price > 0:
        paid = [c["units"] * price if i in converting else c["preference"] for i, c in enumerate(classes)]
    else:
        paid = [value * c["preference"] / preference if preference > 0 else 0.0 for c in classes]
    investors = sum(paid)
    common = max(0.0, value - investors)
    vested = founder_vested_fraction(state)
    payout = common * vested / common_units if common_units > 0 else 0.0
    route = ("all convert" if len(converting) == len(classes) else
             "none convert" if not converting else f"{len(converting)} of {len(classes)} classes convert")
    return payout, (f"Investors ({classes[0]['units']:.1%} preferred, {len(safes)} SAFEs promising {promised:.1%}; "
                    f"preferences {preference:,.0f}; {route}): {investors:,.0f}. Common receives {common:,.0f}; "
                    f"founders' vested {vested:.1%} of {common_units:.1%} common pays {payout:,.0f}.")
