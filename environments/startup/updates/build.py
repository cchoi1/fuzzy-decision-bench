"""Product progress: raw build hours, split by build focus, times judged efficiency, against difficulty.

The world model judges only how efficient each slice of work is (is it aimed at
a real blocker, can this team fix it, does it have the compute it needs) and how
hard each product is. The engine does the accumulation, so readiness can only
move as fast as the hours behind it allow.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from .common import COMPETENT, HOURS_PER_PERSON_MONTH, active_people, find, month, num, private, record, seller_ftes, skill

DEFAULT_TARGET = "General improvement (no build focus set)"


def raw_hours(state: Dict[str, Any]) -> float:
    """Skill-weighted build hours: engineers by team strength, founders by their technical skill.

    A skill of 0.5 (competent) counts each hour once; 0.7 counts it 1.4 times; a founder with no
    technical skill contributes almost nothing however much time they put on build.
    """
    team = state.get("team") or {}
    engineers = num((team.get("headcount") or {}).get("engineering_and_product"))
    strength = num((team.get("strength") or {}).get("engineering_and_product"), COMPETENT)
    build_share = num(((state.get("plan") or {}).get("founder_focus") or {}).get("build"))
    founders = sum(build_share * skill(p, "engineering", "research") / COMPETENT
                   for p in active_people(state, "founder"))
    return HOURS_PER_PERSON_MONTH * (engineers * strength / COMPETENT + founders)


def allocation(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """This month's build rows: the plan's build focus, or an even split across products."""
    rows = [r for r in (state.get("plan") or {}).get("build_focus") or []
            if find(state.get("products"), "product_id", r.get("product_id"))]
    if rows:
        return [{"product_id": r["product_id"], "target": r["target"], "share": float(r["share"])} for r in rows]
    products = state.get("products") or []
    return [{"product_id": p["product_id"], "target": DEFAULT_TARGET, "share": 1 / len(products)}
            for p in products]


def snapshot(state: Dict[str, Any]) -> None:
    """Fix this month's raw hours and allocation before hiring changes the team."""
    priv = private(state)
    priv["build_hours"] = round(raw_hours(state), 1)
    priv["build_allocation"] = allocation(state)
    # Where each product stood before this month's work, so a large win-rate move can be traced to it.
    priv["products_at_start"] = {p["product_id"]: {"readiness": p.get("readiness"), "quality": p.get("quality")}
                                 for p in state.get("products") or []}
    # The blockers customers report now, so this month's work can name them before the offers are judged again.
    for offer in state.get("offers") or []:
        if offer.get("product_id"):
            note_reported(state, offer["product_id"], offer.get("top_blockers") or [])
    team = state.setdefault("team", {})
    team["build_hours"] = priv["build_hours"]
    team["seller_ftes"] = round(seller_ftes(state), 2)


def apply_hours(state: Dict[str, Any], efficiencies: List[Dict[str, Any]]) -> None:
    """Add each row's effective hours to its product and recompute readiness."""
    priv = private(state)
    rows = {(e["product_id"], e["target"]): e for e in efficiencies}
    total = num(priv.get("build_hours"))
    for row in priv.get("build_allocation") or []:
        product = find(state.get("products"), "product_id", row["product_id"])
        if product is None:
            continue
        judged = rows.get((row["product_id"], row["target"])) or {}
        hours = total * row["share"] * num(judged.get("efficiency"))
        product["effective_hours"] = round(num(product.get("effective_hours")) + hours, 1)
        if num(product.get("readiness")) >= 0.5:
            _blocker_work(state, product["product_id"], hours, judged.get("hours_to_resolve"),
                          judged.get("blocker_ids") or [])
        _research(state, product["product_id"], row["target"], hours, judged.get("hours_to_result"))
    for product in state.get("products") or []:
        difficulty = num(product.get("difficulty_hours"))
        product["readiness"] = round(min(1.0, num(product.get("effective_hours")) / difficulty), 4) if difficulty else 0.0


def _research(state: Dict[str, Any], product_id: str, target: str, hours: float, size: Any) -> None:
    """Research work against a judged size. The size is judged once, the first time it is given; the engine adds
    the target's effective hours and, when they reach it, makes a research result due, which the next execution
    stage must report and judge."""
    priv = private(state)
    key = f"{product_id}::{target}"
    work = priv.setdefault("work", {}).setdefault("research", {})
    entry = work.get(key)
    if entry is None or entry.get("done"):
        if size is None or num(size) <= 0 or (entry or {}).get("done"):
            return
        if any(e is not entry and e["product_id"] == product_id and _same(e["target"], target)
               for e in work.values()):
            return      # a rewording of work already sized (or already resolved) is the same work
        entry = work[key] = {"product_id": product_id, "target": target, "needed": float(num(size)), "spent": 0.0,
                             "since": month(state)}
    entry["spent"] = round(entry["spent"] + hours, 1)
    if entry["spent"] < entry["needed"]:
        return
    priv.setdefault("research_due", {})[key] = {"product_id": product_id, "target": target, "month": month(state)}
    entry["spent"] = 0.0      # the next result on this program needs the same work again, at the same size
    record(state, "research_due", product_id=product_id, target=target)


def note_reported(state: Dict[str, Any], product_id: str, texts: List[str]) -> None:
    """Customers' reported blockers, each with an id: a rewording of one still open keeps its id, and one reported
    again after it was resolved is a new blocker."""
    priv, now = private(state), month(state)
    catalog = priv.setdefault("blocker_catalog", {}).setdefault(product_id, [])
    for text in texts:
        entry = next((e for e in catalog if not e.get("resolved_month") and (e["text"] == text or _same(e["text"], text))),
                     None)
        if entry is None:
            priv["blocker_seq"] = int(num(priv.get("blocker_seq"))) + 1
            entry = {"blocker_id": f"blocker_{priv['blocker_seq']}", "first_month": now}
            catalog.append(entry)
        entry.update(text=text, last_month=now)


def open_blockers(state: Dict[str, Any], product_id: str) -> List[Dict[str, Any]]:
    """Unresolved blockers customers raised within REPORTED_MONTHS."""
    now = month(state)
    return [e for e in (private(state).get("blocker_catalog") or {}).get(product_id) or []
            if not e.get("resolved_month") and now - int(e["last_month"]) <= REPORTED_MONTHS]


def _blocker_work(state: Dict[str, Any], product_id: str, hours: float, size: Any, ids: List[str]) -> None:
    """Work on the reported blockers a build row names by id, sized once by the world model; when its effective
    hours reach the size, those blockers are resolved. Work naming any blocker already being fixed continues it."""
    priv = private(state)
    known = {e["blocker_id"]: e for e in open_blockers(state, product_id)}
    ids = sorted({i for i in ids if i in known})
    if not ids:
        return
    work = priv.setdefault("work", {}).setdefault("blockers", {})
    entry = next((e for e in work.values() if not e.get("done") and e["product_id"] == product_id and
                  set(e.get("blocker_ids") or []) & set(ids)), None)
    if entry is None:
        if size is None or num(size) <= 0:
            record(state, "blocker_unsized", product_id=product_id, blocker_ids=ids)
            return
        entry = work[f"{product_id}::{'+'.join(ids)}"] = {
            "product_id": product_id, "target": "; ".join(known[i]["text"] for i in ids), "blocker_ids": ids,
            "needed": float(num(size)), "spent": 0.0, "since": month(state)}
    entry["spent"] = round(entry["spent"] + hours, 1)
    if entry["spent"] < entry["needed"]:
        return
    entry["done"] = True
    for e in (priv.get("blocker_catalog") or {}).get(product_id) or []:
        if e["blocker_id"] in entry["blocker_ids"]:
            e["resolved_month"] = month(state)
    priv.setdefault("resolved_blockers", {}).setdefault(product_id, []).append(
        {"target": entry["target"], "month": month(state)})
    priv.setdefault("blocker_resolved_month", {})[product_id] = month(state)
    record(state, "blocker_resolved", product_id=product_id, blocker_ids=entry["blocker_ids"], hours=entry["spent"])


REPORTED_MONTHS = 6       # a blocker customers raised within this many months still counts as theirs
_STOP = {"the", "and", "for", "with", "that", "this", "from", "into", "their", "they", "them", "customers", "customer",
         "users", "user", "product", "fix", "fixes", "fixing", "build", "improve", "support", "make", "more", "less",
         "about", "when", "than", "have", "need", "needs", "report", "reported", "blocker", "blockers", "issue", "issues"}


def _words(text: str) -> set:
    """Content-word stems (first four letters), so 'fails' and 'failures' match."""
    return {w[:4] for w in re.findall(r"[a-z0-9]+", str(text or "").lower()) if len(w) > 3 and w not in _STOP}


def _same(a: str, b: str, share: float = 0.6) -> bool:
    """Two targets name the same work when most of the shorter one's content words are in the other."""
    wa, wb = _words(a), _words(b)
    return bool(wa and wb) and len(wa & wb) / min(len(wa), len(wb)) >= share
