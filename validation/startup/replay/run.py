"""Play a replay tape through the startup environment with a live dynamics model, one row per month (paid API calls).

    python validation/startup/replay/run.py --company cursor --out traces/startup_replay/<run> [--seed 0] [--model gpt-5.1]

Writes <out>/<company>__s<seed>.json (skipped if it exists). The recorded traces are in recorded_runs/.

The tape is played verbatim; ground truth is never loaded here. Placeholders are bound at run time:
  <product:KEY>, <group:KEY>, <offer:KEY>   rows the tape created earlier (bound when created)
  <best_live_term_sheet>                   the live financing offer that best fills the ask, then valuation
  <best_live_acquisition_offer>            the live acquisition bid with the best price
A decision naming a row created earlier in the same tape row (e.g. pursuing a customer for an offer set
up that month) waits one month, because the new row's ID exists only after the month resolves.
An accept of a term sheet that has not arrived yet turns on same-month acceptance for the open raise
(ASSUMED: the company took the round historically): from the tape's accept month on, the best term sheet
is signed the month it arrives, exactly as if management had set start_process.accept_at to 0 then. An
accept for a round that already closed is redundant and skipped. An acquisition accept with no bid yet
stays pending until a bid arrives. A financing accept in the same row as the start_process that opens its raise
waits a month (the raise exists only once the month resolves), then applies as above. While a raise is open, a
financing sheet that arrived before it opened (an inbound or preemptive sheet) is not the round the tape accepts
unless it fills the raise's ask: the tape accept skips it.
A decision that cannot apply (no live offer, a raise already open, an unbound placeholder, or one the
engine rejects) is dropped and recorded as a divergence; the rest of the row still applies.

Funding-conditional budgets (FundingGate). A tape's spend and hiring were written knowing the historical round
closed; the simulated round may close late, small or not at all. So:
  hold   a budget step-up (spend STEP_UP times current or more, or any rise from zero spend, or a headcount rise)
         that the tape sets while a financing raise is open, starting or queued waits until the raise it is sized
         for closes a round: the raise the tape starts or queues that row, else the one already open. A raise that
         ends with no round releases its held step-ups, applied as far as cash on hand affords (see `afford`).
         A round that closes releases its held step-ups
         before that month's tape budget is read. A newer tape budget replaces the held keys it sets, except that
         a budget held for a later raise leaves step-ups held for earlier raises alone.
  scale  once a tape raise has ended, every later tape budget is scaled by
         min(1, total raised in the simulation / total the tape asked for, over raises that have ended):
         the increase over current spend or headcount times the scale; a tape cut passes through unscaled.
  afford the scale never goes below the share of a step-up the company can fund from cash on hand while keeping
         RUNWAY_FLOOR months of runway at the new burn. Management with cash in the bank hires on its plan as far as
         runway allows.
  chains A tape raise with no accept (no respond accept of a term sheet before the next financing start, and no
         accept_at on the start) followed by a start of the same kind is a restart: the tape's way of writing one
         long negotiation. If the earlier raise ends with no round, the restart's ask replaces its ask in the
         scale instead of adding to it. A chain with no accept anywhere (the round never closed historically)
         holds no step-ups and enters the scale only if the simulation closes a round in it.
Both are logged as divergences. They follow the simulated financing, never ground truth.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import traceback
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List

import yaml
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))   # the release root, without `pip install -e .`

from fuzzy_bench.runtime.env import MDPEnv
from fuzzy_bench.llm import create_llm_client

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PACKAGES = HERE / "companies"   # absolute: the engine resolves a relative state_init_dir against its own folder
load_dotenv(REPO / ".env")
PLACEHOLDER = re.compile(r"<(product|group|offer):([^>]+)>")
RAISE_FOCUS = 0.4   # ASSUMED founder time on raising while a raise is open (see each manifest)


def raise_focus(base: Dict[str, float]) -> Dict[str, float]:
    """The standing focus with RAISE_FOCUS moved to raising and the other shares scaled down."""
    others = {k: v for k, v in base.items() if k != "raise"}
    scale = (1 - RAISE_FOCUS) / (sum(others.values()) or 1) * min(1.0, sum(base.values()))
    return {**{k: round(v * scale, 4) for k, v in others.items()}, "raise": RAISE_FOCUS}


def apply_raise_focus(action: Dict[str, Any], state: Dict[str, Any], base: Dict[str, float]) -> Dict[str, float]:
    """Follow the simulated raise, not the tape's expectation: raising time while a process is open
    (or starts this month), the standing focus otherwise. Returns the standing focus for next month."""
    plan = action.setdefault("plan", {})
    base = dict(plan.get("founder_focus") or base)
    raising = bool((state.get("fundraising") or {}).get("process")) or any(
        d["name"] == "start_process" for d in action.get("decisions") or [])
    wanted = raise_focus(base) if raising else base
    if wanted != (state.get("plan") or {}).get("founder_focus"):
        plan["founder_focus"] = wanted
    else:
        plan.pop("founder_focus", None)
    if not plan:
        del action["plan"]
    return base


def best_offer(state: Dict[str, Any], acquisition: bool, pre_raise: set | frozenset = frozenset()) -> str | None:
    """The live offer management would sign. Acquisitions: the best price. Financing: the sheet that best fills
    the open raise's amount (amount up to the ask), then the best valuation, so a quarter-size sheet at a higher
    price does not beat a full round. While a raise is open, a sheet that arrived before it opened (`pre_raise`:
    inbound or preemptive) is not the round the tape accepts unless it fills the ask."""
    live = [o for o in (state.get("fundraising") or {}).get("offers") or []
            if o.get("status") == "live" and (o.get("kind") == "acquisition") == acquisition]
    if not acquisition:
        live = [o for o in live if o["offer_id"] not in partial_pre_raise(state, pre_raise)]
    if not live:
        return None
    if acquisition:
        return max(live, key=lambda o: (o.get("valuation") or 0, o.get("amount") or 0))["offer_id"]
    ask = float(((state.get("fundraising") or {}).get("process") or {}).get("amount") or 0)
    fill = (lambda o: min(float(o.get("amount") or 0), ask)) if ask > 0 else (lambda o: float(o.get("amount") or 0))
    return max(live, key=lambda o: (round(fill(o), -4), o.get("valuation") or 0))["offer_id"]


def pre_raise_offers(state: Dict[str, Any], seen: set) -> set:
    """Financing sheets that were live before the open raise started. With no raise open, every live sheet is
    pre-raise for the next one; once a raise is open, only those already seen stay pre-raise."""
    fundraising = state.get("fundraising") or {}
    live = {o["offer_id"] for o in fundraising.get("offers") or []
            if o.get("status") == "live" and o.get("kind") != "acquisition"}
    process = fundraising.get("process")
    if not process or process.get("kind") == "sale":
        return live
    return seen & live


def partial_pre_raise(state: Dict[str, Any], pre_raise: set | frozenset) -> set:
    """The pre-raise sheets that do not fill the open raise's ask (none when no financing raise is open, so an
    accept the tape makes with no raise open, e.g. a preemptive round, still takes the best live sheet)."""
    process = (state.get("fundraising") or {}).get("process")
    if not pre_raise or not process or process.get("kind") == "sale":
        return set()
    ask = float(process.get("amount") or 0)
    return {o["offer_id"] for o in (state.get("fundraising") or {}).get("offers") or []
            if o["offer_id"] in pre_raise and float(o.get("amount") or 0) < ask}


BUDGET_KEYS = ("marketing_spend", "product_spend", "headcount_target", "salary_offer")
STEP_UP = 1.5
# Months of runway a funded plan keeps after a step-up (judgment: 18 months is the common post-raise planning
# horizon). Used only to bound how much of a held or scaled step-up cash on hand can fund (`afford`).
RUNWAY_FLOOR = 18
LOADED = 1.2                    # engine's loaded-cost multiplier on salary (updates/common.py LOADED_COST_MULTIPLIER)
OVERHEAD = 1_500.0              # engine's monthly overhead per employee (updates/common.py)


def _spend(budget: Dict[str, Any]) -> float:
    return float(budget.get("marketing_spend") or 0) + float(budget.get("product_spend") or 0)


def _heads(targets: Dict[str, Any] | None) -> int:
    return sum(int(n or 0) for n in (targets or {}).values())


def _is_financing_start(d: Dict[str, Any]) -> bool:
    return d["name"] == "start_process" and (d.get("args") or {}).get("kind") != "sale"


def _is_financing_accept(d: Dict[str, Any]) -> bool:
    args = d.get("args") or {}
    return d["name"] == "respond" and args.get("response") == "accept" and \
        "acquisition" not in str(args.get("offer_id", ""))


def tape_raises(rows: List[Dict[str, Any]], opening: Dict[str, Any] | None) -> List[Dict[str, bool]]:
    """Per financing raise in order (the opening's open process first, then each tape start):
    `continues` = a same-kind restart of a previous raise that had no accept; `accepted` = the chain it belongs
    to has an accept somewhere (module docstring, chains)."""
    starts = [(i, d) for i, r in enumerate(rows) for d in r.get("decisions") or [] if _is_financing_start(d)]
    spans = [(0, (opening or {}).get("kind"), False)] if opening else []
    spans += [(i, (d.get("args") or {}).get("kind"), (d.get("args") or {}).get("accept_at") is not None)
              for i, d in starts]
    out = []
    for j, (begin, kind, preset) in enumerate(spans):
        end = spans[j + 1][0] if j + 1 < len(spans) else len(rows)
        if j + 1 < len(spans) and spans[j + 1][0] == begin:
            end = begin + 1
        accept = preset or any(_is_financing_accept(d) for r in rows[begin:end] for d in r.get("decisions") or [])
        continues = j > 0 and not out[j - 1]["own_accept"] and kind == spans[j - 1][1]
        out.append({"own_accept": accept, "continues": continues})
    for j in range(len(out) - 1, -1, -1):
        nxt = out[j + 1] if j + 1 < len(out) else None
        out[j]["accepted"] = out[j]["own_accept"] or bool(nxt and nxt["continues"] and nxt["accepted"])
    return out


class FundingGate:
    """Holds budget step-ups until the simulated raise closes and scales budgets to the money actually raised
    (module docstring). Deterministic: it reads only the simulated state and the tape's own asks and accepts.
    Without `rows`, every raise counts as accepted and none as a restart."""

    def __init__(self, state: Dict[str, Any], rows: List[Dict[str, Any]] | None = None):
        self.held: List[tuple] = []             # (raise number it waits for, budget)
        self.rounds_seen = len((state.get("cap_table") or {}).get("rounds") or [])
        process = (state.get("fundraising") or {}).get("process")
        self.seq = 1 if process and process.get("kind") != "sale" else 0   # tape financing raises started
        self.open_id: int | None = self.seq or None                       # raise number now open
        self.open_ask: float | None = (float(process.get("amount") or 0) or None) if self.open_id else None
        self.asked = 0.0                        # tape amounts of financing raises that have ended
        self.raised = 0.0                       # simulated amounts closed in those raises
        self.raises = tape_raises(rows, process if self.seq else None) if rows is not None else None
        self.lapsed: tuple | None = None        # (raise number, ask) of the last raise that ended with no round

    def _info(self, n: int) -> Dict[str, bool]:
        if self.raises is None or not 1 <= n <= len(self.raises):
            return {"accepted": True, "continues": False}
        return self.raises[n - 1]

    @property
    def scale(self) -> float:
        return min(1.0, self.raised / self.asked) if self.asked > 0 else 1.0

    @staticmethod
    def afford(budget: Dict[str, Any], state: Dict[str, Any]) -> float:
        """Share of a budget's increase (spend and hires over current) that cash on hand funds while keeping
        RUNWAY_FLOOR months of runway at the new burn. 1.0 when there is no increase."""
        plan, team, fin = state.get("plan") or {}, state.get("team") or {}, state.get("financials") or {}
        extra = 0.0
        for k in ("marketing_spend", "product_spend"):
            if budget.get(k) is not None:
                extra += max(0.0, float(budget[k]) - float(plan.get(k) or 0))
        headcount = team.get("headcount") or {}
        salary = {**(team.get("average_salary") or {}), **(plan.get("salary_offer") or {}),
                  **(budget.get("salary_offer") or {})}
        for f, n in (budget.get("headcount_target") or {}).items():
            hires = max(0, int(n or 0) - int(headcount.get(f) or 0))
            extra += hires * (float(salary.get(f) or 0) * LOADED / 12 + OVERHEAD)
        if extra <= 0:
            return 1.0
        cash, burn = float(fin.get("cash") or 0), max(0.0, float(fin.get("monthly_net_burn") or 0))
        return max(0.0, min(1.0, (cash / RUNWAY_FLOOR - burn) / extra))

    def _scaled(self, budget: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
        out = deepcopy(budget)
        scale = max(self.scale, self.afford(budget, state)) if self.scale < 1.0 else 1.0
        if scale >= 1.0:
            return out
        plan = state.get("plan") or {}
        for k in ("marketing_spend", "product_spend"):
            if out.get(k) is not None:
                now = float(plan.get(k) or 0)      # only the increase over current spend scales; no cut below it
                out[k] = round(now + (float(out[k]) - now) * scale, 2) if float(out[k]) > now else out[k]
        if out.get("headcount_target"):
            # Like spend: only the rise over current headcount scales; a tape cut passes through unscaled.
            headcount = (state.get("team") or {}).get("headcount") or {}
            out["headcount_target"] = {
                f: (now + round((int(n or 0) - now) * scale)) if int(n or 0) > now else int(n or 0)
                for f, n in out["headcount_target"].items() for now in (int(headcount.get(f) or 0),)}
        return out

    def _scaled_afford(self, budget: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
        """A released step-up scaled by affordability alone."""
        saved = (self.raised, self.asked)
        self.raised, self.asked = 0.0, 1.0           # forces scale 0, so _scaled uses afford()
        try:
            return self._scaled(budget, state)
        finally:
            self.raised, self.asked = saved

    def _track(self, state: Dict[str, Any]) -> int | None:
        """Book raises that ended since last month. Returns the raise number a newly closed round belongs to."""
        rounds = (state.get("cap_table") or {}).get("rounds") or []
        new = rounds[self.rounds_seen:]
        self.rounds_seen = len(rounds)
        process = (state.get("fundraising") or {}).get("process")
        financing_open = bool(process) and process.get("kind") != "sale"
        closed_id = (self.open_id or self.seq) if new else None
        self.ended_without_round = None
        if self.open_id is not None and (new or not financing_open):
            if not new:
                self.ended_without_round = self.open_id
            if new or self._info(self.open_id)["accepted"]:
                self.asked += self.open_ask or 0.0
            self.lapsed = None if new else (self.open_id, self.open_ask or 0.0)
            self.open_ask = self.open_id = None
        self.raised += sum(float(r.get("amount") or 0) for r in new)
        return closed_id

    def apply(self, action: Dict[str, Any], state: Dict[str, Any], log: List[str],
              deferred: List[Dict[str, Any]] | None = None) -> None:
        closed_id = self._track(state)
        financing = lambda d: d["name"] == "start_process" and (d.get("args") or {}).get("kind") != "sale"
        starts = [d for d in action.get("decisions") or [] if financing(d)]
        waiting = any(financing(d) for d in deferred or [])     # a tape start waiting for the open raise to end
        process = (state.get("fundraising") or {}).get("process")
        financing_open = bool(process) and process.get("kind") != "sale"
        raising = financing_open or bool(starts)
        # The raise a step-up set this row is sized for: the next one if the tape starts (or queues) one now,
        # otherwise the one already open.
        target = self.seq + 1 if (starts and not financing_open) or waiting else (self.open_id or self.seq)
        plan = action.get("plan") or {}
        budget = {k: v for k, v in (plan.get("budget") or {}).items() if k in BUDGET_KEYS}
        current = state.get("plan") or {}           # state keeps the budget fields flat on plan
        # Release first: a round that closed this month funds the step-ups held for it, before this row's budget
        # is read (otherwise a newer row would erase a step-up in the very month its round closes).
        released: Dict[str, Any] = {}
        lapsed_id = getattr(self, "ended_without_round", None)
        if lapsed_id is not None:
            ready = [h for i, h in self.held if i <= lapsed_id]
            if ready:
                for h in ready:
                    released.update(deepcopy(h))
                self.held = [(i, h) for i, h in self.held if i > lapsed_id]
                log.append(f"held budget step-up released: tape raise {lapsed_id} ended with no round; applied as far "
                           f"as cash affords ({RUNWAY_FLOOR}-month runway)")
        if closed_id is not None:
            ready = [h for i, h in self.held if i <= closed_id]
            if ready:
                for h in ready:
                    released.update(deepcopy(h))
                self.held = [(i, h) for i, h in self.held if i > closed_id]
                log.append(f"held budget step-up applies: tape raise {closed_id} closed a round")
        if budget:
            base = {**current, **released}
            new_spend = _spend({**base, **budget})
            step_up = (new_spend >= STEP_UP * _spend(base) and new_spend > _spend(base)) or (
                _heads(budget.get("headcount_target")) > _heads(base.get("headcount_target"))
                and "headcount_target" in budget)
            hold = (raising or waiting) and step_up
            if hold and not self._info(target)["accepted"]:
                log.append(f"budget step-up not held: tape raise {target} has no accept in the tape")
                hold = False
            # A newer tape budget replaces held keys, but a budget held for a later raise leaves the step-ups
            # held for earlier raises alone: those are the plans the earlier rounds fund.
            for i, held in self.held:
                if not hold or i >= target:
                    for k in budget:
                        held.pop(k, None)
            self.held = [(i, h) for i, h in self.held if h]
            if hold:
                self.held.append((target, deepcopy(budget)))
                for k in budget:
                    plan["budget"].pop(k, None)
                log.append(f"budget step-up held until tape raise {target} closes a round")
                budget = {}
        budget = {**released, **budget}
        if budget:
            scaled = self._scaled(budget, state)
            if lapsed_id is not None and released and self.scale >= 1.0:
                # Nothing raised in an ended raise yet scale 1.0 can't happen; guard the release anyway.
                scaled = {**scaled, **{k: v for k, v in self._scaled_afford(released, state).items()}}
            if scaled != budget:
                log.append(f"tape budget scaled by {max(self.scale, self.afford(budget, state)):.2f} "
                           f"(max of raised / tape-asked and what cash affords at {RUNWAY_FLOOR} months' runway)")
            plan["budget"] = {**(plan.get("budget") or {}), **scaled}
        if plan.get("budget") == {}:
            plan.pop("budget")
        if plan:
            action["plan"] = plan
        else:
            action.pop("plan", None)
        if starts and not financing_open:
            self.seq += 1
            self.open_id = self.seq
            self.open_ask = float((starts[0].get("args") or {}).get("amount") or 0) or None
            if self.lapsed and self.lapsed[0] == self.seq - 1 and self._info(self.seq)["continues"]:
                if self._info(self.lapsed[0])["accepted"]:
                    self.asked -= self.lapsed[1]       # the restart's ask replaces the lapsed one
                log.append(f"tape raise {self.seq} restarts raise {self.lapsed[0]}: one ask in the budget scale")
            self.lapsed = None


class Binder:
    def __init__(self):
        self.bound: Dict[str, str] = {}

    def resolve(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {k: self.resolve(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.resolve(v) for v in value]
        if isinstance(value, str):
            return PLACEHOLDER.sub(lambda m: self.bound.get(f"{m[1]}:{m[2]}", m[0]), value)
        return value

    def learn(self, before: Dict[str, Any], after: Dict[str, Any], decisions: List[Dict[str, Any]]) -> None:
        """Bind each tape key to the row its decision created this month, in creation order."""
        new = {kind: [row[id_key] for row in after.get(factor) or []
                      if row[id_key] not in {r[id_key] for r in before.get(factor) or []}]
               for kind, factor, id_key in (("product", "products", "product_id"),
                                            ("group", "customer_groups", "group_id"),
                                            ("offer", "offers", "offer_id"))}
        for d in decisions:
            for kind, key in (d.get("bind") or {}).items():
                if new[kind]:
                    self.bound[f"{kind}:{key}"] = new[kind].pop(0)


def prepare(row: Dict[str, Any], state: Dict[str, Any], binder: Binder, log: List[str],
            deferred: List[Dict[str, Any]] | None = None, pending: Dict[str, bool] | None = None,
            pre_raise: set | frozenset = frozenset()) -> Dict[str, Any]:
    skip = sorted(partial_pre_raise(state, pre_raise))
    action = {"plan": binder.resolve(deepcopy(row.get("plan") or {}))} if row.get("plan") else {}
    if "build_focus" in action.get("plan", {}):
        focus = [r for r in action["plan"]["build_focus"] if not PLACEHOLDER.search(r["product_id"])]
        if len(focus) != len(action["plan"]["build_focus"]):
            log.append("build_focus row for an unbound product dropped")
            total = sum(r["share"] for r in focus) or 1
            focus = [{**r, "share": round(r["share"] / total, 4)} for r in focus]
        action["plan"]["build_focus"] = focus
    decisions = []
    created_now = {f"{kind}:{key}" for d in row.get("decisions") or [] for kind, key in (d.get("bind") or {}).items()}
    starts_now = any(_is_financing_start(d) for d in row.get("decisions") or [])
    carried = list(deferred or [])
    if deferred is not None:
        deferred.clear()
    for d in carried + list(row.get("decisions") or []):
        names = {f"{m[1]}:{m[2]}" for m in PLACEHOLDER.finditer(json.dumps(d.get("args") or {}))}
        if deferred is not None and names & created_now and not names <= set(binder.bound):
            deferred.append(deepcopy(d))
            log.append(f"{d['name']}: waits a month for a row this month creates")
            continue
        d = binder.resolve(deepcopy(d))
        args = d.get("args") or {}
        if d["name"] == "respond" and args.get("offer_id", "").startswith("<best_live"):
            acquisition = "acquisition" in args["offer_id"]
            offer = best_offer(state, acquisition, pre_raise)
            if offer is None:
                if not acquisition and skip:
                    log.append(f"respond: pre-raise sheet(s) {', '.join(skip)} do not fill the open raise's ask; "
                               "not the round the tape accepts")
                if args.get("response") == "accept" and not acquisition and deferred is not None and \
                        starts_now and not (state.get("fundraising") or {}).get("process"):
                    # The raise this row starts opens only when the month resolves: accept from next month on.
                    deferred.append(deepcopy(d))
                    log.append("respond: accept waits a month for the raise this row starts")
                elif args.get("response") == "accept" and not acquisition:
                    _accept_from_now(state, log)
                elif pending is not None and args.get("response") == "accept":
                    pending["acquisition"] = True
                    log.append(f"respond: no live bid yet for {args['offer_id']}; accept stays pending")
                else:
                    log.append(f"{d['name']}: no live offer for {args['offer_id']}")
                continue
            if pending is not None:
                pending.pop("acquisition" if acquisition else "financing", None)
            args["offer_id"] = offer
        if d["name"] == "pursue_customer" and args.get("expands") and not PLACEHOLDER.search(json.dumps(args)):
            offer = next((o for o in state.get("offers") or [] if o.get("offer_id") == args.get("offer_id")), None)
            if offer is None or int(offer.get("paying_customers") or 0) < 1:
                log.append("pursue_customer: expansion dropped; the offer has no paying customers to expand")
                continue
        if d["name"] == "start_process" and (state.get("fundraising") or {}).get("process"):
            # The environment has no "stop raise": a start the tape makes while a process is still open waits until it ends.
            if deferred is not None:
                deferred.append(deepcopy(d))
                log.append("start_process: a process is still open; start waits until it ends")
            else:
                log.append("start_process: a process is still open; start dropped")
            continue
        if PLACEHOLDER.search(json.dumps(args)):
            log.append(f"{d['name']}: unbound placeholder {PLACEHOLDER.search(json.dumps(args))[0]}")
            continue
        decisions.append({"name": d["name"], "args": args, **({"bind": d["bind"]} if d.get("bind") else {})})
    if pending:
        decisions = _pending_accepts(state, pending, decisions, log, pre_raise)
    action["decisions"] = decisions
    return action


def _accept_from_now(state: Dict[str, Any], log: List[str]) -> None:
    """The tape accepts a round whose term sheet has not arrived: sign it the month it does."""
    fundraising = state.get("fundraising") or {}
    now = (state.get("clock") or {}).get("company_age_months", 0)
    if fundraising.get("process"):
        state.setdefault("_private", {})["auto_accept"] = 0.0
        log.append("respond: no term sheet yet; the raise signs the best one the month it arrives (accept_at 0)")
    elif any(r.get("closed_month", -99) >= now - 3 for r in (state.get("cap_table") or {}).get("rounds") or []):
        log.append("respond: the round already closed; tape accept skipped")
    else:
        log.append("respond: no live term sheet and no open raise; accept dropped")


def _pending_accepts(state, pending, decisions, log, pre_raise=frozenset()):
    """Accept a round the tape already accepted, once its offer exists; give up when the raise ends."""
    responded = {d["args"].get("offer_id") for d in decisions if d["name"] == "respond"}
    for kind in list(pending):
        offer = best_offer(state, kind == "acquisition", pre_raise)
        if offer is not None and offer not in responded:
            decisions.append({"name": "respond", "args": {"offer_id": offer, "response": "accept"}})
            log.append(f"respond: pending {kind} accept applied to {offer}")
            del pending[kind]
        elif offer is None and kind == "financing" and not (state.get("fundraising") or {}).get("process"):
            log.append("respond: pending financing accept dropped; the raise ended with no offer")
            del pending[kind]
    return decisions


def run_one(company: str, seed: int, out: Path, model: str) -> str:
    dest = out / f"{company}__s{seed}.json"
    if dest.exists():
        return "cached"
    tape = yaml.safe_load((PACKAGES / company / "tape.yaml").read_text())
    client = create_llm_client(model=model, temperature=0, max_tokens=24000,
                               reasoning_effort="medium", timeout_s=900, retries=2)
    env = MDPEnv("startup", persona="default", utility_persona="default", dynamics_mode="llm",
                 seed=seed, init_idx=0, state_init_dir=str(PACKAGES / company), llm_client=client, dynamics_model=model)
    env.reset()
    binder = Binder()
    deferred: List[Dict[str, Any]] = []
    pending: Dict[str, bool] = {}
    focus = dict(env.state["plan"]["founder_focus"])
    gate = FundingGate(env.state, tape["rows"])
    pre_raise: set = set()
    trace = {"company": company, "seed": seed, "model": model, "env": "startup", "opening": public(env.state), "months": []}
    try:
        for row in tape["rows"]:
            log: List[str] = []
            pre_raise = pre_raise_offers(env.state, pre_raise)
            action = prepare(row, env.state, binder, log, deferred, pending, pre_raise)
            gate.apply(action, env.state, log, deferred)
            focus = apply_raise_focus(action, env.state, focus)
            sent = {**action, "decisions": [{k: v for k, v in d.items() if k != "bind"} for d in action["decisions"]]}
            before = deepcopy(env.state)
            state, _, done, info = env.step(sent)
            if info.get("valid_action") is False:
                # The engine rejected something the binder could not foresee: keep the plan, drop what it named.
                errors = info.get("errors") or []
                log.append("engine rejected: " + "; ".join(errors))
                rejected = {d["name"] for d in sent["decisions"] if any(d["name"] in e for e in errors)}
                sent["decisions"] = [d for d in sent["decisions"] if d["name"] not in rejected]
                action["decisions"] = [d for d in action["decisions"] if d["name"] not in rejected]
                state, _, done, info = env.step(sent)
            binder.learn(before, state, action["decisions"])
            meta = info.get("dynamics_meta") or {}
            trace["months"].append({"month": row["month"], "action": sent, "divergences": log,
                                    "warnings": info.get("warnings"), "reasoning": meta.get("reasoning_summary"),
                                    "one_time": month_one_time(env.state),
                                    "drift_flags": meta.get("drift_flags"), "state": public(state)})
            print(company, seed, "month", row["month"], "ARR", round(state["financials"]["arr"]),
                  "cash", round(state["financials"]["cash"]), "divergences", len(log), flush=True)
            if done:
                break
        trace["status"] = "ok"
    except Exception as error:
        trace.update(status="error", error=str(error), traceback=traceback.format_exc())
    trace["usage"] = {k: getattr(env.dynamics, k, None) for k in ("total_input_tokens", "total_output_tokens",
                                                                   "total_api_calls", "total_retries")}
    dest.write_text(json.dumps(trace, indent=1, default=str))
    return trace["status"]


def month_one_time(state: Dict[str, Any]) -> float | None:
    """This month's one-time costs (recruiting, severance), for bookkeeping checks: the burn includes them but the
    public state does not show them."""
    priv = state.get("_private") or {}
    return sum(float(c.get("amount") or 0) for c in priv.get("one_time_costs") or [])


def public(state: Dict[str, Any]) -> Dict[str, Any]:
    return {k: deepcopy(v) for k, v in state.items() if not k.startswith("_")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--company", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default="gpt-5.1")   # replays: gpt-5.1, reasoning medium (cutoff 2024-09-30)
    args = parser.parse_args()
    if not (PACKAGES / args.company / "tape.yaml").is_file():
        parser.error(f"no package {args.company} in {PACKAGES}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(args.company, "seed", args.seed, run_one(args.company, args.seed, out, args.model), flush=True)


if __name__ == "__main__":
    main()
