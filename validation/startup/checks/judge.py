#!/usr/bin/env python3
"""Blind LLM-judge panel over Startup calibration-check runs (held-out or dev).

    python validation/startup/checks/run_checks.py --out <runs>                  # 1. simulate (paid)
    python validation/startup/checks/judge.py --split heldout --runs <runs>      # 2. judge (paid)

Judges never see a case's purpose, expected result, check list, arm names or the world model's reasoning; only
company state, actions and outcomes. Three judgments: one simulated month ("step", seed 0), an A/B comparison of
two arms' median outcomes over seeds ("pair", arms anonymized), and a whole sequence arm ("trajectory", seed 0).
Each judge returns pass/fail; the panel verdict is the majority over the judges that returned a label (a tie
fails). Outputs in <runs>/judge/: prompts/, labels/<judge>.json (cached by prompt hash), and judge_<split>.json,
the per-prompt verdicts, which checks/score.py scores.

Held-out discipline: the held-out split is judged once per frozen environment, and its verdicts are never used to
edit prompts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))   # the release root, without `pip install -e .`

from fuzzy_bench.runtime.output_contract import extract_json_object   # noqa: E402
from fuzzy_bench.llm import create_llm_client                      # noqa: E402

from validation.startup.checks import run_checks                    # noqa: E402
from validation.startup.checks.score import majority                  # noqa: E402

load_dotenv(REPO / ".env")
PROMPTS = HERE / "judge_prompts"
DEFAULT_JUDGES = ["gemini-4-carbon", "claude-opus-5-5", "moonshotai/kimi-k3.1-pro"]   # no OpenAI judge: dynamics model is OpenAI
TABLE_KEYS = ["customers", "new", "churned", "revenue", "monthly_revenue", "arr", "cash", "net_burn", "headcount", "executives",
              "morale", "readiness", "quality", "win_rate", "churn_rate", "pipeline", "departures", "offers",
              "offer_pre", "offer_amount", "investors", "acquisition_offers", "best_bid", "accelerator_offers", "raised",
              "founders_fraction", "deals_won", "partnerships_won", "ended", "insolvent"]
ID_KEYS = ("offer_id", "person_id", "product_id", "deal_id", "group_id")


# ── rendering ───────────────────────────────────────────────────────────────
def _r(x):
    if isinstance(x, float):
        return round(x, 4) if abs(x) < 10 else round(x, 1)
    if isinstance(x, dict):
        return {k: _r(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_r(v) for v in x]
    return x


def summarize(state: dict) -> str:
    pub = {k: v for k, v in state.items() if not k.startswith("_")}
    pick = lambda d, keys: {k: d.get(k) for k in keys if k in d}                                  # noqa: E731
    fin = pub.get("financials") or {}
    out = {
        "clock": pub.get("clock"), "status": (pub.get("company_status") or {}).get("status"),
        "strategy": pick(pub.get("strategy") or {}, ["business_strategy", "product_strategy"]),
        "financials": pick(fin, ["cash", "monthly_revenue", "arr", "monthly_net_burn", "runway_months"]),
        "team": pub.get("team"),
        "people": [pick(p, ["person_id", "kind", "role", "function", "status", "annual_salary"])
                   for p in pub.get("people") or []],
        "products": [pick(p, ["product_id", "readiness", "quality", "effective_hours", "difficulty_hours"])
                     for p in pub.get("products") or []],
        "customer_groups": [pick(g, ["group_id", "tam_annual_usd", "sales_cycle_months"])
                            for g in pub.get("customer_groups") or []],
        "offers": [pick(o, ["offer_id", "price", "motion", "retired", "paying_customers", "new_customers",
                            "churned_customers", "pipeline", "lead_rate", "win_rate", "churn_rate",
                            "referral_rate", "monthly_revenue", "gross_margin"]) for o in pub.get("offers") or []],
        "deals": [pick(d, ["deal_id", "customer", "ask", "status", "monthly_value"]) for d in pub.get("customer_deals") or []],
        "fundraising": pub.get("fundraising"),
        "cap_table": pick(pub.get("cap_table") or {}, ["stage", "founders_fraction", "last_post_money", "preference_stack"]),
        "market": pick(pub.get("market") or {}, ["financing_climate", "sector_heat", "competitor_summary", "events"]),
        "plan": pub.get("plan"),
    }
    return json.dumps(_r(out), indent=1, default=str)


def flatten(x, path=""):
    out = {}
    if isinstance(x, dict):
        for k, v in x.items():
            out.update(flatten(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            key = next((v[k] for k in ID_KEYS if isinstance(v, dict) and k in v), i)
            out.update(flatten(v, f"{path}[{key}]"))
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        out[path] = float(x)
    return out


SKIP_CHANGE = ("clock", "financial_history", "cap_table.rounds", "events")


def top_changes(before: dict, after: dict, n: int = 14) -> str:
    a = flatten({k: v for k, v in before.items() if not k.startswith("_")})
    b = flatten({k: v for k, v in after.items() if not k.startswith("_")})
    rows = []
    for key in sorted(set(a) | set(b)):
        if any(s in key for s in SKIP_CHANGE):
            continue
        x, y = a.get(key, 0.0), b.get(key, 0.0)
        if x == y:
            continue
        rows.append((abs(y - x) / max(abs(x), abs(y), 1e-9), key, x, y))
    rows.sort(reverse=True)
    lines = [f"- {k}: {x:.4g} -> {y:.4g}" for _, k, x, y in rows[:n]]
    return "\n".join(lines) or "- (no numeric changes)"


def describe_action(action: dict, conditional: list | None = None) -> str:
    """Scripted action plus any conditional `respond` the runner issued this month (it is management's action)."""
    extra = [{"name": "respond", "args": {k: v for k, v in c.items() if k != "month"}} for c in conditional or []]
    if extra:
        action = {**action, "decisions": list(action.get("decisions") or []) + extra}
    return json.dumps(action, indent=1) if action else "No new action (the standing plan continues)."


def actions_by_month(case, arm):
    acts = run_checks.arm_actions(case, arm)
    rules = run_checks.arm_responses(case, arm)
    if not acts and not rules:
        return "No actions in any month."
    lines = [f"Month {m}: {json.dumps(a)}" for m, a in sorted(acts.items())]
    lines += [f"Month {r['month']}: if a live {r['kind']} offer exists, respond {r.get('response', 'accept')}"
              + (f" with counter {json.dumps({k: r[k] for k in ('counter_valuation', 'counter_amount') if k in r})}"
                 if r.get("response") == "counter" else "") for r in rules]
    return "\n".join(lines)


def table(medians: dict[int, dict]) -> str:
    keys = [k for k in TABLE_KEYS if any(m.get(k) is not None for m in medians.values())]
    rows = ["month | " + " | ".join(keys)]
    for month in sorted(medians):
        rows.append(f"{month} | " + " | ".join("-" if medians[month].get(k) is None else f"{medians[month][k]:.4g}"
                                                for k in keys))
    return "\n".join(rows)


# ── data ────────────────────────────────────────────────────────────────────
def load_records(runs: Path, case, arm, seeds):
    out = []
    for s in seeds:
        p = runs / f"{case['id']}__{arm}__s{s}.json"
        if p.exists():
            rec = json.loads(p.read_text())
            if rec.get("status") == "ok":
                out.append((s, rec))
    return out


def medians(records) -> dict[int, dict]:
    months = sorted({int(m) for _, r in records for m in r["months"]})
    out = {}
    for m in months:
        row = {}
        for k in TABLE_KEYS:
            vals = [r["months"][str(m)].get(k) if str(m) in r["months"] else r["months"].get(m, {}).get(k)
                    for _, r in records]
            vals = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if vals:
                row[k] = statistics.median(vals)
        out[m] = row
    return out


def _event_diff(suite, case, a, b) -> str:
    """Market events and other tape inputs differ between arms without showing in the public state."""
    ea = (run_checks.arm_spec(suite, case, a).get("market") or {}).get("events_by_month")
    eb = (run_checks.arm_spec(suite, case, b).get("market") or {}).get("events_by_month")
    if ea == eb:
        return ""
    return f"\n- scheduled market events by month: arm {a}: {ea or 'none'}; arm {b}: {eb or 'none'}"


def build_tasks(suite, cases, runs: Path, seeds, step_seeds):
    tasks = []
    for case in cases:
        arms = list(case["arms"])
        recs = {a: load_records(runs, case, a, seeds) for a in arms}
        if any(not v for v in recs.values()):
            continue
        before0 = {a: run_checks.build_arm(suite, case, a) for a in arms}
        names = {a: f"{chr(65 + i)}" for i, a in enumerate(arms)}       # blind: arm names never shown
        for arm in arms:
            for seed, rec in recs[arm]:
                steps = rec["steps"]
                if seed in step_seeds:
                    for k, st in enumerate(steps, start=1):
                        before = before0[arm] if k == 1 else steps[k - 2]["state"]
                        tasks.append({
                            "kind": "step", "case": case["id"], "arm": arm, "seed": seed, "month": k,
                            "prompt": (PROMPTS / "judge_step.md").read_text().format(
                                before=summarize(before), after=summarize(st["state"]),
                                action=describe_action(run_checks.arm_actions(case, arm).get(k, {}), [
                                    c for c in rec.get("conditional_actions") or [] if int(c["month"]) == k]),
                                changes=top_changes(before, st["state"]))})
                if case.get("kind") == "sequence" and seed in step_seeds:
                    tasks.append({
                        "kind": "trajectory", "case": case["id"], "arm": arm, "seed": seed,
                        "prompt": (PROMPTS / "judge_trajectory.md").read_text().format(
                            before=summarize(before0[arm]), actions=actions_by_month(case, arm),
                            outcomes=table(medians([(seed, rec)])))})
        # pair judge: first arm vs each other arm; shows medians over seeds
        a0 = arms[0]
        for other in arms[1:]:
            c_block = ""
            tasks.append({
                "kind": "pair", "case": case["id"], "arm": f"{a0}|{other}", "seed": -1,
                "prompt": (PROMPTS / "judge_pair.md").read_text().format(
                    before=summarize(before0[a0]), a_name=names[a0], b_name=names[other],
                    start_diff=(top_changes(before0[a0], before0[other], 12) + _event_diff(suite, case, a0, other)),
                    a_actions=actions_by_month(case, a0), b_actions=actions_by_month(case, other),
                    c_block=c_block, n_seeds=len(recs[a0]),
                    outcomes=f"Arm {names[a0]}:\n{table(medians(recs[a0]))}\n\nArm {names[other]}:\n{table(medians(recs[other]))}")})
    return tasks


# ── judging ─────────────────────────────────────────────────────────────────
def judge_all(tasks, judges, out: Path, workers: int):
    (out / "labels").mkdir(parents=True, exist_ok=True)
    (out / "prompts").mkdir(exist_ok=True)
    labels = {}
    safe = lambda j: j.replace("/", "__")                                  # noqa: E731
    for j in judges:
        p = out / "labels" / f"{safe(j)}.json"
        labels[j] = json.loads(p.read_text()) if p.exists() else {}
    for t in tasks:
        t["key"] = hashlib.sha256((t["kind"] + t["prompt"]).encode()).hexdigest()[:20]
        (out / "prompts" / f"{t['kind']}__{t['case']}__{t['arm'].replace('|', '+')}__s{t['seed']}__{t.get('month', 0)}.md"
         ).write_text(t["prompt"])
    failures: list = []
    dead: set = set()
    lock = threading.Lock()

    def call(args):
        judge, task = args
        if task["key"] in labels[judge] or judge in dead:
            return
        client = create_llm_client(model=judge, temperature=0.2, max_tokens=8000)
        try:
            parsed = extract_json_object(client.chat([{"role": "user", "content": task["prompt"]}]).content)
            if parsed:
                labels[judge][task["key"]] = parsed
            with lock:
                if len(labels[judge]) % 100 == 0:
                    (out / "labels" / f"{safe(judge)}.json").write_text(json.dumps(labels[judge], indent=1))
        except Exception as error:                                          # noqa: BLE001
            # Never cache a failed call: a later rerun must retry it. Credit/quota errors abort the whole run.
            message = f"{type(error).__name__}: {error}"
            failures.append(message)
            if "credit balance" in message or "insufficient_quota" in message:
                dead.add(judge)                      # skip this judge's remaining uncached prompts; others go on

    jobs = [(j, t) for j in judges for t in tasks]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(call, jobs))
    for j in judges:
        (out / "labels" / f"{safe(j)}.json").write_text(json.dumps(labels[j], indent=1))
    if dead:
        print(f"WARNING: judges that ran out of credit and skipped uncached prompts: {sorted(dead)}")
    return labels


def verdict(kind, rec):
    if not rec or "error" in rec:
        return None
    key = {"step": "coherent", "trajectory": "coherent", "pair": "passed"}[kind]
    return bool(rec.get(key))


RATIONALE_CHARS = 400   # judges' rationales are kept for failed comparisons and trajectories, truncated


def write_ratings(tasks, labels, judges, suite, cases, runs: Path, seeds, step_seeds, out: Path, split):
    """Write judge_<split>.json in the shape checks/score.py reads."""
    items = []
    for t in tasks:
        verdicts = {j: verdict(t["kind"], labels[j].get(t["key"])) for j in judges}
        item = {"case": t["case"], "kind": t["kind"], "arm": t["arm"], "seed": t["seed"]}
        if t["kind"] == "step":
            item["month"] = t["month"]
        item["verdicts"] = verdicts
        if t["kind"] != "step" and majority(list(verdicts.values())) is False:
            item["rationales"] = {j: str((labels[j].get(t["key"]) or {}).get("rationale", ""))[:RATIONALE_CHARS]
                                  for j in judges}
        items.append(item)
    scored = {c["id"]: c for c in run_checks.score(suite, cases, runs, seeds=seeds)["cases"]}
    models = sorted({rec.get("model") for case in cases for arm in case["arms"]
                     for _, rec in load_records(runs, case, arm, seeds)} - {None})
    step_label = ", ".join(map(str, sorted(step_seeds)))
    data = {
        "split": split,
        "description": f"Panel verdicts on the Startup calibration checks ({split} split). One item per judged prompt: "
                       f"step = one simulated month (seed {step_label}), pair = two arms' median outcomes over seeds "
                       f"{', '.join(map(str, seeds))}, trajectory = one outcome-check arm (seed {step_label}). verdicts: "
                       "each judge's pass (true), fail (false) or no parseable label (null). Panel verdict = majority "
                       "of non-null verdicts; a tie fails.",
        "dynamics_model": f"{', '.join(models)} (medium reasoning), seeds {', '.join(map(str, seeds))}",
        "run_date": date.today().isoformat(),
        "judges": judges,
        "cases": {c["id"]: {"kind": c.get("kind", "ab"), "mechanism": c["tags"]["mechanism"]} for c in cases},
        "items": items,
        "programmatic_checks": [{"case": c["id"], "passed": scored.get(c["id"], {}).get("passed"),
                                 "total": scored.get(c["id"], {}).get("total")} for c in cases],
    }
    path = out / f"judge_{split}.json"
    path.write_text(json.dumps(data, indent=1))
    print(f"wrote {path} ({len(items)} judged prompts); score it with "
          f"python validation/startup/checks/score.py --stage judge --results {out} --splits {split}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "heldout"], required=True)
    ap.add_argument("--runs", type=Path, required=True, help="output dir of run_checks.py")
    ap.add_argument("--judges", default=",".join(DEFAULT_JUDGES))
    ap.add_argument("--seeds", default="")
    ap.add_argument("--step-seeds", default="0", help="seeds whose individual months get step/trajectory judging")
    ap.add_argument("--cases", default="")
    ap.add_argument("--kind", choices=["ab", "sequence"], default="", help="ab: comparison checks; sequence: outcome checks")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    suite = run_checks.load(run_checks.SPLIT_FILES[args.split])
    cases = run_checks.select(suite, args.kind, {c for c in args.cases.split(",") if c})
    seeds = [int(s) for s in args.seeds.split(",") if s] or suite["seeds"]
    step_seeds = {int(s) for s in args.step_seeds.split(",") if s}
    judges = [j for j in args.judges.split(",") if j]
    out = args.runs / "judge"
    out.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks(suite, cases, args.runs, seeds, step_seeds)
    if not tasks:
        sys.exit(f"no completed runs for {args.split} in {args.runs}")
    labels = judge_all(tasks, judges, out, args.workers)
    write_ratings(tasks, labels, judges, suite, cases, args.runs, seeds, step_seeds, out, args.split)


if __name__ == "__main__":
    main()
