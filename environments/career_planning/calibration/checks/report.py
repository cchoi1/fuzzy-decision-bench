#!/usr/bin/env python3
"""Summarize a dynamics-check run: judge rates, agreement, expected-outcome checks.

Reads runs/<run_id>/predictions.json and labels/*.json and writes
runs/<run_id>/report.md and results.json.

Rates:
  direction correct   share of rated factor changes labeled "correct"
                      (neutral and wrong both count against)
  neutral / wrong     shares labeled "neutral" (the judge finds either sign defensible)
                      and "wrong"; only "wrong" is a direction error
  magnitude right     share labeled "about_right"
  both                share labeled correct and about_right
  coherent            share of trajectories labeled "yes"

Expected-outcome checks need no judge: handcrafted cases that state an
application decision ("reject" or "admit_or_offer_at_exact_tier") are checked
against the dynamics model's selection events.

Usage:
  PYTHONPATH=. python environments/career_planning/calibration/checks/report.py --run <id>
"""

from __future__ import annotations

import argparse
import itertools
from collections import Counter, defaultdict
from typing import Any

from common import cases_path, RUNS_ROOT, dump_json, load_json, load_yaml


def run_bank(run_id: str, metadata: dict) -> dict:
    snapshot = RUNS_ROOT / "runs" / run_id / "bank_snapshot.json"
    return load_json(snapshot) if snapshot.exists() else load_yaml(cases_path(metadata["split"]))


OK = ("correct", "about_right")
ADMIT = {"offered", "admitted", "accepted", "admit", "offer"}
# An admit whose acceptance_probability is at or below this counts as a reject decision.
NEGLIGIBLE_P = 0.05


def load_run(run_id: str) -> tuple[dict, dict[str, dict]]:
    run_dir = RUNS_ROOT / "runs" / run_id
    preds = load_json(run_dir / "predictions.json")
    labels = {p.stem: load_json(p) for p in sorted((run_dir / "labels").glob("*.json"))}
    # Labels are cached across bank edits; count only items that belong to this run.
    keys = {p["key"] for p in preds["predictions"]}
    split = preds["metadata"]["split"]
    refs = {r["id"] for r in (run_bank(run_id, preds["metadata"]).get(split) or {}).get("trajectory_refs") or []}
    seq_index = run_dir / "sequences" / "index.json"
    if seq_index.exists():
        refs |= set(load_json(seq_index))
    for lab in labels.values():
        lab["step"] = {k: v for k, v in (lab.get("step") or {}).items() if k in keys}
        lab["trajectory"] = {k: v for k, v in (lab.get("trajectory") or {}).items() if k in refs}
    return preds, labels


def factor_cells(preds: dict, labels: dict[str, dict]) -> dict[tuple[str, str], dict[str, tuple]]:
    """(prediction key, factor) -> {judge: (direction, magnitude)}."""
    cells: dict[tuple[str, str], dict[str, tuple]] = defaultdict(dict)
    for judge, lab in labels.items():
        for key, rating in lab.get("step", {}).items():
            for factor, r in (rating.get("factor_ratings") or {}).items():
                if isinstance(r, dict):
                    cells[(key, factor)][judge] = (r.get("direction"), r.get("magnitude"))
    return cells


def rates(labels: list[tuple]) -> dict[str, float]:
    n = len(labels)
    if not n:
        return {"n": 0}
    return {"n": n,
            "direction_correct": sum(d == "correct" for d, _ in labels) / n,
            "direction_neutral": sum(d == "neutral" for d, _ in labels) / n,
            "direction_wrong": sum(d == "wrong" for d, _ in labels) / n,
            "magnitude_right": sum(m == "about_right" for _, m in labels) / n,
            "both": sum((d, m) == OK for d, m in labels) / n}


def cohen_kappa(a: list, b: list) -> float | None:
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def _majority_of(values: list) -> Any:
    if not values:
        return None
    (label, count), = Counter(values).most_common(1)
    return label if count > len(values) / 2 else None


def majority(votes: dict[str, tuple]) -> tuple | None:
    """(majority direction, majority magnitude), each voted separately; None if no direction majority."""
    direction = _majority_of([d for d, _ in votes.values()])
    if direction is None:
        return None
    return direction, _majority_of([m for _, m in votes.values()])


# Bucket edges for comparing stated acceptance_probability with how often the model selects.
PROBABILITY_BUCKETS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def probability_calibration(preds: dict) -> list[dict]:
    """Selection rate per stated-probability bucket.

    acceptance_probability is the model's chance that the decision-maker selects
    the student; it is not a cutoff, so a well-calibrated model selects about as
    often as it says (e.g. roughly a third of rows stated at 0.2-0.4).
    """
    edges = PROBABILITY_BUCKETS
    rows = [{"lo": lo, "hi": hi, "n": 0, "selected": 0} for lo, hi in zip(edges, edges[1:])]
    for p in preds["predictions"]:
        meta = p.get("dynamics_meta") or {}
        for array in ("application_decisions", "competition_results", "return_offers", "evaluations"):
            for r in meta.get(array) or []:
                prob = r.get("acceptance_probability") if isinstance(r, dict) else None
                if isinstance(prob, bool) or not isinstance(prob, (int, float)):
                    continue
                if array == "evaluations" and r.get("action_kind") not in ("publish", "submit_creative_work"):
                    continue
                outcome = str(r.get("outcome") or "").lower()
                bucket = next(b for b in rows if prob < b["hi"] or b["hi"] == edges[-1])
                bucket["n"] += 1
                bucket["selected"] += outcome in ADMIT or (array == "competition_results" and outcome == "direct")
    return rows


def expectation_checks(preds: dict, cases: dict[str, dict]) -> list[dict]:
    """Check each case's expected application decision against the model's own decision.

    The engine rolls the model's `acceptance_probability` after the model writes an
    admit, so a correct admit can still end as a rejection by chance. The check
    therefore reads the model's rows before the roll: an expected admit passes when
    the model admits at the requested tier; an expected reject passes when the model
    rejects or gives the admit a negligible probability. An exact-tier-or-reject
    expectation checks tier consistency without turning probability into a cutoff.
    """
    rows = []
    for p in preds["predictions"]:
        exp = (cases.get(p["id"]) or {}).get("review_expectations") or {}
        expected = exp.get("application_decision")
        if expected not in ("reject", "admit_or_offer_at_exact_tier", "admit_or_offer_at_exact_tier_or_reject"):
            continue
        meta = p.get("dynamics_meta") or {}
        estimates = meta.get("_selection_estimates") or meta
        decisions = [r for r in estimates.get("application_decisions") or []
                     if isinstance(r, dict)]
        admits = [r for r in decisions if str(r.get("outcome") or "").lower() == "admit"]
        requested = str(exp.get("requested_tier") or "").lower()
        tiers = sorted({str(r.get("tier") or "").lower() for r in admits} - {""})
        probs = [r.get("acceptance_probability") for r in admits if r.get("acceptance_probability") is not None]
        if not decisions:
            ok = None
        elif expected == "reject":
            ok = not admits or all(isinstance(x, (int, float)) and x <= NEGLIGIBLE_P for x in probs) and len(probs) == len(admits)
        elif expected == "admit_or_offer_at_exact_tier_or_reject":
            ok = not admits or bool(tiers) and (not requested or all(
                str(row.get("tier") or "").lower() == requested for row in admits))
        else:
            ok = bool(admits) and (not requested or requested in tiers)
        rolled = sorted({str(e.get("outcome", "")).lower() for e in (p.get("dynamics_meta") or {}).get("selection_events") or []
                         if str(e.get("action", "")).startswith("apply")})
        rows.append({"id": p["id"], "expected": expected,
                     "outcomes": ["admit" if admits else "rejected"] + ([f"p={probs}"] if probs else []),
                     "after_roll": rolled, "admitted_tiers": tiers, "requested_tier": requested or None,
                     "passed": ok})
    return rows


def sequence_summary(run_id: str) -> list[dict]:
    """Programmatic checks and roll notes for scripted trajectories (sequences.py)."""
    path = RUNS_ROOT / "runs" / run_id / "sequences" / "index.json"
    if not path.exists():
        return []
    return [{"id": cid, "n_steps": r.get("n_steps"), "passed": r.get("checks_passed"), "total": r.get("checks_total"),
             "failed_checks": [k for k, v in (r.get("checks") or {}).items() if not v],
             "notes": r.get("notes") or [], "error": bool(r.get("error"))}
            for cid, r in sorted(load_json(path).items())]


def summarize(run_id: str) -> dict[str, Any]:
    preds, labels = load_run(run_id)
    by_key = {p["key"]: p for p in preds["predictions"]}
    cells = factor_cells(preds, labels)
    bank = run_bank(run_id, preds["metadata"])
    split = preds["metadata"]["split"]
    cases = {c["id"]: c for kind in ("handcrafted", "real_agent")
             for c in (bank.get(split) or {}).get(kind) or []}

    audit_path = RUNS_ROOT / "runs" / run_id / "step_attribution.json"
    attribution = load_json(audit_path) if audit_path.exists() else {}
    per_judge: dict[str, Any] = {}
    for judge in labels:
        own = [(k, f, v[judge]) for (k, f), v in cells.items() if judge in v]
        groups: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
        for key, _, lab in own:
            p = by_key.get(key) or {}
            tags = p.get("tags") or {}
            groups["kind"][p.get("kind", "?")].append(lab)
            groups["objective"][tags.get("objective") or tags.get("path") or "?"].append(lab)
            if tags.get("planner"):
                groups["planner"][tags["planner"]].append(lab)
            if tags.get("bucket"):
                groups["bucket"][tags["bucket"]].append(lab)
        traj = labels[judge].get("trajectory", {})
        coh = [v.get("coherence") for v in traj.values() if v.get("parsed")]
        per_judge[judge] = {
            "overall": rates([lab for _, _, lab in own]),
            "by": {g: {name: rates(labs) for name, labs in sorted(d.items())} for g, d in groups.items()},
            "trajectories": {"n": len(coh), "coherent": (sum(c == "yes" for c in coh) / len(coh)) if coh else None},
            "unparsed": sum(not v.get("parsed") for s in ("step", "trajectory") for v in labels[judge][s].values()),
        }

    agreement = {}
    for j1, j2 in itertools.combinations(sorted(labels), 2):
        shared = [(v[j1], v[j2]) for v in cells.values() if j1 in v and j2 in v]
        d1, d2 = [a[0] for a, _ in shared], [b[0] for _, b in shared]
        m1, m2 = [a[1] for a, _ in shared], [b[1] for _, b in shared]
        agreement[f"{j1} vs {j2}"] = {
            "n": len(shared),
            "direction_agree": (sum(x == y for x, y in zip(d1, d2)) / len(shared)) if shared else None,
            "direction_kappa": cohen_kappa(d1, d2),
            "magnitude_agree": (sum(x == y for x, y in zip(m1, m2)) / len(shared)) if shared else None,
            "magnitude_kappa": cohen_kappa(m1, m2),
        }
    full = [v for v in cells.values() if len(v) == len(labels)]
    worst = Counter(f for (k, f), v in cells.items() if (majority(v) or ("",))[0] == "wrong")

    return {
        "run": run_id, "metadata": preds["metadata"], "step_attribution": attribution, "judges": per_judge, "agreement": agreement,
        "all_judges_ok_share": (sum(all(l == OK for l in v.values()) for v in full) / len(full)) if full else None,
        "most_wrong_factors": worst.most_common(15),
        "failed_predictions": [p["id"] for p in preds["predictions"] if p.get("error") or p.get("validation_error")],
        "expectation_checks": expectation_checks(preds, cases),
        "probability_calibration": probability_calibration(preds),
        "sequences": sequence_summary(run_id),
    }


def pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def render(res: dict) -> str:
    md = [f"# Calibration report: {res['run']}", ""]
    m = res["metadata"]
    md += [f"Dynamics: {m['dynamics_model']} ({m.get('dynamics_reasoning_effort')}), prompt "
           f"{m['dynamics_prompt']}, split {m['split']}", ""]
    audit = res.get("step_attribution") or {}
    if audit:
        counts = Counter(row["source"] for row in audit.values())
        residual = sum(len(row.get("unattributed_or_engine_deltas") or {}) for row in audit.values())
        md += [f"Attribution sources: {dict(counts)}. {residual} changes outside model grading are retained in step_attribution.json.",
               "Historical reported-factors-only inputs cannot separate model and engine contributions on the same factor. Rates use the eligible top 12 changes, so comparisons with the earlier table also reflect changed factor selection.", ""]
    md += ["## Judge rates", "", "| judge | n | direction correct | neutral | wrong | magnitude right | both | coherent (n) | unparsed |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for j, r in res["judges"].items():
        o, t = r["overall"], r["trajectories"]
        md.append(f"| {j} | {o.get('n', 0)} | {pct(o.get('direction_correct'))} | "
                  f"{pct(o.get('direction_neutral'))} | {pct(o.get('direction_wrong'))} | "
                  f"{pct(o.get('magnitude_right'))} | {pct(o.get('both'))} | {pct(t['coherent'])} ({t['n']}) | {r['unparsed']} |")
    md += ["", f"All judges say correct and about right: {pct(res['all_judges_ok_share'])} of fully rated factor changes.", ""]
    md += ["## Agreement between judges", "", "| pair | n | direction | κ | magnitude | κ |", "|---|---:|---:|---:|---:|---:|"]
    for pair, a in res["agreement"].items():
        k = lambda x: "—" if x is None else f"{x:.2f}"  # noqa: E731
        md.append(f"| {pair} | {a['n']} | {pct(a['direction_agree'])} | {k(a['direction_kappa'])} | "
                  f"{pct(a['magnitude_agree'])} | {k(a['magnitude_kappa'])} |")
    for group in ("kind", "objective", "planner", "bucket"):
        names = sorted({n for r in res["judges"].values() for n in r["by"].get(group, {})})
        if not names:
            continue
        md += ["", f"## Direction correct by {group}", "", "| " + group + " | " + " | ".join(res["judges"]) + " |",
               "|---|" + "---:|" * len(res["judges"])]
        for n in names:
            md.append(f"| {n} | " + " | ".join(pct(r["by"].get(group, {}).get(n, {}).get("direction_correct"))
                                              for r in res["judges"].values()) + " |")
    md += ["", "## Factors most often judged wrong (majority vote)", ""]
    md += [f"- {f}: {n}" for f, n in res["most_wrong_factors"]] or ["- none"]
    checks = res["expectation_checks"]
    if checks:
        passed = sum(c["passed"] is True for c in checks)
        md += ["", f"## Expected application decisions: {passed}/{len(checks)} passed", ""]
        md += [f"- {'PASS' if c['passed'] else 'FAIL' if c['passed'] is False else 'NO EVENT'} {c['id']}: "
               f"expected {c['expected']}" + (f" at {c['requested_tier']}" if c.get('requested_tier') else '') + f", got {c['outcomes'] or 'no application event'}" + (f" (admitted at {', '.join(c['admitted_tiers'])})" if c.get('admitted_tiers') else '')
               for c in checks if c["passed"] is not True]
    calibration = res.get("probability_calibration") or []
    md += ["", "## Selection rate by stated acceptance_probability", "",
           "| stated p | rows | selected | rate |", "|---|---:|---:|---:|"]
    md += [f"| {b['lo']:.1f}-{b['hi']:.1f} | {b['n']} | {b['selected']} | "
           + (f"{b['selected'] / b['n']:.0%}" if b["n"] else "—") + " |" for b in calibration]
    seqs = res.get("sequences") or []
    if seqs:
        md += ["", "## Scripted trajectories", "", "| sequence | quarters | checks | notes |", "|---|---:|---:|---|"]
        for s in seqs:
            checks = "error" if s["error"] else f"{s['passed']}/{s['total']}"
            md.append(f"| {s['id']} | {s['n_steps']} | {checks} | {'; '.join(s['notes']) or '—'} |")
        failed = [(s["id"], c) for s in seqs for c in s["failed_checks"]]
        if failed:
            md += [""] + [f"- FAIL {i}: {c}" for i, c in failed]
    if res["failed_predictions"]:
        md += ["", f"## Invalid or failed predictions: {len(res['failed_predictions'])}", ""]
        md += [f"- {i}" for i in res["failed_predictions"]]
    return "\n".join(md) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    res = summarize(args.run)
    run_dir = RUNS_ROOT / "runs" / args.run
    dump_json(res, run_dir / "results.json")
    (run_dir / "report.md").write_text(render(res))
    print(f"-> {run_dir / 'report.md'}")


if __name__ == "__main__":
    main()
