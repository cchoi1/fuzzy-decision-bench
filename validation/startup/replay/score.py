"""Score the replay traces against the ported ground truth and compute the statistics.

    python validation/startup/replay/score.py --traces ROOT --out DIR

No API calls. Scores every <company>__s0.json under ROOT/{test,dev,shutdown}/ into DIR/scores/<group>/, writes
summary.json and stats.json into DIR and prints the numbers (about two minutes, most of it permutation tests).

Checkpoints. Startups are noisy, so numeric checkpoints are scored by how far off they are, not pass/fail at a
tight tolerance. Each one gets a factor error: how many times too high or too low the simulation is (1.0 is exact,
2.0 is off by 2x either way). Lower bounds (at_least, greater_than) count only a shortfall; upper bounds (at_most,
up_to) count only an overshoot. A missing value (no round closed in the window, or a checkpoint past the end of the
trace) is an infinite error. A trace that ended early in a terminal status (acquired, shut down, insolvent) keeps
that status for later status checkpoints. A round matches if one closed in the checkpoint month or the two before
it (the lowest factor error is used). A checkpoint marked `source_sim_basis: latest_round` (close date not
disclosed) compares the latest round closed by the checkpoint month instead.

summary.json. For each company and metric the final-value point is the last scored checkpoint of that
metric: ARR (or run-rate revenue) against the reported value, and for valuation the post-money of the last round the
simulation closed, early or late, against the last reported post-money. summary.json holds Spearman rho per split,
every final-value point, and the shutdown runways (cash at the last replayed month over the mean net burn of the last
three months).

stats.json:
    rank      per split and metric: Spearman rho, n, and a one-sided permutation p (100,000 shuffles of the
              simulated ranks, seed 0); for valuation also how many simulated values are below the real one
    levels    test set: median simulated / real final value (no simulated value counts as zero) and the companies
              simulated above real
    controls  test set, per metric and split: the rated founder reputation in the opening state alone (Spearman rho,
              one-sided permutation p, 100,000 shuffles, seed 0), and the simulator's partial Spearman correlation
              with real values controlling for founder reputation and for the total raise amount the tape asks for
              (with a permutation p, 20,000 shuffles of the real-value rank residuals, seed 0)
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict, List

import yaml

HERE = Path(__file__).resolve().parent
PACKAGES = HERE / "companies"
GROUPS = ("test", "dev", "shutdown")

CFG = yaml.safe_load((HERE / "splits.yaml").read_text())
SPLITS = CFG["splits"]
POST, PRE, DEV = SPLITS["test_after_cutoff"], SPLITS["test_before_cutoff"], SPLITS["development"]
TEST = POST + PRE

# ── company: one company's checkpoints ───────────────────────────────────
WITHIN = 2.0                                     # the primary score's band
LOWER_BOUNDS = {"at_least", "greater_than"}
UPPER_BOUNDS = {"at_most", "up_to"}
EXACT_COUNTS = {"active_founders"}               # small counts: off by one founder is not "within 2x"
TERMINAL = {"acquired", "shut_down", "insolvent"}  # an episode that ended this way stays that way


def metric(state: Dict[str, Any], name: str, closed_window: range,
           latest: bool = False) -> List[float] | float | str | None:
    fin, cap = state["financials"], state["cap_table"]
    if name == "arr":
        return fin["arr"]
    if name == "run_rate":
        return 12 * fin["monthly_revenue"]
    if name == "total_headcount":
        founders = sum(1 for p in state["people"] if p["kind"] == "founder" and p["status"] == "active")
        return founders + sum(state["team"]["headcount"].values())
    if name == "active_founders":
        return sum(1 for p in state["people"] if p["kind"] == "founder" and p["status"] == "active")
    if name == "named_customers":
        return sum(o["paying_customers"] for o in state["offers"])   # won contracts are offer customers
    if name == "status":
        return state["company_status"]["status"]
    if name == "cumulative_raised":
        return sum(r["amount"] for r in cap["rounds"])
    if name == "terminal_value":
        # $0 once shut down or insolvent; otherwise the latest round's post-money (None with no round).
        if state["company_status"]["status"] in {"shut_down", "insolvent"}:
            return 0.0
        last = sorted(cap["rounds"], key=lambda r: r["closed_month"])[-1:]
        return [(r["valuation"] or 0) + (r["amount"] if r["instrument"] == "priced" else 0) for r in last][0] \
            if last else None
    rounds =[r for r in cap["rounds"] if r["closed_month"] in closed_window]
    if latest:
        rounds = sorted(rounds, key=lambda r: r["closed_month"])[-1:]
    if name == "round_amount":
        return [r["amount"] for r in rounds]
    if name == "round_post_money":
        return [(r["valuation"] or 0) + (r["amount"] if r["instrument"] == "priced" else 0) for r in rounds]
    return None


def categorical(name: str, target: Any) -> bool:
    return isinstance(target, str) or name in EXACT_COUNTS


def factor_error(relation: str, target: float, value: float | None) -> float:
    """How many times off the value is (1.0 = on target); one-sided for bounds; inf when missing."""
    if value is None or not math.isfinite(value) or not math.isfinite(target) or value < 0 or target < 0:
        return math.inf
    if relation in LOWER_BOUNDS and value >= target:
        return 1.0
    if relation in UPPER_BOUNDS and value <= target:
        return 1.0
    if value == target:
        return 1.0
    if value == 0 or target == 0:
        return math.inf
    ratio = value / target
    if relation in LOWER_BOUNDS:
        return max(1.0, 1 / ratio)
    if relation in UPPER_BOUNDS:
        return max(1.0, ratio)
    return max(ratio, 1 / ratio)


def judge(name: str, relation: str, target: Any, value: Any) -> Dict[str, Any]:
    if categorical(name, target):
        return {"value": value, "passed": value == target, "factor": None}
    if isinstance(value, list):
        # Match the scoring relation: a distant round can satisfy a one-sided bound while a nearer one fails.
        value = min(value, key=lambda v: factor_error(relation, target, v)) if value else None
    factor = factor_error(relation, target, value)
    return {"value": value, "passed": factor <= WITHIN, "factor": round(factor, 3) if math.isfinite(factor) else None}


def score_trace(trace: Dict[str, Any], truth: Dict[str, Any]) -> List[Dict[str, Any]]:
    opening_age = trace["opening"]["clock"]["company_age_months"]
    by_month = {m["month"]: m["state"] for m in trace["months"]}
    rows = []
    for checkpoint in truth["checkpoints"]:
        step = checkpoint["step"]
        for factor in checkpoint["factors"]:
            if factor["metric"] == "unscored":
                continue
            entry = {"step": step, "month": checkpoint["evaluation_month"], "metric": factor["metric"],
                     "relation": factor["relation"], "target": factor["value"],
                     "kind": "categorical" if categorical(factor["metric"], factor["value"]) else "numeric"}
            state = by_month.get(step)
            last = trace["months"][-1]["state"] if trace["months"] else None
            if state is None and factor["metric"] == "status" and last and \
                    last["company_status"]["status"] in TERMINAL and step > trace["months"][-1]["month"]:
                state = last                     # the episode ended early in a terminal status
            if state is None:
                rows.append({**entry, "value": "not reached", "passed": False, "factor": None})
                continue
            age = opening_age + step
            if factor.get("source_sim_basis") == "latest_round":
                # The close date was not disclosed: compare the latest round closed by the checkpoint.
                value = metric(state, factor["metric"], range(0, age + 1), latest=True)
            else:
                value = metric(state, factor["metric"], range(age - 2, age + 1))
            rows.append({**entry, **judge(factor["metric"], factor["relation"], factor["value"], value)})
    return rows


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    numeric = [r for r in rows if r["kind"] == "numeric"]
    cats = [r for r in rows if r["kind"] == "categorical"]
    factors = [r["factor"] if r["factor"] is not None else math.inf for r in numeric]
    return {"numeric": len(numeric), "within_2x": sum(r["passed"] for r in numeric),
            "share_within_2x": round(sum(r["passed"] for r in numeric) / len(numeric), 3) if numeric else None,
            "median_factor": round(statistics.median(factors), 3) if factors else None,
            "categorical": len(cats), "categorical_passed": sum(r["passed"] for r in cats)}

def score_company(trace_path: Path, out: Path) -> None:
    company = trace_path.name[: -len("__s0.json")]
    truth = yaml.safe_load((PACKAGES / company / "ground_truth.yaml").read_text())
    rows = score_trace(json.loads(trace_path.read_text()), truth)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{company}_score.json").write_text(json.dumps(
        {"within": WITHIN, "summary": summarize(rows), "checkpoints": rows}, indent=1, default=str))

# ── final values and shutdown runways ─────────────────────────────────
CAUSES = CFG["shutdown_causes"]
SHUTDOWN = [(c, CAUSES[c]) for c in ("vega_cloud", "ollie", "climateai", "yupp", "val_town")]
GROUP = {**{c: "test" for c in TEST}, **{c: "dev" for c in DEV}}


def trace(traces: Path, group: str, c: str) -> dict:
    return json.loads((traces / group / f"{c}__s0.json").read_text())


def last_sim_round(tr: dict):
    """Post-money of the last round the simulation closed, whenever it closed (None with no round)."""
    rounds = [r for r in (tr["months"][-1]["state"]["cap_table"]["rounds"] if tr["months"] else []) if r.get("valuation")]
    if not rounds:
        return None
    r = sorted(rounds, key=lambda r: r["closed_month"])[-1]
    return float(r["valuation"]) + (float(r["amount"]) if r["instrument"] == "priced" else 0.0)


def points(c: str, traces: Path, scores: Path) -> dict:
    group = GROUP[c]
    s = json.loads((scores / group / f"{c}_score.json").read_text())["checkpoints"]
    out = {}
    for key, mets in (("arr", ("arr", "run_rate")), ("val", ("round_post_money",))):
        xs = [x for x in s if x["metric"] in mets]
        if xs:
            x = xs[-1]
            v = x["value"] if isinstance(x["value"], (int, float)) and x["value"] else None
            if key == "val":
                v = last_sim_round(trace(traces, group, c))
            out[key] = dict(c=c, month=x["month"], real=float(x["target"]), sim=v, lb=x["relation"] in LOWER_BOUNDS)
    return out


def runway(c: str, traces: Path):
    """Cash at the last replayed month divided by mean net burn over the last three months (months of cash)."""
    ms = trace(traces, "shutdown", c)["months"]
    cash = ms[-1]["state"]["financials"]["cash"]
    burn = sum(m["state"]["financials"]["monthly_net_burn"] for m in ms[-3:]) / 3
    return (max(cash, 0) / burn if burn > 0 else float("inf")), cash <= 0


def rho(rows):
    from scipy.stats import spearmanr
    rs = [r for r in rows if r["sim"]]
    if len(rs) < 3:
        return None, len(rs), None
    t = spearmanr([r["real"] for r in rs], [r["sim"] for r in rs])
    return round(float(t.statistic), 2), len(rs), round(float(t.pvalue), 3)


def write_summary(traces: Path, scores: Path, out: Path) -> dict:
    """Write summary.json (Spearman rho per split, every final-value point, shutdown runways); return the points."""
    out.mkdir(parents=True, exist_ok=True)
    pts = {c: points(c, traces, scores) for c in TEST + DEV}

    def rows(cs, k):
        return [pts[c][k] for c in cs if k in pts[c]]

    shut = [(c, cause, *runway(c, traces)) for c, cause in SHUTDOWN]
    sets = {"test_all": TEST, "test_after_cutoff": POST, "test_before_cutoff": PRE, "development": DEV}
    summary = {name_: {k: rho(rows(cs, k)) for k in ("arr", "val")} for name_, cs in sets.items()}
    summary["shutdown_runway_months"] = {c: ("out of cash" if broke else round(r, 2)) for c, _, r, broke in shut}
    summary["points"] = pts
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return pts


# ── stats.json: permutation tests, levels, controls for replay inputs ────
def _perm_p(real, sim, n: int) -> float:
    """One-sided permutation p for Spearman rho: shuffle the simulated ranks (seed 0)."""
    import numpy as np
    from scipy.stats import rankdata
    rr, sr = rankdata(real), rankdata(sim)
    obs = np.corrcoef(rr, sr)[0, 1]
    rng = np.random.default_rng(0)
    null = np.array([np.corrcoef(rr, rng.permutation(sr))[0, 1] for _ in range(n)])
    return float((np.sum(null >= obs - 1e-12) + 1) / (n + 1))


def rank_agreement(d) -> dict:
    from scipy.stats import spearmanr
    out = {}
    for name_, cs in {"test_all": TEST, "test_after_cutoff": POST, "test_before_cutoff": PRE,
                      "development": DEV}.items():
        out[name_] = {}
        for k in ("val", "arr"):
            rs = [d[c][k] for c in cs if k in d[c] and d[c][k]["sim"]]
            if len(rs) < 3:
                out[name_][k] = None
                continue
            real, sim = [r["real"] for r in rs], [r["sim"] for r in rs]
            out[name_][k] = {"rho": float(spearmanr(real, sim).statistic), "n": len(rs),
                             "perm_p": _perm_p(real, sim, 100_000)}
            if k == "val":
                out[name_][k]["below_real"] = sum((d[c][k]["sim"] or 0) < d[c][k]["real"] for c in cs if k in d[c])
                out[name_][k]["companies"] = sum(k in d[c] for c in cs)
    return out


def levels(d) -> dict:
    out = {}
    for k in ("val", "arr"):
        rs = [d[c][k] for c in TEST if k in d[c]]
        out[k] = {"median_ratio": statistics.median((r["sim"] or 0.0) / r["real"] for r in rs), "n": len(rs),
                  "above_real": sorted(r["c"] for r in rs if (r["sim"] or 0) > r["real"])}
    return out


def asks(c):
    tape = yaml.safe_load((PACKAGES / c / "tape.yaml").read_text())
    return sum(float(a["amount"]) for row in tape["rows"] for dd in row.get("decisions") or []
               for a in [dd.get("args") or {}]
               if dd.get("name") == "start_process" and a.get("kind") != "sale" and isinstance(a.get("amount"), (int, float)))


def reputation(c):
    return float(yaml.safe_load((PACKAGES / c / "init_states.yaml").read_text())["default"][0]["team"]["founder_reputation"])


def _residuals(a, b):
    import numpy as np
    return a - np.polyval(np.polyfit(b, a, 1), b)


def partial(y, x, z):
    """Spearman correlation of y and x controlling for z (Pearson correlation of rank residuals on z's ranks)."""
    import numpy as np
    from scipy.stats import rankdata
    ry, rx, rz = rankdata(y), rankdata(x), rankdata(z)
    return float(np.corrcoef(_residuals(ry, rz), _residuals(rx, rz))[0, 1])


def partial_perm_p(y, x, z, n=20_000, seed=0):
    """One-sided permutation p for the partial correlation: shuffle y's rank residuals on z."""
    import numpy as np
    from scipy.stats import rankdata
    ry, rx, rz = rankdata(y), rankdata(x), rankdata(z)
    ey, ex = _residuals(ry, rz), _residuals(rx, rz)
    obs = np.corrcoef(ey, ex)[0, 1]
    rng = np.random.default_rng(seed)
    null = np.array([np.corrcoef(rng.permutation(ey), ex)[0, 1] for _ in range(n)])
    return float((np.sum(null >= obs - 1e-12) + 1) / (n + 1))


def controls(d) -> dict:
    import numpy as np
    from scipy.stats import spearmanr
    out = {}
    for k in ("val", "arr"):
        out[k] = {}
        for set_name, cs in (("test_all", TEST), ("test_after_cutoff", POST), ("test_before_cutoff", PRE)):
            cs = [c for c in cs if k in d[c]]
            if len(cs) < 3:
                out[k][set_name] = None
                continue
            real = np.array([d[c][k]["real"] for c in cs])
            sim = np.array([d[c][k]["sim"] or 0.0 for c in cs])
            rep = np.array([reputation(c) for c in cs])
            total = np.array([asks(c) for c in cs])
            out[k][set_name] = {
                "n": len(cs), "simulator": float(spearmanr(real, sim).statistic),
                "reputation": float(spearmanr(real, rep).statistic), "reputation_p": _perm_p(real, rep, 100_000),
                "partial_reputation": partial(real, sim, rep),
                "partial_total_asks": partial(real, sim, total), "partial_total_asks_p": partial_perm_p(real, sim, total)}
    return out


def _p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def report(summary: dict, stats: dict) -> None:
    """Print the replay numbers from summary.json and stats.json."""
    rank, lev, ctl = stats["rank"], stats["levels"], stats["controls"]
    lines = []
    for metric, mname in (("val", "valuation"), ("arr", "ARR")):
        for key, label in (("test_all", "all test"), ("test_after_cutoff", "founded after cutoff"),
                           ("test_before_cutoff", "founded before cutoff"), ("development", "development")):
            r = rank[key][metric]
            lines.append((f"{mname} rho, {label}", f"{r['rho']:.2f} (n={r['n']}, permutation p {_p(r['perm_p'])})"
                          if r else "n/a"))
    v = rank["test_all"]["val"]
    lines.append(("test valuations simulated below real", f"{v['below_real']} of {v['companies']}"))
    for metric, label in (("val", "valuation"), ("arr", "ARR")):
        lines.append((f"median simulated/real {label}", f"{lev[metric]['median_ratio']:.2f} (n={lev[metric]['n']})"))
    lines.append(("simulated valuation above real", ", ".join(lev["val"]["above_real"])))
    cells = [ctl["val"]["test_all"], ctl["val"]["test_after_cutoff"], ctl["val"]["test_before_cutoff"],
             ctl["arr"]["test_all"]]
    print_cells = "valuation all / after / before, ARR all"
    lines.append((f"founder reputation alone ({print_cells})", " / ".join(f"{c['reputation']:.2f}" for c in cells)
                  + f" (all-test valuation p {cells[0]['reputation_p']:.2f})"))
    lines.append((f"controlling for founder reputation ({print_cells})",
                  " / ".join(f"{c['partial_reputation']:.2f}" for c in cells)))
    lines.append((f"controlling for total raise asks ({print_cells})",
                  " / ".join(f"{c['partial_total_asks']:.2f} (p {c['partial_total_asks_p']:.3f})" for c in cells)))
    run = summary["shutdown_runway_months"]
    lines.append(("shutdown runway, months", ", ".join(
        f"{c} {r:.1f}" if isinstance(r, (int, float)) else f"{c} {r}" for c, r in run.items())))
    width = max(len(k) for k, _ in lines)
    for k, val in lines:
        print(f"  {k:<{width}}  {val}")


def score_all(root: Path, out: Path) -> None:
    for group in GROUPS:
        if not (root / group).is_dir():
            raise SystemExit(f"missing trace folder: {root / group}")
    for group in GROUPS:
        for trace_path in sorted((root / group).glob("*__s0.json")):
            score_company(trace_path, out / "scores" / group)
    pts = write_summary(root, out / "scores", out)
    stats = {"rank": rank_agreement(pts), "levels": levels(pts), "controls": controls(pts)}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(f"wrote {out}/: summary.json, stats.json, scores/")
    report(json.loads((out / "summary.json").read_text()), stats)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--traces", required=True, type=Path, help="folder with test/, dev/ and shutdown/ traces")
    parser.add_argument("--out", required=True, type=Path, help="results folder")
    args = parser.parse_args()
    score_all(args.traces, args.out)


if __name__ == "__main__":
    main()
