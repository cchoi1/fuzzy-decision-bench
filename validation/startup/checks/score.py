"""Score the judge panel's verdicts on the Startup calibration checks (no API calls).

    python validation/startup/checks/score.py --stage comparison|outcome|judge --results DIR [--splits heldout,dev]

Reads <results>/judge_<split>.json (one pass/fail verdict per judge per judged prompt, as checks/judge.py writes it
to <runs>/judge/), takes the panel majority per prompt (a tie fails) and Gwet's AC1 across the judges.

  comparison  the comparison checks: arms of 3 to 6 months that differ in one decision
  outcome     the outcome checks: scripted sequences of 8 to 18 months
  judge       every check of each split: months plausible, comparisons sensible, trajectories coherent, and AC1

The judge stage pools every check of a split, so its comparison rate also counts the comparisons between the arms of
the outcome checks.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CASE_FILES = {"heldout": HERE / "heldout_cases.yaml",
              "dev": REPO / "environments/startup/calibration/dev_cases.yaml"}
LABEL = {"heldout": "held-out", "dev": "development"}
KIND_NAME = {"step": "months judged plausible", "pair": "comparisons judged sensible",
             "trajectory": "trajectories judged coherent"}


def majority(votes):
    votes = [v for v in votes if v is not None]
    return None if not votes else sum(votes) * 2 > len(votes)


def gwet_ac1(items):
    """Gwet's AC1 for binary verdicts; each item lists its raters' verdicts (all raters present)."""
    items = [i for i in items if len(i) >= 2]
    if not items:
        return None
    pa = statistics.mean(sum(v == w for a, v in enumerate(i) for w in i[a + 1:]) / (len(i) * (len(i) - 1) / 2)
                         for i in items)
    pi = statistics.mean(sum(i) / len(i) for i in items)
    pe = 2 * pi * (1 - pi)
    return None if pe == 1 else (pa - pe) / (1 - pe)


def load(split, results: Path):
    return json.loads((results / f"judge_{split}.json").read_text())


def rates(items):
    out = {}
    for kind in ("step", "pair", "trajectory"):
        votes = [majority(list(i["verdicts"].values())) for i in items if i["kind"] == kind]
        votes = [v for v in votes if v is not None]
        out[kind] = (sum(votes), len(votes))
    return out


def ac1(items):
    full = [list(i["verdicts"].values()) for i in items if all(v is not None for v in i["verdicts"].values())]
    return gwet_ac1(full), len(full)


def pct(a, b):
    return f"{a}/{b} = {a / b:.0%}" if b else "0/0"


def case_counts(split):
    cases = yaml.safe_load(CASE_FILES[split].read_text())["cases"]
    seq = [c for c in cases if c.get("kind", "ab") == "sequence"]
    ab = [c for c in cases if c.get("kind", "ab") != "sequence"]
    return {"checks": len(cases), "comparison": len(ab), "outcome": len(seq),
            "companies": len({c["base"] for c in cases}),
            "ab_months": (min(c["months"] for c in ab), max(c["months"] for c in ab)),
            "seq_months": (min(c["months"] for c in seq), max(c["months"] for c in seq))}


def stage_subset(stage: str, results: Path, splits) -> None:
    kind = "ab" if stage == "comparison" else "sequence"
    print(f"{stage} checks ({'arms that differ in one decision' if kind == 'ab' else 'scripted sequences'})")
    for split in splits:
        data = load(split, results)
        counts = case_counts(split)
        months = counts["ab_months" if kind == "ab" else "seq_months"]
        print(f"  {LABEL[split]}: {counts[stage]} checks, {months[0]} to {months[1]} months per arm")
        r = rates([i for i in data["items"] if data["cases"][i["case"]]["kind"] == kind])
        print(f"    panel verdicts: months {pct(*r['step'])}, comparisons {pct(*r['pair'])}"
              + (f", trajectories {pct(*r['trajectory'])}" if kind == "sequence" else ""))
        progs = [p for p in data["programmatic_checks"] if data["cases"].get(p["case"], {}).get("kind") == kind]
        print(f"    programmatic checks (median of seeds): {sum(p['passed'] or 0 for p in progs)}/"
              f"{sum(p['total'] or 0 for p in progs)}")


def stage_judge(results: Path, splits) -> None:
    for split in splits:
        data = load(split, results)
        r = rates(data["items"])
        counts = case_counts(split)
        print(f"  {LABEL[split]}: {counts['checks']} checks on {counts['companies']} companies"
              f" ({counts['comparison']} comparison + {counts['outcome']} outcome); judges {', '.join(data['judges'])}")
        for kind in ("step", "pair", "trajectory"):
            print(f"    {KIND_NAME[kind]:<32} {pct(*r[kind])}")
        value, n = ac1(data["items"])
        print(f"    {'Gwet AC1 (pooled)':<32} {value:.3f} (n={n})")
        by_kind = {k: ac1([i for i in data["items"] if i["kind"] == k]) for k in ("step", "pair", "trajectory")}
        print("    AC1 by judgment: " + ", ".join(f"{k} {v:.3f} (n={n})" for k, (v, n) in by_kind.items()))
        fails = [i for i in data["items"] if i["kind"] == "pair" and majority(list(i["verdicts"].values())) is False]
        print(f"    failed comparisons: {', '.join(sorted({i['case'].split('_')[0] for i in fails}))}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["comparison", "outcome", "judge"], required=True)
    parser.add_argument("--results", type=Path, required=True, help="folder with judge_<split>.json")
    parser.add_argument("--splits", default="heldout,dev", help="heldout, dev or both")
    args = parser.parse_args()
    splits = [x for x in args.splits.split(",") if x]
    if not splits or set(splits) - set(CASE_FILES):
        parser.error("--splits takes heldout, dev or heldout,dev")
    if args.stage == "judge":
        stage_judge(args.results, splits)
    else:
        stage_subset(args.stage, args.results, splits)


if __name__ == "__main__":
    main()
