"""NFL historical coaching-tenure replay: run and score.

    python -m validation.nfl_head_coach.replay.run score             # recorded runs (no API)
    python -m validation.nfl_head_coach.replay.run plan  [--split heldout]
    python -m validation.nfl_head_coach.replay.run run   --out DIR [--split heldout]
    python -m validation.nfl_head_coach.replay.run score --runs DIR [--split heldout]

Each tenure folder holds `authored_actions.json` (the frozen plan for every real season),
`opening_state/init_states.yaml` (the blinded team before the first season) and `ground_truth.yaml`
(read only by the scorer). `run` plays each tape open-loop through `fuzzy_bench.cli.run_episode
--agent action_replay --no-fallback` on every seed. `score` compares expected titles with real
titles and with four baselines.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SPLITS = {
    "heldout": ROOT / "validation/nfl_head_coach/replay/tenures",
    "dev": ROOT / "environments/nfl_head_coach/calibration/real_world_replay",
}
RECORDED_RUNS = {
    "heldout": ROOT / "validation/nfl_head_coach/replay/recorded_runs/traces.json",
    "dev": SPLITS["dev"] / "recorded_runs/traces.json",
}
SPLIT_LABEL = {"dev": "Development", "heldout": "Held out"}
# Print order.
ORDER = {
    "dev": ["belichick_new_england_patriots", "reid_kansas_city_chiefs", "payton_new_orleans_saints",
            "jackson_cleveland_browns", "patricia_detroit_lions"],
    "heldout": ["coughlin_new_york_giants", "carroll_seattle_seahawks", "mccarthy_green_bay_packers",
                "rhule_carolina_panthers", "bradley_jacksonville_jaguars"],
}
SEEDS = [42, 43, 44, 45, 46]
MODEL = "gpt-5.5"
PROMPT = "main.md"
# Measured on earlier replays: 280 gpt-5.5 seasons cost $14.87.
USD_PER_SEASON = 0.053
APPEARED = {"reached_sb", "sb_win", "sb_loss"}

COLUMNS = [("environment", "Environment"), ("betting", "Betting"), ("first_line", "First-season line"),
           ("prior_record", "Prior-season record"), ("uniform", "1-in-32")]


# ── tenures ──────────────────────────────────────────────────────────────────


def tenures(split: str) -> list[dict]:
    base = SPLITS[split]
    out = []
    for rid in ORDER[split]:
        d = base / rid
        tape = d / "authored_actions.json"
        if not (tape.is_file() and (d / "opening_state/init_states.yaml").is_file()):
            raise SystemExit(f"{d} needs authored_actions.json and opening_state/init_states.yaml")
        gt = yaml.safe_load((d / "ground_truth.yaml").read_text())
        playoffs = {o["season_index"]: o["value"] for o in gt["observations"] if o["metric"] == "playoff_result"}
        n = gt["coverage"]["n_seasons"]
        out.append(dict(
            replay_id=rid, tape=tape, opening=d / "opening_state",
            tape_seasons=len(json.loads(tape.read_text())["actions"]), real_seasons=n,
            real_titles=sum(playoffs.get(i) == "sb_win" for i in range(n)),
            real_appearances=sum(playoffs.get(i) in ("sb_win", "sb_loss") for i in range(n))))
    return out


def splits_arg(value: str) -> list[str]:
    return ["dev", "heldout"] if value == "all" else [value]


# ── running ──────────────────────────────────────────────────────────────────


def episode_argv(t: dict, seed: int, out: Path, args) -> list[str]:
    argv = [sys.executable, "-m", "fuzzy_bench.cli.run_episode",
        "--env", "nfl_head_coach", "--persona", "two_star_window", "--utility", "two_star_window",
        "--state-init-dir", str(t["opening"]), "--init-idx", "0",
        "--agent", "action_replay", "--actions-file", str(t["tape"]), "--no-fallback",
        "--max-steps", str(t["tape_seasons"]), "--seed", str(seed),
        "--dynamics-model", args.model, "--dynamics-prompt", PROMPT, "--temperature", "0",
        "--quiet", "--save", str(out)]
    if args.dynamics_reasoning_effort:
        argv += ["--dynamics-reasoning-effort", args.dynamics_reasoning_effort]
    return argv


def run(args) -> int:
    out_root = Path(args.out).resolve()
    jobs = [(t, s) for split in splits_arg(args.split) for t in tenures(split) for s in args.seeds]
    env = {**os.environ, "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}

    def one(job):
        t, seed = job
        trace = out_root / f"{t['replay_id']}_s{seed}" / "trace.json"
        if trace.exists():
            return t, seed, "kept"
        trace.parent.mkdir(parents=True, exist_ok=True)
        with open(trace.with_name("run.log"), "w") as log:
            code = subprocess.run(episode_argv(t, seed, trace, args), cwd=ROOT, env=env,
                                  stdout=log, stderr=subprocess.STDOUT).returncode
        return t, seed, {0: "ok", 3: "tape_rejected"}.get(code, f"failed (exit {code})")

    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        done = list(pool.map(one, jobs))
    status = {f"{t['replay_id']}_s{s}": st for t, s, st in done}
    (out_root / "status.json").write_text(json.dumps(status, indent=1) + "\n")
    bad = {k: v for k, v in status.items() if v.startswith("failed")}
    rejected = [k for k, v in status.items() if v == "tape_rejected"]
    print(f"{len(done)} episodes: {sum(v in ('ok', 'kept') for v in status.values())} complete, "
          f"{len(rejected)} stopped on a rejected tape action, {len(bad)} failed")
    for k in rejected:
        print(f"  tape rejected: {k} (see {k}/run.log)")
    for k, v in bad.items():
        print(f"  {v}: {k} (see {out_root / k / 'run.log'})")
    return 1 if bad else 0


# ── scoring ──────────────────────────────────────────────────────────────────


def seasons(trace: dict) -> list[dict]:
    out = []
    for step in trace.get("steps") or []:
        res = (((step.get("result") or {}).get("dynamics_meta") or {}).get("season_result")) or {}
        if res.get("regular_season_wins") is not None:
            out.append(res)
    return out


def load_runs(split: str, runs_dir: Path | None) -> dict[str, list[dict]]:
    """replay_id -> list of {seed, trace} for every completed run found."""
    found: dict[str, list[dict]] = {}
    if runs_dir is None:
        path = RECORDED_RUNS[split]
        if not path.is_file():
            return {}
        for v in json.loads(path.read_text())["runs"].values():
            found.setdefault(v["replay_id"], []).append(dict(seed=v["seed"], trace=v))
        return found
    for t in tenures(split):
        for d in sorted(runs_dir.glob(f"{t['replay_id']}_s*")):
            trace = d / "trace.json"
            if trace.is_file():
                found.setdefault(t["replay_id"], []).append(
                    dict(seed=int(d.name.rsplit("_s", 1)[1]), trace=json.loads(trace.read_text())))
    return found


def per_tenure(t: dict, runs: list[dict]) -> dict:
    sims = []
    for r in runs:
        res = seasons(r["trace"])
        sims.append(dict(seed=r["seed"], seasons=len(res),
                         titles=sum(float(x.get("sb_win_probability") or 0) for x in res
                                    if x.get("playoff_result") in APPEARED),
                         appearances=sum(x.get("playoff_result") in APPEARED for x in res)))
    titles = [s["titles"] for s in sims]
    return dict(seeds=len(sims), per_seed=sims, expected_titles=statistics.mean(titles),
                sd=statistics.stdev(titles) if len(titles) > 1 else 0.0,
                seasons=statistics.mean(s["seasons"] for s in sims),
                appearances=statistics.mean(s["appearances"] for s in sims))


def baselines(t: dict, inputs: dict) -> dict:
    fits, ten = inputs["fits"], inputs["tenures"][t["replay_id"]]
    p_line = lambda x: 1 / (1 + math.exp(-(fits["title_given_preseason_line"]["intercept"]
                                            + fits["title_given_preseason_line"]["slope"] * x)))
    p_prior = lambda x: 1 / (1 + math.exp(-(fits["title_given_prior_season_wins"]["intercept"]
                                             + fits["title_given_prior_season_wins"]["slope"] * x)))
    lines, n = ten["preseason_expected_wins_17"], t["real_seasons"]
    assert len(lines) == n, t["replay_id"]
    return dict(betting=sum(p_line(x) for x in lines), first_line=n * p_line(lines[0]),
                prior_record=n * p_prior(ten["prior_season_wins_17"]), uniform=n / 32)


def score(args) -> int:
    shipped = args.runs is None
    runs_dir = None if shipped else Path(args.runs).resolve()
    inputs = json.loads((HERE / "baseline_inputs.json").read_text())
    chosen = splits_arg(args.split)
    rows, totals, missing = {}, {}, []
    for split in chosen:
        ts = tenures(split)
        runs = load_runs(split, runs_dir)
        if not runs:
            missing.append(split)
            continue
        absent = [t["replay_id"] for t in ts if t["replay_id"] not in runs]
        if absent:
            raise SystemExit(f"{split}: no completed runs for {absent}")
        for t in ts:
            rows[t["replay_id"]] = dict(t=t, sim=per_tenure(t, runs[t["replay_id"]]), base=baselines(t, inputs))
        totals[split] = dict(tenures=ts)
    if missing:
        where = "the recorded runs" if shipped else str(runs_dir)
        for split in missing:
            print(f"[replay] no {SPLIT_LABEL[split].lower()} runs in {where}.")
    if not rows:
        return 1
    print(f"\nPer-tenure replay ({'recorded runs' if shipped else runs_dir})")
    print(f"{'Tenure':32s} {'Split':11s} {'Real':>4s} {'Expected':>14s} {'Error':>6s} {'Seasons (real)':>14s} {'Seeds':>5s}")
    for split in chosen:
        for t in totals.get(split, {}).get("tenures", []):
            rid, r = t["replay_id"], rows[t["replay_id"]]
            exp, sd = r["sim"]["expected_titles"], r["sim"]["sd"]
            err = abs(exp - t["real_titles"])
            cell = f"{exp:.2f}" + (f" +/- {sd:.2f}" if sd > 1e-9 else "")
            print(f"{rid:32s} {SPLIT_LABEL[split]:11s} {t['real_titles']:4d} {cell:>14s} {err:6.2f} "
                  f"{r['sim']['seasons']:8.1f} ({t['real_seasons']:2d}) {r['sim']['seeds']:5d}")

    groups = [(s, [t["replay_id"] for t in totals[s]["tenures"]]) for s in chosen if s in totals]
    if len(groups) == 2:
        groups.append(("all", groups[0][1] + groups[1][1]))
    print("\nTitles against baselines: total (summed per-tenure error)")
    print(f"{'Split':12s} {'Real':>5s} " + " ".join(f"{name:>19s}" for _, name in COLUMNS))
    for split, ids in groups:
        real = sum(rows[i]["t"]["real_titles"] for i in ids)
        cells = []
        for key, name in COLUMNS:
            vals = {i: (rows[i]["sim"]["expected_titles"] if key == "environment" else rows[i]["base"][key]) for i in ids}
            total = sum(vals.values())
            err = sum(abs(v - rows[i]["t"]["real_titles"]) for i, v in vals.items())
            cells.append(f"{total:6.2f} ({err:5.2f})")
        label = {"dev": "Development", "heldout": "Held out", "all": "All"}[split]
        print(f"{label:12s} {real:5d} " + " ".join(f"{c:>19s}" for c in cells))

    if "heldout" in totals:
        ids = [t["replay_id"] for t in totals["heldout"]["tenures"]]
        apps = sum(rows[i]["sim"]["appearances"] for i in ids)
        sim_seasons = sum(rows[i]["sim"]["seasons"] for i in ids)
        real_apps = sum(rows[i]["t"]["real_appearances"] for i in ids)
        real_seasons = sum(rows[i]["t"]["real_seasons"] for i in ids)
        per_seed: dict[int, float] = {}
        for i in ids:
            for s in rows[i]["sim"]["per_seed"]:
                per_seed[s["seed"]] = per_seed.get(s["seed"], 0.0) + s["titles"]
        lo, hi = min(per_seed.values()), max(per_seed.values())
        print("\nHeld-out Super Bowl appearances and per-seed title totals")
        print(f"  Super Bowl appearance rate: simulated {apps:.1f}/{sim_seasons:.1f} = {apps / sim_seasons:.0%}, "
              f"real {real_apps}/{real_seasons} = {real_apps / real_seasons:.0%}")
        print(f"  Held-out title total across seeds: {lo:.1f} to {hi:.1f} "
              f"({', '.join(f's{k}={v:.2f}' for k, v in sorted(per_seed.items()))})")
    if missing:
        return 1 if not shipped else 0
    return 0


def plan(args) -> int:
    rows = [t for split in splits_arg(args.split) for t in tenures(split)]
    seasons_max = sum(t["tape_seasons"] for t in rows) * len(args.seeds)
    print(f"[replay] {len(rows)} tenures x {len(args.seeds)} seeds = {len(rows) * len(args.seeds)} episodes, "
          f"at most {seasons_max} seasons ({', '.join(t['replay_id'] for t in rows)})")
    print(f"[replay] estimated cost: at most ${seasons_max * USD_PER_SEASON:.2f} "
          f"({args.model} dynamics at ${USD_PER_SEASON}/season, measured on earlier replays; "
          f"firings end episodes early)")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["plan", "run", "score"])
    ap.add_argument("--split", choices=["heldout", "dev", "all"], default=None,
                    help="default: heldout for plan/run; all for scoring the recorded runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--dynamics-reasoning-effort", default=None)
    ap.add_argument("--out", help="run: output folder for <tenure>_s<seed>/trace.json")
    ap.add_argument("--runs", help="score: a run folder instead of the recorded runs")
    ap.add_argument("--parallel", type=int, default=8)
    args = ap.parse_args()
    if args.split is None:
        args.split = "all" if args.mode == "score" and not args.runs else "heldout"
    if args.mode == "run":
        if not args.out:
            raise SystemExit("run needs --out")
        sys.exit(run(args))
    sys.exit(plan(args) if args.mode == "plan" else score(args))


if __name__ == "__main__":
    main()
