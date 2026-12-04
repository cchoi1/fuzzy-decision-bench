#!/usr/bin/env python3
"""Run planner agents on the dev initial states to produce calibration trajectories.

Each (planner, objective, dev state, seed) is one 15-quarter episode run with
fuzzy_bench/cli/run_episode.py, the same entry point as the benchmark sweep.
Episodes start from state_init/dev/, never from the benchmark's frozen pool. Completed
traces are skipped, so the script can be rerun to resume.

Traces go to traces/career_planning_calibration/rollouts/<dynamics tag>/, where
the tag records the dynamics model and a hash of the dynamics prompt, so
rollouts from different prompt versions never mix.

Usage:
  set -a && source .env && set +a
  PYTHONPATH=. python environments/career_planning/calibration/rollout.py --dry-run
  PYTHONPATH=. python environments/career_planning/calibration/rollout.py
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "checks"))

from common import (DEFAULT_DYNAMICS_MODEL, DEFAULT_REASONING_EFFORT, PLANNERS,  # noqa: E402
                    DEV_STATE_INIT_DIR, ENV_DIR, OBJECTIVES, ROOT, RUNS_ROOT,
                    load_json, load_yaml)


def rollout_dir(dynamics_model: str, prompt: str) -> Path:
    return RUNS_ROOT / "rollouts" / f"{dynamics_model}__{Path(prompt).stem}"


def is_complete(trace: Path) -> bool:
    if not trace.exists():
        return False
    try:
        data = load_json(trace)
    except ValueError:
        return False
    return data.get("final_utility") is not None and not data.get("_partial", False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--planners", nargs="+", default=list(PLANNERS))
    ap.add_argument("--objectives", nargs="+", default=list(OBJECTIVES))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--dynamics-model", default=DEFAULT_DYNAMICS_MODEL)
    ap.add_argument("--dynamics-reasoning-effort", default=DEFAULT_REASONING_EFFORT)
    ap.add_argument("--dynamics-prompt", default="main.md")
    ap.add_argument("--max-parallel", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="list the episodes without running them")
    args = ap.parse_args()

    pool_path = ENV_DIR / DEV_STATE_INIT_DIR / "init_states.yaml"
    dev_pool = load_yaml(pool_path) if pool_path.exists() else {}
    if not dev_pool:
        sys.exit(f"no dev states in {ENV_DIR / DEV_STATE_INIT_DIR}; see state_init/dev/provenance.yaml")
    out_root = rollout_dir(args.dynamics_model, args.dynamics_prompt)

    jobs = []
    for planner in args.planners:
        short, thinking = PLANNERS[planner]
        for utility in args.objectives:
            persona = OBJECTIVES[utility]
            for init_idx in range(len(dev_pool.get(persona) or [])):
                for seed in args.seeds:
                    trace = out_root / short / f"{utility}__init{init_idx}__s{seed}.json"
                    if is_complete(trace):
                        continue
                    cmd = [sys.executable, "-u", "fuzzy_bench/cli/run_episode.py",
                           "--env", "career_planning", "--persona", persona, "--utility", utility,
                           "--state-init-dir", DEV_STATE_INIT_DIR,
                           "--init-idx", str(init_idx), "--seed", str(seed),
                           "--agent", "llm_policy", "--agent-model", planner,
                           "--dynamics-model", args.dynamics_model,
                           "--dynamics-reasoning-effort", args.dynamics_reasoning_effort,
                           "--dynamics-prompt", args.dynamics_prompt,
                           "--save", str(trace), "--quiet"]
                    if thinking:
                        cmd.append("--thinking")
                    if trace.exists():
                        cmd += ["--resume-trace", str(trace)]
                    jobs.append((trace, cmd))

    print(f"{len(jobs)} episodes to run -> {out_root}")
    if args.dry_run:
        for trace, _ in jobs:
            print(f"  {trace.relative_to(out_root)}")
        return

    def run(job: tuple[Path, list[str]]) -> tuple[Path, int]:
        trace, cmd = job
        trace.parent.mkdir(parents=True, exist_ok=True)
        with open(trace.with_suffix(".log"), "w") as log:
            return trace, subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode

    failed = []
    with ThreadPoolExecutor(args.max_parallel) as pool:
        for trace, code in pool.map(run, jobs):
            print(f"  {'ok  ' if code == 0 else 'FAIL'} {trace.relative_to(out_root)}")
            if code != 0:
                failed.append(trace)
    if failed:
        sys.exit(f"{len(failed)} episodes failed; see the .log next to each trace")


if __name__ == "__main__":
    main()
