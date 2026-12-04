#!/usr/bin/env python3
"""Calibration (dev split): sample dev.real_agent and dev.trajectory_refs from the dev rollouts.

Samples transitions per rollout trace, then keeps a stratified subset (round-robin over planner and
objective, rotating quarter buckets). Writes into environments/career_planning/calibration/dynamics_cases_dev.yaml.
handcrafted and trajectories in that file are edited by hand and never touched.

Usage:
  PYTHONPATH=. python environments/career_planning/calibration/build_dev_bank.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "checks"))

from common import DEFAULT_DYNAMICS_MODEL, cases_path, dump_yaml, load_yaml  # noqa: E402
from rollout import rollout_dir  # noqa: E402
from sampling import SEED, sample_dir, stratified_sample  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rollouts", type=Path, help="calibration rollout dir (default: latest for the dynamics model)")
    ap.add_argument("--dynamics-model", default=DEFAULT_DYNAMICS_MODEL)
    ap.add_argument("--dynamics-prompt", default="main.md")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--per-trace", type=int, default=2,
                    help="transitions per rollout trace, from rotating phase buckets (4 = one per bucket)")
    args = ap.parse_args()

    path = cases_path("dev")
    bank = load_yaml(path)
    rollouts = args.rollouts or rollout_dir(args.dynamics_model, args.dynamics_prompt)
    traces = sorted(rollouts.glob("*/*.json"))
    if not traces:
        sys.exit(f"no rollout traces in {rollouts}; run rollout.py first")
    sampled, sampled_refs = sample_dir(traces, "dev", args.seed, args.per_trace)
    cases, refs = stratified_sample(sampled, sampled_refs)
    bank.setdefault("dev", {}).update(real_agent=cases, trajectory_refs=refs)
    dump_yaml(bank, path)
    print(f"dev: {len(cases)} of {len(sampled)} sampled transitions, {len(refs)} trajectory refs -> {path}")


if __name__ == "__main__":
    main()
