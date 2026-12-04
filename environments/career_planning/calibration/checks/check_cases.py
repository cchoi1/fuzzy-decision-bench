#!/usr/bin/env python3
"""Check every single-step case in a bank against the current env, with no API calls.

For each handcrafted / real_agent case: the state must pass the state schema
and the action must pass the engine validator at the case's quarter. Scripted
trajectories are checked quarter by quarter with noop dynamics. Run this after
editing a bank by hand.

Usage:
  PYTHONPATH=. python environments/career_planning/calibration/checks/check_cases.py --split dev
"""

from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from typing import Any

from common import ENV_NAME, SINGLE_STEP_KINDS, cases_path, load_yaml

from fuzzy_bench.runtime.state import StateSchema
from fuzzy_bench.runtime.env import MDPEnv
from fuzzy_bench.runtime.loader import load_environment


def noop_env() -> MDPEnv:
    env = MDPEnv(ENV_NAME, persona="aspiring_researcher", utility_persona="academic_researcher",
                 dynamics_mode="noop", init_idx=0)
    env.reset()
    return env


def place(env: MDPEnv, state: dict[str, Any], step: int) -> None:
    """Put env at the start of 1-indexed quarter `step` with `state`."""
    env.state = deepcopy(state)
    env.step_count = int(step) - 1
    env.trajectory = []
    env.pending_validation_errors = None
    env.pending_failed_action = None


def state_issues(schema: StateSchema, state: dict[str, Any]) -> list[str]:
    return [str(i) for i in schema.validate_state(state, allow_unknown=True) if i.is_error]


def action_errors(env: MDPEnv, state: dict[str, Any], action: dict[str, Any], step: int) -> list[str]:
    place(env, state, step)
    result = env._validate_action(deepcopy(action))
    return [str(e) for e in (result.errors or [])]


def check_trajectory(env: MDPEnv, case: dict[str, Any]) -> list[str]:
    errors = []
    place(env, case.get("initial_state") or env.state, int(case.get("start_step") or 1))
    for q, action in enumerate(case["actions"], start=env.step_count + 1):
        errs = action_errors(env, env.state, action, q)
        if errs:
            errors.append(f"Q{q}: {errs[0]}")
            break
        place(env, env.state, q)
        env.step(deepcopy(action))
    return errors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    args = ap.parse_args()

    section = load_yaml(cases_path(args.split)).get(args.split) or {}
    schema = StateSchema.from_dict(load_environment(ENV_NAME)["state"])
    env = noop_env()
    failures, total = [], 0
    for kind in SINGLE_STEP_KINDS:
        for case in section.get(kind) or []:
            total += 1
            errs = state_issues(schema, case["state"]) + action_errors(env, case["state"], case["action"], case["step"])
            if errs:
                failures.append((case["id"], errs))
    for case in section.get("trajectories") or []:
        total += 1
        errs = state_issues(schema, case["initial_state"]) if case.get("initial_state") else []
        errs += check_trajectory(noop_env(), case)
        if errs:
            failures.append((case["id"], errs))
    for case_id, errs in failures:
        print(f"FAIL {case_id}: {'; '.join(errs[:3])}")
    print(f"{args.split}: {total - len(failures)}/{total} cases valid")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
