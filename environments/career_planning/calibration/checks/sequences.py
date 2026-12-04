#!/usr/bin/env python3
"""Roll every scripted trajectory in a bank with the real dynamics model.

Each `trajectories` case (a fixed 15-quarter action script) runs in one env from
its `initial_state`, like an episode: the dynamics model predicts every quarter
and later quarters build on its earlier predictions. Two things are not fixed by
the script:

  respond_if_offered   [{step, match, action, only_if_unplaced?}] responses (e.g. accepting
                       an admit) added at that quarter only if an offer matching `match`
                       exists, since whether it does depends on the dynamics; with
                       only_if_unplaced: <outcome factor>, only while that outcome is unset.
  invalid quarters     if a scripted quarter is rejected by the validator (for
                       example it works a position that was never offered), the
                       quarter is retried with its structural actions removed and
                       the drop is recorded; if it is still rejected the roll stops.

Each case runs with a fixed seed (shared by contrast arms), as in an episode.

Traces are written in the run_episode.py format to
runs/<run id>/sequences/<case id>.json, with sequences/index.json listing them, so
judge.py rates them like rollout trajectories. Each case's own `expected`
checkpoints are checked programmatically and stored in the index.

Usage:
  PYTHONPATH=. python environments/career_planning/calibration/checks/sequences.py --split dev --run-id <predict run id>
  PYTHONPATH=. python environments/career_planning/calibration/checks/sequences.py --split dev --dynamics-mode noop  # no API
"""

from __future__ import annotations

import argparse
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from typing import Any

from common import (DEFAULT_DYNAMICS_MODEL, DEFAULT_REASONING_EFFORT, ENV_NAME, OBJECTIVES, ROOT, RUNS_ROOT,
                    cases_path, dump_json, load_json, load_yaml, stable_hash)
from predict import run_id

from fuzzy_bench.calibration.runner import check_expected_trajectory
from fuzzy_bench.runtime.env import InvalidActionError, MDPEnv
from fuzzy_bench.llm import create_llm_client

PERSONA_OBJECTIVE = {persona: objective for objective, persona in OBJECTIVES.items()}


def case_persona(case: dict[str, Any]) -> tuple[str, str]:
    tags = case.get("tags") or {}
    persona = (tags.get("pool_entry") or {}).get("persona") or tags.get("persona") or "aspiring_researcher"
    objective = tags.get("objective") or PERSONA_OBJECTIVE.get(persona, "academic_researcher")
    return persona, objective


def make_env(case: dict[str, Any], args: argparse.Namespace) -> MDPEnv:
    client = None
    if args.dynamics_mode == "llm":
        client = create_llm_client(model=args.dynamics_model, temperature=0.0, max_tokens=32768,
                                   reasoning_effort=args.dynamics_reasoning_effort)
    persona, objective = case_persona(case)
    # Contrast arms (__A/__B) share tags.pair, so they share the seed and therefore the
    # acceptance rolls; the arms then differ only by what they test.
    seed = int(stable_hash((case.get("tags") or {}).get("pair") or case["id"])[:8], 16)
    env = MDPEnv(ENV_NAME, persona=persona, utility_persona=objective, seed=seed, llm_client=client,
                 dynamics_mode=args.dynamics_mode, dynamics_model=args.dynamics_model,
                 dynamics_prompt=args.dynamics_prompt)
    env.reset()
    return env


def with_responses(action: dict[str, Any], case: dict[str, Any], state: dict[str, Any], step: int) -> tuple[dict, list]:
    """Add the case's conditional responses for this quarter whose offer exists.

    A response's `match` ({field: value} on the offer row, e.g. source_action) picks
    the first matching offer in the buffer and sets offer_idx to it; with no match
    nothing is added. Without `match`, the scripted offer_idx is used if it exists.
    """
    action = deepcopy(action)
    applied = []
    for resp in case.get("respond_if_offered") or []:
        if int(resp.get("step", -1)) != step:
            continue
        # only_if_unplaced: <outcome factor> applies the response only while that outcome is still
        # unset (no placement accepted in the path), e.g. a fallback accept of a held return offer.
        unplaced = resp.get("only_if_unplaced")
        if unplaced and float(state.get(unplaced) or 0) > 0:
            continue
        act = deepcopy(resp.get("action") or {})
        args = act.setdefault("args", {})
        buffer = state.get(args.get("buffer_name") or "pipeline_offers") or []
        match = resp.get("match") or {}
        if match:
            hits = [i for i, o in enumerate(buffer)
                    if isinstance(o, dict) and all(o.get(k) == v for k, v in match.items())]
            if not hits:
                continue
            args["offer_idx"] = hits[0]
        idx = args.get("offer_idx", 0)
        if isinstance(idx, int) and 0 <= idx < len(buffer):
            action.setdefault("structural_actions", []).append(act)
            applied.append({"offer": buffer[idx].get("source") or buffer[idx].get("offer_type"), **act})
    return action, applied


def try_step(env: MDPEnv, action: dict[str, Any]) -> tuple[Any, list[str]]:
    """One env.step; returns (step output or None, validation errors)."""
    try:
        out = env.step(deepcopy(action))
    except InvalidActionError as exc:
        return None, list(exc.errors)
    info = out[3] if isinstance(out, tuple) and len(out) > 3 else {}
    if isinstance(info, dict) and info.get("valid_action") is False:
        return None, list(info.get("errors") or info.get("validation_errors") or ["invalid action"])
    return out, []


def roll(case: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    env = make_env(case, args)
    if case.get("initial_state"):
        env.state = deepcopy(case["initial_state"])
    env.step_count = int(case.get("start_step") or 1) - 1
    env.trajectory = []
    initial = deepcopy(env.state)
    steps, trace_steps, notes = [], [], []
    for action in case["actions"]:
        q = env.step_count + 1
        before = deepcopy(env.state)
        act, applied = with_responses(action, case, before, q)
        for resp in applied:
            notes.append(f"Q{q}: {resp['args'].get('decision', 'responded')} {resp['offer']}")
        out, errors = try_step(env, act)
        if errors and act.get("structural_actions"):
            # Retry without the scripted structural actions, keeping the conditional
            # responses that matched a live offer; then without anything structural.
            conditional = [{k: v for k, v in r.items() if k != "offer"} for r in applied]
            for keep in ([conditional] if conditional else []) + [[]]:
                retry = {k: v for k, v in act.items() if k != "structural_actions"}
                if keep:
                    retry["structural_actions"] = deepcopy(keep)
                out, retry_errors = try_step(env, retry)
                if not retry_errors:
                    what = "scripted structural actions" if keep else "structural actions"
                    notes.append(f"Q{q}: {what} rejected ({errors[0]}); retried without them")
                    act, errors = retry, []
                    break
        if errors:
            notes.append(f"Q{q}: stopped, quarter rejected: {errors[0]}")
            break
        after, reward, done, info = out
        steps.append({"before": before, "action": act, "after": deepcopy(after), "reward": reward, "done": done})
        trace_steps.append({"result": {"ok": True, "type": "step", "action": act, "_gt_state": before,
                                       "_gt_next_state": deepcopy(after),
                                       "dynamics_meta": (info or {}).get("dynamics_meta") or {},
                                       "warnings": (info or {}).get("warnings") or []}})
        if done:
            break
    checks = check_expected_trajectory(case, initial, steps)
    return {"initial_state": initial, "steps": trace_steps, "notes": notes, "checks": checks,
            "final_utility": steps[-1]["reward"] if steps else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--dynamics-model", default=DEFAULT_DYNAMICS_MODEL)
    ap.add_argument("--dynamics-reasoning-effort", default=DEFAULT_REASONING_EFFORT)
    ap.add_argument("--dynamics-prompt", default="main.md")
    ap.add_argument("--dynamics-mode", choices=("llm", "noop"), default="llm")
    ap.add_argument("--run-id", help="run to attach to (default: the same id predict.py uses)")
    ap.add_argument("--only", nargs="+", help="case ids to roll")
    ap.add_argument("--max-parallel", type=int, default=4)
    args = ap.parse_args()

    cases = (load_yaml(cases_path(args.split)).get(args.split) or {}).get("trajectories") or []
    if args.only:
        cases = [c for c in cases if c["id"] in set(args.only)]
    rid = args.run_id or run_id(args.split, args.dynamics_model, args.dynamics_prompt, args.dynamics_mode,
                                args.dynamics_reasoning_effort)
    out_dir = RUNS_ROOT / "runs" / rid / "sequences"
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "index.json"
    index = load_json(index_path) if index_path.exists() else {}

    jobs = []
    for case in cases:
        key = stable_hash(case, args.dynamics_model, args.dynamics_reasoning_effort, args.dynamics_mode,
                          args.dynamics_prompt)
        if (index.get(case["id"]) or {}).get("key") == key and (out_dir / f"{case['id']}.json").exists():
            continue
        jobs.append((key, case))
    print(f"{len(cases)} scripted trajectories, {len(cases) - len(jobs)} already rolled, {len(jobs)} to run -> {out_dir}")

    lock = threading.Lock()

    def work(job: tuple[str, dict]) -> None:
        key, case = job
        persona, objective = case_persona(case)
        try:
            res = roll(case, args)
        except Exception:  # keep going; the index records the failure
            with lock:
                index[case["id"]] = {"key": key, "error": traceback.format_exc(limit=3)}
                dump_json(index, index_path)
            print(f"  {case['id']}: FAILED")
            return
        trace_path = out_dir / f"{case['id']}.json"
        dump_json({"initial_state": res["initial_state"], "steps": res["steps"], "final_utility": res["final_utility"],
                   "metadata": {"env": ENV_NAME, "persona": persona, "utility_persona": objective,
                                "agent_model": "scripted", "dynamics_model": args.dynamics_model,
                                "dynamics_prompt": args.dynamics_prompt,
                                "sequence_id": case["id"]}}, trace_path)
        passed = sum(bool(v) for v in res["checks"].values())
        with lock:
            index[case["id"]] = {
                "key": key, "id": case["id"], "trace": str(trace_path.relative_to(ROOT)), "kind": "scripted",
                "persona": persona, "objective": objective, "description": case.get("purpose", ""),
                "n_steps": len(res["steps"]), "checks": res["checks"], "checks_passed": passed,
                "checks_total": len(res["checks"]), "notes": res["notes"], "final_utility": res["final_utility"],
            }
            dump_json(index, index_path)
        print(f"  {case['id']}: {len(res['steps'])} quarters, checks {passed}/{len(res['checks'])}"
              + (f", {len(res['notes'])} note(s)" if res["notes"] else ""))

    with ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
        list(pool.map(work, jobs))
    print(f"-> {index_path}")


if __name__ == "__main__":
    main()
