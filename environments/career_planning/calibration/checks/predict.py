#!/usr/bin/env python3
"""Run the current dynamics prompt on every single-step case in the bank.

For each case (state, action, quarter) in the split's case file (dynamics_cases_<split>.yaml), a throwaway env is
placed at that quarter and stepped once with the LLM dynamics. The output
records the predicted next state, the factor deltas the judges rate, the
dynamics model's reasoning, and any validation error.

This is the cheap part of the tuning loop: rerun it after every prompt edit.

Predictions go to traces/career_planning_calibration/runs/<run_id>/predictions.json.
The run id defaults to <split>_core__<dynamics model>-<effort>__<prompt name>; an
interrupted run resumes where it stopped. Pass --run-id to start a separate run
(for example after editing the prompt).

Usage:
  set -a && source .env && set +a
  PYTHONPATH=. python environments/career_planning/calibration/checks/predict.py --split dev
  PYTHONPATH=. python environments/career_planning/calibration/checks/predict.py --split dev --dynamics-mode noop  # no API
"""

from __future__ import annotations

import argparse
import datetime as dt
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any

from common import (DEFAULT_DYNAMICS_MODEL, DEFAULT_REASONING_EFFORT, ENV_NAME, RUNS_ROOT, SINGLE_STEP_KINDS,
                    cases_path, compute_deltas, dump_json, load_json, load_yaml, outcome_factors, stable_hash)

from fuzzy_bench.calibration import CalibrationSuite
from fuzzy_bench.runtime.env import InvalidActionError, MDPEnv
from fuzzy_bench.llm import create_llm_client


def run_id(split: str, model: str, prompt: str, mode: str, effort: str | None = DEFAULT_REASONING_EFFORT) -> str:
    tag = (f"{model}-{effort}" if effort else model) if mode == "llm" else mode
    return f"{split}_core__{tag}__{Path(prompt).stem}"


def make_env(args: argparse.Namespace) -> MDPEnv:
    client = None
    if args.dynamics_mode == "llm":
        client = create_llm_client(model=args.dynamics_model, temperature=0.0, max_tokens=32768,
                                   reasoning_effort=args.dynamics_reasoning_effort)
    # Persona and utility only affect reward, which the review does not use.
    return MDPEnv(ENV_NAME, persona="aspiring_researcher", utility_persona="academic_researcher",
                  llm_client=client, dynamics_mode=args.dynamics_mode,
                  dynamics_model=args.dynamics_model, dynamics_prompt=args.dynamics_prompt)


def model_transition_from_phases(records: list[dict[str, Any]], phase_names: list[str]) -> dict[str, Any] | None:
    """The model's own transition: the before/after states of the step's one LLM phase
    (from `info["phases"]`), not mutable references in the LLM call log.

    A single boundary cannot represent several separated LLM phases without
    including intermediate engine changes. Leave those unattributed for now.
    """
    phases = [p for p in records or [] if p.get("name") in phase_names]
    if len(phases) != 1:
        return None
    phase = phases[0]
    if not isinstance(phase.get("before"), dict) or not isinstance(phase.get("after"), dict):
        return None
    return {"before": deepcopy(phase["before"]), "after": deepcopy(phase["after"])}


def predict_case(case: dict[str, Any], kind: str, args: argparse.Namespace, skip: set[str]) -> dict[str, Any]:
    env = make_env(args)
    env.reset()
    env.state = deepcopy(case["state"])
    env.step_count = int(case["step"]) - 1
    row = {"id": case["id"], "kind": kind, "step": case["step"], "tags": case.get("tags") or {},
           "before": case["state"], "action": case["action"], "after": None, "deltas": {},
           "dynamics_reasoning": "", "validation_error": None, "error": None}
    try:
        after, _, _, info = env.step(deepcopy(case["action"]))
    except InvalidActionError as exc:
        row["validation_error"] = "; ".join(exc.errors)
        return row
    except Exception:  # keep going; the report lists failed cases
        row["error"] = traceback.format_exc(limit=3)
        return row
    if info.get("valid_action") is False:
        row["validation_error"] = "; ".join(info.get("errors") or info.get("validation_errors") or ["invalid action"])
        return row
    log = getattr(getattr(env, "dynamics", None), "call_log", None) or []
    row["after"] = after
    row["deltas"] = compute_deltas(case["state"], after, skip)
    row["dynamics_reasoning"] = (log[-1].get("reasoning") or "") if log else ""
    row["dynamics_meta"] = info.get("dynamics_meta") or {}
    if args.dynamics_mode == "llm":
        phases = list(env.phases)
        names = [p.name for p in phases if p.type.value == "llm"] if phases else ["dynamics"]
        stage = model_transition_from_phases(info.get("phases") or [], names)
        if stage is not None:
            row["model_transition"] = stage
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--kinds", nargs="+", default=list(SINGLE_STEP_KINDS))
    ap.add_argument("--dynamics-model", default=DEFAULT_DYNAMICS_MODEL)
    ap.add_argument("--dynamics-reasoning-effort", default=DEFAULT_REASONING_EFFORT)
    ap.add_argument("--dynamics-prompt", default="main.md")
    ap.add_argument("--dynamics-mode", choices=("llm", "noop"), default="llm")
    ap.add_argument("--run-id", help="override the default run id")
    ap.add_argument("--limit", type=int, help="first N cases per kind (smoke test)")
    ap.add_argument("--max-parallel", type=int, default=8)
    args = ap.parse_args()

    suite = CalibrationSuite.from_path(cases_path(args.split), split=args.split)
    if suite.issues:
        raise SystemExit("\n".join(str(i) for i in suite.issues))
    rid = args.run_id or run_id(args.split, args.dynamics_model, args.dynamics_prompt, args.dynamics_mode,
                                args.dynamics_reasoning_effort)
    out = RUNS_ROOT / "runs" / rid / "predictions.json"
    jobs = []
    for kind in args.kinds:
        for case in suite.cases(kind)[: args.limit]:
            # Case id first: two cases may share state, action, and step (contrast arms). The None
            # keeps keys (and the judge labels cached under them) compatible with earlier runs.
            key = stable_hash(case["id"], case["state"], case["action"], case["step"], None, args.dynamics_model,
                              args.dynamics_reasoning_effort, args.dynamics_prompt)
            jobs.append((key, kind, case))

    done: dict[str, dict] = {}
    if out.exists():
        done = {r["key"]: r for r in load_json(out)["predictions"] if not r.get("error")}
    todo = [j for j in jobs if j[0] not in done]
    print(f"{len(jobs)} cases, {len(jobs) - len(todo)} already predicted, {len(todo)} to run -> {out}")

    skip = outcome_factors()
    lock = threading.Lock()
    meta = {"split": args.split, "dynamics_model": args.dynamics_model,
            "dynamics_reasoning_effort": args.dynamics_reasoning_effort,
            "dynamics_prompt": args.dynamics_prompt, "dynamics_mode": args.dynamics_mode}
    # Expectations are versioned with predictions, so later bank edits cannot
    # silently change what an old run is reported against.
    dump_json(load_yaml(cases_path(args.split)), out.parent / "bank_snapshot.json")

    def save() -> None:
        rows = [done[k] for k, _, _ in jobs if k in done]
        dump_json({"metadata": {**meta, "updated_at": dt.datetime.now().isoformat(timespec="seconds")},
                   "predictions": rows}, out)

    def work(job: tuple[str, str, dict]) -> None:
        key, kind, case = job
        row = {"key": key, **predict_case(case, kind, args, skip)}
        with lock:
            done[key] = row
            if len(done) % 10 == 0:
                save()

    with ThreadPoolExecutor(args.max_parallel) as pool:
        list(pool.map(work, todo))
    save()
    rows = [done[k] for k, _, _ in jobs if k in done]
    bad = sum(bool(r.get("error") or r.get("validation_error")) for r in rows)
    print(f"saved {len(rows)} predictions ({bad} invalid or failed)")


if __name__ == "__main__":
    main()
