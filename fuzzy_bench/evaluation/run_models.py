"""Run the model sweep for one environment.

    python fuzzy_bench/evaluation/run_models.py --env career_planning
    python fuzzy_bench/evaluation/run_models.py --env startup --models claude-opus-5-5 --cases ai_research_frenzy
    python fuzzy_bench/evaluation/run_models.py --env nfl_head_coach --list      # resolved settings, no runs
    python fuzzy_bench/evaluation/run_models.py --env startup --audit            # settings found in existing traces

The model roster and agent settings (each model's frozen effort, token
limit) come from models.yaml and are the same for every environment. Cases, seeds, the
dynamics model and trace names come from the `run:` section of
environments/<env>/benchmark/manifest.yaml.

A complete trace whose recorded settings match is skipped. Partial traces
require --resume; traces with other settings are left alone (choose another
--out-root). --repetitions creates independent output paths without changing
the environment seed.

The environment variables used by the former per-environment scripts still
work: MODEL_FILTER, CASE_FILTER, SEED_FILTER, OUT_ROOT, MAX_PARALLEL,
MAX_STEPS.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import re
import uuid
from itertools import product
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fuzzy_bench.runtime.loader import benchmark_path, list_environments  # noqa: E402
from fuzzy_bench.llm.client import EFFORT_LEVELS  # noqa: E402



def run_envs(*keys: str) -> tuple[str, ...]:
    """Environments whose environments/<env>/benchmark/manifest.yaml has a `run:` section holding every key."""
    envs = []
    for env in list_environments():
        path = benchmark_path(env, "manifest.yaml")
        run = (yaml.safe_load(path.read_text()) or {}).get("run") if path.exists() else None
        if isinstance(run, dict) and all(k in run for k in keys):
            envs.append(env)
    return tuple(envs)


ENVS = run_envs()

# Trace metadata that must match before a trace is skipped or resumed.
SETTINGS = ("agent_model", "reasoning_effort", "agent_max_tokens",
            "dynamics_model", "dynamics_reasoning_effort")


def _split(value: str | None) -> list[str]:
    return [v for v in (value or "").split(",") if v]


def load_config(env: str) -> tuple[dict, dict]:
    roster = yaml.safe_load((ROOT / "models.yaml").read_text())
    manifest = yaml.safe_load(benchmark_path(env, "manifest.yaml").read_text())
    if "run" not in manifest:
        raise SystemExit(f"environments/{env}/benchmark/manifest.yaml has no run: section")
    return roster, manifest


def load_cases(run: dict) -> list[dict]:
    defaults = run.get("case_defaults", {})
    cases = []
    for case in run["cases"]:
        case = {**defaults, **case}
        case = {k: (v.format(**case) if isinstance(v, str) else v) for k, v in case.items()}
        cases.append(case)
    return cases


def case_matches(case: dict, wanted: list[str]) -> bool:
    if not wanted:
        return True
    names = {case["id"], case.get("utility"), case.get("persona")}
    return bool(names & set(wanted))


def option(argv: list[str], name: str) -> str | None:
    return argv[argv.index(name) + 1] if name in argv else None


def drop_option(argv: list[str], *names: str) -> list[str]:
    out, skip = [], False
    for arg in argv:
        if skip:
            skip = False
        elif arg in names:
            skip = True
        else:
            out.append(arg)
    return out


def trace_path(out_root: Path, model: dict, run: dict, case: dict, seed: int,
               repetition: str = "default") -> Path:
    name = run["trace"].format(
        **case, seed=seed, seed_suffix="" if seed == 0 else f"_seed{seed}")
    base = out_root if repetition == "default" else out_root / f"repeat-{repetition}"
    return base / model["dir"] / f"{name}.json"


def episode_command(env: str, manifest: dict, agent: dict, model: dict, case: dict,
                    seed: int, trace: Path, max_steps: str | None) -> list[str]:
    run, dynamics = manifest["run"], manifest["dynamics"]
    command = [
        "python", "-u", "-m", "fuzzy_bench.cli.run_episode",
        "--env", env,
        "--persona", case["persona"], "--utility", case["utility"],
        "--init-idx", str(case.get("init_idx", 0)), "--seed", str(seed),
        "--agent", run.get("agent", "llm_policy"), "--agent-model", model["id"],
        "--reasoning-effort", model["effort"],
        "--agent-max-tokens", str(agent["max_tokens"]),
        "--agent-timeout", str(agent["timeout_s"]),
        "--agent-temperature", str(agent["temperature"]),
        "--dynamics-model", dynamics["model"], "--temperature", "0",
    ]
    if dynamics.get("prompt"):
        command += ["--dynamics-prompt", dynamics["prompt"]]
    if dynamics.get("reasoning_effort"):
        command += ["--dynamics-reasoning-effort", dynamics["reasoning_effort"]]
    if dynamics.get("max_tokens"):
        command += ["--dynamics-max-tokens", str(dynamics["max_tokens"])]
    steps = max_steps or run.get("max_steps")
    if steps:
        command += ["--max-steps", str(steps)]
    command += list(run.get("extra_args", []))
    command += ["--save", str(trace)]
    return command


def expected_settings(manifest: dict, agent: dict, model: dict) -> dict:
    dynamics = manifest["dynamics"]
    return {"agent_model": model["id"], "reasoning_effort": model["effort"],
            "agent_max_tokens": agent["max_tokens"],
            "dynamics_model": dynamics["model"],
            "dynamics_reasoning_effort": dynamics.get("reasoning_effort")}


def trace_status(trace: Path, expected: dict) -> tuple[str, str]:
    """('new'|'complete'|'partial'|'mismatch'|'unreadable', detail)."""
    if not trace.exists():
        return "new", ""
    try:
        data = json.loads(trace.read_text())
        if not isinstance(data, dict) or not isinstance(data.get("metadata"), dict):
            raise ValueError("trace metadata must be an object")
    except (OSError, ValueError) as exc:
        return "unreadable", str(exc)
    meta = data["metadata"]
    diffs = [f"{k}: trace={meta.get(k)!r} run={v!r}"
             for k, v in expected.items() if meta.get(k) != v]
    if diffs:
        return "mismatch", "; ".join(diffs)
    if data.get("_partial") or data.get("final_utility") is None:
        return "partial", ""
    return "complete", ""


def build_jobs(env: str, args) -> tuple[list[dict], dict, dict]:
    roster, manifest = load_config(env)
    if getattr(args, "dynamics_model", None):
        manifest["dynamics"]["model"] = args.dynamics_model
    if getattr(args, "dynamics_effort", None):
        manifest["dynamics"]["reasoning_effort"] = args.dynamics_effort
    run = manifest["run"]
    agent = roster["agent"]
    available_models = roster["models"]
    if args.models:
        available_models = [*available_models, *roster.get("opt_in_models", [])]
    models = [{**m, "effort": args.effort or m["effort"]} for m in available_models
              if not args.models or {m["id"], m["dir"]} & set(args.models)]
    unknown = set(args.models) - {n for m in available_models for n in (m["id"], m["dir"])}
    if unknown:
        raise SystemExit(f"not in models.yaml: {', '.join(sorted(unknown))}")
    cases = [c for c in load_cases(run) if case_matches(c, args.cases)]
    if args.cases and not cases:
        raise SystemExit(f"no case matches {args.cases}")
    seeds = [int(s) for s in args.seeds] if args.seeds else list(run.get("seeds", [0]))
    repetitions = getattr(args, "repetitions", None) or ["default"]
    if len(seeds) != len(set(seeds)) or len(repetitions) != len(set(repetitions)):
        raise SystemExit("duplicate seeds/repetitions would overwrite run outputs")
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", r) for r in repetitions):
        raise SystemExit("repetition IDs must contain only letters, numbers, _ or -")
    out_root = Path(args.out_root or run.get("out_root", f"traces/{env}"))
    jobs = []
    for repetition, model, seed, case in product(repetitions, models, seeds, cases):
        trace = trace_path(out_root, model, run, case, seed, repetition)
        command = episode_command(env, manifest, agent, model, case, seed, trace, args.max_steps)
        jobs.append({
            "model": model, "case": case, "seed": seed, "trace": trace,
            "command": command, "resume": getattr(args, "resume", False),
            "expected": expected_settings(manifest, agent, model),
        })
    if not jobs:
        raise SystemExit("no evaluation jobs selected")
    if len({j["trace"].resolve() for j in jobs}) != len(jobs):
        raise SystemExit("duplicate output paths in the requested sweep")
    return jobs, manifest, agent


def run_job(job: dict, lock: threading.Lock, problems: list[str]) -> None:
    """An exclusive lock prevents simultaneous sweeps from sharing a trace."""
    job["trace"].parent.mkdir(parents=True, exist_ok=True)
    lock_path = job["trace"].with_suffix(".lock")
    with lock_path.open("x") as handle:
        handle.write(str(os.getpid()))
    try:
        _run_job(job, lock, problems)
    finally:
        lock_path.unlink()


def _run_job(job: dict, lock: threading.Lock, problems: list[str]) -> None:
    label = f"{job['model']['dir']}/{job['trace'].stem}"
    status, detail = trace_status(job["trace"], job["expected"])
    if status == "complete":
        print(f"skip {label} (complete)", flush=True)
        return
    if status in ("mismatch", "unreadable"):
        with lock:
            problems.append(f"{status} {job['trace']}: {detail}")
        print(f"LEFT ALONE {label}: {status} ({detail})", flush=True)
        return
    command = list(job["command"])
    if status == "partial":
        if not job.get("resume"):
            with lock:
                problems.append(f"partial {label}: explicit --resume required; no extra attempt made")
            return
        if job["trace"].exists():
            command += ["--resume-trace", str(job["trace"])]
    command[0] = sys.executable
    job["trace"].parent.mkdir(parents=True, exist_ok=True)
    print(f"run  {label}{' (resume)' if status == 'partial' else ''}", flush=True)
    log_path = job["trace"].with_suffix(f".attempt-{uuid.uuid4().hex}.log")
    with log_path.open("x") as log:
        code = subprocess.call(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if code != 0:
        with lock:
            problems.append(f"exit {code} {label}: see {log_path}")
        return
    status, detail = trace_status(job["trace"], job["expected"])
    if status != "complete":
        with lock:
            problems.append(f"{status} after process exit 0: {label}: {detail}; see {log_path}")


def openrouter_effort_problems(models: list[dict]) -> list[str]:
    """Models sent an effort OpenRouter does not list for them.

    OpenRouter may silently map an unsupported effort to another level (GLM
    5.3 takes only low/high/max), so a sweep must not start with one.
    """
    routed = [m for m in models if m["id"].startswith("openrouter/")]
    if not routed:
        return []
    import urllib.request
    try:
        with urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=30) as resp:
            catalog = {m["id"]: m for m in json.load(resp)["data"]}
    except Exception as exc:  # noqa: BLE001
        return [f"could not read OpenRouter model metadata: {exc}"]
    problems = []
    for model in routed:
        meta = catalog.get(model["id"].removeprefix("openrouter/"))
        if meta is None:
            problems.append(f"{model['id']}: not in the OpenRouter catalog")
            continue
        supported = (meta.get("reasoning") or {}).get("supported_efforts") or []
        if model["effort"] != "default" and model["effort"] not in supported:
            problems.append(f"{model['id']}: effort {model['effort']!r} not in "
                            f"supported_efforts {supported}")
    return problems


def list_plan(jobs: list[dict], manifest: dict, agent: dict) -> None:
    from fuzzy_bench.llm import create_llm_client
    from fuzzy_bench.llm.client import provider_effort
    dyn = manifest["dynamics"]
    print(f"dynamics: {dyn['model']} effort={dyn.get('reasoning_effort') or 'provider default'}"
          f" prompt={dyn.get('prompt') or 'env default'}")
    print(f"agent: max_tokens={agent['max_tokens']} temperature={agent['temperature']}")
    seen = {}
    for job in jobs:
        seen.setdefault(job["model"]["id"], (job["model"], Counter()))[1][trace_status(
            job["trace"], job["expected"])[0]] += 1
    for model_id, (model, counts) in seen.items():
        provider = create_llm_client(model=model_id).cfg.provider
        sent = provider_effort(provider, model["effort"]) or "provider default"
        print(f"  {model_id:44s} {provider:10s} effort={model['effort']:8s} sends {sent:16s} "
              + " ".join(f"{k}={v}" for k, v in sorted(counts.items())))


def audit(out_root: Path) -> int:
    """Group every trace under out_root by its recorded settings."""
    groups: dict[tuple, list[str]] = {}
    for trace in sorted(out_root.rglob("*.json")):
        try:
            meta = json.loads(trace.read_text()).get("metadata") or {}
        except (OSError, json.JSONDecodeError, AttributeError):
            continue
        key = tuple((k, meta.get(k)) for k in SETTINGS if k != "agent_model") + (
            ("state_init_dir", meta.get("state_init_dir")),
            ("episode_length", meta.get("episode_length")),)
        groups.setdefault(key, []).append(f"{trace.parent.name}/{trace.stem}")
    for key, traces in groups.items():
        print(", ".join(f"{k}={v}" for k, v in key))
        dirs = Counter(t.split("/")[0] for t in traces)
        print("   " + ", ".join(f"{d} ({n})" for d, n in sorted(dirs.items())))
    if len(groups) > 1:
        print(f"{len(groups)} different settings under {out_root}")
    return 1 if len(groups) > 1 else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--env", required=True, choices=ENVS)
    parser.add_argument("--models", default=os.environ.get("MODEL_FILTER"),
                        help="comma-separated model ids or trace dirs")
    parser.add_argument("--cases", default=os.environ.get("CASE_FILTER"),
                        help="comma-separated case ids, utilities or personas")
    parser.add_argument("--seeds", default=os.environ.get("SEED_FILTER"),
                        help="comma-separated seeds (default: the manifest's)")
    parser.add_argument("--effort", choices=EFFORT_LEVELS,
                        help="one effort for every model, overriding models.yaml "
                             "(ablations only; use a separate --out-root)")
    parser.add_argument("--dynamics-model",
                        help="dynamics model overriding the manifest's "
                             "(ablations only; use a separate --out-root)")
    parser.add_argument("--dynamics-effort", choices=EFFORT_LEVELS,
                        help="dynamics reasoning effort overriding the manifest's")
    parser.add_argument("--out-root", default=os.environ.get("OUT_ROOT") or None)
    parser.add_argument("--repetitions", default="default", help="comma-separated repeat IDs; environment seeds stay unchanged")
    parser.add_argument("--resume", action="store_true", help="explicitly permit another attempt on matching partial runs")
    parser.add_argument("--max-steps", default=os.environ.get("MAX_STEPS") or None)
    parser.add_argument("--max-parallel", type=int,
                        default=int(os.environ.get("MAX_PARALLEL") or 0) or None)
    parser.add_argument("--list", action="store_true", help="print resolved settings only")
    parser.add_argument("--audit", action="store_true",
                        help="group existing traces under the output root by settings")
    args = parser.parse_args()
    args.models, args.cases, args.seeds = (
        _split(args.models), _split(args.cases), _split(args.seeds))
    args.repetitions = _split(args.repetitions)

    os.chdir(ROOT)
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    os.environ["PYTHONPATH"] = str(ROOT) + (
        os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")

    jobs, manifest, agent = build_jobs(args.env, args)
    if args.audit:
        sys.exit(audit(Path(args.out_root or manifest["run"].get(
            "out_root", f"traces/{args.env}"))))
    models = list({j["model"]["id"]: j["model"] for j in jobs}.values())
    effort_problems = openrouter_effort_problems(models)
    if args.list:
        list_plan(jobs, manifest, agent)
        for line in effort_problems:
            print(f"EFFORT PROBLEM {line}")
        return
    if effort_problems:
        raise SystemExit("refusing to run:\n  " + "\n  ".join(effort_problems))

    workers = args.max_parallel or manifest["run"].get("max_parallel", 4)
    lock, problems = threading.Lock(), []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [(job, pool.submit(run_job, job, lock, problems)) for job in jobs]
        for job, future in futures:
            try:
                future.result()
            except Exception as exc:
                problems.append(f"worker exception {job['trace']}: {type(exc).__name__}: {exc}")
    for line in problems:
        print(line)
    print(f"{args.env}: {len(jobs)} runs, {len(problems)} problems")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
