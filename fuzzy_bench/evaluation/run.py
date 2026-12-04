"""One launcher for every evaluation step, in every environment.

    fuzzy-bench eval ENV plan                      # resolved settings and commands; no API calls
    fuzzy-bench eval ENV models [run_models.py options]
    fuzzy-bench eval ENV lower-bound [--cases ...] [--label L]
    fuzzy-bench eval ENV upper-bound [--cases ...] [--label L] [--budget N] [--real-names]
    fuzzy-bench eval ENV score [--label L] [--models-root DIR]

Everything environment-specific comes from environments/<env>/benchmark/manifest.yaml: the model
panel from its `run:` section (fuzzy_bench/evaluation/run_models.py); the bounds come from
environments/<env>/benchmark/bounds.yaml. Bounds write to traces/<env>_bounds/<label>/ (`lower_bound/`,
`upper_bound/`, and `run.jsonl`, one line per launch with its commit and settings).
Bounds run on the current checkout. Completed outputs are skipped on rerun.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fuzzy_bench.evaluation import run_models as RM  # noqa: E402
from fuzzy_bench.evaluation.run_models import drop_option, option  # noqa: E402

STAGES = ("plan", "models", "lower-bound", "upper-bound", "score")
LLM_AGENT_OPTIONS = ("--agent-model", "--reasoning-effort", "--agent-max-tokens",
                     "--agent-timeout", "--agent-temperature")
CODEX_DISABLED = ("browser_use", "computer_use", "apps", "multi_agent", "goals",
                  "image_generation", "plugins", "hooks", "remote_plugin", "skill_search")
REAL_NAMES = ("In free-text fields (companies, labs and advisors, collaborators, programs, venues, "
              "competitions, clubs), name real organizations and people the subject could plausibly "
              "work with or apply to, not placeholders.")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def load(env: str) -> tuple[dict, dict, dict]:
    import yaml
    roster, manifest = RM.load_config(env)
    from fuzzy_bench.runtime.loader import benchmark_path
    path = benchmark_path(env, "bounds.yaml")
    if not path.exists():
        raise SystemExit(f"{path} not found")
    return roster, manifest, yaml.safe_load(path.read_text())


def bound_cases(manifest: dict, bounds: dict, wanted: list[str]) -> list[dict]:
    run = manifest["run"]
    extra = {**run, "cases": bounds.get("extra_cases", [])}
    cases = RM.load_cases(run) + (RM.load_cases(extra) if extra["cases"] else [])
    picked = [c for c in cases if RM.case_matches(c, wanted)]
    if wanted and not picked:
        raise SystemExit(f"no case matches {wanted}; ids: {', '.join(c['id'] for c in cases)}")
    return picked


def template_model(roster: dict, name: str) -> dict:
    for model in roster["models"]:
        if name in (model["id"], model["dir"]):
            return model
    raise SystemExit(f"{name} is not in models.yaml")


def evaluated_command(env: str, manifest: dict, roster: dict, case: dict, seed: int,
                      save: Path, model_name: str) -> list[str]:
    """The model sweep's run_episode argv for this case, as fuzzy_bench/evaluation/run_models.py builds it."""
    model = template_model(roster, model_name)
    argv = RM.episode_command(env, manifest, roster["agent"], model, case, seed, save, None)
    argv[0] = sys.executable
    return argv


def bounds_root(env: str, bounds: dict, label: str) -> Path:
    return (ROOT / bounds.get("out_root", f"traces/{env}_bounds") / label).resolve()


def trace_name(manifest: dict, case: dict, seed: int) -> str:
    return manifest["run"]["trace"].format(**case, seed=seed,
                                           seed_suffix="" if seed == 0 else f"_seed{seed}")


def utility_of(path: Path) -> float | None:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if data.get("_partial"):
        return None
    if (data.get("metadata") or {}).get("dynamics_mode", "llm") != "llm":
        # A run without LLM dynamics (for example --dynamics-mode noop) is a mechanics check,
        # never a model result or a bound.
        print(f"skipping {path}: recorded without LLM dynamics", file=sys.stderr)
        return None
    value = data.get("final_utility", data.get("utility"))
    return float(value) if isinstance(value, (int, float)) else None


def git_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return out.stdout.strip()


def log_launch(root: Path, stage: str, settings: dict) -> None:
    """Append this launch (stage, time, commit, settings) to the label's run.jsonl."""
    root.mkdir(parents=True, exist_ok=True)
    record = dict(stage=stage, at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  commit=git_commit(), settings=settings)
    with (root / "run.jsonl").open("a") as log:  # one line per launch; safe for concurrent launches
        log.write(json.dumps(record) + "\n")


def child_env() -> dict:
    env = os.environ.copy()
    dotenv = ROOT / ".env"
    if dotenv.exists():
        from dotenv import dotenv_values
        env.update({k: v for k, v in dotenv_values(dotenv).items() if v is not None})
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    return env


def run_parallel(jobs: list, worker, limit: int) -> list[dict]:
    rows = []
    if not jobs:
        return rows
    with ThreadPoolExecutor(max_workers=max(1, min(limit, len(jobs)))) as pool:
        futures = [pool.submit(worker, job) for job in jobs]
        for future in as_completed(futures):
            try:
                row = future.result()
            except Exception as error:  # noqa: BLE001 - report and continue with other cases
                row = dict(error=repr(error))
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


# ---------------------------------------------------------------------------
# Lower bound
# ---------------------------------------------------------------------------

def lower_bound_jobs(env, manifest, roster, bounds, cases, seeds, root, out_dir) -> list[dict]:
    spec = bounds["lower_bound"]
    method = spec["method"]
    jobs = []
    for case in cases:
        for seed in seeds:
            name = trace_name(manifest, case, seed)
            save = out_dir / f"{name}.json"
            if method == "run_episode_agent":
                argv = evaluated_command(env, manifest, roster, case, seed, save, spec.get("template_model", "gpt-6.2-astra"))
                argv = drop_option(argv, *LLM_AGENT_OPTIONS)
                argv[argv.index("--agent") + 1] = spec["agent"]
                argv += [str(x).format(repo=str(ROOT)) for x in spec.get("extra_args", [])]
            else:
                raise SystemExit(f"lower_bound method {method!r} is not runnable here")
            jobs.append(dict(case=case["id"], seed=seed, name=name, argv=argv, save=save))
    return jobs


def stage_lower_bound(env, args) -> None:
    roster, manifest, bounds = load(env)
    spec = bounds["lower_bound"]
    if spec["method"] == "released":
        print(f"{env}: the lower bound is released only ({spec['path']}): {spec.get('note', '')}")
        return
    cases = bound_cases(manifest, bounds, args.cases)
    seeds = [int(s) for s in args.seeds] if args.seeds else list(manifest["run"].get("seeds", [0]))
    root = bounds_root(env, bounds, args.label)
    out_dir = root / "lower_bound"
    jobs = lower_bound_jobs(env, manifest, roster, bounds, cases, seeds, root, out_dir)
    if args.dry_run:
        for job in jobs:
            print(" ".join(job["argv"]))
        return
    log_launch(root, "lower-bound", dict(spec=spec, cases=[c["id"] for c in cases], seeds=seeds))
    out_dir.mkdir(parents=True, exist_ok=True)
    env_vars = dict(child_env(), PYTHONPATH=str(ROOT))

    def work(job):
        if utility_of(job["save"]) is not None:
            return dict(job=f"lower_bound/{job['name']}", status="complete (skipped)")
        log = out_dir / f"{job['name']}.log"
        with log.open("w") as fh:
            rc = subprocess.run(job["argv"], cwd=ROOT, env=env_vars, stdout=fh, stderr=subprocess.STDOUT).returncode
        return dict(job=f"lower_bound/{job['name']}", returncode=rc, utility=utility_of(job["save"]))

    rows = run_parallel(jobs, work, spec.get("max_parallel", 8))
    if any(r.get("returncode") not in (None, 0) or "error" in r for r in rows):
        raise SystemExit("some lower-bound jobs need attention")


# ---------------------------------------------------------------------------
# Upper bound
# ---------------------------------------------------------------------------

SEARCH_PROMPT = """Maximize final utility in {env}. You are an independent {model} code-reading search reference.
Read ONLY environments/{env}/**, the supplied reference_search.py/search_config.json interface, and your own data/ and notes. Do not read parent directories, other agents, old runs, git history, research documents, credentials, external sources, or other framework source. No network except the supplied simulation interface. Do not edit environment/framework/interface/config/ledger/state/trace/checkpoint files. No subagents. Write only action JSON and your own notes; generated state must come exclusively from the supplied interface.
Case {case}; persona {persona}; objective {utility}; seed{seed}; init_idx{init_idx}. You have a TOTAL budget of {budget} successful step-transitions across all branches. Each episode has {length} steps. Rewinds, forks and resets ARE ALLOWED using the commands below. Explore materially different plans/actions, not just repeated identical actions to fish for a favorable random judgment. No seed/RNG manipulation. Read environment code, plan deeply, then exploit your search budget. Complete at least one whole trajectory FIRST before spending the remaining budget on forks/resets; preserve all completed branches. Use the remaining budget for meaningful alternative actions or plans and finish improved branches; don't stop after one episode merely because it is strong. The maximum utility among all your complete branches is your result. Invalid actions may be corrected before advancement ({ceiling} attempt ceiling).{extra}
Use only this interface to run simulations; do not invoke other simulation CLI commands directly:
python reference_search.py init --session main
python reference_search.py show --session main
Write JSON {{"actions":[ACTION]}} to data/action.json, then:
python reference_search.py step --session main --action-file data/action.json
python reference_search.py status
Every successful step automatically saves a checkpoint. Rewind/fork a saved prefix into a new branch:
python reference_search.py fork --session branch2 --from-session main --at-step 10
Reset into a new branch at the same initial state:
python reference_search.py reset --session restart --from-session main
Use show/step with the new branch session name. Forking itself costs no transitions; only new successful steps consume budget. The interface preserves inherited checkpoints. Session traces are data/sessions/SESSION/trace.json; your audit ledger is data/search_ledger.json. You may read your own traces, including terminal outcomes, to optimize. The dynamics use {dynamics_model} {dynamics_effort}. Read the supplied environment code and prompts for this environment's scoring rules.
At completion report first completed utility, best completed utility, chosen branch, transitions used, alternatives tried, and strategy. Do not stop early without a complete trajectory."""


def interactive_init_args(env: str, manifest: dict, case: dict, seed: int) -> list[str]:
    dynamics, extra = manifest["dynamics"], manifest["run"].get("extra_args", [])
    args = ["--env", env, "--persona", case["persona"], "--utility", case["utility"],
            "--seed", str(seed), "--init-idx", str(case.get("init_idx", 0)),
            "--dynamics-model", dynamics["model"]]
    if option(extra, "--state-init-dir"):
        args += ["--state-init-dir", option(extra, "--state-init-dir")]
    if dynamics.get("prompt"):
        args += ["--dynamics-prompt", dynamics["prompt"]]
    if dynamics.get("reasoning_effort"):
        args += ["--dynamics-reasoning-effort", dynamics["reasoning_effort"]]
    if dynamics.get("max_tokens"):
        args += ["--dynamics-max-tokens", str(dynamics["max_tokens"])]
    return args


def code_search_agent_prompt() -> str:
    """Standing instructions for the code-reading Claude agent."""
    text = (ROOT / "fuzzy_bench" / "evaluation" / "code-ub-searcher.md").read_text()
    if text.startswith("---"):
        text = text.split("---", 2)[2]
    return text.strip()


def search_name(manifest: dict, case: dict, seed: int, search: int | None) -> str:
    """Trace name of one search; with several searches per case, each gets a `_search<k>` suffix."""
    name = trace_name(manifest, case, seed)
    return name if search is None else f"{name}_search{search}"


def prepare_code_search(env, manifest, spec, case, seed, root, settings, driver: str,
                        search: int | None = None) -> dict | None:
    """Workspace, prompt, and paths for one code-reading search. None when already done."""
    from fuzzy_bench.runtime.loader import load_environment
    name = search_name(manifest, case, seed, search)
    out_dir = root / "upper_bound"
    case_dir = out_dir / name
    best_path = out_dir / f"{name}.json"
    if utility_of(best_path) is not None:
        return None
    work = case_dir / "workspace"
    if not work.exists():
        staging = case_dir / "workspace.setup"
        if staging.exists():
            shutil.rmtree(staging)
        # The search reads and runs its own copy of the current fuzzy_bench.
        ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store")
        shutil.copytree(ROOT / "fuzzy_bench", staging / "fuzzy_bench", ignore=ignore)
        # ...and of the environment it searches (environments live outside the package).
        shutil.copytree(load_environment(env)["env_dir"], staging / "environments" / env, ignore=ignore)
        shutil.copy2(ROOT / "fuzzy_bench" / "evaluation" / "reference_search.py", staging / "reference_search.py")
        staging.rename(work)
    length = int(load_environment(env)["domain"]["episode_length"])
    config = dict(case=case["id"], episode_length=length, transition_budget=settings["budget"],
                  attempt_ceiling=settings["attempt_ceiling"],
                  init_args=interactive_init_args(env, manifest, case, seed) + ["--driver", driver])
    config_path = work / "search_config.json"
    config_tmp = config_path.with_suffix(".tmp")
    config_tmp.write_text(json.dumps(config, indent=2))
    config_tmp.replace(config_path)
    dynamics = manifest["dynamics"]
    prompt = SEARCH_PROMPT.format(
        env=env, model=spec["model"], case=case["id"], persona=case["persona"], utility=case["utility"],
        seed=seed, init_idx=case.get("init_idx", 0), budget=settings["budget"], length=length,
        ceiling=settings["attempt_ceiling"], extra=(" " + REAL_NAMES) if settings["real_names"] else "",
        dynamics_model=dynamics["model"], dynamics_effort=dynamics.get("reasoning_effort") or "")
    (case_dir / "prompt.txt").write_text(prompt)
    return dict(name=name, out_dir=out_dir, case_dir=case_dir, best_path=best_path, work=work,
                ledger_path=work / "data" / "search_ledger.json", prompt=prompt)


def finish_code_search(job: dict, rc: int) -> dict:
    ledger_path = job["ledger_path"]
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    completed = ledger.get("completed", [])
    row = dict(job=f"upper_bound/{job['name']}", returncode=rc, complete_branches=len(completed),
               transitions=ledger.get("successful_transitions"), attempts=ledger.get("step_attempts"))
    if completed:
        best, first = max(completed, key=lambda x: x["utility"]), completed[0]
        shutil.copy2(job["work"] / "data/sessions" / first["session"] / "trace.json",
                     job["out_dir"] / f"{job['name']}.first.json")
        (job["case_dir"] / "search_result.json").write_text(json.dumps(
            dict(first=first, best=best, ledger=ledger), indent=2))
        best_tmp = job["best_path"].with_suffix(".tmp")
        shutil.copy2(job["work"] / "data/sessions" / best["session"] / "trace.json", best_tmp)
        best_tmp.replace(job["best_path"])
        row.update(first=first["utility"], best=best["utility"])
    return row


def codex_search(env, manifest, spec, case, seed, root, env_vars, settings, search=None) -> dict:
    job = prepare_code_search(env, manifest, spec, case, seed, root, settings, f"codex:{spec['model']}", search)
    if job is None:
        return dict(job=f"upper_bound/{search_name(manifest, case, seed, search)}", status="complete (skipped)")
    cmd = ["codex", "exec", "--json", "--ignore-user-config", "--ignore-rules", "--ephemeral",
           "--skip-git-repo-check", "--cd", str(job["work"]),
           # Writes stay inside the workspace; network is on for the simulation's dynamics calls.
           "--sandbox", "workspace-write", "-c", "sandbox_workspace_write.network_access=true",
           "-c", 'approval_policy="never"',
           "-m", spec["model"], "-c", f'model_reasoning_effort="{spec.get("effort", "high")}"',
           "-c", 'web_search="disabled"', "--output-last-message", str(job["case_dir"] / "report.txt")]
    for feature in CODEX_DISABLED:
        cmd += ["--disable", feature]
    with (job["case_dir"] / "events.jsonl").open("w") as log:
        rc = subprocess.run(cmd, input=job["prompt"], text=True, cwd=job["work"],
                            env=dict(env_vars, PYTHONPATH=str(job["work"])),
                            stdout=log, stderr=subprocess.STDOUT).returncode
    return finish_code_search(job, rc)


def _claude_report(log_path: Path) -> str:
    text = ""
    if not log_path.exists():
        return text
    for line in log_path.read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "result" and isinstance(event.get("result"), str):
            text = event["result"]
    return text


def claude_search(env, manifest, spec, case, seed, root, env_vars, settings, search=None) -> dict:
    """One code-reading search driven by the Claude Code agent ``code-ub-searcher``."""
    job = prepare_code_search(env, manifest, spec, case, seed, root, settings, f"claude:{spec['model']}", search)
    if job is None:
        return dict(job=f"upper_bound/{search_name(manifest, case, seed, search)}", status="complete (skipped)")
    log_path = job["case_dir"] / "events.jsonl"
    cmd = ["claude", "-p", job["prompt"],
           "--append-system-prompt", code_search_agent_prompt(),
           "--model", spec["model"], "--effort", spec.get("effort", "high"),
           # Unattended: the workspace is a copy, and Bash must reach the dynamics API.
           "--permission-mode", "bypassPermissions",
           "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence",
           "--output-format", "stream-json", "--verbose",
           # Last: --tools consumes every following argument.
           "--tools", "Bash", "Read", "Grep", "Glob", "Edit", "Write"]
    with log_path.open("w") as log:
        rc = subprocess.run(cmd, cwd=job["work"], env=dict(env_vars, PYTHONPATH=str(job["work"])),
                            stdout=log, stderr=subprocess.STDOUT).returncode
    report = _claude_report(log_path)
    if report:
        (job["case_dir"] / "report.txt").write_text(report)
    return finish_code_search(job, rc)


def stage_upper_bound(env, args) -> None:
    roster, manifest, bounds = load(env)
    spec = bounds["upper_bound"]
    method = spec["method"]
    if method == "released":
        print(f"{env}: the upper bound is released only ({spec['path']}): {spec.get('note', '')}")
        return
    if args.dynamics_model:
        # Replace only the dynamics model; effort, prompt and token limits stay as in the manifest.
        manifest = dict(manifest, dynamics=dict(manifest["dynamics"], model=args.dynamics_model))
    cases = bound_cases(manifest, bounds, args.cases)
    seeds = [int(s) for s in args.seeds] if args.seeds else [0]
    root = bounds_root(env, bounds, args.label)
    settings = dict(method=method, model=spec.get("model"), effort=spec.get("effort"),
                    dynamics=manifest["dynamics"],
                    budget=args.budget or spec.get("budget"),
                    attempt_ceiling=args.attempt_ceiling or spec.get("attempt_ceiling"),
                    real_names=args.real_names or bool(spec.get("real_names")),
                    searches=int(spec.get("searches", 1)),
                    cases=[c["id"] for c in cases], seeds=seeds)
    runners = {"codex_code_search": codex_search, "claude_code_search": claude_search}
    if method in runners:
        if args.dry_run:
            print(json.dumps(settings, indent=2))
            for case in cases:
                for seed in seeds:
                    print(case["id"], "interactive init:", " ".join(interactive_init_args(env, manifest, case, seed)))
            return
        log_launch(root, "upper-bound", settings)
        (root / "upper_bound").mkdir(parents=True, exist_ok=True)
        env_vars = child_env()
        # `searches: N` runs N independent searches per case and keeps the best complete one.
        indices = [None] if settings["searches"] == 1 else list(range(settings["searches"]))
        jobs = [(case, seed, k) for case in cases for seed in seeds for k in indices]
        search = runners[method]
        rows = run_parallel(jobs, lambda job: search(env, manifest, spec, job[0], job[1], root,
                                                     env_vars, settings, job[2]), spec.get("max_parallel", 8))
        if settings["searches"] > 1:
            out_dir = root / "upper_bound"
            for case in cases:
                for seed in seeds:
                    found = [(utility_of(out_dir / f"{search_name(manifest, case, seed, k)}.json"), k) for k in indices]
                    found = [(u, k) for u, k in found if u is not None]
                    if found:
                        best = max(found, key=lambda item: item[0])[1]
                        shutil.copy2(out_dir / f"{search_name(manifest, case, seed, best)}.json",
                                     out_dir / f"{trace_name(manifest, case, seed)}.json")
        bad = [r for r in rows if "error" in r or (r.get("status") is None and (
            r.get("returncode") != 0 or not r.get("complete_branches") or r.get("transitions") != settings["budget"]))]
        if bad:
            raise SystemExit(f"{len(bad)} search(es) need attention")
    else:
        raise SystemExit(f"upper_bound method {method!r} is unknown")


# ---------------------------------------------------------------------------
# Score
# ---------------------------------------------------------------------------

def bound_utility(directory: Path, manifest: dict, case: dict, seed: int) -> float | None:
    """The bound's utility for this case: the trace for this seed, else seed 0."""
    for s in (seed, 0):
        value = utility_of(directory / f"{trace_name(manifest, case, s)}.json")
        if value is not None:
            return value
    return None


def stage_score(env, args) -> None:
    roster, manifest, bounds = load(env)
    root = bounds_root(env, bounds, args.label)
    lb_dir, ub_dir = root / "lower_bound", root / "upper_bound"
    models_root = ROOT / (args.models_root or manifest["run"].get("out_root", f"traces/{env}"))
    cases = bound_cases(manifest, bounds, args.cases) if args.cases else RM.load_cases(manifest["run"])
    seeds = [int(s) for s in args.seeds] if args.seeds else list(manifest["run"].get("seeds", [0]))
    rows, missing = [], []
    for model in roster["models"]:
        per_seed = {}
        for case in cases:
            for seed in seeds:
                u = utility_of(models_root / model["dir"] / f"{trace_name(manifest, case, seed)}.json")
                lb, ub = bound_utility(lb_dir, manifest, case, seed), bound_utility(ub_dir, manifest, case, seed)
                if u is None:
                    continue
                if lb is None or ub is None or ub == lb:
                    missing.append(case["id"])
                    continue
                per_seed.setdefault(seed, []).append(dict(raw=u, lower=lb, upper=ub, norm=(u - lb) / (ub - lb)))
        complete = {s: v for s, v in per_seed.items() if len(v) == len(cases)}
        if complete:
            raw = [statistics.mean(r["raw"] for r in v) for v in complete.values()]
            norm = [statistics.mean(r["norm"] for r in v) for v in complete.values()]
            sd = lambda xs: statistics.stdev(xs) if len(xs) > 1 else float("nan")  # noqa: E731
            rows.append(dict(model=model["dir"], seeds=len(complete), raw=statistics.mean(raw),
                             normalized=statistics.mean(norm), normalized_sd=sd(norm)))
    rows.sort(key=lambda r: -r["normalized"])
    rel = lambda path: os.path.relpath(path, ROOT)  # noqa: E731
    print(f"{env}: models {rel(models_root)}, bounds {rel(lb_dir)} / {rel(ub_dir)}")
    print(f"{'model':40s} seeds   raw    normalized")
    for r in rows:
        print(f"{r['model']:40s} {r['seeds']:>5d}  {r['raw']:.3f}  {r['normalized']:.3f} ± {r['normalized_sd']:.3f}")
    if missing:
        print(f"no lower/upper bound for: {', '.join(sorted(set(missing)))}", file=sys.stderr)
    if not args.dry_run and rows:
        root.mkdir(parents=True, exist_ok=True)
        (root / "scores.json").write_text(json.dumps(dict(models_root=str(models_root), rows=rows), indent=2))


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------

def stage_plan(env, args) -> None:
    roster, manifest, bounds = load(env)
    run = manifest["run"]
    print(f"{env}: dynamics {manifest['dynamics']}")
    print(f"model panel: {len(roster['models'])} models x {len(RM.load_cases(run))} cases x seeds {run.get('seeds', [0])} -> {run.get('out_root', f'traces/{env}')}")
    print(f"  fuzzy-bench eval {env} models")
    print(f"lower bound: {bounds['lower_bound']}")
    print(f"upper bound: {bounds['upper_bound']}")
    print(f"bound cases: {', '.join(c['id'] for c in bound_cases(manifest, bounds, []))}")
    print(f"bounds root: {os.path.relpath(bounds_root(env, bounds, args.label), ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("env", choices=RM.ENVS)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--cases", type=lambda s: [c for c in s.split(",") if c], default=[])
    parser.add_argument("--seeds", type=lambda s: [c for c in s.split(",") if c], default=[])
    parser.add_argument("--label", default="default", help="bounds run name under traces/<env>_bounds/")
    parser.add_argument("--budget", type=int, help="upper bound: successful transitions per search")
    parser.add_argument("--attempt-ceiling", type=int, help="upper bound: step attempts per search")
    parser.add_argument("--real-names", action="store_true", help="upper bound: ask for real names in free text")
    parser.add_argument("--dynamics-model", help="upper bound: replace the manifest's dynamics model")
    parser.add_argument("--models-root", help="score: model traces (default: the manifest's run.out_root)")
    parser.add_argument("--dry-run", action="store_true", help="print commands and settings; run nothing")
    parser.add_argument("--profile", help="named validation command from manifest run.profiles")
    args, rest = parser.parse_known_args()
    if args.profile:
        _, manifest, _ = load(args.env)
        spec = manifest["run"].get("profiles", {}).get(args.profile)
        if spec is None:
            parser.error(f"unknown profile {args.profile}")
        if args.stage not in ("plan", "models", "score"):
            parser.error("validation profiles use plan, models, or score")
        fields = {"python": sys.executable, "repo": str(ROOT), "env": args.env}
        command = [str(x).format(**fields) for x in spec["argv"]]
        print(json.dumps({"profile": args.profile, "command": command, "settings": spec}, indent=2), flush=True)
        if args.stage == "plan" or args.dry_run:
            return
        if rest:
            parser.error("profile options belong in the manifest")
        raise SystemExit(subprocess.run(command, cwd=ROOT, env=child_env()).returncode)
    if args.stage in ("plan", "models"):
        # An environment whose model sweep has its own protocol and roster (not models.yaml)
        # names a script as run.model_sweep; `models` runs it so every env has one sweep command.
        _, manifest, _ = load(args.env)
        sweep = manifest["run"].get("model_sweep")
        if sweep and not manifest["run"].get("cases"):
            fields = {"python": sys.executable, "repo": str(ROOT), "env": args.env}
            command = [str(x).format(**fields) for x in sweep["argv"]]
            print(json.dumps({"model_sweep": command, "note": sweep.get("note")}, indent=2), flush=True)
            if args.stage == "plan" or args.dry_run:
                return
            if rest or args.cases or args.seeds:
                parser.error(f"{args.env}'s sweep script takes its options from environment variables; see {sweep['argv'][-1]}")
            raise SystemExit(subprocess.run(command, cwd=ROOT, env=child_env()).returncode)
    if args.stage == "models":
        cmd = [sys.executable, str(ROOT / "fuzzy_bench/evaluation/run_models.py"), "--env", args.env, *rest]
        if args.cases:
            cmd += ["--cases", ",".join(args.cases)]
        if args.seeds:
            cmd += ["--seeds", ",".join(args.seeds)]
        if args.dry_run:
            cmd += ["--list"]
        raise SystemExit(subprocess.run(cmd, cwd=ROOT).returncode)
    if rest:
        parser.error(f"unrecognized arguments: {' '.join(rest)}")
    if args.stage != "plan" and not {"lower_bound", "upper_bound"} <= set(load(args.env)[2] or {}):
        raise SystemExit(f"{args.env} has no lower/upper bound (environments/{args.env}/benchmark/bounds.yaml is empty), "
                         f"so it has no {args.stage} stage; see environments/{args.env}/README.md")
    {"plan": stage_plan, "lower-bound": stage_lower_bound, "upper-bound": stage_upper_bound,
     "score": stage_score}[args.stage](args.env, args)


if __name__ == "__main__":
    main()
