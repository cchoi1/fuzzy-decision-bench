"""The `fuzzy-bench` command.

    fuzzy-bench eval <env> <stage> [options]    benchmark launcher (fuzzy_bench.evaluation.run)
    fuzzy-bench episode [options]               run one episode (fuzzy_bench.cli.run_episode)
    fuzzy-bench build scaffold|validate NAME    start or check an environment (fuzzy_bench.cli.build)
    fuzzy-bench calibrate --env NAME [options]  authored dynamics calibration cases
    fuzzy-bench viz [PATH]                      serve the trajectory viewer
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

COMMANDS = {
    "eval": ("fuzzy_bench.evaluation.run", "benchmark launcher: plan, models, lower-bound, upper-bound, score"),
    "episode": ("fuzzy_bench.cli.run_episode", "run one episode of an environment"),
    "build": ("fuzzy_bench.cli.build", "scaffold or validate an environment"),
    "calibrate": (None, "run authored dynamics calibration cases"),
    "viz": ("fuzzy_bench.cli.viz", "index trajectories and serve the viewer"),
}

_CALIBRATE_HELP = "Run authored dynamics cases with optional LLM judges and human review."


def _models(values: list[str] | None) -> list[str]:
    return [item.strip() for value in values or [] for item in value.split(",") if item.strip()]


def _human_queue(result: dict) -> dict:
    return {
        "instructions": (
            "Review the full transition or trajectory. Set verdict to pass, minor, or major; "
            "describe causal, magnitude, missing-factor, or spurious-factor problems."
        ),
        "cases": [
            {
                "id": case.get("id"),
                "kind": case.get("kind"),
                "purpose": case.get("purpose", ""),
                "artifact": case,
                "human_review": {"verdict": "", "issues": [], "rationale": ""},
            }
            for case in result.get("cases", [])
        ],
    }


def calibrate() -> None:
    """``fuzzy-bench calibrate``. Imports the engine only when this command runs."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    from fuzzy_bench.calibration import (
        CalibrationSuite,
        judge_calibration_result,
        render_markdown_report,
        run_calibration_suite,
    )
    from fuzzy_bench.runtime.env import MDPEnv
    from fuzzy_bench.runtime.loader import load_environment
    from fuzzy_bench.llm import create_llm_client

    parser = argparse.ArgumentParser(description=_CALIBRATE_HELP, allow_abbrev=False)
    parser.add_argument("--env", required=True)
    parser.add_argument("--cases")
    parser.add_argument("--split", choices=("all", "dev", "heldout"), default="all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--persona", help="starting-state persona (default: the bank's first key)")
    parser.add_argument("--utility", help="utility persona (default: the first in utility.yaml)")
    parser.add_argument("--init-idx", type=int,
                        help="bank index for cases without their own state (default: the persona's first "
                             "dev index in state_init/manifest.json, else a seeded random index)")
    parser.add_argument("--dynamics-mode", default="llm")
    parser.add_argument("--dynamics-model", help="default: the environment's benchmark manifest, else gpt-6.1-sol")
    parser.add_argument("--dynamics-reasoning-effort", help="default: the environment's benchmark manifest, else medium")
    parser.add_argument("--dynamics-prompt", help="override the environment's dynamics prompt (default: its own)")
    parser.add_argument("--judge-model", action="append")
    parser.add_argument("--save", required=True)
    parser.add_argument("--report")
    parser.add_argument("--human-review")
    args = parser.parse_args()

    env_cfg = load_environment(args.env, dynamics_prompt=args.dynamics_prompt)
    from fuzzy_bench.runtime.loader import manifest_dynamics
    _dynamics = manifest_dynamics(args.env)
    args.dynamics_model = args.dynamics_model or _dynamics["model"]
    args.dynamics_reasoning_effort = args.dynamics_reasoning_effort or _dynamics["reasoning_effort"]
    from fuzzy_bench.cli.build import default_personas

    default_persona, default_utility = default_personas(env_cfg)
    persona = args.persona or default_persona
    utility = args.utility or default_utility
    init_idx = args.init_idx
    if init_idx is None:
        manifest_path = Path(env_cfg["env_dir"]) / "state_init" / "manifest.json"
        if manifest_path.exists():
            dev = (json.loads(manifest_path.read_text()).get("splits") or {}).get("dev") or []
            if dev:
                init_idx = int(dev[0])
    dynamics_client = None
    if args.dynamics_mode == "llm":
        dynamics_client = create_llm_client(
            model=args.dynamics_model,
            temperature=0.0,
            max_tokens=32768,
            reasoning_effort=args.dynamics_reasoning_effort,
        )
    cases_path = Path(args.cases) if args.cases else Path(env_cfg["env_dir"]) / "eval_cases.yaml"
    suite = CalibrationSuite.from_path(cases_path, split=args.split)
    for item in suite.issues:
        if not item.is_error:
            print(f"warning: {cases_path.name}: {item}", file=sys.stderr)
    result = run_calibration_suite(
        lambda: MDPEnv(
            args.env,
            persona=persona,
            utility_persona=utility,
            seed=args.seed,
            init_idx=init_idx,
            llm_client=dynamics_client,
            dynamics_mode=args.dynamics_mode,
            dynamics_model=args.dynamics_model,
            dynamics_prompt=args.dynamics_prompt,
        ),
        suite,
    )
    judges = _models(args.judge_model)
    if judges:
        result = judge_calibration_result(result, models=judges, state_cfg=env_cfg["state"])

    output = Path(args.save)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, default=str) + "\n")
    if args.report:
        report = Path(args.report)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(render_markdown_report(result))
    if args.human_review:
        queue = Path(args.human_review)
        queue.parent.mkdir(parents=True, exist_ok=True)
        queue.write_text(json.dumps(_human_queue(result), indent=2, default=str) + "\n")
    from fuzzy_bench.calibration.report import summarize_calibration
    summary = summarize_calibration(result)
    line = (f"{args.env}: {summary['total']} cases ({args.split}, {persona} index "
            f"{'random' if init_idx is None else init_idx}), {summary['failed_checks']} failed authored checks, "
            f"{summary['failed_preflight']} failed preflight")
    if summary["judged"]:
        line += f", {summary['judge_failed']}/{summary['judged']} judge failures"
    print(line + f"\nwrote {output}" + (f" and {args.report}" if args.report else ""))


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print(__doc__.strip())
        for name, (_, about) in COMMANDS.items():
            print(f"  {name:10s} {about}")
        raise SystemExit(0 if argv and argv[0] in ("-h", "--help") else 2)
    sys.argv = [f"fuzzy-bench {argv[0]}", *argv[1:]]
    if argv[0] == "calibrate":
        calibrate()
        return
    module_name, _ = COMMANDS[argv[0]]
    module = __import__(module_name, fromlist=["main"])
    module.main()


if __name__ == "__main__":
    main()
