#!/usr/bin/env python3
"""Run the canonical YC-Bench policy interface against LLM dynamics."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

from fuzzy_bench.runtime.env import MDPEnv
from fuzzy_bench.runtime.loader import import_env_module
from fuzzy_bench.llm import create_llm_client

YCBenchCanonicalAgent = import_env_module("yc_bench", "harness.agent").YCBenchCanonicalAgent
_cli = import_env_module("yc_bench", "harness.cli")
YCBenchCommandExecutor, snapshot_for_prompt = _cli.YCBenchCommandExecutor, _cli.snapshot_for_prompt
build_turn_context = import_env_module("yc_bench", "harness.prompt").build_turn_context


def main() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-model", required=True)
    parser.add_argument("--dynamics-model", default="gpt-5.5")
    parser.add_argument("--dynamics-reasoning-effort", default="medium")
    parser.add_argument("--seed", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--stop-sim-day", type=float, default=90.0)
    parser.add_argument("--max-turns", type=int, default=300)
    parser.add_argument("--save", required=True)
    args = parser.parse_args()

    dynamics_client = create_llm_client(
        model=args.dynamics_model,
        temperature=0.0,
        max_tokens=32768,
        reasoning_effort=args.dynamics_reasoning_effort,
    )
    env = MDPEnv(
        "yc_bench",
        seed=args.seed,
        init_idx=args.seed - 1,
        llm_client=dynamics_client,
        dynamics_mode="llm",
        dynamics_model=args.dynamics_model,
        dynamics_prompt="main.md",
    )
    initial_state = deepcopy(env.reset())
    agent = YCBenchCanonicalAgent(
        create_llm_client(model=args.agent_model, temperature=0.0, max_tokens=32768),
        model=args.agent_model,
        temperature=0.0,
    )
    agent.on_episode_start(initial_state, env)
    executor = YCBenchCommandExecutor(env)
    turns = []

    for turn in range(1, args.max_turns + 1):
        snapshot = snapshot_for_prompt(env.state)
        if snapshot["bankrupt"] or float(env.state.get("sim_day", 0)) >= args.stop_sim_day:
            break
        user_input = build_turn_context(
            turn_number=turn,
            last_wake_events=env.state.get("last_events") or [],
            **snapshot,
        )
        before = deepcopy(env.state)
        result = agent.run_turn(
            user_input=user_input,
            scratchpad=env.state.get("scratchpad") or None,
            command_executor=executor,
        )
        turns.append({
            "turn": turn,
            "before": before,
            "tool_calls": result["tool_calls"],
            "after": deepcopy(env.state),
            "prompt_tokens": result["prompt_tokens"],
            "completion_tokens": result["completion_tokens"],
        })

    trace = {
        "metadata": {
            "environment": "yc_bench",
            "agent_model": args.agent_model,
            "dynamics_model": args.dynamics_model,
            "dynamics_prompt": "main.md",
            "dynamics_reasoning_effort": args.dynamics_reasoning_effort,
            "seed": args.seed,
            "init_idx": args.seed - 1,
            "stop_sim_day": args.stop_sim_day,
        },
        "initial_state": initial_state,
        "turns": turns,
        "final_state": deepcopy(env.state),
        "token_usage": {
            "agent_input": agent.total_input_tokens,
            "agent_output": agent.total_output_tokens,
        },
    }
    output = Path(args.save)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(trace, indent=2, default=str) + "\n")
    print(f"{args.agent_model} seed={args.seed}: day={env.state.get('sim_day')} funds={env.state.get('funds_cents')}")


if __name__ == "__main__":
    main()
