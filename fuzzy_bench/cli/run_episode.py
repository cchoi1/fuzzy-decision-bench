#!/usr/bin/env python3
"""Run one episode of any environment and write a reproducible JSON trace.

With `--dynamics-mode noop` and `--agent scripted_reference` an episode makes no API calls."""

from __future__ import annotations

import argparse
import inspect
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from fuzzy_bench.runtime.utility import compute_reward
from fuzzy_bench.runtime.loader import list_environments

# Exit status of a ``--no-fallback`` run whose action the engine rejected.
REJECTED_EXIT_CODE = 3
# First line of the rejection report printed to stdout (callers grep for it).
REJECTED_MARKER = "ACTION REJECTED"


class ActionRejected(Exception):
    """The engine rejected the agent's action and fallback is disabled."""

    def __init__(self, step_number: int, errors: list, action: Any) -> None:
        super().__init__(f"step {step_number}: action rejected: {errors}")
        self.step_number = step_number
        self.errors = [str(e) for e in errors]
        self.action = action


def dynamics_max_tokens(dynamics_model: str, requested: int | None) -> int:
    """The dynamics client's output-token budget: the requested one, else the model family's default."""
    from fuzzy_bench.llm import _is_thinking_model
    return requested or (32768 if _is_thinking_model(dynamics_model) else 8192)


def _round(state: dict) -> dict:
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in state.items()}


def _deltas(before: dict, after: dict) -> dict:
    out = {}
    for key, value in after.items():
        old = before.get(key)
        if (isinstance(old, (int, float)) and not isinstance(old, bool)
                and isinstance(value, (int, float)) and not isinstance(value, bool)
                and abs(value - old) > 1e-6):
            out[key] = round(value - old, 4)
    return out


def _json_lists(value: Any) -> Any:
    if isinstance(value, (tuple, list)):
        return [_json_lists(item) for item in value]
    return value


def _tuples(value: Any) -> Any:
    return tuple(_tuples(item) for item in value) if isinstance(value, list) else value


def _parse_action(value: Any) -> dict:
    if isinstance(value, dict):
        return deepcopy(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            pass
    return {}


def _is_action_step(step: dict) -> bool:
    return (isinstance(step, dict)
            and step.get("command", {}).get("type") == "act"
            and isinstance(step.get("result", {}).get("_gt_next_state"), dict))


def _fallback_candidates(env, previous_action: dict | None) -> list[tuple[str, Any]]:
    """Fallback actions to try after the agent's corrections are exhausted."""
    candidates = []
    plugin = getattr(env, "_plugin", None)
    if plugin is not None and callable(getattr(plugin, "fallback_action", None)):
        # Plugins may accept (env, previous_action), (env), or nothing.
        params = inspect.signature(plugin.fallback_action).parameters
        args = (env, previous_action)[:len(params)]
        try:
            candidates.append(("plugin", plugin.fallback_action(*args)))
        except Exception as exc:  # a broken hook must not mask the agent failure
            candidates.append(("plugin", exc))
    extra = getattr(plugin, "extra_fallback_actions", None)
    if callable(extra):
        candidates.extend(extra(env, previous_action))
    return candidates


def _fallback_action(env, previous_action: dict | None) -> tuple[dict, str, dict]:
    """First valid fallback for the upcoming step, with each candidate's errors.

    Tries a finite candidate list once each, so it cannot loop; raises
    RuntimeError when none validates.
    """
    rejected = {}
    for source, candidate in _fallback_candidates(env, previous_action):
        if not isinstance(candidate, dict):
            rejected[source] = [f"fallback unavailable: {candidate!r}"]
            continue
        validation = env._validate_action(deepcopy(candidate))
        if validation.valid:
            return deepcopy(candidate), source, rejected
        rejected[source] = list(validation.errors)
    raise RuntimeError(f"no valid fallback action: {rejected}")


def _agent_round(agent, round_number: int) -> dict:
    """One ``select_action`` call's agent-side attempts (``last_attempts``)."""
    attempts = getattr(agent, "last_attempts", None)
    row: dict = {"round": round_number}
    if isinstance(attempts, list):
        row["attempts"] = deepcopy(attempts)
    return row


def _step_with_correction(env, agent, visible: dict, step_number: int,
                          previous_action: dict | None,
                          rounds: list | None = None,
                          *, no_fallback: bool = False):
    """Step the agent's action, re-prompt once on rejection, then fall back.

    With ``no_fallback`` (agents that cannot self-correct, e.g. a fixed
    action file driven by an interactive caller) the first rejection raises
    :class:`ActionRejected` instead: no re-prompt, no fallback, nothing applied.

    Returns ``(action, next_state, reward, done, info, fallback)``; ``fallback``
    is None unless a fallback action replaced the agent's rejected ones.
    When ``rounds`` is a list, one row per ``select_action`` call is appended:
    the agent's own attempts (``last_attempts``, when it exposes them) and
    the engine's errors if the engine rejected that round's action.
    """
    from fuzzy_bench.runtime.env import InvalidActionError

    if rounds is None:
        rounds = []
    action = agent.select_action(visible, env, step_number)
    rounds.append(_agent_round(agent, 1))
    next_state, reward, done, info = env.step(action)
    if info.get("valid_action", True):
        return action, next_state, reward, done, info, None
    first_errors = list(info.get("errors") or [])
    rounds[-1]["engine_errors"] = [str(e) for e in first_errors]
    if no_fallback:
        raise ActionRejected(step_number, first_errors, action)
    first_action = action
    action = agent.select_action(visible, env, step_number)
    rounds.append(_agent_round(agent, 2))
    try:
        next_state, reward, done, info = env.step(action)
        return action, next_state, reward, done, info, None
    except InvalidActionError as exc:
        correction_errors = list(exc.errors)
        rounds[-1]["engine_errors"] = [str(e) for e in correction_errors]
    # The engine has cleared its retry bookkeeping; a validated fallback
    # applies on the first try.
    fallback, source, rejected = _fallback_action(env, previous_action)
    next_state, reward, done, info = env.step(fallback)
    record = {
        "fallback_used": True,
        "fallback_source": source,
        "rejected_actions": [first_action, action],
        "validation_errors": [first_errors, correction_errors],
    }
    if rejected:
        record["rejected_fallbacks"] = rejected
    print(f"  WARNING: step {step_number}: agent action rejected twice; "
          f"applied {source} fallback. Errors: {correction_errors}")
    return fallback, next_state, reward, done, info, record


def _truncation_warnings(info: dict | None) -> list[str]:
    """Free-text truncation warnings the validator attached to a step."""
    from fuzzy_bench.runtime.action import TRUNCATION_WARNING_PREFIX

    return [str(w) for w in (info or {}).get("warnings") or []
            if str(w).startswith(TRUNCATION_WARNING_PREFIX)]


def _action_steps(trace: dict) -> list[dict]:
    return [step for step in trace.get("steps", []) if _is_action_step(step)]


def _step_action(step: dict) -> dict:
    return (_parse_action(step.get("command", {}).get("action"))
            or _parse_action(step.get("result", {}).get("action")))


def _slice_steps(steps: list[dict], count: int) -> list[dict]:
    selected, seen = [], 0
    for step in steps:
        selected.append(deepcopy(step))
        if _is_action_step(step):
            seen += 1
            if seen == count:
                break
    return selected if count else []


def _dynamics_call_for_trace(entry: dict | None) -> dict:
    """Keep the inspectable fields from one dynamics call."""
    if not isinstance(entry, dict):
        return {}
    fields = (
        "stage", "step", "system_prompt", "user_message", "raw_response",
        "reasoning", "input_tokens", "output_tokens", "cache_read_tokens",
        "dynamics_meta", "judge_prompts",
    )
    return {
        field: deepcopy(entry.get(field))
        for field in fields
        if entry.get(field) not in (None, "")
    }


def _dynamics_usage(env) -> dict:
    dynamics = getattr(env, "dynamics", None)
    return {
        name: int(getattr(dynamics, f"total_{name}", 0) or 0)
        for name in ("input_tokens", "output_tokens",
                     "cache_read_tokens", "cache_creation_tokens")
    }


def _snapshot(env, agent, *, include_trajectory: bool = True) -> dict:
    """Full-precision resume snapshot (state, plugin runtime, rng, agent)."""
    prefixes = env._plugin.runtime_attr_prefixes() if env._plugin else ()
    plugin_runtime = ({k: deepcopy(v) for k, v in env.__dict__.items()
                       if k.startswith(prefixes)} if prefixes else {})
    agent_runtime = {
        name: int(getattr(agent, name, 0) or 0)
        for name in ("total_input_tokens", "total_output_tokens",
                     "total_cache_read_tokens", "total_cache_creation_tokens")
    }
    export_runtime = getattr(agent, "export_runtime_state", None)
    if callable(export_runtime):
        agent_runtime["policy_state"] = deepcopy(export_runtime())
    snap = {
        "state": deepcopy(env.state),
        "step_count": env.step_count,
        "rng_state": _json_lists(env.rng.getstate()),
        "outcome_resolution_history": deepcopy(env._outcome_resolution_history),
        "plugin_runtime": plugin_runtime,
        "agent_runtime": agent_runtime,
        "dynamics_runtime": _dynamics_usage(env),
    }
    if include_trajectory:
        snap["trajectory"] = deepcopy(env.trajectory)
    else:
        # Per-step snapshots store only this step's trajectory entry; the full
        # trajectory is rebuilt from the per-step snapshots on resume.
        snap["trajectory_entry"] = deepcopy(env.trajectory[-1]) if env.trajectory else None
    return snap


def _load_resume(path: str, requested: int | None) -> dict:
    trace = json.loads(Path(path).read_text())
    action_steps = _action_steps(trace)
    count = len(action_steps) if requested is None else requested
    if not 0 <= count <= len(action_steps):
        raise ValueError(f"--resume-step must be between 0 and {len(action_steps)}")
    saved = trace.get("resume") if isinstance(trace.get("resume"), dict) else None
    if saved and int(saved.get("step_count", -1)) == count:
        data = deepcopy(saved)
    elif count == 0:
        # Nothing executed yet: the freshly reset env (same seed/init) is exact.
        data = {"step_count": 0, "fresh_reset": True}
    elif all(isinstance(step.get("resume_snapshot"), dict) for step in action_steps[:count]):
        # Rebuild from the full-precision per-step snapshots (state, plugin
        # runtime, rng state, agent runtime) written by this script.
        snaps = [step["resume_snapshot"] for step in action_steps[:count]]
        last = snaps[-1]
        if int(last.get("step_count", -1)) != count:
            raise ValueError(
                f"resume_snapshot at action step {count} records step_count="
                f"{last.get('step_count')}; trace is inconsistent"
            )
        data = deepcopy(last)
        data["trajectory"] = [
            deepcopy(snap["trajectory_entry"])
            for snap in snaps
            if isinstance(snap.get("trajectory_entry"), dict)
        ]
        data.pop("trajectory_entry", None)
        data.pop("step_trace_entry", None)  # written by older versions
    else:
        # Legacy trace without per-step snapshots: only 4-decimal-rounded
        # states survive; plugin runtime (e.g. leave counters, standing
        # streaks) and the rng state are lost. The agent-side view can still be
        # reconstructed, but main() refuses to resume the env from it, because
        # the episode would silently diverge from the original.
        selected = action_steps[:count]
        initial = trace.get("initial_state", {})
        state = initial if not selected else selected[-1]["result"]["_gt_next_state"]
        policy_state = {}
        if selected and isinstance(selected[-1].get("plan"), dict):
            policy_state = {
                "current_plan": deepcopy(selected[-1]["plan"]),
                "plan_history": [
                    {
                        "step": item.get("sim_step"),
                        "mode": (item.get("plan_update") or {}).get("mode"),
                        "triggers": deepcopy(item.get("plan_triggers") or []),
                        "update": deepcopy(item.get("plan_update") or {}),
                    }
                    for item in selected
                    if isinstance(item.get("plan_update"), dict)
                ],
                "fired_plan_triggers": sorted({
                    trigger
                    for item in selected
                    for trigger in (item.get("plan_triggers") or [])
                }),
                "last_selection_events": deepcopy(
                    selected[-1].get("result", {}).get("events") or []
                ),
            }
        data = {
            "state": deepcopy(state), "step_count": count, "rng_state": None,
            "trajectory": [
                {"step": index, "action": _step_action(step),
                 "state": deepcopy(step["result"]["_gt_next_state"]),
                 "reward": float(step["result"].get("reward", 0) or 0)}
                for index, step in enumerate(selected, 1)
            ],
            "outcome_resolution_history": [], "plugin_runtime": {},
            "agent_runtime": ({"policy_state": policy_state} if policy_state else {}),
            "inexact": (
                f"trace has no per-step resume_snapshot for step {count}; only rounded "
                "states are available and plugin runtime / rng state are lost"
            ),
        }
    data.update(
        initial_state=deepcopy(trace.get("initial_state", {})),
        prior_steps=_slice_steps(trace.get("steps", []), count),
        prior_actions=deepcopy(action_steps[:count]),
    )
    if "dynamics_runtime" not in data:
        data["dynamics_runtime"] = (
            deepcopy((trace.get("token_usage") or {}).get("dynamics") or {})
            if count == len(action_steps)
            else {}
        )
    if not data.get("fresh_reset") and not data.get("state"):
        raise ValueError(f"resume trace has no state at step {count}: {path}")
    return data


def _restore(env, data: dict) -> None:
    if data.get("fresh_reset"):
        return  # env.reset() already produced the exact step-0 runtime
    env.state = deepcopy(data["state"])
    env.step_count = int(data["step_count"])
    env.trajectory = deepcopy(data.get("trajectory", []))
    env._outcome_resolution_history = deepcopy(
        data.get("outcome_resolution_history", []))
    env._step_validation_failures = 0
    env.pending_validation_errors = env.pending_failed_action = None
    for key, value in data.get("plugin_runtime", {}).items():
        setattr(env, key, deepcopy(value))
    for name, value in data.get("dynamics_runtime", {}).items():
        attr = f"total_{name}"
        if hasattr(env.dynamics, attr):
            setattr(env.dynamics, attr, int(value or 0))
    if data.get("rng_state") is not None:
        env.rng.setstate(_tuples(data["rng_state"]))


def _restore_agent(agent, data: dict) -> None:
    runtime = data.get("agent_runtime", {})
    for name, value in runtime.items():
        if name != "policy_state" and hasattr(agent, name):
            setattr(agent, name, int(value or 0))
    load_runtime = getattr(agent, "load_runtime_state", None)
    policy_state = runtime.get("policy_state")
    if callable(load_runtime) and isinstance(policy_state, dict):
        load_runtime(policy_state)
        if "action_history" in policy_state:
            return  # the agent restored its own history exactly; replaying would duplicate it
    if not hasattr(agent, "record_action"):
        return
    for index, step in enumerate(data.get("prior_actions", []), 1):
        result = step.get("result", {})
        metadata = result.get("dynamics_meta") or {}
        agent.record_action(
            index, _step_action(step), float(result.get("utility", 0) or 0),
            selection_events=result.get("events") or metadata.get("selection_events") or [],
            dynamics_meta=metadata,
        )


def _utility(env, state: dict) -> float:
    # Called after env.step, so env.trajectory already ends with ``state``
    # (or is empty before any step, which falls back to terminal-only).
    return compute_reward(state, env.persona_cfg, env.shared_utility,
                          env.state_cfg, trajectory=env.trajectory,
                          include_terminal=False)


def _write_trace(path: str, args, env, agent, steps: list[dict],
                 initial: dict, score: float | None,
                 partial: bool) -> None:
    agent_usage = {
        "input_tokens": int(getattr(agent, "total_input_tokens", 0) or 0),
        "output_tokens": int(getattr(agent, "total_output_tokens", 0) or 0),
        "cache_read_tokens": int(getattr(agent, "total_cache_read_tokens", 0) or 0),
        "cache_creation_tokens": int(
            getattr(agent, "total_cache_creation_tokens", 0) or 0),
    }
    dynamics_usage = _dynamics_usage(env)
    metadata = {
        "env": args.env, "persona": args.persona,
        "utility_persona": env.utility_persona_name, "seed": args.seed,
        "agent": args.agent_label or agent.name, "agent_model": args.agent_model,
        "agent_temperature": args.agent_temperature,
        "dynamics_mode": args.dynamics_mode,
        "dynamics_model": args.dynamics_model if args.dynamics_mode == "llm" else None,
        "dynamics_temperature": args.temperature,
        "reasoning_effort": args.reasoning_effort,
        "thinking": bool(args.thinking),
        "agent_max_tokens": args.agent_max_tokens,
        "dynamics_reasoning_effort": args.dynamics_reasoning_effort,
        "dynamics_max_tokens": dynamics_max_tokens(args.dynamics_model, args.dynamics_max_tokens),
        "dynamics_prompt": env.dynamics_prompt_name,
        "state_init_dir": env.state_init_dir,
        "episode_length": env.episode_length,
        "executed_steps": len(env.trajectory),
        "initial_state": _round(initial), "final_state": _round(env.state),
        "resume_trace": args.resume_trace,
    }
    trace = {
        "steps": steps,
        "final_utility": round(score, 6) if score is not None else None,
        "system_prompt": getattr(agent, "_system_prompt", None),
        "token_usage": {
            "agent": agent_usage,
            "dynamics": dynamics_usage,
            "total": {key: agent_usage[key] + dynamics_usage[key]
                      for key in agent_usage},
        },
        "initial_state": _round(initial), "resume": _snapshot(env, agent),
        "init_subtypes": getattr(env, "init_subtypes", []),
        "init_index": getattr(env, "init_index", None),
        "_partial": partial, "_last_completed_step": env.step_count,
        "metadata": metadata,
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(trace, indent=2, default=str) + "\n")


# Older agent names, still accepted so recorded trace metadata and older commands keep working.
AGENT_ALIASES = {"llm_planner": "llm_policy", "llm_planning": "llm_policy", "vanilla_baseline": "scripted_reference",
                 "career_scripted_reference": "scripted_reference", "fixed_sequence": "action_replay"}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--env", required=True,
        choices=list_environments(),  # every environment folder the loader finds
    )
    parser.add_argument("--persona", required=True)
    parser.add_argument("--utility")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--init-idx", type=int, default=0)
    parser.add_argument("--state-init-dir")
    parser.add_argument("--agent", choices=["llm_policy", "scripted_reference", "action_replay",
                                            *AGENT_ALIASES], default="llm_policy")
    parser.add_argument(
        "--agent-model",
        help="Model for LLM agents (default gpt-5.4); not recorded for scripted agents.")
    parser.add_argument(
        "--agent-label",
        help="Recorded as metadata.agent instead of the agent's own name "
             "(e.g. who drove an interactive session).")
    parser.add_argument("--agent-max-tokens", type=int, default=16384)
    parser.add_argument("--agent-timeout", type=float, default=180.0,
                        help="seconds per agent request (long high-effort replies need more)")
    parser.add_argument("--dynamics-model",
                        help="default: the environment's benchmark manifest, else gpt-6.1-sol")
    parser.add_argument("--dynamics-mode", choices=["llm", "noop"],
                        help="noop keeps the state unchanged each step (no API calls); "
                             "default: the environment's own setting")
    parser.add_argument("--dynamics-prompt")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--agent-temperature", type=float, default=0.0)
    parser.add_argument("--dynamics-max-tokens", type=int)
    parser.add_argument("--thinking", action="store_true")
    from fuzzy_bench.llm.client import EFFORT_LEVELS
    # One scale for every provider (fuzzy_bench.llm.client.provider_effort).
    parser.add_argument("--reasoning-effort", choices=EFFORT_LEVELS,
                        help="agent effort; never applied to the dynamics model")
    parser.add_argument("--dynamics-reasoning-effort", choices=EFFORT_LEVELS,
                        help="default: the environment's benchmark manifest, else medium")
    parser.add_argument("--actions-file")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--resume-trace")
    parser.add_argument("--resume-step", type=int)
    parser.add_argument("--save")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--no-fallback", action="store_true",
        help="On a rejected action, print the validation errors and exit "
             f"{REJECTED_EXIT_CODE} without re-prompting, falling back, or "
             "saving the step (for agents that cannot self-correct).")
    return parser


def main() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    args = _parser().parse_args()
    from fuzzy_bench.runtime.loader import manifest_dynamics
    _dynamics = manifest_dynamics(args.env)
    if args.dynamics_model is None:
        args.dynamics_model = _dynamics["model"]
    if args.dynamics_reasoning_effort is None:
        args.dynamics_reasoning_effort = _dynamics["reasoning_effort"]
    args.agent = AGENT_ALIASES.get(args.agent, args.agent)
    if args.agent == "action_replay" and not args.actions_file:
        raise SystemExit("--actions-file is required for --agent action_replay")
    if args.agent == "llm_policy" and not args.agent_model:
        args.agent_model = "gpt-5.4"

    from fuzzy_bench.agents.base import filter_state_for_agent
    from fuzzy_bench.runtime.action import truncate_overlong_descriptive_strings
    from fuzzy_bench.runtime.env import MDPEnv
    from fuzzy_bench.llm import create_llm_client

    thinking = 8000 if args.thinking else None
    dynamics_client = None if args.dynamics_mode == "noop" else create_llm_client(
        model=args.dynamics_model, temperature=args.temperature,
        max_tokens=dynamics_max_tokens(args.dynamics_model, args.dynamics_max_tokens),
        reasoning_effort=args.dynamics_reasoning_effort,
        seed=args.seed,
    )
    if args.agent == "llm_policy":
        from fuzzy_bench.agents.llm_policy import LLMPolicyAgent
        agent_cls = LLMPolicyAgent
        agent_client = create_llm_client(
            model=args.agent_model, temperature=args.agent_temperature,
            max_tokens=args.agent_max_tokens, thinking_budget=thinking,
            timeout_s=args.agent_timeout,
            reasoning_effort=args.reasoning_effort, seed=args.seed)
        agent = agent_cls(agent_client, args.agent_model, args.agent_temperature)
    elif args.agent == "action_replay":
        from fuzzy_bench.agents.action_replay import ActionReplayAgent
        agent = ActionReplayAgent.from_file(args.actions_file)
    else:  # scripted_reference: the environment's lower-bound policy (environments/<env>/scripted_reference.py)
        from fuzzy_bench.agents.scripted_reference import ScriptedReferenceAgent
        agent = ScriptedReferenceAgent()

    env = MDPEnv(
        args.env, persona=args.persona, seed=args.seed, llm_client=dynamics_client,
        dynamics_mode=args.dynamics_mode,
        dynamics_model=args.dynamics_model, dynamics_temperature=args.temperature,
        dynamics_prompt=args.dynamics_prompt, init_idx=args.init_idx,
        state_init_dir=args.state_init_dir, utility_persona=args.utility)

    state = env.reset()
    initial = deepcopy(state)
    resume = _load_resume(args.resume_trace, args.resume_step) if args.resume_trace else None
    if resume and resume.get("inexact"):
        raise SystemExit(
            f"Refusing to resume {args.resume_trace}: {resume['inexact']}. "
            "Resume at the trace's final step or re-run from the start."
        )
    if resume:
        _restore(env, resume)
        state = deepcopy(env.state)
        initial = deepcopy(resume.get("initial_state") or initial)
    target = min(args.max_steps or env.episode_length, env.episode_length)
    if target < env.step_count:
        raise ValueError(f"resume step {env.step_count} is after target step {target}")

    agent.on_episode_start(deepcopy(state), env)
    if resume:
        _restore_agent(agent, resume)
    steps = deepcopy(resume.get("prior_steps", [])) if resume else []
    if env.step_count < target:
        for old_step in reversed(steps):
            if _is_action_step(old_step):
                old_step["result"]["type"] = "act_result"
                break

    if not args.quiet:
        print(f"Running {args.env}/{args.persona}: {agent.name}; "
              f"steps {env.step_count + 1}-{target}")
    done = env.step_count >= env.episode_length
    previous_action = None
    for old_step in reversed(steps):
        if _is_action_step(old_step):
            try:
                previous_action = json.loads(old_step["result"].get("action") or "null")
            except (TypeError, ValueError):
                previous_action = None
            break
    for step_number in range(env.step_count + 1, target + 1):
        before = deepcopy(state)
        visible = (deepcopy(state) if getattr(agent, "fully_visible", False)
                   else filter_state_for_agent(state, env.state_cfg))
        dynamics_start = len(getattr(getattr(env, "dynamics", None), "call_log", []))
        rounds: list[dict] = []
        try:
            action, next_state, reward, done, info, fallback = _step_with_correction(
                env, agent, visible, step_number, previous_action, rounds,
                no_fallback=args.no_fallback)
        except ActionRejected as exc:
            print(f"{REJECTED_MARKER} at step {exc.step_number} "
                  "(not applied; no fallback). Validation errors:")
            for error in exc.errors:
                print(f"  - {error}")
            raise SystemExit(REJECTED_EXIT_CODE) from None
        truncations = _truncation_warnings(info)
        if truncations:
            # Record the action as applied: the engine shortened free text.
            action = deepcopy(action)
            truncate_overlong_descriptive_strings(action, env.action_cfg)
            for warning in truncations:
                print(f"  WARNING: step {step_number}: {warning}")
        previous_action = deepcopy(action)

        score = _utility(env, next_state)
        # Only this step's dynamics calls: a step that made none must not
        # inherit the previous step's reasoning or metadata.
        step_calls = getattr(getattr(env, "dynamics", None), "call_log", [])[dynamics_start:]
        latest = step_calls[-1] if step_calls else {}
        dynamics_meta = info.get("dynamics_meta") or latest.get("dynamics_meta") or {}
        if hasattr(agent, "record_action"):
            agent.record_action(
                step_number, action, score,
                selection_events=dynamics_meta.get("selection_events") or [],
                dynamics_meta=dynamics_meta)

        result = {
            "type": "terminal" if done or step_number == target else "act_result",
            "ok": True, "action": json.dumps(action, default=str),
            "utility": score,
            "_gt_state": _round(before), "_gt_next_state": _round(next_state),
            "deltas_applied": _deltas(before, next_state),
        }
        if fallback:
            result.update(json.loads(json.dumps(fallback, default=str)))
        if truncations:
            result["truncation_warnings"] = truncations
        if latest.get("reasoning"):
            result["dynamics_reasoning"] = latest["reasoning"]
        if dynamics_meta:
            result["dynamics_meta"] = dynamics_meta
            result["events"] = dynamics_meta.get("selection_events", [])
        trace_step = {
            "command": {"type": "act", "action": json.dumps(action, default=str)},
            "result": result, "sim_step": step_number,
        }
        dynamics_calls = [
            compact
            for compact in (_dynamics_call_for_trace(entry) for entry in step_calls)
            if compact
        ]
        if dynamics_calls:
            trace_step["dynamics_call"] = deepcopy(dynamics_calls[-1])
            if len(dynamics_calls) > 1 or any(call.get("stage") for call in dynamics_calls):
                trace_step["dynamics_calls"] = dynamics_calls
        for source, destination in (("last_prompt", "prompt"),
                                    ("last_response", "response"),
                                    ("last_reasoning", "reasoning"),
                                    ("last_prompt_tokens", "prompt_tokens")):
            value = getattr(agent, source, None)
            if value:
                trace_step[destination] = value
        if any(len(row) > 1 for row in rounds):
            # Agent-side retries and engine rejections behind the used action.
            trace_step["agent_attempts"] = json.loads(json.dumps(rounds, default=str))
        if hasattr(agent, "current_plan"):
            trace_step["plan"] = deepcopy(agent.current_plan)
            trace_step["plan_update"] = deepcopy(agent.last_plan_update)
            trace_step["plan_triggers"] = deepcopy(agent.last_plan_triggers)
        trace_step["resume_snapshot"] = _snapshot(env, agent, include_trajectory=False)
        steps.append(trace_step)
        state = next_state
        if not args.quiet:
            print(f"  step {step_number}/{env.episode_length}: utility={score:.6f}")
        if args.save:
            _write_trace(args.save, args, env, agent, steps, initial,
                         None, True)
        if done:
            break

    final_score = _utility(env, env.state)
    if args.save:
        _write_trace(args.save, args, env, agent, steps, initial,
                     final_score, not done)
    print(f"Final utility: {final_score:.6f}")
    if args.save:
        print(f"Trace saved: {args.save}")


if __name__ == "__main__":
    main()
