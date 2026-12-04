"""Interactive episode runner for human or agent-driven evaluation.

Per-step protocol:
  init   — create env, reset, dump initial_state + empty trace
  step   — read current trace, take ONE action from --action-file, advance env, dump updated trace
  show   — pretty-print current state, recent history, available actions
  reset  — wipe the session and re-init (same persona/seed)
  fork   — branch a new session from an existing one after its first N steps
  list   — every session under the sessions root, best utility first

Any environment works (``--env``). ``init`` fills omitted dynamics settings
(model, prompt, reasoning effort, max tokens) and the utility from
``environments/<env>/benchmark/manifest.yaml`` when it has them, so a session runs the
environment the way evaluations do. ``--sessions-root`` (before or after the
command) keeps separate searches apart; the default is ``data/sessions``.

State persistence uses the existing `--resume-trace` mechanism in run_episode.py,
so each `step` invocation re-initialises the env from the most recent trace and
advances by exactly one step. No long-running process required.

A session dir contains:
  - trace.json    — the full trace (used by --resume-trace next step)
  - session.json  — meta (persona, seed, agent settings, episode_length, step_count)
  - persona.json  — the persona config
  - step_NN.log   — run_episode output for step NN
  - last_show.md  — human-readable summary written by `show`

Every step run_episode writes stores a full-precision ``resume_snapshot``
(state, plugin runtime, rng state, step_count), so ``fork --at-step N`` cuts
the trace after its Nth step and the next ``step`` resumes from exactly that
snapshot without replaying earlier steps.

The action file format is the same as run_episode's `--actions-file` (a single-
element list of actions, or a dict with "actions": [...]).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

from fuzzy_bench.cli.run_episode import (
    REJECTED_EXIT_CODE,
    REJECTED_MARKER,
    _round,
    _snapshot,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SESSIONS_ROOT = REPO_ROOT / "data" / "sessions"
#: Where sessions live; ``--sessions-root`` replaces it for one invocation.
SESSIONS_ROOT = DEFAULT_SESSIONS_ROOT


def _session_dir(session_id: str) -> Path:
    return SESSIONS_ROOT / session_id


def _load_session(session_id: str) -> Dict[str, Any]:
    sd = _session_dir(session_id)
    with open(sd / "session.json") as f:
        return json.load(f)


def _save_session(session_id: str, sess: Dict[str, Any]) -> None:
    sd = _session_dir(session_id)
    sd.mkdir(parents=True, exist_ok=True)
    with open(sd / "session.json", "w") as f:
        json.dump(sess, f, indent=2)


def _load_trace(session_id: str) -> Dict[str, Any]:
    with open(_session_dir(session_id) / "trace.json") as f:
        return json.load(f)


def _act_steps(trace: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [s for s in trace.get("steps", [])
            if s.get("result", {}).get("type") in ("act_result", "terminal")]


def _filter_state_for_agent_summary(
    state: Dict[str, Any], state_cfg: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """The agent-visible state: no ``_`` bookkeeping and, given ``state_cfg``,
    no factors hidden from LLM agents (e.g. outcomes), as ``run_episode``
    shows its agents."""
    from fuzzy_bench.runtime.state import filter_state_for_audience

    visible = (
        filter_state_for_audience(state, state_cfg)
        if isinstance(state_cfg, dict)
        else {k: v for k, v in state.items() if not str(k).startswith("_")}
    )
    return {
        k: round(v, 4) if isinstance(v, float) else v
        for k, v in sorted(visible.items())
    }


def cmd_init(args: argparse.Namespace) -> None:
    """Bootstrap a session: build and reset the env here (no step taken) and
    write a step-0 trace that ``run_episode --resume-trace`` can continue."""

    sd = _session_dir(args.session_id)
    if sd.exists() and not args.force:
        print(f"session {args.session_id} already exists at {sd}. Use --force to overwrite.")
        sys.exit(1)
    if sd.exists():
        import shutil
        shutil.rmtree(sd)
    sd.mkdir(parents=True)

    # Local import so we only pay env-init cost when needed.
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    from fuzzy_bench.runtime.env import MDPEnv
    from fuzzy_bench.llm import create_llm_client

    dyn_client = create_llm_client(
        model=args.dynamics_model, temperature=0.0, max_tokens=4096,
    )
    env = MDPEnv(
        env_name=args.env, persona=args.persona, seed=args.seed,
        llm_client=dyn_client, dynamics_model=args.dynamics_model,
        state_init_dir=args.state_init_dir, init_idx=args.init_idx,
        dynamics_prompt=getattr(args, "dynamics_prompt", None),
        utility_persona=getattr(args, "utility", None),
    )
    initial_state = env.reset()

    # Bootstrap a minimal trace that matches the structure run_episode expects.
    # The resume snapshot lets us pick up at step 0 cleanly.
    # The init index actually used (a None --init-idx picks one from the
    # seed); `step` passes it on so every resumed env matches this one.
    init_idx = getattr(env, "init_index", None)
    if init_idx is None:
        init_idx = args.init_idx
    trace = {
        "steps": [],
        "final_utility": None,
        "initial_state": _round(initial_state),
        "resume": _snapshot(env, None),
        "init_subtypes": list(getattr(env, "init_subtypes", []) or []),
        "init_index": getattr(env, "init_index", None),
        "_partial": True,
        "_last_completed_step": 0,
        "metadata": {
            "env": args.env,
            "persona": args.persona,
            "seed": args.seed,
            "agent": _agent_label(args),
            "agent_model": getattr(args, "driver", None),
            "dynamics_model": args.dynamics_model,
            "dynamics_prompt": getattr(env, "dynamics_prompt_name", None),
            "episode_length": env.episode_length,
            "state_init_dir": args.state_init_dir,
            "init_idx": init_idx,
        },
    }

    with open(sd / "trace.json", "w") as f:
        json.dump(trace, f, indent=2, default=str)

    sess = {
        "session_id": args.session_id,
        "env": args.env,
        "persona": args.persona,
        "utility": getattr(args, "utility", None),
        "seed": args.seed,
        "dynamics_model": args.dynamics_model,
        "dynamics_prompt": getattr(args, "dynamics_prompt", None),
        "dynamics_reasoning_effort": getattr(args, "dynamics_reasoning_effort", None),
        "dynamics_max_tokens": getattr(args, "dynamics_max_tokens", None),
        "state_init_dir": args.state_init_dir,
        "init_idx": init_idx,
        "driver": getattr(args, "driver", None),
        "agent_label": _agent_label(args),
        "episode_length": env.episode_length,
        "step_count": 0,
        "persona_cfg": env.persona_cfg,
    }
    _save_session(args.session_id, sess)

    # Persist persona + first state summary so the agent can read them
    with open(sd / "persona.json", "w") as f:
        json.dump(env.persona_cfg, f, indent=2, default=str)

    print(f"session {args.session_id} initialized at {sd}")
    print(f"  persona      = {args.persona}")
    print(f"  seed         = {args.seed}")
    print(f"  episode_len  = {env.episode_length}")
    print("  initial step = 0")
    print(f"  trace        = {sd / 'trace.json'}")
    print(f"  goal         = {(env.persona_cfg.get('vague_goal') or '')[:200]}")
    print(f"  formula      = {env.persona_cfg.get('formula', '?')}")
    print("Next: run `show` to inspect state, then `step --action-file <path>` to advance.")


def cmd_step(args: argparse.Namespace) -> None:
    sess = _load_session(args.session_id)
    sd = _session_dir(args.session_id)
    if sess["step_count"] >= sess["episode_length"]:
        print(f"episode already at step {sess['step_count']}/{sess['episode_length']}. Use `reset` for a retry.")
        sys.exit(1)
    if _episode_done(_load_trace(args.session_id)):
        # Ended early (e.g. a terminal state such as being fired).
        print(f"episode ended at step {sess['step_count']}/{sess['episode_length']}. "
              "Use `fork` or `reset` for a retry.")
        sys.exit(1)

    # Validate that the action file exists and parses
    action_path = Path(args.action_file)
    if not action_path.exists():
        print(f"action file not found: {action_path}", file=sys.stderr)
        sys.exit(1)
    with open(action_path) as f:
        action_data = json.load(f)
    actions = action_data if isinstance(action_data, list) else action_data.get("actions", [])
    if not actions:
        print(f"action file is empty: {action_path}", file=sys.stderr)
        sys.exit(1)

    # Use action_replay + resume to take exactly one step
    target_step = sess["step_count"] + 1
    cmd = [
        sys.executable, "-m", "fuzzy_bench.cli.run_episode",
        "--env", sess["env"],
        "--persona", sess["persona"],
        "--seed", str(sess["seed"]),
        "--dynamics-model", sess["dynamics_model"],
        "--agent", "action_replay",
        "--agent-label", sess.get("agent_label") or "interactive",
        "--actions-file", str(action_path),
        "--resume-trace", str(sd / "trace.json"),
    ]
    if sess.get("state_init_dir"):
        cmd += ["--state-init-dir", sess["state_init_dir"]]
    if sess.get("utility"):
        cmd += ["--utility", sess["utility"]]
    if sess.get("dynamics_prompt"):
        cmd += ["--dynamics-prompt", sess["dynamics_prompt"]]
    if sess.get("dynamics_reasoning_effort"):
        cmd += ["--dynamics-reasoning-effort", sess["dynamics_reasoning_effort"]]
    if sess.get("dynamics_max_tokens"):
        cmd += ["--dynamics-max-tokens", str(sess["dynamics_max_tokens"])]
    cmd += [
        "--resume-step", str(sess["step_count"]),
        "--max-steps", str(target_step),
        "--save", str(sd / "trace.new.json"),
        # A fixed action file cannot self-correct: a rejected action must be
        # reported back, never silently replaced by the fallback action.
        "--no-fallback",
    ]
    if sess.get("init_idx") is not None:
        cmd += ["--init-idx", str(sess["init_idx"])]

    log_path = sd / f"step_{target_step:02d}.log"
    with open(log_path, "w") as lf:
        ret = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=REPO_ROOT)
    if ret.returncode == REJECTED_EXIT_CODE:
        # Session and trace are untouched; the caller fixes and resubmits.
        (sd / "trace.new.json").unlink(missing_ok=True)
        print(f"=== step {target_step} REJECTED: action not applied, session unchanged ===")
        print(_rejection_report(log_path) or f"(see {log_path})")
        print(f"Fix {action_path} and rerun `step` for step {target_step}.")
        sys.exit(ret.returncode)
    if ret.returncode != 0:
        print(f"step failed (exit {ret.returncode}); see {log_path}", file=sys.stderr)
        # Don't update session; let user see what went wrong
        sys.exit(ret.returncode)

    # Move new trace into place
    new_trace_path = sd / "trace.new.json"
    if not new_trace_path.exists():
        print(f"run_episode did not produce {new_trace_path}", file=sys.stderr)
        sys.exit(1)
    os.replace(new_trace_path, sd / "trace.json")

    # Update session step count
    trace = _load_trace(args.session_id)
    completed = len(_act_steps(trace))
    sess["step_count"] = completed
    _save_session(args.session_id, sess)

    # Pretty summary
    print(f"=== step {target_step} done ({completed}/{sess['episode_length']}) ===")
    last_step = trace["steps"][-1]
    r = last_step.get("result", {})
    util = r.get("utility")
    print(f"  utility after step = {util}")
    for line in _step_warning_lines(r):
        print(line)
    if completed >= sess["episode_length"]:
        print(f"  *** EPISODE COMPLETE ***  final_utility = {trace.get('final_utility')}")
    # Echo events + new offers
    evts = r.get("events") or []
    if evts:
        print(f"  events: {evts[:5]}")
    fs = r.get("_gt_next_state") or {}
    for line in _session_plugin(sess["env"]).interactive_step_lines(fs):
        print(line)
    print(f"  run `show` for full state. trace at {sd / 'trace.json'}")


def _rejection_report(log_path: Path) -> str:
    """The ``ACTION REJECTED`` block run_episode printed to the step log."""
    try:
        lines = log_path.read_text().splitlines()
    except OSError:
        return ""
    for i, line in enumerate(lines):
        if line.startswith(REJECTED_MARKER):
            block = [line]
            block.extend(l for l in lines[i + 1:] if l.startswith("  - "))
            return "\n".join(block)
    return ""


def _step_warning_lines(result: Dict[str, Any]) -> List[str]:
    """Summary lines for a fallback or free-text truncation on this step."""
    lines = []
    if result.get("fallback_used"):
        errors = result.get("validation_errors") or []
        last = errors[-1] if errors else []
        lines.append(
            f"  WARNING: agent action rejected; {result.get('fallback_source')} "
            f"fallback action applied instead. Errors: {last}")
    for warning in result.get("truncation_warnings") or []:
        lines.append(f"  WARNING: {warning}")
    return lines


def _agent_label(args: argparse.Namespace) -> str:
    driver = getattr(args, "driver", None)
    return f"interactive ({driver})" if driver else "interactive"


def _session_plugin(env_name: str) -> Any:
    """The env's ``Plugin`` (no LLM client) for the CLI's env-specific sections."""
    from fuzzy_bench.runtime.env import _load_plugin
    from fuzzy_bench.runtime.plugin_base import EnvironmentPlugin
    from fuzzy_bench.runtime.loader import load_environment

    try:
        env_data = load_environment(env_name)
    except (ImportError, ValueError, KeyError, FileNotFoundError):
        return EnvironmentPlugin()
    return _load_plugin(
        env_name, state_cfg=env_data.get("state"), action_cfg=env_data.get("action"),
    )


# Env prompt-extras hooks that LLM agents see each step (llm_policy).
_PROMPT_HINT_HOOKS = (
    "format_action_reminders",
)


def _agent_prompt_hint_lines(sess: Dict[str, Any], trace_path: Path) -> List[str]:
    """The env's per-step reminders that LLM agents receive for the next step.

    Rebuilds the env at the session's current step from the trace (no LLM
    client; nothing is stepped) and calls the env's ``agent_prompt_extras``
    hooks with the agent-visible state, as ``LLMPolicyAgent`` does. Returns no
    lines for envs without prompt extras or once the episode is over.
    """
    try:
        from fuzzy_bench.agents.base import filter_state_for_agent
        from fuzzy_bench.agents.prompts.prompt_extras import call_optional, load_agent_prompt_extras
        from fuzzy_bench.runtime.env import MDPEnv
        from fuzzy_bench.cli.run_episode import _load_resume, _restore

        env = MDPEnv(
            env_name=sess["env"], persona=sess["persona"], seed=sess["seed"],
            llm_client=None, dynamics_model=sess.get("dynamics_model"),
            state_init_dir=sess.get("state_init_dir"), init_idx=sess.get("init_idx"),
            dynamics_prompt=sess.get("dynamics_prompt"),
            utility_persona=sess.get("utility"),
        )
        extras = load_agent_prompt_extras(env)
        if not any(callable(getattr(extras, hook, None)) for hook in _PROMPT_HINT_HOOKS):
            return []
        env.reset()
        _restore(env, _load_resume(str(trace_path), int(sess.get("step_count") or 0)))
        step = env.step_count + 1
        if step > env.episode_length:
            return []
        visible = filter_state_for_agent(env.state, env.state_cfg)
        blocks = [
            str(call_optional(extras, hook, env, visible, step) or "").strip()
            for hook in _PROMPT_HINT_HOOKS
        ]
    except Exception as exc:  # display aid only; never break `show`
        return [f"## Step reminders\n(unavailable: {type(exc).__name__}: {exc})"]
    blocks = [b for b in blocks if b]
    if not blocks:
        return []
    return [f"## Step {step} reminders (shown to LLM agents)", *blocks]


def cmd_show(args: argparse.Namespace) -> None:
    sess = _load_session(args.session_id)
    sd = _session_dir(args.session_id)
    trace = _load_trace(args.session_id)
    out_lines = []

    out_lines.append(f"# Session {args.session_id}")
    out_lines.append("")
    out_lines.append(f"- env: `{sess['env']}` (dynamics={sess['dynamics_model']})")
    out_lines.append(f"- persona: **{sess['persona']}** (seed={sess['seed']}, init_idx={sess['init_idx']})")
    out_lines.append(f"- step: **{sess['step_count']}/{sess['episode_length']}**")

    with open(sd / "persona.json") as f:
        persona_cfg = json.load(f)
    out_lines.append("")
    out_lines.append("## Persona")
    out_lines.append(f"- goal: {persona_cfg.get('vague_goal', '')}")
    out_lines.append(f"- utility formula: `{persona_cfg.get('formula', '')}`")
    out_lines.append(f"- target_outcome: `{persona_cfg.get('target_outcome', '')}`")

    # Pick current state
    act_steps = _act_steps(trace)
    if act_steps:
        cur_state = act_steps[-1].get("result", {}).get("_gt_next_state") or {}
    else:
        cur_state = trace.get("initial_state") or {}

    try:
        from fuzzy_bench.runtime.loader import load_environment
        state_cfg = load_environment(sess["env"]).get("state")
    except (ImportError, ValueError, FileNotFoundError):
        state_cfg = None
    state_filtered = _filter_state_for_agent_summary(cur_state, state_cfg)
    out_lines.append("")
    out_lines.append("## Current state (player-visible)")
    out_lines.append("```json")
    out_lines.append(json.dumps(state_filtered, indent=2, default=str))
    out_lines.append("```")

    plugin = _session_plugin(sess["env"])
    pace = plugin.interactive_status_lines(sess, cur_state)
    if pace:
        out_lines.append("")
        out_lines.extend(pace)

    hints = _agent_prompt_hint_lines(sess, sd / "trace.json")
    if hints:
        out_lines.append("")
        out_lines.extend(hints)

    # Recent history
    out_lines.append("")
    out_lines.append("## Action history")
    if not act_steps:
        out_lines.append("(no steps taken yet)")
    else:
        for i, s in enumerate(act_steps):
            act = s.get("result", {}).get("action") or {}
            if isinstance(act, str):
                try:
                    act = json.loads(act)
                except json.JSONDecodeError:
                    act = {}
            sas = act.get("structural_actions") or []
            top_str = plugin.interactive_action_summary(act)
            util = s.get("result", {}).get("utility")
            util_s = f"util={util:.4f}" if isinstance(util, (int, float)) else ""
            sa_names = [sa.get("name") for sa in sas if isinstance(sa, dict)]
            line = f"- step {i+1}: {top_str} {util_s}"
            if sa_names:
                line += f" — structural: {sa_names}"
            out_lines.append(line)

    out_lines.extend(plugin.interactive_detail_lines(cur_state))
    if act_steps:
        out_lines.extend(plugin.interactive_last_step_lines(len(act_steps), act_steps[-1]))

    # Last step's dynamics narrative
    if act_steps:
        dr = act_steps[-1].get("result", {}).get("dynamics_reasoning")
        if dr:
            out_lines.append("")
            out_lines.append("## Last-step dynamics narrative")
            out_lines.append("> " + str(dr).replace("\n", "\n> "))

    output = "\n".join(out_lines)
    with open(sd / "last_show.md", "w") as f:
        f.write(output)
    print(output)


def cmd_reset(args: argparse.Namespace) -> None:
    sd = _session_dir(args.session_id)
    if not sd.exists():
        print(f"no session at {sd}; nothing to reset", file=sys.stderr)
        sys.exit(1)
    sess = _load_session(args.session_id)
    # Re-init via cmd_init with same params
    init_args = argparse.Namespace(
        session_id=args.session_id,
        env=sess["env"],
        persona=sess["persona"],
        utility=sess.get("utility"),
        seed=sess["seed"],
        state_init_dir=sess["state_init_dir"],
        init_idx=sess.get("init_idx"),
        dynamics_model=sess["dynamics_model"],
        dynamics_prompt=sess.get("dynamics_prompt"),
        dynamics_reasoning_effort=sess.get("dynamics_reasoning_effort"),
        dynamics_max_tokens=sess.get("dynamics_max_tokens"),
        driver=sess.get("driver"),
        force=True,
    )
    cmd_init(init_args)


def _episode_done(trace: Dict[str, Any]) -> bool:
    """True once run_episode recorded the episode as over (``_partial`` false)."""
    return bool(_act_steps(trace)) and trace.get("_partial") is False


def _trace_utility(trace: Dict[str, Any]) -> float | None:
    """The utility run_episode reports for the trace so far (None before any step)."""
    if isinstance(trace.get("final_utility"), (int, float)):
        return float(trace["final_utility"])
    steps = _act_steps(trace)
    util = steps[-1].get("result", {}).get("utility") if steps else None
    return float(util) if isinstance(util, (int, float)) else None


def cmd_fork(args: argparse.Namespace) -> None:
    """Branch a new session from SRC after its first N action steps.

    Nothing is replayed. The new trace keeps SRC's first N steps, and its
    ``resume`` snapshot is rebuilt from their per-step ``resume_snapshot``s
    (state, plugin runtime, rng state), so the next ``step`` continues from
    exactly the env SRC had after step N.
    """
    from fuzzy_bench.cli.run_episode import _load_resume, _slice_steps

    src, dst = _session_dir(args.session_id), _session_dir(args.new_session_id)
    if not (src / "session.json").exists():
        print(f"no session {args.session_id} at {src}", file=sys.stderr)
        sys.exit(1)
    if dst.exists() and not args.force:
        print(f"session {args.new_session_id} already exists at {dst}. Use --force to overwrite.",
              file=sys.stderr)
        sys.exit(1)
    sess = _load_session(args.session_id)
    trace = _load_trace(args.session_id)
    done_steps = len(_act_steps(trace))
    at = args.at_step
    if not 0 <= at <= done_steps:
        print(f"--at-step {at} is out of range: {args.session_id} has {done_steps} step(s).",
              file=sys.stderr)
        sys.exit(1)
    resume = _load_resume(str(src / "trace.json"), at)
    if resume.get("inexact"):
        print(f"cannot fork {args.session_id} at step {at}: {resume['inexact']}", file=sys.stderr)
        sys.exit(1)
    for key in ("initial_state", "prior_steps", "prior_actions"):
        resume.pop(key, None)

    kept = _slice_steps(trace.get("steps", []), at)
    new_trace = dict(trace)
    new_trace["steps"] = kept
    new_trace["resume"] = resume
    new_trace["_last_completed_step"] = at
    if at < done_steps:
        new_trace["_partial"] = True
        new_trace["final_utility"] = _trace_utility({"steps": kept})
    new_trace["metadata"] = dict(trace.get("metadata") or {},
                                 forked_from=f"{args.session_id}@{at}")

    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    with open(dst / "trace.json", "w") as f:
        json.dump(new_trace, f, indent=2, default=str)
    if (src / "persona.json").exists():
        shutil.copy2(src / "persona.json", dst / "persona.json")
    for i in range(1, at + 1):
        log = src / f"step_{i:02d}.log"
        if log.exists():
            shutil.copy2(log, dst / log.name)
    sess = dict(sess, session_id=args.new_session_id, step_count=at,
                forked_from={"session_id": args.session_id, "at_step": at})
    _save_session(args.new_session_id, sess)
    print(f"forked {args.session_id} @ step {at} -> {args.new_session_id} at {dst}")
    print(f"  {at} step(s) carried; the next `step` is step {at + 1}/{sess['episode_length']}.")


def _session_row(sd: Path) -> Dict[str, Any] | None:
    """One session's summary for `list`; None for a half-written directory."""
    try:
        sess = json.loads((sd / "session.json").read_text())
        trace = json.loads((sd / "trace.json").read_text())
    except (OSError, ValueError):
        return None
    steps = len(_act_steps(trace))
    total = sess.get("episode_length")
    return {
        "session_id": sd.name,
        "env": sess.get("env"),
        "persona": sess.get("persona"),
        "utility_persona": sess.get("utility"),
        "seed": sess.get("seed"),
        "init_idx": sess.get("init_idx"),
        "steps": steps,
        "episode_length": total,
        "finished": _episode_done(trace) or (isinstance(total, int) and steps >= total),
        "utility": _trace_utility(trace),
        "forked_from": sess.get("forked_from"),
    }


def cmd_list(args: argparse.Namespace) -> None:
    """Every session under the sessions root, best utility first."""
    rows = [_session_row(d) for d in sorted(SESSIONS_ROOT.glob("*")) if d.is_dir()]
    rows = [r for r in rows if r
            and (not args.env or r["env"] == args.env)
            and (not args.persona or r["persona"] == args.persona)]
    rows.sort(key=lambda r: (r["utility"] is None, -(r["utility"] or 0.0), r["session_id"]))
    if args.json:
        print(json.dumps(rows, indent=1))
        return
    if not rows:
        print(f"no sessions under {SESSIONS_ROOT}")
        return
    print(f"{'session':28s} {'env':16s} {'persona':28s} {'seed':>4s} {'steps':>7s} "
          f"{'done':>5s} {'utility':>10s}")
    for r in rows:
        util = f"{r['utility']:10.4f}" if r["utility"] is not None else f"{'-':>10s}"
        steps = f"{r['steps']}/{r['episode_length']}"
        print(f"{r['session_id']:28s} {str(r['env']):16s} {str(r['persona']):28s} "
              f"{str(r['seed']):>4s} {steps:>7s} {str(r['finished']):>5s} {util}")


#: init settings filled from ``environments/<env>/benchmark/manifest.yaml`` when omitted,
#: and the fallback when the manifest has none.
_MANIFEST_DYNAMICS = (
    ("dynamics_model", "model", "gpt-6.1-sol"),
    ("dynamics_prompt", "prompt", None),
    ("dynamics_reasoning_effort", "reasoning_effort", "medium"),
    ("dynamics_max_tokens", "max_tokens", None),
)


def _manifest_case_utility(manifest: Dict[str, Any], persona: str, init_idx: int | None) -> str | None:
    """The utility of the manifest case for ``persona`` (and ``init_idx`` when given)."""
    run = manifest.get("run") or {}
    defaults = run.get("case_defaults") or {}
    found = set()
    for case in run.get("cases") or []:
        case = {**defaults, **case}
        fields = {k: str(v).format(id=case.get("id")) if isinstance(v, str) else v
                  for k, v in case.items()}
        if fields.get("persona") != persona:
            continue
        if init_idx is not None and fields.get("init_idx") is not None \
                and int(fields["init_idx"]) != int(init_idx):
            continue
        if fields.get("utility"):
            found.add(fields["utility"])
    return found.pop() if len(found) == 1 else None


def _apply_manifest_defaults(args: argparse.Namespace) -> None:
    """Fill init settings the caller omitted from the env's benchmark manifest."""
    manifest: Dict[str, Any] = {}
    from fuzzy_bench.runtime.loader import benchmark_path
    path = benchmark_path(args.env, "manifest.yaml")
    if path.exists():
        import yaml
        manifest = yaml.safe_load(path.read_text()) or {}
    dynamics = manifest.get("dynamics") or {}
    for attr, key, fallback in _MANIFEST_DYNAMICS:
        if getattr(args, attr) is None:
            setattr(args, attr, dynamics.get(key, fallback))
    if args.utility is None:
        args.utility = _manifest_case_utility(manifest, args.persona, args.init_idx)


def main():
    global SESSIONS_ROOT
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--sessions-root", default=None,
                    help=f"Directory holding the sessions (default: {DEFAULT_SESSIONS_ROOT}).")
    # Also accepted after the command; there it overrides the top-level value.
    root_opt = argparse.ArgumentParser(add_help=False)
    root_opt.add_argument("--sessions-root", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    sub = ap.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Create a new session.", allow_abbrev=False,
                            parents=[root_opt])
    p_init.add_argument("--session-id", required=True)
    p_init.add_argument("--env", required=True)
    p_init.add_argument("--persona", required=True)
    p_init.add_argument("--utility", default=None,
                        help="Utility persona for scoring (default: the utility of the env "
                             "manifest's case for --persona, else --persona). "
                             "e.g. --persona balanced_contender --utility rings_balanced_contender.")
    p_init.add_argument("--seed", type=int, default=0)
    p_init.add_argument("--state-init-dir", default="state_init")
    p_init.add_argument("--init-idx", type=int, default=None)
    p_init.add_argument("--dynamics-model", default=None,
                        help="Dynamics model (default: the env manifest's, else gpt-6.1-sol).")
    p_init.add_argument("--dynamics-prompt", default=None,
                        help="Override the env's dynamics prompt filename "
                             "(relative to dynamics/prompts/, e.g. 'v12.md'; default: the env manifest's).")
    p_init.add_argument("--dynamics-reasoning-effort", default=None,
                        help="Dynamics reasoning effort passed to every step "
                             "(default: the env manifest's, else run_episode's).")
    p_init.add_argument("--dynamics-max-tokens", type=int, default=None,
                        help="Dynamics max tokens passed to every step "
                             "(default: the env manifest's, else run_episode's).")
    p_init.add_argument("--driver", default=None,
                        help="Who drives the session (e.g. a model id or 'human'); recorded in trace metadata.")
    p_init.add_argument("--force", action="store_true")
    p_init.set_defaults(func=cmd_init)

    p_step = sub.add_parser("step", help="Advance the episode by one step.", allow_abbrev=False,
                            parents=[root_opt])
    p_step.add_argument("--session-id", required=True)
    p_step.add_argument("--action-file", required=True,
                        help="Path to JSON file with [action] or {'actions': [...]}.")
    p_step.set_defaults(func=cmd_step)

    p_show = sub.add_parser("show", help="Print state + history + env-specific sections.",
                            allow_abbrev=False, parents=[root_opt])
    p_show.add_argument("--session-id", required=True)
    p_show.set_defaults(func=cmd_show)

    p_reset = sub.add_parser("reset", help="Wipe session and re-init same persona/seed.",
                             allow_abbrev=False, parents=[root_opt])
    p_reset.add_argument("--session-id", required=True)
    p_reset.set_defaults(func=cmd_reset)

    p_fork = sub.add_parser("fork", help="Branch a new session from an existing one after N steps.",
                            allow_abbrev=False, parents=[root_opt])
    p_fork.add_argument("--session-id", required=True, help="Source session.")
    p_fork.add_argument("--new-session-id", required=True)
    p_fork.add_argument("--at-step", type=int, required=True,
                        help="Keep the source's steps 1..N; the next `step` is N+1.")
    p_fork.add_argument("--force", action="store_true")
    p_fork.set_defaults(func=cmd_fork)

    p_list = sub.add_parser("list", help="Every session, best utility first.",
                            allow_abbrev=False, parents=[root_opt])
    p_list.add_argument("--env", default=None, help="Only sessions of this env.")
    p_list.add_argument("--persona", default=None, help="Only sessions of this persona.")
    p_list.add_argument("--json", action="store_true")
    p_list.set_defaults(func=cmd_list)

    args = ap.parse_args()
    if args.sessions_root:
        SESSIONS_ROOT = Path(args.sessions_root).resolve()
    if args.command == "init":
        _apply_manifest_defaults(args)
    args.func(args)


if __name__ == "__main__":
    main()
