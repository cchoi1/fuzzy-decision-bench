"""Replay recorded episode traces through this release with their recorded dynamics replies (no API calls).

    python -m validation.replay_recorded TRACE.json [TRACE.json ...] [--json report.json]

For each trace, this builds the same environment (env, persona, utility, init index, seed), plays the recorded
actions in order, and answers every dynamics request from the trace instead of a model. After every step it
compares the engine state with the state the trace recorded, and at the end it compares the final utility.
Each trace is reported as a match, or with its first divergent step and the keys that differ.

Where the replies come from:
  career_planning, nfl_head_coach  `steps[i].dynamics_calls[*].raw_response` (or the single `dynamics_call`):
      the model's raw text, served in order. A call recorded as an API failure (no reply) is replayed as
      provider errors, so the engine carries the state forward as it did then. The system prompt and user
      message the release builds are also compared with the recorded ones.
  startup (traces from startup_v11)  the traces keep each month's parsed stage outputs
      (`execution_stages[0].raw_output`), not the raw text, so each stage request (execution, commercial,
      capital) is answered with that stage's own families from the record. The horizon valuation calls are
      answered with the marks the final state recorded (`_private.terminal_marks`), one per call.

What is compared after each step:
  traces with `resume_snapshot` (full precision): state, step count, RNG state, outcome history and the
      plugin's runtime attributes, exactly.
  traces without it (startup): the recorded `_gt_next_state` (top-level floats rounded to 4 places, nested
      values exact); the final full-precision `resume` block is compared at the end.
  State the release deliberately no longer writes is skipped; see IGNORED_PATHS.

Only the final applied action of a step is replayed. Actions the engine rejected first are not recorded as
actions, and a rejection changes no state (validation and `check_early_return` are pure), so skipping them is
exact. One known difference is replayed, not hidden: the startup_v11 engine ignored undeclared top-level action
keys, while the release rejects them; such an action is replayed without those keys and listed under
`rejected_unknown_keys`. Retries inside one dynamics call keep only the last reply in the trace; it is served to the first
request, so a step whose recorded reply needed repair (a partial-field retry) would show up as an extra request.
"""
from __future__ import annotations

import argparse
import json
import re
import socket
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

ENV_ALIASES = {"startup_v11": "startup"}  # the name the evaluated environment had before release

# State the evaluated code wrote that the release no longer keeps, left out of the comparison. Each entry was
# write-only on the evaluated path (nothing read it there), so dropping it cannot change any outcome.
#   startup _private.reported_blockers: startup_v11 updates/judgments.py appended each offer's top_blockers here;
#       its only reader, updates/build.py:_reported, ran only with the blocker_ids fix off, and every evaluated
#       run had all fixes on. The release keeps the blocker_ids path (build.note_reported / blocker_catalog) only.
IGNORED_PATHS = {"startup": [("_private", "reported_blockers")]}


class ReplayOverrun(BaseException):
    """The engine asked for more dynamics replies than the trace recorded for this step.

    A BaseException, so the dynamics model's retry loop (which catches Exception) cannot swallow it."""


class RecordedAPIFailure(Exception):
    """Stands in for a provider error at a step where the trace recorded that the API never answered."""


API_FAILURE = object()  # reply marker: every request this step fails, as it did when the trace was recorded


class ReplayClient:
    """The only LLM client in a replay: `chat()` returns the next recorded reply for the current step."""

    def __init__(self) -> None:
        self.replies: List[Any] = []
        self.calls: List[list] = []

    def load(self, replies: List[Any]) -> None:
        self.replies, self.calls = list(replies), []

    def chat(self, messages, response_format=None, **kwargs):
        self.calls.append(messages)
        if not self.replies:
            raise ReplayOverrun(f"dynamics request {len(self.calls)} has no recorded reply")
        if self.replies[0] is API_FAILURE:
            raise RecordedAPIFailure("recorded API failure")
        reply = self.replies.pop(0)
        content = reply(messages) if callable(reply) else reply
        return SimpleNamespace(content=content, input_tokens=0, output_tokens=0,
                               cache_read_tokens=0, cache_creation_tokens=0)


def block_network() -> None:
    """Fail loudly on any socket connection or real client construction."""
    def refuse(*args, **kwargs):
        raise RuntimeError("network access attempted during an offline replay")
    socket.socket.connect = refuse
    socket.create_connection = refuse
    import fuzzy_bench.runtime.dynamics as dynamics  # no real waiting between replayed API failures
    dynamics.time = SimpleNamespace(monotonic=dynamics.time.monotonic, sleep=lambda seconds: None)
    import fuzzy_bench.llm as llm
    llm.create_llm_client = refuse


# ── Comparison ──────────────────────────────────────────────────────────

def _plain(value: Any) -> Any:
    """JSON round trip: tuples become lists, as in the saved trace."""
    return json.loads(json.dumps(value, default=str))


def _round_top(state: Dict[str, Any]) -> Dict[str, Any]:
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in state.items()}


def drop_ignored(state: Any, env_name: str) -> Any:
    state = deepcopy(state)
    for path in IGNORED_PATHS.get(env_name, []):
        node = state
        for key in path[:-1]:
            node = node.get(key) if isinstance(node, dict) else None
        if isinstance(node, dict):
            node.pop(path[-1], None)
    return state


def diff_paths(a: Any, b: Any, path: str = "", out: List[str] | None = None, limit: int = 12) -> List[str]:
    """Paths where `a` (replayed) and `b` (recorded) differ, at most `limit`."""
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b), key=str):
            if key not in a or key not in b:
                out.append(f"{path}.{key}" + (" (only recorded)" if key not in a else " (only replayed)"))
            else:
                diff_paths(a[key], b[key], f"{path}.{key}", out, limit)
            if len(out) >= limit:
                break
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            diff_paths(x, y, f"{path}[{i}]", out, limit)
    elif a != b:
        shown = lambda v: (json.dumps(v, default=str)[:80])
        out.append(f"{path}: replayed {shown(a)} != recorded {shown(b)}")
    return out


# ── Recorded replies ────────────────────────────────────────────────────

def recorded_raw_replies(step: Dict[str, Any]) -> List[Any]:
    """The step's raw replies in order. A call the trace records as an API failure (no reply at all) is replayed
    as provider errors; the dynamics model then carries the state forward exactly as it did originally."""
    calls = step.get("dynamics_calls") or ([step["dynamics_call"]] if step.get("dynamics_call") else [])
    replies: List[Any] = []
    for call in calls:
        failure = (call.get("dynamics_meta") or {}).get("dynamics_failure") or {}
        replies.append(API_FAILURE if not call.get("raw_response") and failure.get("type") == "api_failure"
                       else call.get("raw_response", ""))
    return replies


def startup_replies(step: Dict[str, Any], final_marks: List[Any], is_last: bool, called: List[str]) -> list:
    """Reply makers for one startup month: each reads the stage from the request and answers from the record.

    Two trace formats exist. Traces from the `startup` runner record each stage call in
    `step["dynamics_calls"]` (with `stage` and `raw_response`); those replies are fed back in order.
    Older `startup_v11` traces keep only the merged stage outputs in
    `execution_stages[staged_dynamics].raw_output`; those are split back into one reply per stage.
    """
    calls = step.get("dynamics_calls") or []
    if calls and not step.get("result", {}).get("execution_stages"):
        queues: Dict[str, List[str]] = {}
        for call in calls:
            queues.setdefault(call.get("stage"), []).append(call.get("raw_response") or "")

        def answer_recorded(messages):
            stage = re.search(r"## Stage: (\w+)\.", json.dumps(messages)).group(1)
            called.append(stage)
            queue = queues.get(stage) or []
            if not queue:
                raise ReplayOverrun(f"no recorded reply left for stage {stage}")
            return queue.pop(0)

        return [answer_recorded] * 32

    from fuzzy_bench.runtime.loader import import_env_module
    families = import_env_module("startup", "updates.staged_dynamics").FAMILIES
    raw = next((s.get("raw_output") for s in step["result"].get("execution_stages") or []
                if s.get("name") == "staged_dynamics"), None) or {}
    summaries = dict(re.findall(r"(?ms)^(execution|commercial|capital): (.*?)(?=^(?:execution|commercial|capital): |\Z)",
                                str(raw.get("reasoning_summary") or "")))
    marks = list(final_marks) if is_last else []

    def answer(messages):
        stage = re.search(r"## Stage: (\w+)\.", json.dumps(messages)).group(1)
        called.append(stage)
        if stage == "valuation":
            if not marks:
                raise ReplayOverrun("valuation request with no recorded mark left")
            return json.dumps({"terminal_marks": [marks.pop(0)], "reasoning_summary": "recorded mark"})
        reply = {fam: raw.get(fam) or [] for fam in families[stage]}
        reply["reasoning_summary"] = summaries.get(stage, "").strip() or f"{stage} (recorded)"
        return json.dumps(reply)

    return [answer] * 32  # more than any month needs; unused makers are discarded


# ── Replay ──────────────────────────────────────────────────────────────

def build_env(trace: Dict[str, Any], client: ReplayClient):
    from fuzzy_bench.runtime.env import MDPEnv
    from fuzzy_bench.runtime.loader import load_environment
    meta = trace["metadata"]
    env_name = ENV_ALIASES.get(meta["env"], meta["env"])
    env_dir = Path(load_environment(env_name)["env_dir"])
    notes = []
    prompt = meta.get("dynamics_prompt")
    if prompt and not (env_dir / "dynamics" / "prompts" / prompt).exists():
        notes.append(f"dynamics prompt {prompt!r} is not in the release; using the default")
        prompt = None
    init_dir = meta.get("state_init_dir")
    if init_dir and not (env_dir / init_dir).exists():
        notes.append(f"state_init_dir {init_dir!r} is not in the release; using the default bank")
        init_dir = None
    env = MDPEnv(env_name, persona=meta["persona"], seed=int(meta["seed"]), llm_client=client,
                 dynamics_model=meta.get("dynamics_model") or "gpt-5.5",
                 dynamics_temperature=float(meta.get("dynamics_temperature") or 0.0),
                 dynamics_prompt=prompt, init_idx=trace.get("init_index"), state_init_dir=init_dir,
                 utility_persona=meta.get("utility_persona"))
    return env, notes


def replay_trace(trace: Dict[str, Any], name: str = "") -> Dict[str, Any]:
    from fuzzy_bench.runtime.utility import compute_reward
    client = ReplayClient()
    env, notes = build_env(trace, client)
    report: Dict[str, Any] = {"trace": name, "env": env.env_name, "notes": notes, "match": False}
    state = env.reset()
    initial_diff = diff_paths(_plain(_round_top(state)), _plain(trace.get("initial_state") or {}))
    if initial_diff:
        report.update(divergent_step=0, diffs=initial_diff)
        return report

    steps = [s for s in trace["steps"] if (s.get("command") or {}).get("type") == "act"]
    final_marks = ((trace.get("resume") or {}).get("state") or {}).get("_private", {}).get("terminal_marks") or []
    prompt_mismatches: List[str] = []
    for index, step in enumerate(steps, 1):
        called: List[str] = []
        if env.env_name == "startup":
            client.load(startup_replies(step, final_marks, index == len(steps), called))
        else:
            client.load(recorded_raw_replies(step))
        log_start = len(getattr(env.dynamics, "call_log", []))
        action = json.loads(step["command"]["action"])
        try:
            state, _, done, info = env.step(action)
        except ReplayOverrun as exc:
            report.update(divergent_step=index, diffs=[f"engine error: {exc}"])
            return report
        unknown = [m.group(1) for e in info.get("errors") or []
                   for m in [re.fullmatch(r"Unknown action group or field '(.+)'", str(e))] if m]
        if not info.get("valid_action", True) and unknown and len(unknown) == len(info["errors"]):
            # The startup_v11 engine ignored undeclared top-level keys; the release rejects them. Replay what
            # the evaluated engine did (drop them) and record the difference.
            report.setdefault("rejected_unknown_keys", []).append(f"step {index}: {unknown}")
            action = {k: v for k, v in action.items() if k not in unknown}
            state, _, done, info = env.step(action)
        if not info.get("valid_action", True):
            report.update(divergent_step=index, diffs=[f"action rejected: {info.get('errors')}"])
            return report

        diffs: List[str] = []
        if env.env_name == "startup":
            ran = (next((s.get("raw_output") for s in step["result"].get("execution_stages") or []
                         if s.get("name") == "staged_dynamics"), None) or {}).get("dynamics_stages")
            monthly = [s for s in called if s != "valuation"]
            if ran is not None and monthly != ran:
                diffs.append(f"stages run: replayed {monthly} != recorded {ran}")
        elif client.replies and client.replies != [API_FAILURE]:
            diffs.append(f"{len(client.replies)} recorded dynamics replies left unused")
        else:
            recorded = step.get("dynamics_calls") or [step.get("dynamics_call") or {}]
            for got, want in zip(env.dynamics.call_log[log_start:], recorded):
                for field in ("system_prompt", "user_message"):
                    if want.get(field) is not None and got.get(field) != want[field]:
                        # Same lines in another order: Career Planning lists respond_to_opportunity's
                        # control args in frozenset order, which depends on PYTHONHASHSEED.
                        same_lines = sorted(str(got.get(field)).splitlines()) == sorted(want[field].splitlines())
                        prompt_mismatches.append(f"step {index}: {field}" + (" (line order only)" if same_lines else ""))

        snap = step.get("resume_snapshot")
        if snap:
            replayed = {"state": drop_ignored(env.state, env.env_name), "step_count": env.step_count, "rng_state": env.rng.getstate(),
                        "outcome_resolution_history": env._outcome_resolution_history,
                        "plugin_runtime": {k: getattr(env, k) for k in snap.get("plugin_runtime", {})
                                           if hasattr(env, k)}}
            recorded_snap = {k: snap.get(k) for k in replayed}
            recorded_snap["state"] = drop_ignored(recorded_snap["state"], env.env_name)
            diffs += diff_paths(_plain(replayed), _plain(recorded_snap))
        else:
            diffs += diff_paths(_plain(_round_top(drop_ignored(env.state, env.env_name))),
                                _plain(drop_ignored(step["result"]["_gt_next_state"], env.env_name)))
        recorded_utility = step["result"].get("utility")
        utility = compute_reward(env.state, env.persona_cfg, env.shared_utility, env.state_cfg,
                                 trajectory=env.trajectory, include_terminal=False)
        if recorded_utility is not None and abs(utility - float(recorded_utility)) > 1e-9:
            diffs.append(f"step utility: replayed {utility!r} != recorded {recorded_utility!r}")
        if diffs:
            report.update(divergent_step=index, diffs=diffs)
            return report
        if done:
            break

    end = trace.get("resume") or {}
    if end.get("state") is not None:
        diffs = diff_paths(_plain(drop_ignored(env.state, env.env_name)),
                           _plain(drop_ignored(end["state"], env.env_name)))
        if end.get("rng_state") is not None:
            diffs += diff_paths(_plain(env.rng.getstate()), end["rng_state"], ".rng_state")
        if diffs:
            report.update(divergent_step="final resume block", diffs=diffs)
            return report
    final = round(compute_reward(env.state, env.persona_cfg, env.shared_utility, env.state_cfg,
                                 trajectory=env.trajectory, include_terminal=False), 6)
    report.update(steps=env.step_count, final_utility=final, recorded_final_utility=trace.get("final_utility"),
                  prompt_mismatches=prompt_mismatches)
    if trace.get("final_utility") is not None and abs(final - float(trace["final_utility"])) > 1e-6:
        report.update(divergent_step="final utility", diffs=[f"{final} != {trace['final_utility']}"])
        return report
    report["match"] = True
    return report


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("traces", nargs="+", help="trace JSON files ('-' reads one trace from stdin)")
    parser.add_argument("--json", help="also write the per-trace reports here")
    args = parser.parse_args(argv)
    block_network()
    reports = []
    for path in args.traces:
        trace = json.load(sys.stdin) if path == "-" else json.loads(Path(path).read_text())
        try:
            report = replay_trace(trace, path)
        except Exception as exc:  # report and continue with the next trace
            report = {"trace": path, "match": False, "divergent_step": "error", "diffs": [repr(exc)]}
        reports.append(report)
        if report["match"]:
            mismatches = report.get("prompt_mismatches") or []
            order_only = sum("line order only" in m for m in mismatches)
            extra = (f"; prompt line-order-only differences: {order_only}" if order_only else "") + (
                f"; PROMPT CONTENT MISMATCHES: {[m for m in mismatches if 'line order only' not in m]}"
                if len(mismatches) > order_only else "")
            print(f"MATCH    {path}  steps={report['steps']} utility={report['final_utility']}{extra}")
        else:
            print(f"DIVERGE  {path}  at step {report.get('divergent_step')}")
            for line in report.get("diffs", []):
                print(f"           {line}")
        for item in report.get("rejected_unknown_keys", []):
            print(f"           RELEASE REJECTS (evaluated engine ignored): {item}")
        for note in report.get("notes", []):
            print(f"           note: {note}")
        sys.stdout.flush()
    matched = sum(r["match"] for r in reports)
    print(f"\n{matched}/{len(reports)} traces match")
    if args.json:
        Path(args.json).write_text(json.dumps(reports, indent=2, default=str) + "\n")
    return 0 if matched == len(reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
