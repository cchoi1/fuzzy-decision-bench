"""`fuzzy-bench build`: start a new environment, and check one against the release contract.

    fuzzy-bench build scaffold NAME   write a minimal, runnable environment folder
    fuzzy-bench build validate NAME   check its files against the schemas and reset it
                                      with no-op dynamics (no API calls)
    fuzzy-bench build freeze-bank NAME --per-persona N [--seed S] [--splits dev=2,test=2,heldout=1]
                                      sample the frozen bank from init.yaml into
                                      state_init/init_states.yaml and state_init/manifest.json

The env-builder skill (`env-builder/`) is the guide to everything between
those two commands. The scaffold writes every file of the standard outline:

    README.md  design_proposal.md  state.yaml  action.yaml  utility.yaml
    init_decomposition.md  init.yaml  state_init/init_states.yaml
    dynamics.yaml  output_contract.yaml  dynamics/prompts/main.md
    updates/__init__.py  updates/common.py  validation.py  eval_cases.yaml
    __init__.py  plugin.py  scripted_reference.py

Templates substitute `{name}` (the package name) and `{title}` (its display name)
by plain text replacement, so code braces need no escaping.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fuzzy_bench.runtime.loader import load_environment, load_yaml, validate_environment_contract
from fuzzy_bench.runtime.env import MDPEnv


FILES = {
    "__init__.py": '"""{title} environment."""\n',
    "README.md": """# {title}

TODO: one paragraph on what this environment models: who decides, what they
optimize, the step cadence and the horizon.

## Files

| File | Purpose |
|---|---|
| `design_proposal.md` | Decision-maker, objective, cadence, horizon, tradeoffs, open questions |
| `state.yaml` | State variables: type, range or values, who updates it, limits, visibility |
| `action.yaml` | Action groups and actions with their arguments and constraints |
| `utility.yaml` | Utility formula over state variables, one per objective (persona) |
| `init_decomposition.md` | Archetypes and the variables sampled for each (approved by the designer) |
| `init.yaml` | Recipe for sampling initial states |
| `state_init/init_states.yaml` | Frozen initial states, generated from `init.yaml` (a one-state placeholder until you generate the real bank) |
| `dynamics.yaml` | Dynamics LLM calls and engine phases, in order |
| `output_contract.yaml` | Typed fields of each dynamics LLM judgment |
| `dynamics/prompts/main.md` | Dynamics prompt |
| `updates/*.py` | Code engine rules specific to this environment (`common.py` to start) |
| `validation.py` | Extra action checks specific to this environment, named by `action.yaml` |
| `eval_cases.yaml` | Calibration checks, split into dev and held-out |
| `plugin.py` | `Plugin`: engine hooks around each step (rolls, bookkeeping, terminal checks) |
| `scripted_reference.py` | `act()`: the lower-bound policy run by `--agent scripted_reference` |

The design itself is in [design_proposal.md](design_proposal.md). The [env-builder skill](../../env-builder/SKILL.md) walks through the design,
with templates and guides. See the acceptance checklist in
[CONTRIBUTING.md](../../CONTRIBUTING.md#adding-a-new-environment).

## Evaluation

TODO: add `environments/{name}/benchmark/manifest.yaml` (cases, seeds, dynamics model) and
`environments/{name}/benchmark/bounds.yaml`, then check the launch with
`fuzzy-bench eval {name} plan`. Record the calibration evidence and bounds here.
""",
    "design_proposal.md": """# {title}: design proposal

Record every design choice here before drafting the schemas, and keep it current.

- Decision-maker: TODO
- Objective: TODO
- Cadence and horizon: TODO
- Exogenous variables: TODO
- Terminal outcomes: TODO
- Candidate state variables: TODO
- Candidate actions: TODO
- Engine-owned mechanics (clock, budgets, eligibility, bookkeeping): TODO
- LLM-owned judgments: TODO
- Key tradeoffs: TODO
- Assumptions: TODO
- Out of scope: TODO
- Representative good and bad trajectories: TODO

## Open questions

Each with the options and a recommended answer for the designer.

- TODO
""",
    "init_decomposition.md": """# {title}: initial-state archetypes

One row per archetype: a high-level description of the starting situation and the
state variables that vary within it. The designer approves these before `init.yaml`
is written and the bank is generated.

| Archetype (persona) | Description | Variables sampled | Fixed variables |
|---|---|---|---|
| default | TODO | TODO | TODO |
""",
    "init.yaml": """# Recipe for sampling initial states (the v1 format read by
# fuzzy_bench/runtime/initial_state.py). Evaluation starts from the frozen bank in
# state_init/init_states.yaml, which is generated from this recipe; when the bank has
# no states for a persona, reset draws one from here instead.
domain: {name}
version: v1
defaults:
  numeric_with_range: uniform_range
  enum: uniform
  list: empty
  record: empty
joint: []
personas:
- name: default
  weight: 1.0
  description: Replace with the archetypes in init_decomposition.md.
  overrides:
    progress:
      distribution: fixed
      value: 0.0
""",
    "output_contract.yaml": """# Typed fields of each dynamics LLM judgment that returns rows beyond state
# changes (decisions, offers, deals). See fuzzy_bench/runtime/output_contract.py
# for the format. Empty until the dynamics returns such rows.
schemas: {}
arrays: {}
""",
    "state.yaml": """domain:
  name: {name}
  display_name: {title}
  episode_length: 10
  dynamics:
    llm_prompt: dynamics/prompts/main.md
groups:
  - name: progress
    description: Minimal scaffold group; replace during authoring.
factors:
  - name: progress
    group: progress
    type: continuous
    range: [0.0, 1.0]
    init: {value: 0.0}
    update: {mode: delta, owner: llm}   # how it may change, and who may change it
    description: Replace with a domain-grounded factor.
""",
    "action.yaml": """domain: {name}
validation_extensions:
- validation:validate_action_rules
groups:
  - name: decisions
    kind: parameter_set
parameters:
  - name: decision
    parameter_group: decisions
    operator_form: selection
    type: enum
    values: [act, wait]
    default: wait
    description: Replace with the domain action interface.
""",
    "utility.yaml": """domain: {name}
shared: {}
personas:
  - name: default
    display_name: Default objective
    description: Replace this placeholder objective during authoring.
    formula: progress
""",
    "dynamics.yaml": """# Optional. Without this file the environment runs one implicit LLM phase using
# the prompt named in state.yaml. Add engine phases here (type: code) when
# deterministic mechanics run before or after the LLM transition.
phases:
  - name: unified_dynamics
    type: llm
    owner: llm
    prompt: dynamics/prompts/main.md
    output: transition
""",
    "dynamics/prompts/main.md": """# {title} dynamics

Use the current state and action to emit one schema-valid transition.
Update only LLM-owned factors. Explain causal changes in the required audit field.
""",
    "state_init/init_states.yaml": """# Frozen bank of starting states: one top-level key per persona (`--persona NAME`),
# each a list of complete states (every factor in state.yaml). This one-state
# placeholder lets the scaffold run; replace it with `fuzzy-bench build freeze-bank {name}`,
# which samples init.yaml (env-builder/references/initial-states.md). Never edit states by hand.
default:
  - progress: 0.0
""",
    "eval_cases.yaml": """environment: {name}
dev:
  smoke: []
  adversarial: []
  counterfactual: []
  trajectories: []
heldout:
  smoke: []
  adversarial: []
  counterfactual: []
  trajectories: []
""",
    "plugin.py": '''"""{title} environment plugin.

The engine calls these hooks around every step (see
``fuzzy_bench.runtime.plugin_base`` for the full list and their order). Keep
exact mechanics here or in ``updates/``; leave context-dependent judgments to
the dynamics prompt. Every hook below currently keeps the base behavior.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Tuple

from fuzzy_bench.runtime.plugin_base import EnvironmentPlugin

from .updates.common import NOOP_ACTION


class Plugin(EnvironmentPlugin):
    def on_reset(self, env: Any) -> None:
        """Adjust ``env.state`` once after the initial state is loaded."""

    def pre_dynamics(
        self, env: Any, action: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Apply engine-owned effects of the action before the LLM transition.

        Returns the (possibly rewritten) action and a context dict that is
        passed on to ``post_dynamics``.
        """
        return action, {}

    def dynamics_prompt_context(
        self,
        env: Any,
        state: Dict[str, Any],
        action: Dict[str, Any],
        step: int,
        labels: Any = None,
    ) -> str:
        """Per-step text added to the dynamics request (e.g. engine roll results)."""
        return ""

    def post_dynamics(
        self,
        env: Any,
        action: Dict[str, Any],
        transition: Any,
        context: Dict[str, Any],
    ) -> None:
        """Apply engine-owned bookkeeping after the LLM transition (clock, budgets)."""

    def resolve_outcomes(
        self,
        state: Dict[str, Any],
        action: Dict[str, Any],
        step: int,
        rng: Any,
        *,
        resolution_history: List[Dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Resolve stochastic outcome factors with ``rng``; return factor updates."""
        return {}

    def is_terminal(self, env: Any, state: Dict[str, Any]) -> bool:
        """End the episode early on a content-driven terminal state."""
        return False

    def fallback_action(self) -> Dict[str, Any]:
        """The safe action used when the agent's action cannot be repaired."""
        return deepcopy(NOOP_ACTION)
''',
    "scripted_reference.py": '''"""Scripted reference (lower bound) for {title}, run by fuzzy_bench.agents.ScriptedReferenceAgent.

TODO: replace with a simple, plausible policy that makes no LLM calls. It
currently takes the no-op action every step.
"""

from __future__ import annotations

from copy import deepcopy

from .updates.common import NOOP_ACTION


def act(state, env, step):
    """Return this step's action from the agent-visible state."""
    return deepcopy(NOOP_ACTION)
''',
    "updates/__init__.py": '"""Deterministic factor-family updates for {name}."""\n',
    "updates/common.py": '''"""Environment-wide helpers and constants for {name}."""

from __future__ import annotations

from typing import Any

PROGRESS_MAX = 1.0

NOOP_ACTION = {"decisions": {"decision": "wait"}}


def to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
''',
    "validation.py": '''"""Action-time validation extensions for {name}.

Wired via ``validation_extensions`` in action.yaml. The engine has already
checked types, enums and ranges; these functions add domain rules that depend
on the state. Errors appended to ``errors`` reject the action and ask the
agent to resubmit.
"""

from __future__ import annotations

from typing import Any, Dict, List

from .updates.common import PROGRESS_MAX, to_float


def validate_action_rules(
    coerced_action: Dict[str, Any],
    step: int,
    state: Dict[str, Any],
    active_structural: Dict[str, Dict[str, Any]],
    errors: List[str],
    *,
    validation_context: Dict[str, Any] | None = None,
) -> None:
    """Entry point for action.yaml ``validation_extensions``."""
    decisions = coerced_action.get("decisions") or {}
    if decisions.get("decision") == "act" and to_float(state.get("progress")) >= PROGRESS_MAX:
        errors.append("decision=act is not allowed: progress is already at its maximum.")
''',
}


def scaffold_environment(name: str, root: str | Path, *, force: bool = False) -> Path:
    if not name.replace("_", "").isalnum() or name.startswith("_") or name != name.lower():
        raise ValueError("environment name must use lowercase letters, digits, and underscores")
    target = Path(root) / name
    title = name.replace("_", " ").title()
    if not force:
        for relative in FILES:
            if (target / relative).exists():
                raise FileExistsError(f"refusing to overwrite {target / relative}")
    for relative, template in FILES.items():
        path = target / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(template.replace("{name}", name).replace("{title}", title))
    return target


def bank_personas(env_dir: str | Path) -> list[str]:
    """Persona keys of the frozen bank, `state_init/init_states.yaml` (keys starting with `_` are metadata)."""
    path = Path(env_dir) / "state_init" / "init_states.yaml"
    bank = load_yaml(path) if path.exists() else {}
    return [str(key) for key in (bank or {}) if not str(key).startswith("_")]


def default_personas(cfg: dict) -> tuple[str, str]:
    """The starting-state persona and utility persona commands use when none is given.

    The persona is the bank's first key (else the first `init_subtypes.yaml` key, else
    `default`); the utility persona is the first one in `utility.yaml`.
    """
    env_dir = Path(cfg["env_dir"])
    personas = bank_personas(env_dir)
    if personas:
        persona = personas[0]
    else:
        subtype_path = env_dir / "state_init" / "init_subtypes.yaml"
        subtypes = load_yaml(subtype_path) if subtype_path.exists() else {}
        persona = next(iter(subtypes or {}), "default")
    utility_personas = (cfg.get("utility") or {}).get("personas") or []
    if isinstance(utility_personas, list):
        utility = next(
            (item.get("name") for item in utility_personas if isinstance(item, dict) and item.get("name")),
            persona,
        )
    else:
        utility = next(iter(utility_personas), persona)
    return persona, utility


def validate_environment(name: str, *, smoke_reset: bool = True) -> list[str]:
    """Contract errors, then (with `smoke_reset`) a no-API check that the environment runs.

    The run check resets every persona in the frozen bank and, when the environment has
    `scripted_reference.py`, takes one step with its action and no-op dynamics, so
    missing plugin hooks and invalid actions fail here rather than in a paid run.
    """
    errors = list(validate_environment_contract(name))
    if not smoke_reset or errors:
        return errors
    try:
        cfg = load_environment(name)
    except Exception as exc:  # pragma: no cover - surfaced to CLI
        return [f"load failed: {exc}"]
    env_dir = Path(cfg["env_dir"])
    personas = bank_personas(env_dir)
    if not personas:
        return [
            f"no starting states: add the frozen bank {env_dir / 'state_init' / 'init_states.yaml'} "
            "(one top-level key per persona, each a list of complete states)"
        ]
    _, utility = default_personas(cfg)
    for persona in personas:
        try:
            MDPEnv(name, persona=persona, utility_persona=utility, dynamics_mode="noop").reset()
        except Exception as exc:  # pragma: no cover - surfaced to CLI
            errors.append(f"reset failed for persona {persona!r}: {exc}")
    if errors or not (env_dir / "scripted_reference.py").exists():
        return errors
    try:
        from fuzzy_bench.agents.base import filter_state_for_agent
        from fuzzy_bench.agents.scripted_reference import ScriptedReferenceAgent

        env = MDPEnv(name, persona=personas[0], utility_persona=utility, dynamics_mode="noop", init_idx=0)
        state = env.reset()
        action = ScriptedReferenceAgent().select_action(filter_state_for_agent(state, env.state_cfg), env, 1)
        _, _, _, info = env.step(action)
        if not info.get("valid_action", True):
            errors.append(f"step 1 with scripted_reference: action rejected: {info.get('errors')}")
    except Exception as exc:  # pragma: no cover - surfaced to CLI
        errors.append(f"step 1 with scripted_reference and no-op dynamics failed: {type(exc).__name__}: {exc}")
    return errors


def parse_splits(text: str | None) -> dict[str, int]:
    """`dev=2,test=2,heldout=1` -> {"dev": 2, "test": 2, "heldout": 1}."""
    splits: dict[str, int] = {}
    for part in (text or "").split(","):
        if not part.strip():
            continue
        key, _, count = part.partition("=")
        if not key.strip() or not count.strip().isdigit():
            raise ValueError(f"bad split {part!r}: use name=count, for example dev=2")
        splits[key.strip()] = int(count)
    return splits


def freeze_bank(name: str, per_persona: int, *, seed: int = 0, splits: dict[str, int] | None = None,
                force: bool = False) -> Path:
    """Sample the frozen bank from `init.yaml` and record how it was made.

    For each persona in `init.yaml` (or `default` when it lists none), draws `per_persona`
    states, the i-th from its own RNG seeded by (seed, persona, i), so adding personas or
    states never changes the ones already drawn. Writes `state_init/init_states.yaml`
    and `state_init/manifest.json`. `splits` assigns each persona's states, in order, to
    named splits (dev, test, heldout); the counts must add up to `per_persona`.
    A bank that already has a `manifest.json` is frozen: replacing it needs `force`.
    """
    import datetime
    import json
    import random

    import yaml

    from fuzzy_bench.runtime.initial_state import InitSchema, is_v2
    from fuzzy_bench.runtime.state import StateSchema

    if per_persona < 1:
        raise ValueError("--per-persona must be at least 1")
    splits = splits or {}
    if splits and sum(splits.values()) != per_persona:
        raise ValueError(f"split counts add up to {sum(splits.values())}, not --per-persona {per_persona}")
    cfg = load_environment(name)
    env_dir = Path(cfg["env_dir"])
    init_path = env_dir / "init.yaml"
    if not init_path.exists():
        raise ValueError(f"{init_path} does not exist: write the sampling recipe first")
    raw = load_yaml(init_path) or {}
    if is_v2(raw):
        raise ValueError("init.yaml uses the v2 format, which this command does not sample; use the v1 format")
    out_dir = env_dir / "state_init"
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists() and not force:
        raise FileExistsError(f"{manifest_path} exists, so the bank is frozen; pass --force to replace it")
    state_schema = StateSchema.from_dict(cfg["state"])
    schema = InitSchema.from_dict(raw, state_schema)
    problems = [str(item) for item in schema.issues if item.is_error]
    if problems:
        raise ValueError("init.yaml: " + "; ".join(problems))
    personas = [str(p["name"]) for p in raw.get("personas") or [] if isinstance(p, dict) and p.get("name")]
    personas = personas or ["default"]
    bank = {
        persona: [
            schema.sample(state_schema, random.Random(f"{seed}:{persona}:{index}"),
                          persona=None if persona == "default" and not raw.get("personas") else persona)
            for index in range(per_persona)
        ]
        for persona in personas
    }
    assignment: dict[str, list[int]] = {}
    start = 0
    for split, count in splits.items():
        assignment[split] = list(range(start, start + count))
        start += count
    out_dir.mkdir(parents=True, exist_ok=True)
    header = (f"# Frozen bank generated from init.yaml by `fuzzy-bench build freeze-bank {name}`;\n"
              "# see manifest.json. Never edit these states by hand: change init.yaml and regenerate.\n")
    (out_dir / "init_states.yaml").write_text(
        header + yaml.safe_dump(bank, sort_keys=False, allow_unicode=True))
    manifest = dict(
        recipe="init.yaml",
        generator="fuzzy-bench build freeze-bank",
        seed=seed,
        per_persona=per_persona,
        personas=personas,
        splits=assignment,
        created=datetime.date.today().isoformat(),
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return out_dir


def calibration_warnings(name: str) -> list[str]:
    """Expectations in eval_cases.yaml that the calibration runner does not check."""
    cfg = load_environment(name)
    path = Path(cfg["env_dir"]) / "eval_cases.yaml"
    if not path.exists():
        return []
    from fuzzy_bench.calibration.suite import CalibrationSuite

    return [str(item) for item in CalibrationSuite.from_path(path).issues if not item.is_error]


def main() -> None:
    parser = argparse.ArgumentParser(prog="fuzzy-bench build")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("scaffold")
    create.add_argument("name")
    create.add_argument("--root", default="environments",
                        help="folder to create the environment in (default: environments/)")
    create.add_argument("--force", action="store_true")
    check = commands.add_parser("validate")
    check.add_argument("name")
    bank = commands.add_parser("freeze-bank", help="sample the frozen bank from init.yaml")
    bank.add_argument("name")
    bank.add_argument("--per-persona", type=int, required=True, help="states to draw for each persona")
    bank.add_argument("--seed", type=int, default=0)
    bank.add_argument("--splits", help="state indices per split, in order, e.g. dev=2,test=2,heldout=1")
    bank.add_argument("--force", action="store_true", help="replace a bank that already has a manifest.json")
    args = parser.parse_args()

    if args.command == "freeze-bank":
        try:
            out = freeze_bank(args.name, args.per_persona, seed=args.seed,
                              splits=parse_splits(args.splits), force=args.force)
        except (ValueError, FileExistsError) as exc:
            raise SystemExit(f"freeze-bank: {exc}")
        print(f"wrote {out / 'init_states.yaml'} and {out / 'manifest.json'}\n"
              f"next: fuzzy-bench build validate {args.name}")
        return

    if args.command == "scaffold":
        target = scaffold_environment(args.name, Path(args.root), force=args.force).resolve()
        print(f"created {target}\n"
              "next:\n"
              "  1. follow env-builder/SKILL.md to design the state, actions, utility and dynamics prompt\n"
              f"  2. fuzzy-bench build freeze-bank {args.name} --per-persona N   (samples init.yaml)\n"
              f"  3. fuzzy-bench build validate {args.name}\n"
              f"  4. fuzzy-bench episode --env {args.name} --persona PERSONA --agent scripted_reference "
              "--dynamics-mode noop   (PERSONA: a top-level key in state_init/init_states.yaml; no API calls)")
        return
    errors = validate_environment(args.name)
    if errors:
        raise SystemExit("\n".join(errors))
    for warning in calibration_warnings(args.name):
        print(f"warning: eval_cases.yaml: {warning}")
    print(f"{args.name}: valid")



if __name__ == "__main__":
    main()
