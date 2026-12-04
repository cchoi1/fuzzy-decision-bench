"""Find, load and check environments.

Environments are not part of the fuzzy_bench package. Each one is a folder
(`state.yaml`, `action.yaml`, ...) that lives in an environment root:

1. every folder listed in the FUZZY_BENCH_ENVS variable (separated by ":"),
2. `environments/` in the current directory,
3. `environments/` next to the fuzzy_bench package (this repository's own).

The first root that has a folder with the name wins.

Environment code never names its own package:

- Python files import each other with relative imports (`from .common import x`).
- Hooks in `action.yaml` and `utility.yaml` are written relative to the
  environment folder: `validation:check`. A hook that starts
  with `fuzzy_bench.` names shared code instead.
- Code outside an environment gets its modules with `import_env_module`.

Inside Python, an environment's modules live under one internal package
(`ENV_PACKAGE`), whose search path is the environment roots.
"""

from __future__ import annotations

import importlib
import os
import sys
import types
from pathlib import Path
from typing import Any, Dict, List

import yaml

from fuzzy_bench.runtime.initial_state import InitSchema, is_v2
from fuzzy_bench.runtime.output_contract import OutputContract
from fuzzy_bench.runtime.plugin_base import read_phases
from fuzzy_bench.runtime.state import StateSchema
from fuzzy_bench.runtime.action import ActionConfig, normalize_action_config

#: The repository that holds the fuzzy_bench package.
REPO_ROOT = Path(__file__).resolve().parents[2]

#: The internal package name that environment modules are imported under.
ENV_PACKAGE = "fuzzy_bench_envs"


def environment_roots() -> List[Path]:
    """Return the folders searched for environments, in search order."""
    roots = [Path(p).expanduser() for p in os.environ.get("FUZZY_BENCH_ENVS", "").split(os.pathsep) if p]
    roots += [Path.cwd() / "environments", REPO_ROOT / "environments"]
    seen, out = set(), []
    for root in roots:
        key = root.resolve()
        if key not in seen and root.is_dir():
            seen.add(key)
            out.append(root.resolve())
    return out


def _env_package() -> types.ModuleType:
    """Create (once) the internal package, and point its search path at the roots."""
    package = sys.modules.get(ENV_PACKAGE)
    if package is None:
        package = types.ModuleType(ENV_PACKAGE, "Environments found by fuzzy_bench.runtime.loader.")
        package.__package__ = ENV_PACKAGE
        package.__path__ = []
        sys.modules[ENV_PACKAGE] = package
    package.__path__[:] = [str(root) for root in environment_roots()]
    return package


def env_module_name(env: str, module: str) -> str:
    """Return the full Python name of `module` (for example `updates.common`) in environment `env`."""
    return f"{ENV_PACKAGE}.{env}.{module}"


def import_env_module(env: str, module: str) -> types.ModuleType:
    """Import `module` (for example `updates.common` or `plugin`) from environment `env`."""
    _env_package()
    return importlib.import_module(env_module_name(env, module))


def qualify_hook(env: str, spec: str) -> str:
    """Turn a hook written relative to the environment folder into a full `module:function` name.

    `updates.x:fn` becomes `<ENV_PACKAGE>.<env>.updates.x:fn`.
    A hook that starts with `fuzzy_bench.` already names shared code and is kept.
    """
    module, sep, attr = spec.strip().partition(":")
    if not sep or module.startswith("fuzzy_bench."):
        return spec
    return f"{env_module_name(env, module)}:{attr}"


def _qualify_hooks(env: str, action: Dict[str, Any], utility: Dict[str, Any]) -> None:
    """Rewrite every hook in the action and utility configs to its full name, in place."""
    for key in ("pre_validation_extensions", "validation_extensions"):
        if isinstance(action.get(key), list):
            action[key] = [qualify_hook(env, s) if isinstance(s, str) else s for s in action[key]]

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "computed_by" and isinstance(v, str) and ":" in v:
                    node[k] = qualify_hook(env, v)
                else:
                    walk(v)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(utility)


_env_package()


def _is_environment(path: Path) -> bool:
    return path.is_dir() and not path.name.startswith(("_", ".")) and (path / "state.yaml").exists()


def list_environments() -> list[str]:
    """Return the names of all environments in all roots."""
    return sorted({d.name for root in environment_roots() for d in root.iterdir() if _is_environment(d)})


def environment_dir(name: str) -> Path:
    """Return the folder of the environment called `name`."""
    for root in environment_roots():
        if _is_environment(root / name):
            return root / name
    raise ValueError(f"Unknown environment: {name!r}. Available: {list_environments()}")


def benchmark_path(name: str, filename: str) -> Path:
    """Return `<environment folder>/benchmark/<filename>` (manifest.yaml or bounds.yaml)."""
    return environment_dir(name) / "benchmark" / filename


#: Dynamics settings for an environment whose manifest names none (the benchmark default).
DEFAULT_DYNAMICS = {"model": "gpt-6.1-sol", "reasoning_effort": "medium"}


def manifest_dynamics(name: str) -> Dict[str, Any]:
    """The dynamics settings the environment's results use: `benchmark/manifest.yaml`'s
    `dynamics:` block, with `DEFAULT_DYNAMICS` filling anything it leaves out."""
    path = benchmark_path(name, "manifest.yaml")
    manifest = (load_yaml(path) or {}) if path.exists() else {}
    return {**DEFAULT_DYNAMICS, **(manifest.get("dynamics") or {})}


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def load_text(path: str | Path) -> str:
    with open(path) as f:
        return f.read()


def _load_optional_yaml(path: Path) -> Dict[str, Any]:
    return load_yaml(path) if path.exists() else {}


def _first_llm_prompt(dynamics_cfg: Dict[str, Any]) -> str | None:
    for phase in dynamics_cfg.get("phases", []) or []:
        if isinstance(phase, dict) and phase.get("type") == "llm" and phase.get("prompt"):
            return str(phase["prompt"])
    return None


def load_environment(name: str, dynamics_prompt: str | None = None) -> Dict[str, Any]:
    """Load all configs for a named environment.

    Every environment has two required files:
      - state.yaml    (factors, groups, initialization, outcomes, exogenous dynamics)
      - action.yaml   (action fields, constraints)

    Optional files:
      - utility.yaml  (shared components, persona definitions)
      - init.yaml     (executable initialization contract for new environments)

    And an LLM dynamics prompt, located in either:
      - dynamics/prompts/*.md
      - dynamics.md (env root)

    Args:
        name: Environment name (e.g. "career_planning").
        dynamics_prompt: Override which prompt file to load. Can be:
            - A filename (e.g. "v2_deltas.md") — looked up under dynamics/prompts/,
              then the environment root.
            - None — uses the default from state.yaml (``dynamics.md``).
    """
    env_dir = environment_dir(name)

    state = load_yaml(env_dir / "state.yaml")
    action = normalize_action_config(load_yaml(env_dir / "action.yaml"))
    utility = _load_optional_yaml(env_dir / "utility.yaml")
    _qualify_hooks(name, action, utility)
    init = _load_optional_yaml(env_dir / "init.yaml")
    dynamics_cfg = _load_optional_yaml(env_dir / "dynamics.yaml")
    output_contract_path = _find_output_contract_path(env_dir)
    output_contract = (
        OutputContract.from_path(output_contract_path)
        if output_contract_path is not None
        else None
    )

    # Domain metadata lives in state.yaml
    domain = state.get("domain", {})

    # Dynamics prompt: explicit override > dynamics.yaml > state.yaml default
    prompt_name = (
        dynamics_prompt
        or _first_llm_prompt(dynamics_cfg)
        or domain.get("dynamics", {}).get("llm_prompt", "dynamics.md")
    )
    prompt_text = _resolve_prompt(env_dir, prompt_name)

    # Prompts can opt into compact schema references without hand-copying
    # state/action descriptions. This is intentionally placeholder-based so
    # existing prompts keep their current text unless they ask for expansion.
    if prompt_text is not None:
        from fuzzy_bench.runtime.schema_reference_prompt import (
            expand_schema_reference_placeholders,
        )

        prompt_text = expand_schema_reference_placeholders(
            prompt_text,
            state_cfg=state,
            action_cfg=action,
        )

    # Auto-append authoritative enum reference from action.yaml so the dynamics
    # LLM can never hallucinate enum values (e.g. emit "advisor_contact_level":
    # "weekly" when only [none, grad_student_only, postdoc_direct,
    # faculty_occasional, faculty_close] are valid). Single source of truth.
    if prompt_text is not None:
        enum_ref = _generate_enum_reference(action)
        if enum_ref:
            prompt_text = prompt_text.rstrip() + "\n\n" + enum_ref + "\n"

    return {
        "domain": domain,
        "state": state,
        "action": action,
        "utility": utility,
        "init": init,
        "dynamics_cfg": dynamics_cfg,
        "dynamics_mode": domain.get("dynamics", {}).get("mode", "llm"),
        "dynamics_prompt": prompt_text,
        "dynamics_prompt_name": prompt_name,
        "output_contract": output_contract,
        "env_dir": str(env_dir),
    }


def _generate_enum_reference(action_cfg: Dict[str, Any]) -> str:
    """Build an authoritative enum-values appendix from action.yaml.

    The dynamics prompt names enum fields (e.g. ``advisor_contact_level``) but
    historically did not enumerate their valid values; the dynamics LLM cannot
    consult action.yaml at runtime, so it would hallucinate plausible-sounding
    values like ``"weekly"`` or ``"legal_analysis"`` that fail action
    validation when echoed into ``committed_action`` payloads. Appending this
    auto-generated reference to the system prompt closes that gap.

    Returns an empty string if the action config has no enum-typed args.
    """
    ta_lines: list[str] = []
    struct_lines: list[str] = []

    for p in action_cfg.get("parameters", []) or []:
        if not isinstance(p, dict):
            continue
        args = p.get("arguments") or []
        enum_args = [
            a for a in args
            if isinstance(a, dict)
            and a.get("type") == "enum"
            and a.get("values")
        ]
        if not enum_args:
            continue
        block = [f"\n**`{p['name']}`** args:"]
        for a in enum_args:
            req = "required" if a.get("required") else "optional"
            block.append(f"  - `{a['name']}` ({req}) ∈")
            block.extend(_format_enum_values_lines(a["values"]))
            # Surface the action.yaml description if it contains a hint that
            # isn't trivially redundant with the enum list (e.g. "Do NOT use
            # 'regular' — use 'faculty_occasional' for normal faculty
            # contact"). Cheap heuristic: include when a value-name appears
            # quoted with explanatory prose around it.
            desc = (a.get("description") or "").strip()
            if desc and ("Do NOT" in desc or "do not " in desc.lower()
                         or "default for" in desc.lower()):
                block.append(f"    Note: {desc}")
        block_str = "\n".join(block)

        group = p.get("parameter_group") or p.get("group", "")
        if group == "time_allocation" and p.get("type") == "parameterized":
            ta_lines.append(block_str)
        elif group == "structural" or p.get("type") in ("structural", "trigger"):
            struct_lines.append(block_str)

    if not ta_lines and not struct_lines:
        return ""

    out = [
        "## Appendix Z. Authoritative enum reference (auto-generated from action.yaml)",
        "",
        "The values below are the ONLY valid values for the listed enum-typed",
        "fields. When emitting any `time_allocation` slot or action argument, use these exact",
        "values — do NOT substitute paraphrases (`\"weekly\"`, `\"regular\"`,",
        "`\"ongoing\"`, etc.). Pick the closest valid option or omit the field.",
    ]
    if ta_lines:
        out.append("\n### Time-allocation parameterized slots")
        out.extend(ta_lines)
    if struct_lines:
        out.append("\n### Structural action args")
        out.extend(struct_lines)
    return "\n".join(out)


def _format_enum_values_lines(values: list[Any], *, max_width: int = 100) -> list[str]:
    """Format enum values as wrapped lines for prompt readability."""
    tokens = [f"`{value}`" for value in values]
    lines = ["    {"]
    current = "      "
    for token in tokens:
        piece = token + ", "
        if len(current) + len(piece) > max_width and current.strip():
            lines.append(current.rstrip(", "))
            current = "      " + piece
        else:
            current += piece
    if current.strip():
        lines.append(current.rstrip(", "))
    lines.append("    }")
    return lines


def _resolve_prompt(env_dir: Path, name: str) -> str | None:
    """Find and load a dynamics prompt file.

    Search order:

    * ``dynamics/prompts/<name>``
    * ``<name>``  (env root, e.g. ``dynamics.md``)
    * ``dynamics/prompts/<name>.md``
    """
    candidates = [
        env_dir / "dynamics" / "prompts" / name,
        env_dir / name,
    ]
    if not name.endswith(".md"):
        candidates.append(env_dir / "dynamics" / "prompts" / (name + ".md"))
    for p in candidates:
        if p is not None and p.exists():
            return load_text(p)
    return None


def _find_output_contract_path(env_dir: Path) -> Path | None:
    for path in (env_dir / "dynamics" / "output_contract.yaml", env_dir / "output_contract.yaml"):
        if path.exists():
            return path
    return None


def validate_environment_contract(name: str) -> list[str]:
    """Return environment contract errors. Empty list means declared contract is valid."""
    errors: list[str] = []
    try:
        env = load_environment(name)
    except Exception as exc:
        return [str(exc)]

    domain = env["domain"]
    expected_name = domain.get("name") or name
    for cfg_key in ("action", "utility", "init"):
        cfg_domain = env[cfg_key].get("domain")
        if cfg_domain and cfg_domain != expected_name:
            errors.append(f"{cfg_key}.domain={cfg_domain!r} != {expected_name!r}")

    seen: set[str] = set()
    for factor in env["state"].get("factors") or []:
        factor_id = factor.get("id") or factor.get("name")
        if factor_id in seen:
            errors.append(f"duplicate state factor {factor_id!r}")
        seen.add(factor_id)

    state_schema = StateSchema.from_dict(env["state"])
    errors.extend(str(item) for item in state_schema.issues if item.is_error)
    errors.extend(_action_config_errors(env["action"]))

    env_dir = Path(env["env_dir"])
    init_path = env_dir / "init.yaml"
    if init_path.exists():
        if is_v2(env["init"]):
            errors.append("init.yaml: the v2 (bank-builder) format is not supported; commit the frozen "
                          "bank as state_init/init_states.yaml, and keep init.yaml in the v1 format or drop it")
        else:
            init_schema = InitSchema.from_dict(env["init"], state_schema)
            errors.extend(str(item) for item in init_schema.issues if item.is_error)

    dynamics_path = env_dir / "dynamics.yaml"
    if dynamics_path.exists():
        _, phase_spec_issues = read_phases(_load_optional_yaml(dynamics_path))
        errors.extend(str(item) for item in phase_spec_issues if item.is_error)

    errors.extend(_utility_errors(env["utility"], env["state"]))

    eval_path = env_dir / "eval_cases.yaml"
    if eval_path.exists():
        from fuzzy_bench.calibration.suite import CalibrationSuite

        try:
            suite = CalibrationSuite.from_path(eval_path)
        except yaml.YAMLError as exc:
            errors.append(f"eval_cases.yaml is not valid YAML: {exc}")
        else:
            errors.extend(str(item) for item in suite.issues if item.is_error)

    output_contract = env.get("output_contract")
    if output_contract is not None:
        errors.extend(str(item) for item in output_contract.issues if item.is_error)

    mode = env.get("dynamics_mode", "llm")
    if str(mode).startswith("llm") and not env.get("dynamics_prompt"):
        errors.append(f"dynamics.mode={mode!r} requires a prompt")

    legacy_init_dir = env_dir / "state_init"
    if legacy_init_dir.exists() and not (legacy_init_dir / "init_states.yaml").exists():
        errors.append(f"missing init pool: {legacy_init_dir / 'init_states.yaml'}")

    return errors


# Group kinds `action.yaml` may declare.
_ACTION_GROUP_KINDS = {"resource_allocation", "parameter_set", "choice", "event_list", "record_list", "freeform"}


def _action_config_errors(action_cfg: Dict[str, Any]) -> list[str]:
    """Structural problems in `action.yaml`, and whether the engine can read it."""
    errors: list[str] = []
    for idx, group in enumerate(action_cfg.get("groups") or []):
        if not isinstance(group, dict) or not group.get("name"):
            errors.append(f"action groups[{idx}]: a group needs a name")
        elif str(group.get("kind", "parameter_set")).lower() not in _ACTION_GROUP_KINDS:
            errors.append(f"action group {group['name']!r}: unknown kind {group.get('kind')!r}")
    seen: set[str] = set()
    for idx, param in enumerate(action_cfg.get("parameters") or []):
        if not isinstance(param, dict):
            errors.append(f"action parameters[{idx}]: must be a mapping")
            continue
        param_id = param.get("id") or param.get("name")
        if not param_id:
            errors.append(f"action parameters[{idx}]: missing id/name")
        elif not (param.get("parameter_group") or param.get("group")):
            errors.append(f"action parameter {param_id!r}: missing group/parameter_group")
        elif param_id in seen:
            errors.append(f"duplicate action parameter {param_id!r}")
        seen.add(param_id)
    if not errors:
        try:
            ActionConfig.from_dict(action_cfg)
        except Exception as exc:  # reported, not raised: the validator lists every problem
            errors.append(f"action.yaml cannot be read by the engine: {type(exc).__name__}: {exc}")
    return errors


def _utility_errors(utility_cfg: Dict[str, Any], state_cfg: Dict[str, Any]) -> list[str]:
    """Problems in `utility.yaml`: personas without a formula, formulas that do not parse, and
    names a formula uses that are neither state factors nor `shared:` terms (names starting with
    "_" are the engine's own state keys and are allowed)."""
    import ast

    from fuzzy_bench.runtime.utility import _FUNCTIONS, _compile

    shared = utility_cfg.get("shared") or {}
    known = set(shared) | set(_FUNCTIONS) | {"latest_priced_post_money"}
    for factor in state_cfg.get("factors") or []:
        if isinstance(factor, dict):
            known.update(str(factor[k]) for k in ("id", "name") if factor.get(k))
    formulas = [(f"shared.{name}", spec.get("formula")) for name, spec in shared.items()
                if isinstance(spec, dict) and spec.get("formula") and not spec.get("computed_by")]
    errors: list[str] = []
    personas = utility_cfg.get("personas") or []
    if not personas:
        errors.append("utility.yaml: no personas; add `personas: [{name, formula}]`")
    for persona in personas:
        if not isinstance(persona, dict) or not persona.get("name") or not persona.get("formula"):
            errors.append(f"utility.yaml: every persona needs a name and a formula ({persona!r:.60})")
            continue
        formulas.append((f"personas.{persona['name']}", persona["formula"]))
    for where, formula in formulas:
        try:
            _compile(str(formula).strip())
        except ValueError as exc:
            errors.append(f"utility.yaml {where}: {exc}")
            continue
        for node in ast.walk(ast.parse(str(formula).strip(), mode="eval")):
            if isinstance(node, ast.Name) and node.id not in known and not node.id.startswith("_"):
                errors.append(f"utility.yaml {where}: unknown name {node.id!r} (not a state factor or shared term)")
    return errors

