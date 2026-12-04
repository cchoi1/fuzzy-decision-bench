"""Build the first state of an episode.

Where it comes from, in order:
1. The frozen bank: ready-made starting states in `<state_init_dir>/init_states.yaml`.
   Evaluation always starts here.
2. If the bank has nothing for this persona: a state drawn from the environment's
   `init.yaml` (the v1 format; a v2 `init.yaml` is not sampled).

`init.yaml` (v1) sections, each optional:
- `defaults`: values for factors nothing else sets.
- `joint`: groups of factors drawn together, so they are linked.
- `personas`: kinds of starting situation, picked by weight or by name; each may
  override how some factors are drawn.
- `marginals`: how to draw single factors on their own.
- `invariants`: rules the starting state must follow, and what to do if one breaks.
- `anchors`: fixed example states, checked against the state schema.

Drawing order: defaults, then `joint` groups, then the persona's overrides, then
`marginals` for factors not set yet. Factor names and types come from `state.yaml`.
Rules that run after each step live in each plugin's `finalize_transition_state`.
"""

from __future__ import annotations

import copy
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import yaml

from fuzzy_bench.runtime.issues import ValidationIssue, issue
from fuzzy_bench.runtime.state import FactorSpec, FactorType, StateSchema


def _state_init_subdir(state_init_dir: str | None = None) -> str:
    """Return the name of the folder, inside the env folder, that holds `init_states.yaml`.

    Uses `state_init_dir` if it is given and not blank. Otherwise uses "state_init".
    """
    return (state_init_dir or "").strip() or "state_init"


# ── Initialization ────────────────────────────────────────────────────

# YAML files that have already been read, keyed by path.
# Banks never change, so reading each file once is enough.
_YAML_CACHE: Dict[str, Any] = {}


def _load_yaml_cached(path: Path) -> Dict[str, Any]:
    """Read a YAML file once, then reuse the result.

    Returns `{}` if the file is missing. A missing file is not remembered,
    so it is looked for again next time.
    """
    key = str(path)
    if key in _YAML_CACHE:
        return _YAML_CACHE[key]
    if not path.exists():
        return {}
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    _YAML_CACHE[key] = data
    return data


def load_init_states(
    env_dir: str | Path,
    state_init_dir: str | None = None,
) -> Dict[str, List[Dict[str, Any]] | Dict[int, Dict[str, Any]]]:
    """Load the bank of starting states. The result is keyed by persona.

    Each persona's entry has one of two shapes:
    - A list of states. A state's index is its position in the list.
    - A "sparse" bank: a dict holding one state.
      Its key is that state's index in the larger bank it was cut from.
    """
    return _load_yaml_cached(Path(env_dir) / _state_init_subdir(state_init_dir) / "init_states.yaml")


def _original_pool_size(pool: Path, persona: str) -> Any:
    """Return the size of the full bank that a sparse bank was cut from.

    It reads `source_states_per_persona` from `sampling_metadata.json`.
    That value is either one number for every persona, or a dict with one number per persona.
    Returns None if the file is missing.
    """
    path = pool / "sampling_metadata.json"
    if not path.exists():
        return None
    size = json.loads(path.read_text()).get("source_states_per_persona")
    return size.get(persona) if isinstance(size, dict) else size


def load_init_subtypes(
    env_dir: str | Path,
    state_init_dir: str | None = None,
) -> Dict[str, List[List[str]] | Dict[int, List[str]]]:
    """Load the subtype tags for each starting state. The result is keyed by persona.

    A subtype tag is a short label that describes a starting state.
    The shape matches `load_init_states`: a list, or a sparse dict keyed by index.
    """
    return _load_yaml_cached(Path(env_dir) / _state_init_subdir(state_init_dir) / "init_subtypes.yaml")


def _default_value_from_init(init_block: Any) -> Any:
    """Work out a default value for a factor, from its `init` block in `state.yaml`.

    The first matching rule wins:
    - The block has a `value`: use a copy of it.
    - Its type is "persona" or "persona_correlated", with a `range`: use the middle of the range.
    - Its type is "beta", with `alpha` and `beta`: use the average of that beta distribution.
    - Anything else: None, meaning no default.
    """
    if not isinstance(init_block, dict):
        return None
    if "value" in init_block:
        v = init_block["value"]
        return copy.deepcopy(v) if isinstance(v, (list, dict)) else v
    t = init_block.get("type")
    if t in ("persona", "persona_correlated") and "range" in init_block:
        lo, hi = init_block["range"]
        return (lo + hi) / 2.0
    if t == "beta" and "alpha" in init_block and "beta" in init_block:
        a, b = float(init_block["alpha"]), float(init_block["beta"])
        return a / (a + b)
    return None


def _fill_missing_factors(state: Dict[str, Any], state_cfg: Optional[Dict]) -> Dict[str, Any]:
    """Fill in factors that `state.yaml` lists but `state` is missing.

    Each missing factor gets the default from `_default_value_from_init`.
    A factor with no default is left out.
    Changes `state` in place, and also returns it.
    """
    if not state_cfg:
        return state
    for factor in state_cfg.get("factors", []):
        name = factor.get("name")
        if not name or name in state:
            continue
        default = _default_value_from_init(factor.get("init"))
        if default is not None:
            state[name] = default
    return state


def initialize_state_from_pool(
    env_dir: str | Path,
    persona: str,
    rng: random.Random,
    state_cfg: Optional[Dict[str, Any]] = None,
    init_idx: Optional[int] = None,
    state_init_dir: str | None = None,
) -> Optional[Dict[str, Any]]:
    """Pick one starting state for a persona from the bank.

    Which state is picked:
    - If `init_idx` is given: the state at that index.
    - Otherwise, for a full bank: a random index, drawn with `rng`.
    - Otherwise, for a sparse bank: its only state.

    Returns None if the bank has no states for this persona.
    Raises ValueError for a bad index, or for a sparse bank that is set up wrong.

    Missing factors are filled in with defaults.
    The result also holds `_init_index`, so the caller can look up the state's subtypes.
    """
    states = load_init_states(env_dir, state_init_dir=state_init_dir).get(persona, [])
    if not states:
        return None

    if isinstance(states, dict):
        # A sparse bank keeps each state's index from the full bank.
        # It also uses up one random draw, just as the full bank would.
        # Why: then every later random draw in the episode is the same
        # as it would have been with the full bank.
        # A sparse bank must hold exactly one state, with a whole-number index
        # inside the full bank's size.
        pool = Path(env_dir) / _state_init_subdir(state_init_dir)
        original_size = _original_pool_size(pool, persona)
        if (len(states) != 1 or type(original_size) is not int
                or original_size <= 0
                or any(type(key) is not int or not 0 <= key < original_size
                       for key in states)):
            raise ValueError(f"Invalid sparse initial-state bank for persona '{persona}'")
        idx = next(iter(states)) if init_idx is None else init_idx
        if idx not in states:
            raise ValueError(f"init_idx={idx} not retained for persona '{persona}'; "
                             f"available indices: {list(states)}")
        rng.randrange(original_size)
    else:
        # Always use up one random draw, even when `init_idx` is given.
        # Why: then later random draws are the same whichever way the state was chosen.
        random_idx = rng.randrange(len(states))
        idx = random_idx if init_idx is None else init_idx
        if not 0 <= idx < len(states):
            raise ValueError(
                f"init_idx={idx} out of range for persona '{persona}' "
                f"(has {len(states)}, valid: 0–{len(states)-1})"
            )

    # Make a full copy, including nested lists and dicts.
    # Why: an episode changes its state as it runs. The saved bank must stay
    # unchanged, so the next episode starts from the same states.
    state = copy.deepcopy(states[idx])
    _fill_missing_factors(state, state_cfg)
    state["_init_index"] = idx
    return state


def initialize_state(
    env_dir: str | Path,
    persona: str,
    rng: random.Random,
    state_cfg: Dict[str, Any],
    *,
    init_idx: int | None = None,
    state_init_dir: str | None = None,
) -> Optional[Dict[str, Any]]:
    """Return the first state of an episode for `persona`.

    Steps:
    1. If the bank has this persona: pick a state from it, and check it follows
       the rules in `state.yaml`. Raise ValueError if it does not.
    2. Otherwise, if `init.yaml` exists: draw a random state from it.
       A newer ("v2") `init.yaml` is not sampled here.
       So with a v2 file, this raises ValueError.
    3. If neither exists: return None.
    """
    state_schema = StateSchema.from_dict(state_cfg)
    pooled = initialize_state_from_pool(
        env_dir,
        persona,
        rng,
        state_cfg,
        init_idx=init_idx,
        state_init_dir=state_init_dir,
    )
    if pooled is not None:
        # Leave out the engine's own `_init_...` keys when checking.
        checked = {k: v for k, v in pooled.items() if not k.startswith("_init_")}
        _raise_if_invalid_state(checked, state_schema, label="pooled initial state")
        return pooled
    if persona in (None, "", "default"):
        bank_keys = [key for key in load_init_states(env_dir, state_init_dir=state_init_dir)
                     if not str(key).startswith("_")]
        if bank_keys:
            # Without this, init.yaml would quietly sample a random, unfrozen persona.
            raise ValueError(
                f"no frozen bank entry for persona {persona!r}; the bank has {bank_keys}. "
                "Pass one of them with --persona."
            )
    init_cfg = _load_yaml_cached(Path(env_dir) / "init.yaml")
    if not init_cfg:
        return None
    if is_v2(init_cfg):
        raise ValueError(
            f"No frozen bank entry for persona {persona!r} in "
            f"{Path(env_dir) / _state_init_subdir(state_init_dir)}, and a v2 init.yaml is never sampled "
            "at reset: add this persona's starting states to the frozen bank (state_init/init_states.yaml)."
        )
    init_schema = InitSchema.from_dict(init_cfg, state_schema)
    return init_schema.sample(state_schema, rng, persona=persona)


def _raise_if_invalid_state(
    state: Dict[str, Any],
    state_schema: StateSchema,
    *,
    label: str,
) -> None:
    """Raise ValueError if `state` breaks the rules in `state.yaml`.

    Keys that `state.yaml` does not list are allowed.
    Only errors count. Warnings are ignored.
    `label` names the state in the error message.
    """
    issues = [item for item in state_schema.validate_state(state, allow_unknown=True) if item.is_error]
    if issues:
        rendered = "; ".join(str(item) for item in issues)
        raise ValueError(f"{label} is invalid: {rendered}")


# The names of the random distributions `init.yaml` may use.
_DISTRIBUTIONS = {
    "fixed",
    "uniform",
    "uniform_range",
    "categorical",
    "truncated_normal",
    "beta",
    "conditional",
    "correlated_truncated_normal",
    "conditional_categorical",
}
# What to do when a starting state breaks an invariant (a rule it must follow):
# - "resample": throw the state away and draw a new one.
# - "clip_and_log": keep the state.
# - "fail_episode_init": stop with an error.
_INVARIANT_POLICIES = {"resample", "clip_and_log", "fail_episode_init"}


def is_v2(raw: Mapping[str, Any] | None) -> bool:
    """True if this `init.yaml` uses the newer format, marked by `schema: v2`."""
    return bool(raw) and str(raw.get("schema", "")).lower() == "v2"


@dataclass(frozen=True)
class InitSchema:
    """The contents of `init.yaml`, plus any problems found while checking it."""

    # The config, as read from the file.
    raw: dict[str, Any]
    issues: tuple[ValidationIssue, ...] = ()

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], state_schema: StateSchema) -> "InitSchema":
        """Check an `init.yaml` config against the state schema.

        What is checked:
        - Every factor named in `joint`, `personas`, and `marginals` exists.
        - Every distribution name is a known one.
        - Each persona has a unique name and a weight of 0 or more.
          All persona weights add up to 1.
        - Each invariant has a rule and a known policy.
        - Each anchor has a unique ID, and its state passes the state schema.

        Problems are recorded in `issues`, not raised.
        """
        data = dict(raw)
        issues: list[ValidationIssue] = []

        for idx, joint in enumerate(data.get("joint", []) or []):
            _check_mapping(joint, f"joint[{idx}]", issues)
            for name in joint.get("factors", []) or []:
                _check_factor(str(name), state_schema, f"joint[{idx}].factors", issues)
            _check_distribution(joint.get("distribution"), f"joint[{idx}].distribution", issues)

        total_weight = 0.0
        seen_personas: set[str] = set()
        for idx, persona in enumerate(data.get("personas", []) or []):
            _check_mapping(persona, f"personas[{idx}]", issues)
            name = str(persona.get("name") or "")
            if not name:
                issues.append(issue("persona missing name", path=f"personas[{idx}]"))
            elif name in seen_personas:
                issues.append(issue(f"duplicate persona {name!r}", path=f"personas[{idx}]"))
            seen_personas.add(name)
            weight = persona.get("weight", 0)
            if not isinstance(weight, (int, float)) or weight < 0:
                issues.append(issue("persona weight must be non-negative", path=f"personas[{idx}].weight"))
            else:
                total_weight += float(weight)
            for factor_id, spec in (persona.get("overrides") or {}).items():
                _check_factor(str(factor_id), state_schema, f"personas[{idx}].overrides", issues)
                _check_distribution((spec or {}).get("distribution"), f"personas[{idx}].overrides.{factor_id}", issues)
        if data.get("personas") and not math.isclose(total_weight, 1.0, abs_tol=1e-6):
            issues.append(issue("persona weights must sum to 1.0", path="personas", code="weight_sum"))

        for factor_id, spec in (data.get("marginals") or {}).items():
            _check_factor(str(factor_id), state_schema, "marginals", issues)
            _check_distribution((spec or {}).get("distribution"), f"marginals.{factor_id}", issues)

        for idx, invariant in enumerate(data.get("invariants", []) or []):
            _check_mapping(invariant, f"invariants[{idx}]", issues)
            if not invariant.get("rule"):
                issues.append(issue("invariant missing rule", path=f"invariants[{idx}]"))
            policy = invariant.get("on_violation")
            if policy not in _INVARIANT_POLICIES:
                issues.append(issue(
                    f"unknown invariant policy {policy!r}",
                    path=f"invariants[{idx}].on_violation",
                ))

        seen_anchors: set[str] = set()
        for idx, anchor in enumerate(data.get("anchors", []) or []):
            _check_mapping(anchor, f"anchors[{idx}]", issues)
            anchor_id = str(anchor.get("id") or "")
            if not anchor_id:
                issues.append(issue("anchor missing id", path=f"anchors[{idx}]"))
            elif anchor_id in seen_anchors:
                issues.append(issue(f"duplicate anchor {anchor_id!r}", path=f"anchors[{idx}]"))
            seen_anchors.add(anchor_id)
            state = anchor.get("state") or {}
            issues.extend(
                issue(item.message, path=f"anchors[{idx}].state.{item.path}", code=item.code)
                for item in state_schema.validate_state(state)
            )
        return cls(raw=data, issues=tuple(issues))

    def sample(
        self,
        state_schema: StateSchema,
        rng: random.Random,
        *,
        persona: str | None = None,
        max_attempts: int = 100,
    ) -> dict[str, Any]:
        """Draw a random starting state.

        Args:
            rng: The random number generator. Use a seeded one for repeatable results.
            persona: The name of the persona to use. If None, one is picked at random by weight.
            max_attempts: How many states to draw before giving up.

        How it works. Up to `max_attempts` times:
        1. Draw a state.
        2. If it breaks the state schema, draw again.
        3. If it breaks no invariants, return it.
        4. If a broken invariant says "fail_episode_init", stop with an error.
        5. If no broken invariant says "resample", return the state anyway.
        6. Otherwise, draw again.

        Raises ValueError if the config has problems, or if no good state was found.
        """
        if self.issues:
            raise ValueError("\n".join(str(item) for item in self.issues))
        last_state_issues: list[ValidationIssue] = []
        for _ in range(max_attempts):
            state = _sample_once(self.raw, state_schema, rng, persona)
            last_state_issues = state_schema.validate_state(state)
            if any(item.is_error for item in last_state_issues):
                continue
            violations = _violated_invariants(self.raw, state)
            if not violations:
                return state
            policies = {item.get("on_violation") for item in violations}
            if "fail_episode_init" in policies:
                ids = [str(item.get("id") or "<unnamed>") for item in violations]
                raise ValueError(f"initialization invariants failed: {ids}")
            if "resample" not in policies:
                return state
        if last_state_issues:
            rendered = "; ".join(str(item) for item in last_state_issues if item.is_error)
            raise ValueError(f"failed to sample a schema-valid initial state: {rendered}")
        raise ValueError("failed to sample a valid initial state after 100 attempts")


def _sample_once(
    raw: Mapping[str, Any],
    state_schema: StateSchema,
    rng: random.Random,
    persona_name: str | None,
) -> dict[str, Any]:
    """Draw one starting state, without any checks.

    See the top of this file for the order factors are set in.
    `touched` keeps track of which factors have been set on purpose,
    so `marginals` do not overwrite them.
    """
    defaults = raw.get("defaults") or {}
    state = {
        factor_id: _sample_default(spec, rng, defaults)
        for factor_id, spec in state_schema.factors.items()
    }
    touched: set[str] = set()

    for joint in raw.get("joint", []) or []:
        touched.update(_apply_joint(joint, state, state_schema, rng))

    persona = _pick_persona(raw.get("personas") or [], rng, persona_name)
    for factor_id, dist in (persona.get("overrides") or {}).items():
        state[factor_id] = _sample_distribution(dist, state_schema.factors[factor_id], state, rng)
        touched.add(factor_id)

    for factor_id, dist in (raw.get("marginals") or {}).items():
        if factor_id not in touched:
            state[factor_id] = _sample_distribution(dist, state_schema.factors[factor_id], state, rng)
            touched.add(factor_id)
    return state


def _pick_persona(personas: list[dict[str, Any]], rng: random.Random, requested: str | None) -> dict[str, Any]:
    """Choose a persona.

    - If a name was requested, return that persona. An unknown name is an error.
      (None, "", and "default" all mean no name was requested.)
    - Otherwise, pick one at random. A persona with a bigger weight is more likely.
    - If there are no personas, return an empty dict.
    """
    if not personas:
        if requested not in (None, "", "default"):
            raise ValueError(f"unknown persona {requested!r}; init.yaml declares none")
        return {}
    if requested not in (None, "", "default"):
        match = next((item for item in personas if item.get("name") == requested), None)
        if match is None:
            raise ValueError(f"unknown persona {requested!r}")
        return match
    # Weighted random pick: draw a number between 0 and 1,
    # then walk the personas, adding up weights, until the total passes that number.
    needle = rng.random()
    total = 0.0
    for persona in personas:
        total += float(persona.get("weight", 0))
        if needle <= total:
            return persona
    return personas[-1]


def _apply_joint(
    joint: Mapping[str, Any],
    state: dict[str, Any],
    state_schema: StateSchema,
    rng: random.Random,
) -> set[str]:
    """Draw a group of linked factors, and write them into `state`.

    Returns the set of factors it set.

    Two kinds of group are supported:

    - "correlated_truncated_normal" (exactly 2 factors):
        Two bell-curve values that tend to move together.
        `correlation` says how strongly (from -1 to 1).
        Each value is then kept inside its `bounds`.

    - "conditional_categorical":
        A `parent` factor, which already has a value, decides how each child is drawn.
        `children` maps each child to {parent value: how to draw it}.

    Any other kind sets nothing.
    """
    factors = [str(name) for name in joint.get("factors", []) or []]
    dist = joint.get("distribution")
    if dist == "correlated_truncated_normal" and len(factors) == 2:
        # Make two linked standard bell-curve numbers, z1 and z2.
        # Then scale each one by its own mean and spread.
        means, stds = joint["means"], joint["stds"]
        corr = float(joint.get("correlation", 0))
        z1 = rng.gauss(0, 1)
        z2 = corr * z1 + math.sqrt(max(0.0, 1 - corr * corr)) * rng.gauss(0, 1)
        bounds = joint.get("bounds") or [None, None]
        for idx, (factor_id, z) in enumerate(zip(factors, (z1, z2))):
            lo, hi = bounds[idx]
            state[factor_id] = _clamp(float(means[idx]) + float(stds[idx]) * z, lo, hi)
        return set(factors)
    if dist == "conditional_categorical":
        parent = str(joint["parent"])
        touched = {parent}
        for factor_id, by_parent in (joint.get("children") or {}).items():
            child_dist = (by_parent or {}).get(state[parent])
            if child_dist:
                state[factor_id] = _sample_distribution(
                    child_dist,
                    state_schema.factors[factor_id],
                    state,
                    rng,
                )
                touched.add(factor_id)
        return touched
    return set()


def _sample_default(spec: FactorSpec, rng: random.Random, defaults: Mapping[str, Any] | None = None) -> Any:
    """Pick a value for a factor that nothing else in `init.yaml` sets.

    The first matching rule wins:
    1. The factor has a default value: use a copy of it.
    2. An outcome factor, and `defaults.outcome` is "zero": use 0.
    3. A derived factor, and `defaults.derived` is "recompute_after_sampling":
       use an empty value. It is worked out properly later.
    4. A number with a range: pick at random within the range.
    5. An enum: pick one of its choices at random.
    6. Otherwise, an empty value: False, [], {}, or "".
    """
    defaults = defaults or {}
    if spec.default is not None:
        return copy.deepcopy(spec.default)
    if spec.group == "outcomes" and defaults.get("outcome") == "zero":
        return 0
    if spec.group == "derived" and defaults.get("derived") == "recompute_after_sampling":
        return _zero_value(spec)
    if spec.type == FactorType.CONTINUOUS and spec.range:
        return rng.uniform(float(spec.range[0]), float(spec.range[1]))
    if spec.type == FactorType.INTEGER and spec.range:
        return rng.randint(int(spec.range[0]), int(spec.range[1]))
    if spec.type == FactorType.ENUM and spec.values:
        return rng.choice(list(spec.values))
    if spec.type == FactorType.BOOL:
        return False
    if spec.type == FactorType.LIST:
        return []
    if spec.type in {FactorType.RECORD, FactorType.MAP}:
        return {}
    return ""


def _sample_distribution(
    dist: Mapping[str, Any],
    spec: FactorSpec,
    state: Mapping[str, Any],
    rng: random.Random,
) -> Any:
    """Draw one factor's value, using the distribution described in `dist`.

    Supported distributions:
    - "fixed": always `value`.
    - "uniform" / "uniform_range": any value in the factor's range, all equally likely.
      For an enum, any of its choices.
    - "categorical": one of `values`, chosen using `weights`.
    - "truncated_normal": a bell curve with `mean` and `std`, kept inside
      `bounds` (or the factor's range).
    - "beta": a beta distribution with `alpha` and `beta`, stretched to fit the factor's range.
    - "conditional": a small formula (`rule`) that can read other factors. See `_eval_rule`.

    Anything else falls back to `_sample_default`.
    """
    kind = str(dist.get("distribution") or "")
    if kind == "fixed":
        return copy.deepcopy(dist.get("value"))
    if kind in {"uniform", "uniform_range"}:
        if spec.type == FactorType.ENUM:
            return rng.choice(list(spec.values))
        if spec.type == FactorType.INTEGER and spec.range:
            return rng.randint(int(spec.range[0]), int(spec.range[1]))
        if spec.range:
            return rng.uniform(float(spec.range[0]), float(spec.range[1]))
    if kind == "categorical":
        return rng.choices(list(dist.get("values") or []), weights=dist.get("weights"), k=1)[0]
    if kind == "truncated_normal":
        lo, hi = dist.get("bounds") or spec.range or (None, None)
        return _truncated_normal(rng, float(dist["mean"]), float(dist["std"]), lo, hi)
    if kind == "beta":
        value = rng.betavariate(float(dist["alpha"]), float(dist["beta"]))
        if spec.range:
            lo, hi = spec.range
            return float(lo) + value * (float(hi) - float(lo))
        return value
    if kind == "conditional":
        try:
            return _eval_rule(str(dist["rule"]), state, rng)
        except Exception as exc:  # report which factor's rule failed, not a bare traceback
            raise ValueError(f"init.yaml rule for '{spec.name or spec.id}' failed: {type(exc).__name__}: {exc}") from exc
    return _sample_default(spec, rng)


def _truncated_normal(rng: random.Random, mean: float, std: float, lo: Any, hi: Any) -> float:
    """Draw from a bell curve, keeping only values between `lo` and `hi`.

    It draws up to 100 times until a value lands inside the bounds.
    If none do, it returns the mean, moved inside the bounds.
    Either bound may be None, meaning no limit on that side.
    """
    for _ in range(100):
        value = rng.gauss(mean, std)
        if (lo is None or value >= lo) and (hi is None or value <= hi):
            return value
    return _clamp(mean, lo, hi)


def _eval_rule(rule: str, state: Mapping[str, Any], rng: random.Random) -> Any:
    """Run a small multi-line formula from `init.yaml` and return its result.

    - Every line except the last is run as a Python statement, such as `x = gpa * 2`.
    - The last line is the expression whose value is returned.

    The formula can read the factors drawn so far, by name.
    It can also call `truncated_normal(mean=, std=, bounds=)`, `clamp(value, lo, hi)`,
    `min`, `max`, `abs` and `round`. Other Python built-ins are turned off.
    """
    lines = [line.strip() for line in rule.strip().splitlines() if line.strip()]
    env = {
        **dict(state),
        "truncated_normal": lambda **kw: _truncated_normal(
            rng,
            float(kw["mean"]),
            float(kw["std"]),
            *(kw.get("bounds") or (None, None)),
        ),
        "clamp": _clamp,
        "min": min,
        "max": max,
        "abs": abs,
        "round": round,
    }
    for line in lines[:-1]:
        exec(line, {"__builtins__": {}}, env)
    return eval(lines[-1], {"__builtins__": {}}, env)


def _violated_invariants(raw: Mapping[str, Any], state: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return every invariant that this state breaks.

    Each invariant's `rule` is a Python expression that reads factors by name,
    such as `gpa >= 2.0`. It may also use `len`.
    A rule that raises an error counts as broken.
    """
    violated: list[dict[str, Any]] = []
    env = {**dict(state), "len": len}
    for invariant in raw.get("invariants", []) or []:
        try:
            ok = bool(eval(str(invariant["rule"]), {"__builtins__": {}}, env))
        except Exception:
            ok = False
        if not ok:
            violated.append(dict(invariant))
    return violated


def _check_mapping(value: Any, path: str, issues: list[ValidationIssue]) -> None:
    """Record a problem if `value` is not a dict."""
    if not isinstance(value, Mapping):
        issues.append(issue("expected mapping", path=path))


def _check_factor(name: str, state_schema: StateSchema, path: str, issues: list[ValidationIssue]) -> None:
    """Record a problem if the state schema has no factor called `name`."""
    if name not in state_schema.factors:
        issues.append(issue(f"unknown factor {name!r}", path=path, code="unknown_factor"))


def _check_distribution(value: Any, path: str, issues: list[ValidationIssue]) -> None:
    """Record a problem if `value` is not a known distribution name. None is allowed."""
    if value is not None and value not in _DISTRIBUTIONS:
        issues.append(issue(f"unknown distribution {value!r}", path=path))


def _clamp(value: float, lo: Any, hi: Any) -> float:
    """Move `value` inside `lo` to `hi`. Either bound may be None, meaning no limit."""
    if lo is not None:
        value = max(float(lo), value)
    if hi is not None:
        value = min(float(hi), value)
    return value


def _zero_value(spec: FactorSpec) -> Any:
    """An empty starting value for a factor: 0 for numbers, [] for lists, {} for dicts.

    For any other type, it uses `_sample_default` with a fixed seed,
    so the result is always the same.
    """
    if spec.type in {FactorType.CONTINUOUS, FactorType.INTEGER}:
        return 0
    if spec.type == FactorType.LIST:
        return []
    if spec.type in {FactorType.RECORD, FactorType.MAP}:
        return {}
    return _sample_default(spec, random.Random(0), {})
