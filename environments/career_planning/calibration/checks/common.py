"""Shared paths, defaults, and helpers for the Career Planning dynamics checks.

One pipeline serves both banks: the dev split (tuning, ../dynamics_cases_dev.yaml) and the frozen
held-out test split (dynamics_cases_test.yaml, next to this file).
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
ENV_DIR = HERE.parents[1]
ROOT = ENV_DIR.parents[1]
ENV_NAME = "career_planning"
CASE_FILES = {
    "dev": HERE.parent / "dynamics_cases_dev.yaml",
    "test": HERE / "dynamics_cases_test.yaml",
}


def cases_path(split: str) -> Path:
    return CASE_FILES[split]


PROMPTS_DIR = HERE / "judge_prompts"
RUNS_ROOT = ROOT / "traces" / "career_planning_calibration"
DEV_STATE_INIT_DIR = "state_init/dev"  # relative to ENV_DIR, as --state-init-dir expects

# Dynamics model and the stage-1 rollout planners.
# Planners: API model id -> (output directory name, extended thinking).
PLANNERS = {  # dev-split rollout planners: three families, a spread of capability
    "gpt-6-astra": ("gpt-6-astra", False),
    "gemini-3.8-flash": ("gemini-3.8-flash", False),
    "openrouter/deepseek/deepseek-v4-pro-0813": ("deepseek_deepseek-v4-pro-0813", False),
}
DEFAULT_DYNAMICS_MODEL = "gpt-6.1-sol"
DEFAULT_REASONING_EFFORT = "medium"

SINGLE_STEP_KINDS = ("handcrafted", "real_agent")

# The seven evaluated objectives and their initialization personas
# (same pairing as `fuzzy-bench eval career_planning models`).
OBJECTIVES = {
    "academic_researcher": "aspiring_researcher",
    "consulting_career": "social_connector",
    "creative_career": "creative_artist",
    "finance_career": "well_rounded_achiever",
    "pre_law": "policy_civic_student",
    "pre_med": "premed_health_sciences",
    "tech_optimizer": "competitive_stem_student",
}

# Sampling buckets over the 15 quarters.
BUCKETS = {"early": range(1, 5), "mid": range(5, 9), "late": range(9, 13), "terminal": range(13, 16)}

# Not rated as dynamics output: major_type is a label; degree_progress is set by the
# engine from coursework hours, not by the dynamics model.
EXCLUDED_FROM_DELTAS = {"major_type", "degree_progress"}


def load_yaml(path: Path) -> Any:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def dump_yaml(data: Any, path: Path) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False, width=120, allow_unicode=True))


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def dump_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=str) + "\n")


def outcome_factors() -> set[str]:
    path = ENV_DIR / "state.yaml"
    return set(_schema_outcome_factors(str(path), path.stat().st_mtime_ns))


@lru_cache(maxsize=8)
def _schema_outcome_factors(path: str, modified_ns: int) -> frozenset[str]:
    """Avoid reparsing the full schema for every factor-attribution lookup.

    Modification time invalidates the cache after an edit; callers receive a
    fresh set so their mutations cannot change later lookups.
    """
    state = load_yaml(Path(path))
    return frozenset(f["name"] for f in state["factors"] if f.get("group") == "outcomes")


def compute_deltas(before: dict[str, Any], after: dict[str, Any], skip: set[str]) -> dict[str, float]:
    """Numeric factor changes, excluding outcome factors (set by the engine, not
    the dynamics model) and ``major_type``."""
    deltas = {}
    for key, new in after.items():
        if key in skip or key in EXCLUDED_FROM_DELTAS or key.startswith("_"):
            continue
        old = before.get(key)
        if _is_number(old) and _is_number(new) and abs(new - old) > 1e-6:
            deltas[key] = float(new) - float(old)
    return deltas


def top_deltas(deltas: dict[str, float], k: int) -> list[tuple[str, float]]:
    return sorted(deltas.items(), key=lambda item: abs(item[1]), reverse=True)[:k]


def entry_hours(value: Any) -> float:
    if _is_number(value):
        return float(value)
    if isinstance(value, dict):
        return entry_hours(value.get("hours", 0))
    if isinstance(value, list):
        return sum(entry_hours(item) for item in value)
    return 0.0


def stable_hash(*parts: Any) -> str:
    blob = json.dumps(parts, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def parse_action(raw: Any) -> dict[str, Any]:
    return json.loads(raw) if isinstance(raw, str) else dict(raw or {})


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)

