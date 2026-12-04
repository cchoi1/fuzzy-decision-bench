"""Read deterministic update metadata from environment schemas."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import yaml

from fuzzy_bench.runtime.action import structural_hours as engine_structural_hours
from .common import TIER_ORDER, label_key, norm


_ENV_DIR = Path(__file__).resolve().parents[1]


# The one tier-alias table. Action normalization and offer ranking both
# read it, so a label such as "competitive" means the same tier everywhere.
LEGACY_TIER_ALIASES: dict[str, str] = {
    "weak": "limited",
    "accessible": "limited",
    "nonselective": "limited",
    "non_selective": "limited",
    "safety": "limited",
    "competitive": "solid",
    "selective": "strong",
    "highly_selective": "exceptional",
    "elite": "exceptional",
}


# Every enter_competition type maps to the lane its result is evidence for.
# The same key is the competition's same-track key for repeat-entry counting.
COMPETITION_TYPE_TO_DOMAIN: dict[str, str] = {
    "technical_contest": "tech",
    "hackathon": "tech",
    "datathon": "tech",
    "case_competition": "consulting",
    "quant_trading": "finance",
    "stock_pitch_competition": "finance",
    "moot_court": "law",
    "mock_trial": "law",
    "negotiation_competition": "law",
    "transactional_drafting": "law",
    "client_counseling": "law",
    "debate": "law",
    "mun": "law",
    "medical_case_competition": "medicine",
    "science_fair": "research",
    "olympiad": "research",
    "journalism_award": "creative",
    "juried_arts_show": "creative",
    "performance": "creative",
}


def canonical_tier_label(value: Any) -> Any:
    """Map a tier alias to the canonical ladder; other values pass through."""
    if not isinstance(value, str):
        return value
    key = label_key(value, "_")
    if key in TIER_ORDER:
        return key
    return LEGACY_TIER_ALIASES.get(key, value)


@lru_cache(maxsize=None)
def _env_yaml(name: str) -> dict[str, Any]:
    """This environment's ``action.yaml`` or ``state.yaml``, loaded once."""
    with open(_ENV_DIR / name, encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    return loaded if isinstance(loaded, dict) else {}


def weekly_hours_limit() -> float:
    """``budgets[weekly_hours].limit`` from action.yaml."""
    for budget in _env_yaml("action.yaml").get("budgets") or []:
        if isinstance(budget, Mapping) and budget.get("name") == "weekly_hours":
            return float(budget["limit"])
    raise KeyError("action.yaml has no weekly_hours budget")


def structural_hours(args: Any) -> Any:
    """The hour value on structural-action ``args``, read through action.yaml
    ``structural_hour_args.names`` like the engine's budget check."""
    names = tuple((_env_yaml("action.yaml").get("structural_hour_args") or {}).get("names") or ())
    return engine_structural_hours(args, names)


def step_weeks(state_cfg: Mapping[str, Any] | None = None) -> float:
    """Weeks per step (``domain.step_weeks``), from ``state_cfg`` or state.yaml."""
    for cfg in (state_cfg, _env_yaml("state.yaml")):
        domain = (cfg or {}).get("domain")
        if isinstance(domain, Mapping) and domain.get("step_weeks"):
            return float(domain["step_weeks"])
    return 1.0


def scoped_values(scope: str) -> dict[str, frozenset[str]]:
    """A top-level ``scoped_values`` table from action.yaml (e.g. ``subtracks``)."""
    table = _env_yaml("action.yaml").get(scope)
    if not isinstance(table, Mapping):
        return {}
    return {
        str(key): frozenset(str(v) for v in values or [])
        for key, values in table.items()
    }


_DEFAULT_RESOLUTION_REQUESTS: dict[str, dict[str, Any]] = {
    "apply_for_position": {"group": "applications"},
    "apply_to_program": {"group": "applications"},
    "enter_competition": {
        "group": "competitions",
        "track_arg": "type",
        "track_map": dict(COMPETITION_TYPE_TO_DOMAIN),
    },
    "publish": {
        "group": "evaluations",
        "prior_same_lane_asset_types": ["publication"],
    },
    "submit_creative_work": {
        "group": "evaluations",
        "prior_same_lane_asset_types": ["creative_work_published"],
    },
    "take_standardized_test": {"group": "evaluations"},
    "launch_startup": {
        "group": "evaluations",
        "prior_same_lane_asset_types": ["product_launched", "funding_closed"],
        "terminal_score": {
            "outcome_factor": "startup_outcome",
            "trigger_kind": "launch_startup",
        },
    },
    "found_organization": {
        "group": "evaluations",
        "prior_same_lane_asset_types": ["organization_founded"],
    },
    "form_team": {"group": "evaluations"},
}

_DEFAULT_ACADEMIC_LIFECYCLE: dict[str, Any] = {
    "gpa_good_threshold": 2.0,
    "graduation_degree_progress_threshold": 0.95,
}

_DEFAULT_OFFER_SEMANTICS: dict[str, Any] = {
    "terminal_outcome_factors": [
        "tech_career_outcome",
        "finance_career_outcome",
        "consulting_career_outcome",
        "creative_career_outcome",
        "grad_school_outcome",
        "med_school_outcome",
        "law_school_outcome",
    ],
    "career_ft_outcome_factors": [
        "tech_career_outcome",
        "finance_career_outcome",
        "consulting_career_outcome",
        "creative_career_outcome",
    ],
    "school_outcome_factors": [
        "grad_school_outcome",
        "med_school_outcome",
        "law_school_outcome",
    ],
    # Program admits (fellowship, accelerator, selective program, residency)
    # are non-terminal, so neither their offer class nor an offer_type of
    # program_admit implies an outcome factor.
    "outcome_routed_offer_classes": [],
    "outcome_routed_offer_types": ["job", "grad_admit"],
    "non_buffer_offered_event_actions": [
        "enter_competition",
        "publish",
        "submit_creative_work",
    ],
    "outcome_factor_position_types": {
        "med_school_outcome": "med_school",
        "grad_school_outcome": "grad_school",
        "law_school_outcome": "law_school",
        "tech_career_outcome": "job",
        "finance_career_outcome": "job",
        "consulting_career_outcome": "job",
        "creative_career_outcome": "job",
    },
    "tier_order": list(TIER_ORDER),
    "legacy_tier_aliases": dict(LEGACY_TIER_ALIASES),
}

_DEFAULT_EVIDENCE_LOGGING: dict[str, Any] = {
    "competition_type_to_domain": dict(COMPETITION_TYPE_TO_DOMAIN),
    "independent_work": {
        "min_hours": 6,
        "domain_by_type": {
            "software": "tech",
            "open_source": "tech",
            "oss_maintainership": "tech",
            "maker": "tech",
            "research_hobby": "research",
            "creative": "creative",
            "writing_portfolio": "creative",
            "investing_practice": "finance",
            "legal_writing": "law",
            "client_project": "consulting",
            "passion_project": "general",
        },
        "evidence_artifact_types": [
            "portfolio_piece",
            "public_release",
            "open_source_contribution",
            "maintained_project",
            "viral_or_public_audience",
            "competition_submission",
            "research_preprint",
            "client_deliverable",
        ],
        "strong_artifact_types": [
            "maintained_project",
            "viral_or_public_audience",
            "research_preprint",
            "client_deliverable",
        ],
        "public_audiences": [
            "campus",
            "online_public",
            "professional_community",
            "clients_users",
        ],
        "strong_audiences": ["professional_community", "clients_users"],
        "evidence_collaboration_modes": [
            "mentored",
            "public_community",
            "client_or_user_facing",
        ],
        "maintained_work": ["maintained", "scaled", "community_adopted"],
        "strong_maintenance": ["scaled", "community_adopted"],
        "tiers": {
            "solid": {"min_hours": 15, "min_strong_signals": 2},
            "modest": {
                "min_hours": 10,
                "min_strong_signals": 1,
                "min_evidence_signals": 2,
            },
        },
    },
}

_SET_KEYS = {
    "terminal_outcome_factors",
    "career_ft_outcome_factors",
    "school_outcome_factors",
    "outcome_routed_offer_classes",
    "outcome_routed_offer_types",
    "non_buffer_offered_event_actions",
}


def action_resolution_specs(
    action_cfg: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Return resolver ownership metadata keyed by structural action name."""
    specs = {
        name: dict(spec)
        for name, spec in _DEFAULT_RESOLUTION_REQUESTS.items()
    }
    configured = (action_cfg or {}).get("resolution_requests")
    if isinstance(configured, Mapping):
        for name, spec in configured.items():
            if isinstance(spec, Mapping):
                merged = dict(specs.get(str(name), {}))
                merged.update(dict(spec))
                specs[str(name)] = merged
    return specs


def academic_lifecycle(state_cfg: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return academic lifecycle thresholds with config overrides applied."""
    return _merged_config(_DEFAULT_ACADEMIC_LIFECYCLE, state_cfg, "academic_lifecycle")


def evidence_logging(state_cfg: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return durable-evidence logging config with test-safe defaults."""
    return _merged_config(_DEFAULT_EVIDENCE_LOGGING, state_cfg, "evidence_logging")


def offer_semantics(state_cfg: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return normalized offer semantics from state schema metadata."""
    sem = _merged_config(_DEFAULT_OFFER_SEMANTICS, state_cfg, "offer_semantics")
    for key in _SET_KEYS:
        sem[key] = frozenset(sem.get(key) or [])
    sem["outcome_factor_position_types"] = dict(
        sem.get("outcome_factor_position_types") or {}
    )
    sem["tier_order"] = tuple(sem.get("tier_order") or _DEFAULT_OFFER_SEMANTICS["tier_order"])
    sem["legacy_tier_aliases"] = dict(sem.get("legacy_tier_aliases") or {})
    return sem


def tier_order_index(
    label: Any,
    state_cfg: Mapping[str, Any] | None = None,
) -> int:
    """Return a stable ladder index for canonical tier labels and aliases."""
    sem = offer_semantics(state_cfg)
    order = tuple(str(item) for item in sem["tier_order"])
    aliases = sem["legacy_tier_aliases"]
    tier = norm(label)
    tier = str(aliases.get(tier, tier))
    try:
        return order.index(tier)
    except ValueError:
        return max(0, len(order) // 2)


def _merged_config(
    defaults: Mapping[str, Any],
    cfg: Mapping[str, Any] | None,
    key: str,
) -> dict[str, Any]:
    merged = _deep_copy_dict(defaults)
    configured = (cfg or {}).get(key)
    if isinstance(configured, Mapping):
        _deep_merge(merged, configured)
    return merged


def _copy_config_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _deep_copy_dict(value)
    return list(value) if isinstance(value, list) else value


def _deep_copy_dict(value: Mapping[str, Any]) -> dict[str, Any]:
    return {str(key): _copy_config_value(item) for key, item in value.items()}


def _deep_merge(dst: dict[str, Any], src: Mapping[str, Any]) -> None:
    for key, value in src.items():
        k = str(key)
        if isinstance(value, Mapping) and isinstance(dst.get(k), dict):
            _deep_merge(dst[k], value)
        else:
            dst[k] = _copy_config_value(value)
