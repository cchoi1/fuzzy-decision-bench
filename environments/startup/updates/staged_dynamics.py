"""Run the month's judgments in three stages: execution, then commercial, then capital.

Each stage sees the outcomes of the stages before it (applied to a scratch copy
of the state) and returns only its own rows. Nothing touches the real state
here: the engine applies all accepted rows once, in `plugin.materialize_results`.
"""
from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

from fuzzy_bench.runtime.output_contract import OutputContract
from fuzzy_bench.runtime.dynamics import LLMDynamicsModel

from . import finance, judgments
from ..validation import judged_issues
from .common import TERMINAL_MARKS, num, private
from .prompt import anchors_for, month_manifest, response_format

FAMILIES = {**{stage: frozenset(fams) for stage, fams in judgments.STAGE_FAMILIES.items()},
            "valuation": frozenset({"terminal_marks"})}
MONTHLY_STAGES = ("execution", "commercial", "capital")
PROMPTS = Path(__file__).parent.parent / "dynamics" / "prompts"
COUNTERS = ("total_input_tokens", "total_output_tokens", "total_latency_s", "total_api_calls",
            "total_retries", "total_api_errors", "total_failed_transitions")


def stage_contract(contract: OutputContract, stage: str) -> OutputContract:
    arrays = {k: v for k, v in contract.arrays.items() if k in FAMILIES[stage]}
    schemas = {v["item_schema"]: deepcopy(contract.schemas[v["item_schema"]]) for v in arrays.values()}
    return OutputContract(schemas=schemas, arrays=arrays)


def capital_needed(state: Dict[str, Any]) -> bool:
    """Investors and buyers act when invited, when an answer is owed, or when the company draws inbound."""
    fundraising = state.get("fundraising") or {}
    team = state.get("team") or {}
    return bool(fundraising.get("process") or fundraising.get("offers")
                or num((state.get("financials") or {}).get("monthly_revenue")) > 0
                or num(team.get("founder_reputation")) >= 0.5)


def stage_prompt(stage: str) -> str:
    return "\n\n".join([(PROMPTS / "shared.md").read_text(), (PROMPTS / f"{stage}.md").read_text(),
                        anchors_for(stage)])


def stage_context(stage: str, state: Dict[str, Any], step: int, horizon: int,
                  accepted: Dict[str, Any]) -> str:
    families = ", ".join(f"`{f}`" for f in sorted(FAMILIES[stage]))
    parts = [f"## Stage: {stage}. Return only: {families}, plus `reasoning_summary`."]
    if stage != "valuation":
        parts.append(month_manifest(state, step, horizon, stage))
    # Terminal marks use only the sanitized company record. Replaying accepted capital rows here
    # would restore the financing offers deliberately withheld by plugin.valuation_view.
    if accepted and stage != "valuation":
        parts.append("Earlier stages this month (already applied to the state shown):\n"
                     + json.dumps(accepted, separators=(",", ":"), default=str))
    return "\n\n".join(parts)


def reject_foreign(raw: Dict[str, Any], stage: str) -> Dict[str, Any]:
    extra = set(raw) - FAMILIES[stage] - {"reasoning_summary"}
    if extra:
        raise ValueError(f"{stage} cannot return {sorted(extra)}")
    return raw


class StagedDynamicsModel:
    def __init__(self, *, env, plugin, default_model_kwargs):
        self.env, self.plugin = env, plugin
        self.call_log = []
        self.total_transitions = 0
        for name in COUNTERS:
            setattr(self, name, 0)
        self.accepted: Dict[str, Any] = {}
        self.model = default_model_kwargs.get("model")
        self.system_prompt = (PROMPTS / "shared.md").read_text()
        self.models = {}
        for stage in FAMILIES:
            contract = stage_contract(plugin._contract, stage)
            repair = MissingFieldRepair(contract, response_format(contract, f"startup_{stage}"))
            opts = dict(default_model_kwargs)
            view = plugin.dynamics_world_view if stage != "valuation" else plugin.valuation_view
            opts.update(
                dynamics_prompt=stage_prompt(stage),
                prompt_state_transform=view,
                output_contract=contract,
                response_format=repair.format,
                retry_scope_builder=repair.scope,
                retry_output_merger=repair.merge,
                retry_message_adapter=repair.message,
                compact_prompt_json=True,
                response_adapter=lambda raw, s=stage: reject_foreign(raw, s),
                transition_validator=lambda old, new, action, step, dynamics_meta=None, s=stage: _validate(
                    old, dynamics_meta, s),
                prompt_context_builder=lambda state, action, step, labels, s=stage: stage_context(
                    s, state, step, env.episode_length, self.accepted),
                fail_on_invalid_response=True)
            self.models[stage] = LLMDynamicsModel(**opts)

    def compute_transition(self, state, action, step, time_step_labels=None):
        self.total_transitions += 1
        self.accepted = {}
        combined: Dict[str, Any] = {}
        summaries = []
        working = deepcopy(state)
        if (working.get("company_status") or {}).get("status") != "operating":
            return {"next_state": state, "rarity_label": None,
                    "dynamics_meta": {"reasoning_summary": "Company is not operating.", "warnings": []}}
        # "Management did this month" lists management's decisions only; outcomes earlier stages record while
        # being applied below are shown as those stages' rows instead.
        decided = deepcopy(private(working).get("requests") or [])
        for stage in MONTHLY_STAGES:
            if stage == "commercial" and not (working.get("offers") or working.get("customer_deals")):
                continue
            if stage == "capital" and not capital_needed(working):
                continue
            view = deepcopy(working)
            private(view)["requests"] = deepcopy(decided)
            if stage == "capital":
                # Investors see this month's results, not last month's.
                finance.update(view, [])
                view["company_status"] = deepcopy(working["company_status"])
            meta = self._run(stage, view, action, step, time_step_labels)
            owned = {k: deepcopy(meta.get(k) or []) for k in FAMILIES[stage]}
            combined.update(owned)
            summaries.append(f"{stage}: {meta.get('reasoning_summary') or ''}")
            self.accepted[stage] = {k: v for k, v in owned.items() if v}
            judgments.apply(working, owned, stage)
        combined["reasoning_summary"] = "\n".join(summaries)
        combined["dynamics_stages"] = list(self.accepted)
        combined["warnings"] = []
        return {"next_state": state, "rarity_label": None, "dynamics_meta": combined}

    def _run(self, stage, view, action, step, labels):
        model = self.models[stage]
        before = {name: getattr(model, name) for name in COUNTERS}
        start = len(model.call_log)
        try:
            result = model.compute_transition(view, action, step, labels)
        finally:
            for name in COUNTERS:
                setattr(self, name, getattr(self, name) + getattr(model, name) - before[name])
            self.call_log.extend({**deepcopy(c), "stage": stage} for c in model.call_log[start:])
        meta = result.get("dynamics_meta") or {}
        if not str(meta.get("reasoning_summary") or "").strip():
            # An unparseable response decodes to {}; never commit it as a quiet month.
            raise ValueError(f"{stage} returned no reasoning_summary")
        return meta


def _validate(old: Dict[str, Any], meta: Dict[str, Any], stage: str) -> None:
    issues = judged_issues(old, meta or {}, stage)
    if issues:
        raise ValueError("; ".join(issues))


def judge_terminal_marks(dynamics: Any, state: Dict[str, Any], step: int) -> list:
    """Independent valuations of the company's operating business (excluding cash). Without a valuation model, or
    with fewer than TERMINAL_MARKS marks, this raises so the step rolls back rather than scoring a silent 0."""
    model = getattr(dynamics, "models", {}).get("valuation")
    if model is None:
        raise RuntimeError("terminal valuation needs the staged dynamics model's valuation stage")
    marks = []
    for _ in range(TERMINAL_MARKS):
        meta = dynamics._run("valuation", deepcopy(state), {"decisions": []}, step, None)
        rows = meta.get("terminal_marks") or []
        if rows:
            marks.append(deepcopy(rows[0]))
    if len(marks) < TERMINAL_MARKS:
        raise ValueError(f"terminal valuation returned {len(marks)} of {TERMINAL_MARKS} marks")
    return marks


class MissingFieldRepair:
    """On a retry, ask only for the fields the contract says are missing; keep the rest."""

    PATH = re.compile(r"([a-z_]+)\[(\d+)\]\.([a-z_]+)")

    def __init__(self, contract, response_format):
        self.contract = contract
        self.full_format = response_format
        self.base = None

    def scope(self, error, raw):
        self.base = None
        paths = set()
        for issue in (i for i in self.contract.normalize_payload(raw).issues if i.is_error):
            match = self.PATH.fullmatch(issue.path)
            if not match or issue.code != "missing_" + match[3]:
                return set()
            if match[3] not in self.full_format["schema"]["properties"][match[1]]["items"]["properties"]:
                return set()
            paths.add(issue.path)
        self.base = deepcopy(raw) if paths else None
        return paths

    def format(self, paths=None):
        if not paths:
            return deepcopy(self.full_format)
        properties = {}
        for path in sorted(paths):
            family, _, field = self.PATH.fullmatch(path).groups()
            properties[path] = deepcopy(
                self.full_format["schema"]["properties"][family]["items"]["properties"][field])
        return {"type": "json_schema", "name": self.full_format["name"] + "_repair", "strict": False,
                "schema": {"type": "object", "properties": properties, "required": list(properties),
                           "additionalProperties": False}}

    def message(self, original):
        if self.base is None:
            return original
        return (original + "\nThe schema keys are literal paths of missing fields. Return only those keys, "
                "consistent with the rest of your answer:\n" + json.dumps(self.base, separators=(",", ":")))

    def merge(self, base, patch, paths):
        if set(patch) != set(paths):
            raise ValueError("A repair must return exactly the requested field paths")
        merged = deepcopy(base)
        for path in paths:
            family, index, field = self.PATH.fullmatch(path).groups()
            merged[family][int(index)][field] = deepcopy(patch[path])
        return merged
