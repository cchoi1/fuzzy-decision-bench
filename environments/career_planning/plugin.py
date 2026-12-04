"""Career-planning environment plugin.

Each hook is a fixed sequence of named phase calls; the phases live in
``updates``.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Tuple

from fuzzy_bench.runtime.output_contract import OutputContract
from fuzzy_bench.runtime.plugin_base import EnvironmentPlugin

from .dynamics.output_schema import OUTPUT_CONTRACT, dynamics_response_format
from .updates.academic_lifecycle import (
    apply_academic_updates,
    guard_gpa_without_coursework,
    reset_academic_runtime,
)
from .validation.agent_surface import agent_unavailable, fallback_action
from .updates.cold_inbound import draw_cold_inbound
from .updates.common import append_warnings, max_uses
from .updates.dynamics_prompt import dynamics_prompt_context, strip_agent_prose
from .updates.effects import apply_resolution_effects
from .updates.effects.offers import STRONG_EVIDENCE_ATTR
from .updates.effects.offer_consistency import (
    reconcile_offers_and_events,
    strip_dynamics_selection_events,
)
from .updates.effects.positions import (
    add_accepted_positions,
    annotate_implicit_position_drops,
    drop_held_placements,
    expire_positions,
    record_program_quarters_served,
    record_role_quarters_served,
    remove_dropped_positions,
    update_opportunity_buffers,
)
from .updates.evidence.log import log_step_evidence
from .updates.interactive import (
    action_hours_summary,
    graduation_pace_lines,
    new_offer_lines,
    offer_and_position_lines,
)
from .updates.evidence.terminal import (
    clamp_terminal_scores_to_evidence,
    fill_missing_terminal_scores,
    resolve_outcome_scores,
    strong_evidence_record,
)
from .updates.positions import build_position_activity_map
from .updates.projects import apply_project_updates, link_project_results, start_new_projects
from .updates.quarters import DEFAULT_EPISODE_LENGTH
from .updates.resolution_requests import (
    collect_return_offer_requests,
    collect_step_requests,
    record_competition_entries,
)
from .updates.response_checks import (
    apply_result_caps,
    gate_cold_inbound,
    redact_verbose_reasoning,
    resolve_response,
    response_rule_issues,
)
from .updates.ventures import (
    fallback_score_requests,
    reset_venture_for_launch,
    resolve_venture_transition,
    sync_startup_position,
)


class Plugin(EnvironmentPlugin):
    """Connect career-planning updates to the generic engine lifecycle."""

    def __init__(
        self,
        *,
        action_cfg: Dict[str, Any] | None = None,
        **_: Any,
    ) -> None:
        structural_actions = [
            item for item in (action_cfg or {}).get("parameters", [])
            if isinstance(item, dict) and item.get("parameter_group") == "structural"
        ]
        self._pos_type_to_ta_key = build_position_activity_map(structural_actions)
        self._take_leave_max_uses = max_uses(action_cfg, "take_leave")
        self._study_abroad_max_uses = max_uses(action_cfg, "study_abroad")
        self._pending_terminal_scores: List[Dict[str, Any]] = []
        self._step_renege_hints: List[Dict[str, Any]] = []
        self._step_dropped_placement_factors: set[str] = set()
        self._inbound_allowed = False
        self._current_env: Any | None = None

    def on_reset(self, env: Any) -> None:
        self._current_env = env
        self._step_launch_succeeded = False
        reset_academic_runtime(env)
        self._pending_terminal_scores = []
        self._step_renege_hints = []
        self._step_dropped_placement_factors = set()
        self._inbound_allowed = False

    def check_early_return(self, env: Any, action: Dict[str, Any]) -> str | None:
        if env.state.get("enrollment_status") == "dropped_out":
            return "dropped_out: action skipped"
        return None

    def pre_dynamics(
        self,
        env: Any,
        action: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        offer_snapshot = {
            "pipeline_offers": deepcopy(env.state.get("pipeline_offers") or []),
            "unsolicited_offers": deepcopy(env.state.get("unsolicited_offers") or []),
        }
        current_step = env.step_count + 1
        # Strong evidence classes per path at the start of the quarter, shown
        # in the dynamics request block.
        setattr(env, STRONG_EVIDENCE_ATTR, strong_evidence_record(env.state))
        # A (re)launch starts a fresh venture, so its launch review scores the
        # new venture rather than a shut-down one.
        startup_before = {k: env.state.get(k) for k in ("mvp_status", "product_market_fit", "funding_stage")}
        self._step_launch_succeeded = False
        reset_venture_for_launch(env.state, action)
        start_new_projects(env.state, action, current_step, env.state_cfg)
        requests = collect_step_requests(env, action, current_step)
        record_competition_entries(env, action, current_step)
        add_accepted_positions(env, action)
        self._step_renege_hints = [
            dict(hint)
            for hint in env.state.get("_placement_renege_hints") or []
            if isinstance(hint, dict)
        ]
        self._step_dropped_placement_factors = set(drop_held_placements(env, action))
        action = annotate_implicit_position_drops(env, action)
        # Include internships accepted and completed in this same quarter.
        requests["return_offers"] = collect_return_offer_requests(env, action, current_step)
        context: Dict[str, Any] = {}
        context["_startup_before_step"] = startup_before
        context["_resolution_requests"] = requests
        context["_offer_snapshot_before_step"] = offer_snapshot
        context["_state_before_step"] = {
            key: value
            for key, value in env.state.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        env._resolution_requests = requests
        env._rule_retries_remaining = 1
        self._pending_terminal_scores = []
        self._inbound_allowed = draw_cold_inbound(
            env.state, current_step, getattr(env, "episode_length", DEFAULT_EPISODE_LENGTH), env.rng,
        )
        self._current_env = env
        return action, context

    def post_dynamics(
        self,
        env: Any,
        action: Dict[str, Any],
        transition: Any,
        context: Dict[str, Any],
    ) -> None:
        ctx = context or {}
        requests = ctx.get("_resolution_requests") or {}
        offer_snapshot = ctx.get("_offer_snapshot_before_step") or {
            "pipeline_offers": [],
            "unsolicited_offers": [],
        }
        dynamics_meta = getattr(transition, "dynamics_meta", None) or {}
        append_warnings(transition, guard_gpa_without_coursework(
            env.state, action, ctx.get("_state_before_step") or {},
        ))
        resolved, requests = resolve_response(dynamics_meta, requests)
        append_warnings(transition, fill_missing_terminal_scores(
            resolved, fallback_score_requests(action, resolved, requests),
        ))
        append_warnings(transition, clamp_terminal_scores_to_evidence(
            resolved, requests, ctx.get("_state_before_step") or {},
        ))
        self._step_launch_succeeded = resolve_venture_transition(
            env.state, ctx.get("_startup_before_step") or {}, action, resolved,
        )
        # Drop inbound rows the engine did not draw before capping, so the
        # caps warn only about rows that are stored.
        gate_cold_inbound(resolved, self._inbound_allowed, transition)
        append_warnings(transition, apply_result_caps(resolved, requests))
        apply_resolution_effects(env, transition, resolved)
        step = env.step_count + 1
        # Project stages update first so independent-work rows can tell a
        # stage advance from a repeat of the same deliverable.
        append_warnings(transition, apply_project_updates(env.state, action, resolved, step))
        log_step_evidence(env.state, action, dynamics_meta, step, env.state_cfg)
        link_project_results(env.state, resolved, step)
        remove_dropped_positions(env, action)
        record_program_quarters_served(env, action)
        record_role_quarters_served(env, action)
        expire_positions(env)
        self._pending_terminal_scores = list(resolved.get("terminal_scores") or [])
        append_warnings(transition, reconcile_offers_and_events(
            env.state,
            getattr(transition, "dynamics_meta", None),
            offer_snapshot,
            env.state_cfg,
        ))
        redact_verbose_reasoning(getattr(transition, "dynamics_meta", None))

    def run_post_step(self, ctx: Any) -> Any:
        # Same as the base hook, but academic warnings (e.g. unmet graduation
        # requirements) reach the step's info["warnings"].
        ctx.warnings.extend(self.on_post_step(ctx.env, ctx.action, ctx.old_state))
        return ctx

    def on_post_step(
        self,
        env: Any,
        action: Dict[str, Any],
        old_state: Dict[str, Any],
    ) -> List[str]:
        warnings = list(apply_academic_updates(env, action, old_state) or [])
        sync_startup_position(
            env.state,
            action,
            env.step_count,
            env.episode_length,
            env.state_cfg,
            launch_succeeded=self._step_launch_succeeded,
        )
        update_opportunity_buffers(env, action)
        return warnings

    def validate_dynamics_transition(
        self,
        old_state: Dict[str, Any],
        new_state: Dict[str, Any],
        action: Dict[str, Any],
        step: int,
        dynamics_meta: Dict[str, Any] | None = None,
    ) -> None:
        env = self._current_env
        requests = getattr(env, "_resolution_requests", None) if env else None
        strip_dynamics_selection_events(
            old_state,
            new_state,
            dynamics_meta,
            state_cfg=getattr(env, "state_cfg", None) if env else None,
            action_cfg=getattr(env, "action_cfg", None) if env else None,
            requests=requests,
        )
        issues = response_rule_issues(
            dynamics_meta,
            requests or {},
            old_state,
            step,
            episode_length=getattr(env, "episode_length", DEFAULT_EPISODE_LENGTH),
            inbound_allowed=self._inbound_allowed,
            state_cfg=getattr(env, "state_cfg", None) if env else None,
        )
        if not issues:
            return
        meta = dynamics_meta if isinstance(dynamics_meta, dict) else None
        if meta is not None:
            meta.setdefault("warnings", []).extend(
                f"career-planning rule: [{item.code}] {item}" for item in issues
            )
        # A rule violation on the final attempt would end the episode, so it
        # stays a warning then.
        final_attempt = bool(getattr(getattr(env, "dynamics", None), "is_final_attempt", False))
        retries_remaining = getattr(env, "_rule_retries_remaining", 0) if env else 0
        if retries_remaining > 0 and not final_attempt:
            env._rule_retries_remaining = retries_remaining - 1
            detail = "; ".join(f"[{item.code}] {item}" for item in issues)
            raise ValueError(f"career-planning game-rule violations: {detail}")

    def resolve_outcomes(
        self,
        state: Dict[str, Any],
        action: Dict[str, Any],
        step: int,
        rng: Any,
        *,
        resolution_history: List[Dict[str, Any]] | None = None,
        **_: Any,
    ) -> Dict[str, Any]:
        env = self._current_env
        return resolve_outcome_scores(
            state,
            getattr(env, "state_cfg", None) if env else None,
            self._pending_terminal_scores,
            self._step_renege_hints,
            self._step_dropped_placement_factors,
        )

    def dynamics_response_format(self) -> Dict[str, Any]:
        return dynamics_response_format()

    def dynamics_output_contract(self) -> OutputContract:
        return OUTPUT_CONTRACT

    def dynamics_fail_on_invalid_response(self) -> bool:
        # A carried-forward quarter silently freezes the student for a step,
        # so stop the episode instead; the runner resumes from the saved trace.
        return True

    def dynamics_prompt_context(
        self,
        env: Any,
        state: Dict[str, Any],
        action: Dict[str, Any],
        step: int,
        labels: Any = None,
    ) -> str | Dict[str, Any]:
        return dynamics_prompt_context(env, state, step, inbound_allowed=self._inbound_allowed)

    def interactive_status_lines(
        self, session: Dict[str, Any], state: Dict[str, Any],
    ) -> List[str]:
        return graduation_pace_lines(session, state)

    def interactive_action_summary(self, action: Dict[str, Any]) -> str:
        return action_hours_summary(action)

    def interactive_detail_lines(self, state: Dict[str, Any]) -> List[str]:
        return offer_and_position_lines(state)

    def interactive_step_lines(self, next_state: Dict[str, Any]) -> List[str]:
        return new_offer_lines(next_state)

    def runtime_attr_prefixes(self) -> Tuple[str, ...]:
        return (
            "_prior_",
            "_non_good_",
            "_leave_",
            "_resolution_",
            "_rule_",
        )

    def agent_unavailable(
        self,
        env: Any,
        state: Dict[str, Any],
        step: int,
    ) -> Dict[str, str]:
        return agent_unavailable(
            env, state, step,
            take_leave_max_uses=self._take_leave_max_uses,
            study_abroad_max_uses=self._study_abroad_max_uses,
        )

    def action_validation_context(self, env: Any) -> Dict[str, Any]:
        return {
            "episode_length": getattr(env, "episode_length", None),
            "state_cfg": getattr(env, "state_cfg", None),
            "take_leave_max_uses": self._take_leave_max_uses,
            "study_abroad_max_uses": self._study_abroad_max_uses,
        }

    def dynamics_prompt_state_transform(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return strip_agent_prose(state)

    def fallback_action(self) -> Dict[str, Any]:
        return fallback_action(self._current_env)

    def extra_fallback_actions(
        self, env: Any, previous_action: Dict[str, Any] | None,
    ) -> List[Tuple[str, Dict[str, Any]]]:
        # Repeat the previous step's hours without its structural actions.
        ta = (previous_action or {}).get("time_allocation")
        if isinstance(ta, dict) and ta:
            return [("previous_time_allocation",
                     {"time_allocation": deepcopy(ta), "structural_actions": []})]
        return []
