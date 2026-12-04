"""Career-planning action rules: the ``validation_extensions`` entry point.

``normalize`` holds the ``pre_validation_extensions`` hooks; ``academic``,
``activities``, and ``offers`` hold the rule families run here;
``agent_surface`` reports blocked actions and builds the fallback action.
"""

from __future__ import annotations

from .academic import (
    apply_academic_coursework_minimum,
    apply_apply_for_position_subtype_constraint,
    apply_apply_to_program_selective_program_domain_constraint,
    apply_apply_to_program_step_gate,
    apply_apply_to_program_subtype_constraint,
    apply_declare_major_value,
    apply_one_application_per_lane_tier,
    apply_one_evaluation_per_kind,
    apply_study_abroad_rules,
    apply_self_published_tier_cap,
    apply_subtrack_subtype_consistency,
    apply_take_standardized_test_attempt_cap,
    apply_take_standardized_test_stem_gate,
)
from .activities import (
    apply_activity_position_gates,
    apply_launch_startup_one_time_gate,
    apply_leave_state_rules,
)
from .offers import (
    apply_acceptance_step_commitments,
    apply_canonical_offer_tier,
    apply_distinct_offer_responses,
    apply_drop_position_reference,
    apply_full_time_internship_overlap_rule,
    apply_one_internship_per_lane,
    apply_full_time_job_application_step_window,
    apply_no_duplicate_terminal_accept_within_step,
    apply_overbudget_commitment_conflict,
    apply_respond_offer_reference_requirement,
    apply_terminal_career_accept_step_window,
    apply_total_internship_cap,
)

from ..updates.projects import validate_project_references
from ..updates.early_programs import validate_early_career_programs

def apply_career_planning_rules(
    coerced_action: dict,
    step: int,
    state: dict,
    active_structural: dict[str, dict],
    errors: list[str],
    *,
    validation_context: dict | None = None,
) -> None:
    """Entry point for ``action.yaml`` ``validation_extensions``."""
    ctx = validation_context or {}
    apply_distinct_offer_responses(coerced_action, errors)
    apply_leave_state_rules(
        coerced_action, state, active_structural, errors,
        max_uses=int(ctx.get("take_leave_max_uses", 1)),
    )
    apply_study_abroad_rules(
        coerced_action, state, active_structural, errors,
        max_uses=int(ctx.get("study_abroad_max_uses", 1)),
    )
    apply_academic_coursework_minimum(
        coerced_action, step, state, active_structural, errors
    )
    # Broad IP work (copyright, trademark, licensing, litigation) is open to
    # non-STEM students. Patent-bar eligibility is enforced only on the
    # patent_bar test itself.
    apply_take_standardized_test_stem_gate(coerced_action, state, active_structural, errors)
    apply_apply_for_position_subtype_constraint(coerced_action, state, active_structural, errors)
    apply_apply_to_program_subtype_constraint(coerced_action, state, active_structural, errors)
    apply_apply_to_program_selective_program_domain_constraint(
        coerced_action,
        state,
        active_structural,
        errors,
    )
    apply_subtrack_subtype_consistency(coerced_action, state, active_structural, errors)
    apply_take_standardized_test_attempt_cap(coerced_action, state, active_structural, errors)
    apply_self_published_tier_cap(coerced_action, state, active_structural, errors)
    apply_apply_to_program_step_gate(
        coerced_action, step, state, active_structural, errors,
        episode_length=ctx.get("episode_length"),
    )
    apply_full_time_job_application_step_window(
        coerced_action, step, errors, episode_length=ctx.get("episode_length"),
    )
    apply_launch_startup_one_time_gate(
        coerced_action, step, state, active_structural, errors,
        episode_length=ctx.get("episode_length"),
    )
    apply_one_internship_per_lane(coerced_action, state, step, errors)
    apply_one_application_per_lane_tier(coerced_action, state, active_structural, errors)
    apply_one_evaluation_per_kind(coerced_action, state, active_structural, errors)
    apply_declare_major_value(coerced_action, step, state, active_structural, errors)
    apply_drop_position_reference(coerced_action, state, errors)
    apply_respond_offer_reference_requirement(coerced_action, state, errors)
    apply_canonical_offer_tier(coerced_action, state, errors)
    apply_full_time_internship_overlap_rule(coerced_action, state, step, errors)
    apply_total_internship_cap(coerced_action, state, errors)
    apply_no_duplicate_terminal_accept_within_step(
        coerced_action, state, errors, state_cfg=ctx.get("state_cfg"),
    )
    apply_terminal_career_accept_step_window(
        coerced_action, step, state, errors,
        episode_length=ctx.get("episode_length"),
        state_cfg=ctx.get("state_cfg"),
    )
    apply_acceptance_step_commitments(coerced_action, step, state, errors)
    apply_activity_position_gates(coerced_action, step, state, active_structural, errors)
    apply_overbudget_commitment_conflict(
        coerced_action, step, state, active_structural, errors,
        state_cfg=ctx.get("state_cfg"),
    )
    validate_project_references(
        coerced_action, state, errors, state_cfg=ctx.get("state_cfg"),
    )
    validate_early_career_programs(coerced_action, step, errors)
