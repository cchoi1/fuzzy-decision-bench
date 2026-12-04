"""Action normalization for career_planning.

Registered from ``action.yaml`` via ``pre_validation_extensions`` so the core
engine stays environment-agnostic.
"""

from __future__ import annotations

from typing import Any

from ..updates.common import (
    MED_PROGRAM_SUBTYPES,
    canonical_language,
    canonical_major,
    known_major_name,
    label_key,
    responded_offer,
    structural_args,
    structural_items,
)
from ..updates.schema_config import canonical_tier_label as _canonical_tier


def normalise_structural_tier_aliases(
    coerced_action: dict, step: int, state: dict
) -> None:
    """Canonicalize tier labels; a bare ``tier`` fills ``target_tier``/``program_tier``."""
    for item in structural_items(coerced_action):
        args = item.get("args")
        if not isinstance(args, dict):
            continue
        for key in ("tier", "target_tier", "program_tier"):
            if key in args:
                args[key] = _canonical_tier(args[key])
        if "tier" in args:
            args.setdefault("target_tier", args["tier"])
            args.setdefault("program_tier", args["tier"])


DEPARTMENT_ALIASES = {
    "biology": "bio",
    "bioengineering": "bioe",
    "bio engineering": "bioe",
    "chemistry": "chem",
    "computer science": "cs",
    "comp sci": "cs",
    "compsci": "cs",
    "csci": "cs",
    "economics": "econ",
    "electrical engineering": "ee",
    "english literature": "english",
    "literature": "english",
    "materials science": "mat_sci",
    "materials engineering": "mat_sci",
    "materials science and engineering": "mat_sci",
    "mathematics": "math",
    "applied mathematics": "math",
    "applied math": "math",
    "mathematical and computational science": "math",
    "mathematical and computational sciences": "math",
    "applied physics": "physics",
    "engineering physics": "physics",
    "human biology": "bio",
    "molecular biology": "bio",
    "biochemistry": "chem",
    "chemical engineering": "chem",
    "biomedical engineering": "bioe",
    "computer engineering": "ee",
    "electrical and computer engineering": "ee",
    "data science": "stats",
    "mechanical engineering": "me",
    "political science": "polisci",
    "pol sci": "polisci",
    "policy": "polisci",
    "psychology": "psych",
    "statistics": "stats",
}


_PROGRAM_DEPARTMENT_ALIASES = {
    **DEPARTMENT_ALIASES,
    # `law` is a valid undergraduate coursework department but not a valid
    # `apply_to_program.department` label. For JD applications, political
    # science is the closest declared department label; `domain=law` still
    # carries the law-school routing signal.
    "law": "polisci",
    "legal": "polisci",
    "medicine": "bio",
    "medical": "bio",
    # `sym_sys` is a program department label, not a coursework/research one.
    "symbolic systems": "sym_sys",
}


def canonical_department(value: Any, aliases: dict[str, str]) -> Any:
    if not isinstance(value, str):
        return value
    return aliases.get(label_key(value), value)


def canonicalise_department_aliases(
    coerced_action: dict, step: int, state: dict
) -> None:
    """Normalize obvious natural-language department labels before enum checks.

    This keeps the action surface canonical without making the LLM memorize
    every abbreviation. It intentionally handles only synonym-like labels; it
    does not infer strategic choices or bypass availability/budget validation.
    """
    ta = coerced_action.get("time_allocation")
    if isinstance(ta, dict):
        coursework = ta.get("coursework")
        course_items = coursework if isinstance(coursework, list) else [coursework]
        for item in course_items:
            if isinstance(item, dict) and "department" in item:
                item["department"] = canonical_department(
                    item["department"], DEPARTMENT_ALIASES,
                )

        research = ta.get("research")
        if isinstance(research, dict) and isinstance(research.get("departments"), list):
            research["departments"] = [
                canonical_department(v, DEPARTMENT_ALIASES)
                for v in research["departments"]
            ]

    for item in structural_items(coerced_action):
        args = item.get("args")
        if isinstance(args, dict) and "department" in args:
            aliases = (
                _PROGRAM_DEPARTMENT_ALIASES
                if item.get("name") == "apply_to_program"
                else DEPARTMENT_ALIASES
            )
            args["department"] = canonical_department(args["department"], aliases)


def canonicalise_declare_major(
    coerced_action: dict, step: int, state: dict
) -> None:
    """Store ``declare_major.major`` under its canonical :data:`KNOWN_MAJORS` name.

    An accepted name or alias ("MechE", "ms&e", "Aero/Astro") becomes the
    canonical name ("Mechanical Engineering"), so ``major_type`` and the STEM
    check see one spelling. Any other string only has its whitespace
    collapsed, and declare_major validation rejects it.
    """
    for args in structural_args(coerced_action, "declare_major"):
        major = args.get("major")
        if isinstance(major, str):
            args["major"] = known_major_name(major) or canonical_major(major)


def canonicalise_test_language(
    coerced_action: dict, step: int, state: dict
) -> None:
    """Map ``take_standardized_test.language`` aliases to the enum spelling."""
    for args in structural_args(coerced_action, "take_standardized_test"):
        if args.get("language") is not None:
            args["language"] = canonical_language(args["language"])


def canonicalise_offer_indices(
    coerced_action: dict, step: int, state: dict
) -> None:
    """Store a whole-number ``offer_idx`` such as ``0.0`` as the int ``0``."""
    for args in structural_args(coerced_action, "respond_to_opportunity"):
        value = args.get("offer_idx")
        if isinstance(value, float) and value.is_integer():
            args["offer_idx"] = int(value)


def canonicalise_professional_program_types(
    coerced_action: dict, step: int, state: dict
) -> None:
    """Map professional-school subtypes off grad_school requests.

    Agents may use ``apply_to_program(type=grad_school,
    subtype=md)`` for med-school applications. The canonical action surface has a
    dedicated ``med_school`` type, so normalize the obvious professional
    subtypes before enum validation and resolver request collection.
    """
    for args in structural_args(coerced_action, "apply_to_program"):
        program_type, subtype = args.get("type"), args.get("subtype")
        if not isinstance(program_type, str) or not isinstance(subtype, str):
            continue
        if program_type.strip().lower() != "grad_school":
            continue
        subtype = subtype.strip().lower()
        if subtype in MED_PROGRAM_SUBTYPES:
            args.update(type="med_school", subtype=subtype)
        elif subtype == "jd":
            args.update(type="law_school", subtype=subtype)


# A tuple, not a set, so the rebuilt args (and the dynamics prompt) keep one fixed order.
_RESPONSE_CONTROL_KEYS = (
    "buffer_name",
    "offer_idx",
    "decision",
    "hours_per_week",
)


def canonicalise_respond_to_opportunity_offer_fields(
    coerced_action: dict, step: int, state: dict
) -> None:
    """Attach the selected offer row to respond_to_opportunity args.

    Agents only need to identify the row they are responding to. The engine
    owns the canonical offer payload, so it should not ask the agent to copy a
    long JSON row exactly just to accept or decline it.
    """

    for item in structural_items(coerced_action):
        args = item.get("args")
        if item.get("name") != "respond_to_opportunity" or not isinstance(args, dict):
            continue
        entry = responded_offer(state, args)
        if isinstance(entry, dict):
            control = {key: args[key] for key in _RESPONSE_CONTROL_KEYS if key in args}
            item["args"] = {**entry, **control}
