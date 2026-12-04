"""Compact summaries for authored calibration runs."""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping


def summarize_calibration(result: Mapping[str, Any]) -> dict[str, Any]:
    cases = list(result.get("cases") or [])
    by_kind = Counter(case.get("kind", "unknown") for case in cases)
    failed_checks = [case for case in cases if not case.get("checks_passed", False)]
    failed_preflight = [
        case for case in cases
        if not (case.get("preflight") or {}).get("passed", True)
    ]
    judged = [case for case in cases if case.get("judge")]
    judge_failed = [
        case for case in judged
        if not bool((case.get("judge") or {}).get("passed", False))
    ]
    clusters = cluster_failures(result)
    return {
        "total": len(cases),
        "by_kind": dict(sorted(by_kind.items())),
        "failed_checks": len(failed_checks),
        "failed_preflight": len(failed_preflight),
        "judged": len(judged),
        "judge_failed": len(judge_failed),
        "failure_clusters": clusters,
    }


def render_markdown_report(result: Mapping[str, Any]) -> str:
    summary = summarize_calibration(result)
    lines = [
        "# Dynamics Calibration Report",
        "",
        f"- total cases: {summary['total']}",
        f"- failed authored checks: {summary['failed_checks']}",
        f"- failed preflight: {summary['failed_preflight']}",
    ]
    if summary["judged"]:
        lines.append(
            f"- judged cases: {summary['judged']} "
            f"({summary['judge_failed']} judge failures)"
        )
    if summary["by_kind"]:
        lines.extend(["", "## Cases By Kind"])
        lines.extend(f"- {kind}: {count}" for kind, count in summary["by_kind"].items())
    if summary["failure_clusters"]:
        lines.extend(["", "## Failure Clusters"])
        for name, data in summary["failure_clusters"].items():
            examples = ", ".join(f"`{case_id}`" for case_id in data["cases"][:5])
            lines.append(f"- {name}: {data['count']} case(s)" + (f" ({examples})" if examples else ""))

    problem_cases = [
        case for case in result.get("cases") or []
        if not case.get("checks_passed", False)
        or not (case.get("preflight") or {}).get("passed", True)
        or (case.get("judge") and not (case.get("judge") or {}).get("passed", False))
    ]
    if problem_cases:
        lines.extend(["", "## Problem Cases"])
        for case in problem_cases:
            parts = []
            if not case.get("checks_passed", False):
                failed = [name for name, ok in (case.get("checks") or {}).items() if not ok]
                parts.append("checks=" + ",".join(failed or ["failed"]))
            pf = case.get("preflight") or {}
            if not pf.get("passed", True):
                parts.append(f"preflight={len(pf.get('issues') or [])}")
            judge = case.get("judge") or {}
            if judge and not judge.get("passed", False):
                vote_text = (
                    f"{judge.get('votes_passed')}/{judge.get('votes_total')}"
                    if judge.get("votes_total") else "failed"
                )
                parts.append(f"judge={vote_text}")
            lines.append(f"- `{case.get('id')}` ({case.get('kind')}): " + "; ".join(parts))

    # Every judge verdict, passed or not: judges often pass a case while naming real problems.
    judged = [case for case in result.get("cases") or [] if case.get("judge")]
    if judged:
        lines.extend(["", "## Judge Findings"])
        for case in judged:
            judge = case["judge"]
            verdict = "passed" if judge.get("passed") else "failed"
            severity = judge.get("severity")
            lines.append(f"### `{case.get('id')}` ({case.get('kind')}): {verdict}"
                         + (f", {severity}" if severity else ""))
            for issue in judge.get("issues") or []:
                lines.append(f"- {issue}")
            if judge.get("rationale"):
                lines.extend(["", str(judge["rationale"])])
            lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def cluster_failures(result: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    clusters: dict[str, set[str]] = {}
    for case in result.get("cases") or []:
        case_id = str(case.get("id") or "<unknown>")
        for check, ok in (case.get("checks") or {}).items():
            if not ok:
                _add_cluster(clusters, f"authored:{_check_family(str(check))}", case_id)
        preflight = case.get("preflight") or {}
        if not preflight.get("passed", True):
            for issue in preflight.get("issues") or []:
                _add_cluster(clusters, f"preflight:{_issue_family(str(issue))}", case_id)
        judge = case.get("judge") or {}
        if judge and not judge.get("passed", False):
            severity = str(judge.get("severity") or "major")
            _add_cluster(clusters, f"judge:{severity}", case_id)
            for issue in judge.get("issues") or []:
                _add_cluster(clusters, f"judge_issue:{_issue_family(str(issue))}", case_id)
    return {
        name: {"count": len(case_ids), "cases": sorted(case_ids)}
        for name, case_ids in sorted(
            clusters.items(),
            key=lambda item: (-len(item[1]), item[0]),
        )
    }


def _add_cluster(clusters: dict[str, set[str]], name: str, case_id: str) -> None:
    clusters.setdefault(name, set()).add(case_id)


def _check_family(check: str) -> str:
    if check.startswith("checkpoint["):
        return "trajectory_checkpoint"
    if check.startswith("final."):
        return "trajectory_final"
    return check.split(":", 1)[0]


def _issue_family(issue: str) -> str:
    lowered = issue.lower()
    for needle, family in (
        ("wrong_owner", "ownership"),
        ("source", "ownership"),
        ("wrong_patch_op", "patch_op"),
        ("range", "range"),
        ("unknown factor", "unknown_factor"),
        ("missing", "missing"),
        ("expected", "type_or_shape"),
        ("json", "json"),
        ("contrast", "contrast"),
        ("magnitude", "magnitude"),
        ("spurious", "spurious"),
        ("causal", "causality"),
    ):
        if needle in lowered:
            return family
    words = [word.strip(".,:;()[]{}").lower() for word in issue.split()]
    return "_".join(words[:3]) if words else "unknown"
