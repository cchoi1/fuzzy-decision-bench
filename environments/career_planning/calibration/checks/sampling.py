"""Sample single-step transitions and trajectory refs from planner traces.

Used by the dev split (environments/career_planning/calibration/build_dev_bank.py,
dev rollouts); the frozen test split was sampled the same way from a benchmark rerun. Each trace
contributes one transition per bucket (early Q1-4, mid Q5-8, late Q9-12,
terminal Q13-15), chosen with a fixed seed. With per_trace < 4, each trace
contributes that many buckets, rotating across traces so every bucket is
covered about equally. A transition is the pre-step state,
the agent's action, and the quarter; predictions are made fresh by predict.py.
Trajectories are closed-loop agent runs and cannot be replayed from their
actions, so they are stored as references to the trace files. stratified_sample picks
the subset of the sampled transitions and refs that the dev bank keeps.
"""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from common import BUCKETS, ROOT, load_json, parse_action, stable_hash

SEED = 20261008


def _rel(path: Path) -> str:
    """Repo-relative path when possible, so the bank is portable."""
    path = path.resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _transitions(trace: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Quarter -> (state, action) for every successfully applied step."""
    out = {}
    for idx, step in enumerate(trace.get("steps") or [], start=1):
        result = step.get("result") or {}
        if result.get("ok") and result.get("_gt_state") and result.get("action"):
            out[idx] = {"state": result["_gt_state"], "action": parse_action(result["action"])}
    return out


def sample_trace(path: Path, prefix: str, rng: random.Random,
                 buckets: list[str] | None = None) -> tuple[list[dict], dict]:
    trace = load_json(path)
    meta = trace.get("metadata") or {}
    planner_dir = path.parent.name
    steps = _transitions(trace)
    provenance = {
        "planner": meta.get("agent_model"),
        "objective": meta.get("utility_persona"),
        "persona": meta.get("persona"),
        "init_idx": trace.get("init_index", meta.get("init_idx")),
        "seed": meta.get("seed"),
        "dynamics_model": meta.get("dynamics_model"),
        "dynamics_prompt": meta.get("dynamics_prompt"),
        "source_trace": _rel(path),
    }
    cases = []
    for bucket, quarters in BUCKETS.items():
        if buckets is not None and bucket not in buckets:
            continue
        eligible = [q for q in quarters if q in steps]
        if not eligible:
            continue
        q = rng.choice(eligible)
        cases.append({
            "id": f"{prefix}__{planner_dir}__{path.stem}__q{q:02d}",
            "purpose": f"{provenance['planner']} pursuing {provenance['objective']}, quarter {q} ({bucket})",
            "step": q,
            "state": steps[q]["state"],
            "action": steps[q]["action"],
            "tags": {**provenance, "bucket": bucket},
        })
    ref = {"id": f"{prefix}__{planner_dir}__{path.stem}", "trace": _rel(path),
           "n_steps": len(trace.get("steps") or []), **provenance}
    return cases, ref


def sample_dir(traces: list[Path], prefix: str, seed: int, per_trace: int = 4) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    names = list(BUCKETS)
    cases, refs = [], []
    for i, path in enumerate(sorted(traces)):
        start = (i * per_trace) % len(names)
        buckets = None if per_trace >= len(names) else [names[(start + k) % len(names)] for k in range(per_trace)]
        c, r = sample_trace(path, prefix, rng, buckets)
        cases += c
        refs.append(r)
    return cases, refs


def stratified_sample(cases, refs, limit=42):
    """Round-robin planner/objective strata; rotate phases and initial states."""
    groups = defaultdict(list)
    for c in cases:
        t = c.get('tags') or {}
        groups[(str(t.get('planner')), str(t.get('objective')))].append(c)
    for index, (key, rows) in enumerate(sorted(groups.items())):
        # Each successive choice advances through phase buckets rather than
        # taking multiple neighboring quarters from one trace.
        phase_order = ['early', 'mid', 'late', 'terminal']
        offset = index % 4
        phases = {phase: sorted([c for c in rows if c['tags']['bucket']==phase],
                                key=lambda c: stable_hash(c['id'])) for phase in phase_order}
        ordered, seen_sources = [], set()
        while any(phases.values()):
            for k in range(4):
                phase = phase_order[(offset+k)%4]
                candidates = phases[phase]
                if candidates:
                    pick = next((c for c in candidates if c['tags']['source_trace'] not in seen_sources), candidates[0])
                    candidates.remove(pick);ordered.append(pick)
                    seen_sources.add(pick['tags']['source_trace'])
        groups[key] = ordered
    chosen = []
    keys = sorted(groups)
    while len(chosen) < limit and any(groups.values()):
        for key in keys:
            if groups[key] and len(chosen) < limit:
                chosen.append(groups[key].pop(0))
    paths = {c['tags']['source_trace'] for c in chosen}
    eligible = [r for r in refs if r.get('trace') in paths]
    by_objective = defaultdict(list)
    for r in eligible:
        by_objective[str(r.get('objective'))].append(r)
    selected_refs = []
    for index, (_, rows) in enumerate(sorted(by_objective.items())):
        planners = sorted({str(r.get('planner')) for r in rows})
        for k in range(min(2,len(planners))):
            planner = planners[(index+k)%len(planners)]
            candidate = min((r for r in rows if str(r.get('planner'))==planner),key=lambda r:stable_hash(r['id']))
            selected_refs.append(candidate)
    selected_refs = selected_refs[:14]
    return chosen, selected_refs
