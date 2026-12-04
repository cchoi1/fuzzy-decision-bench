#!/usr/bin/env python3
"""Day-90 model-ranking agreement between LLM dynamics and the upstream Python simulator.

    python validation/yc_bench/score.py --traces traces/yc_bench

Scores an LLM-dynamics sweep (<dir>/<model>/seed<k>.json from run_yc_bench.py, seeds 1-3) at the first state at or
after day 90 and ranks the 8 models' mean funds against two independent runs of the upstream Python simulator
(Spearman rho, the Pearson correlation of ranks). No API calls.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scipy.stats import pearsonr, rankdata

# Model rank (1 = most funds) by mean funds at day 90 over seeds 1-3 in each upstream Python simulator run.
PYTHON_RANKS = {  # model id: (run 1, run 2)
    "gpt-5.5": (2, 3),
    "claude-sonnet-4-6": (5, 1),
    "claude-opus-4-8": (1, 2),
    "kimi-k2.6": (4, 4),
    "gemini-3.1-pro-preview": (6, 6),
    "gemini-3-flash-preview": (7, 7),
    "glm-5": (3, 5),
    "gpt-5.4-mini": (8, 8),
}
SEEDS = (1, 2, 3)


def ranks(values: list[float]) -> list[float]:
    """Rank 1 = largest; ties get the mean rank."""
    return list(rankdata([-v for v in values]))


def rho(x: list[float], y: list[float]) -> float:
    return float(pearsonr(x, y)[0])


def day90_funds(trace: dict, endpoint: float = 90.0) -> float:
    """Funds at the first state at or after the endpoint, else the last state reached."""
    states = [trace["initial_state"]] + [turn["after"] for turn in trace.get("turns", [])]
    for state in states:
        if float(state.get("sim_day", 0)) >= endpoint:
            return float(state["funds_cents"])
    return float(states[-1]["funds_cents"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", type=Path, required=True, help="sweep folder: <model>/seed<k>.json")
    args = ap.parse_args()
    models = list(PYTHON_RANKS)
    means = {}
    for model in models:
        files = [args.traces / model.replace("/", "_") / f"seed{s}.json" for s in SEEDS]
        missing = [str(f) for f in files if not f.exists()]
        if missing:
            raise SystemExit(f"missing traces: {', '.join(missing)}")
        means[model] = sum(day90_funds(json.loads(f.read_text())) for f in files) / len(files) / 1e5  # $K
    print("LLM-dynamics sweep, mean funds at day 90 ($K, seeds 1-3):")
    for model in models:
        print(f"  {model:<24} {means[model]:8.1f}")
    llm = ranks([means[m] for m in models])
    run1 = [float(PYTHON_RANKS[m][0]) for m in models]
    run2 = [float(PYTHON_RANKS[m][1]) for m in models]
    print("Spearman rho over the 8 models:")
    print(f"  LLM dynamics vs Python run 1: {rho(llm, run1):.3f}")
    print(f"  LLM dynamics vs Python run 2: {rho(llm, run2):.3f}")
    print(f"  Python run 1 vs Python run 2: {rho(run1, run2):.3f}")


if __name__ == "__main__":
    main()
