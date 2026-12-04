#!/usr/bin/env bash
# YC-Bench dynamics calibration: run the authored checks in eval_cases.yaml through
# `fuzzy-bench calibrate` and write a JSON result, a Markdown report and a human-review queue.
# Makes paid dynamics calls unless DYNAMICS_MODE=noop.
#
#   bash environments/yc_bench/calibration/run.sh
#   DYNAMICS_MODE=noop bash environments/yc_bench/calibration/run.sh      # no API calls
#   JUDGE_MODELS=<model>,<model> bash environments/yc_bench/calibration/run.sh  # add LLM judges
#
# Outputs: traces/yc_bench_calibration/<timestamp>/ (override with OUT_ROOT).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

OUT_ROOT="${OUT_ROOT:-traces/yc_bench_calibration/$(date +%Y%m%d_%H%M%S)}"
DYNAMICS_MODE="${DYNAMICS_MODE:-llm}"
DYNAMICS_MODEL="${DYNAMICS_MODEL:-gpt-5.5}"
JUDGE_MODELS="${JUDGE_MODELS:-}"

command=(python -m fuzzy_bench.cli.main calibrate
  --env yc_bench --cases "$HERE/eval_cases.yaml" --persona default --utility default
  --dynamics-mode "$DYNAMICS_MODE" --dynamics-model "$DYNAMICS_MODEL"
  --dynamics-prompt main.md --save "$OUT_ROOT/results.json"
  --report "$OUT_ROOT/report.md" --human-review "$OUT_ROOT/human_review.json")
[[ -n "$JUDGE_MODELS" ]] && command+=(--judge-model "$JUDGE_MODELS")
"${command[@]}"

printf 'YC-Bench calibration artifacts: %s\n' "$OUT_ROOT"
