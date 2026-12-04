#!/usr/bin/env bash
# One pass of the Career Planning dynamics checks: predict -> sequences -> judge -> report.
# Makes paid API calls (dynamics and judges) unless DYNAMICS_MODE=noop, which still calls the judges.
#   bash environments/career_planning/calibration/run.sh                          dev split (tuning)
#   SPLIT=test bash environments/career_planning/calibration/checks/pipeline.sh   frozen held-out bank
#
# Environment variables:
#   SPLIT=dev|test (required)   DYNAMICS_MODE=llm|noop   DYNAMICS_MODEL   DYNAMICS_PROMPT
#   RUN_ID   JUDGES="<model> <model> ..."
#   SKIP_SEQUENCES=1   PREDICT_PARALLEL   SEQ_PARALLEL   JUDGE_PARALLEL
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

CHECKS=environments/career_planning/calibration/checks
SPLIT="${SPLIT:?set SPLIT=dev or SPLIT=test}"
DYNAMICS_MODE="${DYNAMICS_MODE:-llm}"
DYNAMICS_MODEL="${DYNAMICS_MODEL:-gpt-6.1-sol}"
DYNAMICS_PROMPT="${DYNAMICS_PROMPT:-main.md}"
RUN_ID="${RUN_ID:-$(python -c "import sys; sys.path.insert(0, '$CHECKS'); from predict import run_id; \
print(run_id('$SPLIT', '$DYNAMICS_MODEL', '$DYNAMICS_PROMPT', '$DYNAMICS_MODE'))")}"

python "$CHECKS/predict.py" --split "$SPLIT" --dynamics-mode "$DYNAMICS_MODE" \
  --dynamics-model "$DYNAMICS_MODEL" --dynamics-prompt "$DYNAMICS_PROMPT" --run-id "$RUN_ID" \
  --max-parallel "${PREDICT_PARALLEL:-8}"

# Scripted trajectories (<split>.trajectories); SKIP_SEQUENCES=1 to skip.
if [[ -z "${SKIP_SEQUENCES:-}" ]]; then
  python "$CHECKS/sequences.py" --split "$SPLIT" --dynamics-mode "$DYNAMICS_MODE" \
    --dynamics-model "$DYNAMICS_MODEL" --dynamics-prompt "$DYNAMICS_PROMPT" --run-id "$RUN_ID" \
    --max-parallel "${SEQ_PARALLEL:-4}"
fi

judge_args=(--run "$RUN_ID" --max-parallel "${JUDGE_PARALLEL:-8}")
[[ -n "${JUDGES:-}" ]] && read -r -a judge_list <<<"$JUDGES" && judge_args+=(--judges "${judge_list[@]}")
python "$CHECKS/judge.py" "${judge_args[@]}"

python "$CHECKS/report.py" --run "$RUN_ID"
printf 'Run: %s\n' "$RUN_ID"
