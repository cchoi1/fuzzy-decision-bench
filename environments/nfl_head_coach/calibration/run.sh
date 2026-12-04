#!/usr/bin/env bash
# Development-split calibration for nfl_head_coach (what the dynamics prompt is tuned on).
#
#   bash environments/nfl_head_coach/calibration/run.sh [--dry-run] [--part cases|replay]...
#
#   cases    the authored dev cases in ../eval_cases.yaml through `fuzzy-bench calibrate`
#            (smoke, counterfactual, adversarial, trigger and trajectory cases; 13 cases,
#            about 24 dynamics calls). Optional LLM judges: JUDGE_MODELS=model1,model2.
#   replay   the five development tenures in real_world_replay/ (Belichick, Reid, Payton, Jackson,
#            Patricia) on seeds 42-46, then scored against real titles and four baselines
#            (at most 36 seasons x 5 seeds = 180 gpt-5.5 seasons, about $9.54).
#
# Default: both parts, paid (gpt-5.5 dynamics), after a confirmation prompt (--yes skips it).
# --dry-run makes no API calls (noop dynamics for the cases; the replay prints its plan only). Held-out evaluation is
# validation/nfl_head_coach/validate.sh; never tune on it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ -f .env ]]; then set -a; source .env; set +a; fi
PY="${PYTHON:-python}"

DRY=0 YES=0 PARTS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --yes|-y) YES=1; shift ;;
    --part) PARTS+=("$2"); shift 2 ;;
    -h|--help) sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ ${#PARTS[@]} -eq 0 ]] && PARTS=(cases replay)
OUT_ROOT="${OUT_ROOT:-validation/nfl_head_coach/runs/calibration_$(date +%Y%m%d_%H%M%S)}"
DYNAMICS_MODEL="${DYNAMICS_MODEL:-gpt-5.5}"
JUDGE_MODELS="${JUDGE_MODELS:-}"
if [[ $DRY == 0 && $YES == 0 ]]; then
  printf 'Paid run (%s dynamics): %s; estimated about $1.30 for the cases and at most $9.54 for the replay.\n' \
    "$DYNAMICS_MODEL" "${PARTS[*]}"
  if [[ -t 0 ]]; then
    read -r -p "Make these paid API calls? [y/N] " answer
    [[ $answer == y || $answer == Y ]] || { echo "aborted"; exit 1; }
  else
    echo "refusing paid calls without a terminal; pass --yes to confirm" >&2; exit 1
  fi
fi

for part in "${PARTS[@]}"; do
  case "$part" in
    cases)
      mode=llm; [[ $DRY == 1 ]] && mode=noop
      cmd=("$PY" -m fuzzy_bench.cli.main calibrate --env nfl_head_coach
        --persona balanced_contender --utility rings_balanced_contender
        --dynamics-mode "$mode" --dynamics-model "$DYNAMICS_MODEL" --dynamics-prompt main.md
        --save "$OUT_ROOT/cases/results.json" --report "$OUT_ROOT/cases/report.md"
        --human-review "$OUT_ROOT/cases/human_review.json")
      [[ -n "$JUDGE_MODELS" && $DRY == 0 ]] && cmd+=(--judge-model "$JUDGE_MODELS")
      "${cmd[@]}"
      printf 'dev cases: %s/cases/report.md\n' "$OUT_ROOT"
      ;;
    replay)
      "$PY" -m validation.nfl_head_coach.replay.run plan --split dev
      [[ $DRY == 1 ]] && continue
      "$PY" -m validation.nfl_head_coach.replay.run run --split dev --model "$DYNAMICS_MODEL" --out "$OUT_ROOT/replay"
      "$PY" -m validation.nfl_head_coach.replay.run score --split dev --runs "$OUT_ROOT/replay"
      ;;
    *) echo "unknown part: $part" >&2; exit 2 ;;
  esac
done
