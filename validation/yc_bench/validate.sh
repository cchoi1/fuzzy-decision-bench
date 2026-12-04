#!/usr/bin/env bash
# YC-Bench simulator-fidelity validation.
#
#   bash validation/yc_bench/validate.sh [--stage comparison]... [--run]
#
# comparison: day-90 model-ranking agreement between LLM dynamics and two runs of the upstream Python simulator.
#
# Default (no flag): offline, no API calls. Scores a complete local LLM-dynamics sweep at OUT_ROOT if there is one
#   (trajectories are not shipped).
# --run:     paid run of the 24 LLM-dynamics trajectories (8 policy models x seeds 1-3, GPT-5.5 dynamics, day 90),
#            then scoring. Prints a cost estimate first, then asks for confirmation
#            (CONFIRM_PAID=1 skips the prompt; required off a terminal). Completed traces are skipped.
#
# Variables for --run: OUT_ROOT (traces/yc_bench), MAX_PARALLEL (3), MAX_TURNS (300),
# MODEL_FILTER and SEED_FILTER (comma-separated subsets).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

HERE=validation/yc_bench
ALL_STAGES=(outcome comparison judge human replay)
stages=()
RUN=0
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; stages+=("$2"); shift 2 ;;
    --stage=*) stages+=("${1#--stage=}"); shift ;;
    --run) RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done
(( ${#stages[@]} )) || stages=("${ALL_STAGES[@]}")
for s in "${stages[@]}"; do
  [[ " ${ALL_STAGES[*]} " == *" $s "* ]] || { printf 'unknown stage: %s\n' "$s" >&2; exit 2; }
done
want() { [[ " ${stages[*]} " == *" $1 "* ]]; }
banner() { printf '\n== %s ==\n' "$1"; }

OUT_ROOT="${OUT_ROOT:-traces/yc_bench}"
MAX_PARALLEL="${MAX_PARALLEL:-3}"
MAX_TURNS="${MAX_TURNS:-300}"
MODEL_FILTER="${MODEL_FILTER:-}"
SEED_FILTER="${SEED_FILTER:-}"
MODELS=(gpt-5.5 gpt-5.4-mini claude-sonnet-4-6 claude-opus-4-8 gemini-3.1-pro-preview gemini-3-flash-preview kimi-k2.6 glm-5)
SEEDS=(1 2 3)

# The sweep's (model, seed) jobs after filters, as "model seed output" lines.
jobs() {
  local model seed
  for model in "${MODELS[@]}"; do
    [[ -n "$MODEL_FILTER" && ",$MODEL_FILTER," != *",$model,"* ]] && continue
    for seed in "${SEEDS[@]}"; do
      [[ -n "$SEED_FILTER" && ",$SEED_FILTER," != *",$seed,"* ]] && continue
      printf '%s %s %s\n' "$model" "$seed" "$OUT_ROOT/${model//\//_}/seed$seed.json"
    done
  done
}

# True when every model has all three seeds (the analysis needs the full panel).
sweep_complete() {
  local model seed
  for model in "${MODELS[@]}"; do
    for seed in "${SEEDS[@]}"; do [[ -f "$OUT_ROOT/${model//\//_}/seed$seed.json" ]] || return 1; done
  done
}

# ---------------------------------------------------------------- --run
if (( RUN )) && want comparison; then
  banner "estimated cost"
  todo=0
  while read -r model seed output; do [[ -f "$output" ]] || todo=$((todo + 1)); done < <(jobs)
  # Rough: no measured per-run cost is on file. Assumes 40-80 GPT-5.5 dynamics calls to reach
  # day 90 at $0.10-0.25 each, plus $2-12 of policy-model calls per run.
  python - "$todo" <<'PY'
import sys
n = int(sys.argv[1])
lo, hi = n * (40 * 0.10 + 2), n * (80 * 0.25 + 12)
print(f"{n} trajectories to run (8 models x seeds 1-3, skipping complete ones): roughly ${lo:.0f}-${hi:.0f}")
PY
  if (( todo > 0 )) && [[ "${CONFIRM_PAID:-}" != 1 ]]; then
    if [[ -t 0 ]]; then
      read -r -p "Proceed with paid API calls? [y/N] " answer
      [[ "$answer" == y || "$answer" == Y ]] || { echo "aborted"; exit 1; }
    else
      echo "Not a terminal: set CONFIRM_PAID=1 to proceed with paid API calls." >&2; exit 1
    fi
  fi
  banner "sweep: $OUT_ROOT"
  failed=0
  run_one() {
    local model="$1" seed="$2" output="$3"
    [[ -f "$output" ]] && { printf 'skip %s seed %s\n' "$model" "$seed"; return 0; }
    python -m validation.yc_bench.run_yc_bench \
      --agent-model "$model" --dynamics-model gpt-5.5 --seed "$seed" \
      --stop-sim-day 90 --max-turns "$MAX_TURNS" --save "$output"
  }
  pids=()
  while read -r model seed output; do
    run_one "$model" "$seed" "$output" &
    pids+=("$!")
    if (( ${#pids[@]} >= MAX_PARALLEL )); then
      wait "${pids[0]}" || failed=1
      pids=("${pids[@]:1}")
    fi
  done < <(jobs)
  for pid in "${pids[@]+"${pids[@]}"}"; do wait "$pid" || failed=1; done
  (( failed )) && { echo "some sweep runs failed; rerun to resume" >&2; exit 1; }
fi

# ---------------------------------------------------------------- scoring (offline)
status=0
if want comparison; then
  banner "comparison: day-90 ranking agreement"
  if sweep_complete; then
    python "$HERE/score.py" --traces "$OUT_ROOT" || status=1
  else
    echo "No complete LLM-dynamics sweep at $OUT_ROOT (trajectories are not shipped). Run it (paid):"
    echo "  bash $HERE/validate.sh --stage comparison --run"
  fi
fi
for s in outcome judge human replay; do want "$s" && { banner "$s"; echo "n/a for yc_bench"; }; done
exit $status
