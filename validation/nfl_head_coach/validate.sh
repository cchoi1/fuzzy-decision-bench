#!/usr/bin/env bash
# NFL head-coach validation: one entry point for every stage.
#
#   bash validation/nfl_head_coach/validate.sh [--stage outcome|comparison|judge|human|replay]... [--run]
#
#   (default)   offline, no API calls: rescore the recorded replay runs in replay/recorded_runs/.
#               The checks have no recorded run; they need --run (41 dynamics calls, about $2).
#   --run       paid regeneration on the held-out split only (gpt-5.5 dynamics), then scoring.
#               Prints the estimated cost first and asks for confirmation (--yes skips the prompt).
#
# Stages (default: all): outcome and comparison are the held-out calibration checks
# (checks/), replay is the held-out coaching-tenure replay (replay/). judge and human do
# not apply to this environment. Exits nonzero on any failure.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ -f .env ]]; then set -a; source .env; set +a; fi
PY="${PYTHON:-python}"

usage() { sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

STAGES=() MODE=offline YES=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; IFS=, read -ra s <<< "$2"; STAGES+=("${s[@]}"); shift 2 ;;
    --stage=*) IFS=, read -ra s <<< "${1#--stage=}"; STAGES+=("${s[@]}"); shift ;;
    --run) MODE=run; shift ;;
    --yes|-y) YES=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done
[[ ${#STAGES[@]} -eq 0 ]] && STAGES=(outcome comparison judge human replay)
for s in "${STAGES[@]}"; do
  case "$s" in outcome|comparison|judge|human|replay) ;; *) echo "unknown stage: $s" >&2; exit 2 ;; esac
done
has() { local s; for s in "${STAGES[@]}"; do [[ $s == "$1" ]] && return 0; done; return 1; }

CHECKS=0 KIND=()
if has outcome && has comparison; then CHECKS=1
elif has outcome; then CHECKS=1 KIND=(--kind outcome)
elif has comparison; then CHECKS=1 KIND=(--kind comparison); fi
REPLAY=0; has replay && REPLAY=1

FAILED=()
step() {  # step NAME CMD...
  local name="$1"; shift
  printf '\n== %s ==\n' "$name"
  if "$@"; then printf -- '-- %s: ok\n' "$name"; else printf -- '-- %s: FAILED\n' "$name"; FAILED+=("$name"); fi
}
has judge && printf '\n== judge ==\nn/a for nfl_head_coach\n  (its references are historical replays; no LLM judge enters any reported number)\n'
has human && printf '\n== human ==\nn/a for nfl_head_coach\n  (no human evaluation is reported)\n'

case "$MODE" in
  offline)
    [[ $CHECKS == 1 ]] && printf '\n== checks ==\nno recorded run; regenerate with --run (estimate below)\n' \
      && "$PY" -m validation.nfl_head_coach.checks.run plan ${KIND[@]+"${KIND[@]}"}
    [[ $REPLAY == 1 ]] && step "replay, recorded runs" "$PY" -m validation.nfl_head_coach.replay.run score
    ;;
  run)
    OUT="${OUT:-validation/nfl_head_coach/runs/$(date +%Y%m%d_%H%M%S)}"
    printf '\n== estimated cost (held-out split only) ==\n'
    [[ $CHECKS == 1 ]] && "$PY" -m validation.nfl_head_coach.checks.run plan ${KIND[@]+"${KIND[@]}"}
    [[ $REPLAY == 1 ]] && "$PY" -m validation.nfl_head_coach.replay.run plan --split heldout
    if [[ $CHECKS == 0 && $REPLAY == 0 ]]; then printf '\nnothing to run\n'; exit 0; fi
    printf 'outputs: %s\n' "$OUT"
    if [[ $YES != 1 ]]; then
      if [[ -t 0 ]]; then
        read -r -p "Make these paid API calls? [y/N] " answer
        [[ $answer == y || $answer == Y ]] || { echo "aborted"; exit 1; }
      else
        echo "refusing paid calls without a terminal; pass --yes to confirm" >&2; exit 1
      fi
    fi
    [[ $CHECKS == 1 ]] && step "checks (paid run + scoring)" \
      "$PY" -m validation.nfl_head_coach.checks.run run --out "$OUT/checks" ${KIND[@]+"${KIND[@]}"}
    if [[ $REPLAY == 1 ]]; then
      step "replay (paid run)" "$PY" -m validation.nfl_head_coach.replay.run run --split heldout --out "$OUT/replay"
      step "replay scoring" "$PY" -m validation.nfl_head_coach.replay.run score --split heldout --runs "$OUT/replay"
    fi
    ;;
esac

if [[ ${#FAILED[@]} -gt 0 ]]; then
  printf '\nFAILED: %s\n' "${FAILED[*]}"; exit 1
fi
printf '\nnfl_head_coach validation (%s): all selected stages passed\n' "$MODE"
