#!/usr/bin/env bash
# Startup validation: one entry point for every stage.
#
#   bash validation/startup/validate.sh [--stage outcome|comparison|judge|replay]... [--run]
#
# Stages (default: all):
#   comparison  held-out comparison checks: two or three arms of 3 to 6 months that differ in one decision
#   outcome     held-out outcome checks: scripted trajectories of 8 to 18 months
#   judge       the LLM-judge panel's verdicts on those checks (months plausible, comparisons sensible,
#               trajectories coherent, Gwet's AC1)
#   replay      historical replay of real companies (test, development and shutdown companies; gpt-5.1 medium, seed 0)
#   (`--stage human` is accepted and prints n/a: startup has no human study.)
#
# Modes:
#   (default)   offline, no API calls: rescore the recorded replay traces (replay/recorded_runs/). The check and
#               judge stages have no offline input; run them with --run.
#   --run       paid regeneration on the held-out checks / test companies only, then scoring. Prints an estimated
#               cost first and asks for confirmation (set CONFIRM=yes to skip the prompt). Outputs go to
#               $OUT (default traces/startup/validation_<date>).
#
# Loads .env from the release root if present.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
HERE=validation/startup
PY="${PYTHON:-python}"
# The Python entry points also load .env themselves (python-dotenv).
if [[ -f .env ]]; then set -a; . ./.env 2>/dev/null || echo "warning: could not source .env in bash" >&2; set +a; fi

STAGES=()
MODE=offline
while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) [[ $# -ge 2 ]] || { echo "--stage needs a value" >&2; exit 2; }; STAGES+=("$2"); shift 2 ;;
    --stage=*) STAGES+=("${1#*=}"); shift ;;
    --run) MODE=run; shift ;;
    -h|--help) sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ ${#STAGES[@]} -gt 0 ]] || STAGES=(comparison outcome judge replay)
for s in "${STAGES[@]}"; do
  case "$s" in comparison|outcome|judge|human|replay) ;; *) echo "unknown stage: $s" >&2; exit 2 ;; esac
done
has() { local s; for s in "${STAGES[@]}"; do [[ $s == "$1" ]] && return 0; done; return 1; }

TEST_COMPANIES=$("$PY" -c "import yaml; s=yaml.safe_load(open('$HERE/replay/splits.yaml'))['splits']; print(' '.join(s['test_after_cutoff'] + s['test_before_cutoff']))")
OUT="${OUT:-traces/startup/validation_$(date +%Y%m%d)}"
SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/startup_validate.XXXXXX")"
trap 'rm -rf "$SCRATCH"' EXIT
FAILED=0
banner() { printf '\n== %s\n' "$*"; }
step() { "$@" || { FAILED=$((FAILED + 1)); echo "FAILED: $*" >&2; }; }

RECORDED=$HERE/replay/recorded_runs

# Score a trace root (test/, dev/, shutdown/ of <company>__s0.json) into a results folder: scores/,
# summary.json and stats.json.
score_replay() {  # trace_root out_dir
  "$PY" "$HERE/replay/score.py" --traces "$1" --out "$2"
}

# A trace root whose test/ is $1 and whose dev/ and shutdown/ are the recorded runs (--run replays the 20 test
# companies only).
mixed_root() {  # test_dir root
  local test_dir="$1"
  [[ $test_dir == /* ]] || test_dir="$ROOT/$test_dir"
  mkdir -p "$2"
  ln -s "$test_dir" "$2/test"
  ln -s "$ROOT/$RECORDED/dev" "$2/dev"
  ln -s "$ROOT/$RECORDED/shutdown" "$2/shutdown"
}

# ── cost estimate for --run (measured token use of earlier runs; no cached-token discount) ──────────────────
estimate_cost() {
  "$PY" - "$@" <<'EOF'
import sys
stages = set(sys.argv[1:])
# USD per million tokens (input, output).
RATES = {"gpt-6.1-sol": (2, 10), "gpt-5.1": (1.25, 10), "gemini-4-carbon": (2, 10), "claude-opus-5-5": (4, 20),
         "kimi-k3.1-pro": (2, 10)}
# Measured on an earlier held-out run (gpt-6.1-sol, seeds 0-2): input and output tokens.
SIM = {"comparison": (18.16e6, 0.89e6, 219), "outcome": (11.79e6, 0.56e6, 60)}
# Judge prompts per kind of check and mean prompt tokens; output tokens per call are an assumption (reasoning included).
JUDGE_PROMPTS = {"comparison": (307, 2000), "outcome": (201, 2050)}
JUDGE_OUT = {"gemini-4-carbon": 3000, "claude-opus-5-5": 3000, "kimi-k3.1-pro": 6000}
# Measured on the recorded replay of the 20 test companies (replay/recorded_runs/test, gpt-5.1, seed 0).
REPLAY = (8.46e6, 2.65e6)
rows, total = [], 0.0
def add(label, model, tin, tout):
    global total
    cost = tin / 1e6 * RATES[model][0] + tout / 1e6 * RATES[model][1]
    total += cost
    rows.append(f"  {label:<52} {model:<16} {tin / 1e6:6.2f}M in {tout / 1e6:5.2f}M out  ${cost:7.2f}")
sim = {k for k in ("comparison", "outcome") if k in stages} or ({"comparison", "outcome"} if "judge" in stages else set())
for k in sorted(sim):
    tin, tout, runs = SIM[k]
    add(f"simulate held-out {k} checks ({runs} runs)", "gpt-6.1-sol", tin, tout)
if "judge" in stages:
    for k in sorted(sim):
        n, size = JUDGE_PROMPTS[k]
        for model, out in JUDGE_OUT.items():
            add(f"judge {k} checks ({n} prompts)", model, n * size, n * out)
if "replay" in stages:
    add("replay 20 test companies (seed 0)", "gpt-5.1", *REPLAY)
print("Estimated API cost (list prices, no prompt-cache discount; judge output tokens assumed):")
print("\n".join(rows) if rows else "  nothing to run")
print(f"  {'total':<52} {'':<16} {'':>23}  ${total:7.2f}")
EOF
}

# ── offline ─────────────────────────────────────────────────────────────────────────────────────────────────────
offline() {
  local stage
  for stage in comparison outcome judge; do
    if has $stage; then banner "$stage (offline)"
      echo "  no offline input; run: bash $HERE/validate.sh --stage comparison --stage outcome --stage judge --run"; fi
  done
  if has replay; then
    banner "replay (offline): recorded traces in $RECORDED"
    score_replay "$RECORDED" "$HERE/results/replay" || { FAILED=$((FAILED + 1)); echo "FAILED: scoring the recorded replay" >&2; }
  fi
}

# ── paid run ────────────────────────────────────────────────────────────────────────────────────────────────────
paid() {
  local sim=() billable=() s
  has comparison && sim+=(comparison)
  has outcome && sim+=(outcome)
  for s in "${STAGES[@]}"; do [[ $s != human ]] && billable+=("$s"); done
  [[ ${#billable[@]} -gt 0 ]] || return 0
  estimate_cost "${billable[@]}"
  echo "Outputs: $OUT"
  if [[ "${CONFIRM:-}" != yes ]]; then
    if [[ -t 0 ]]; then read -r -p "Proceed with paid API calls? [y/N] " ans; [[ $ans == y || $ans == Y ]] || { echo "aborted"; exit 1; }
    else echo "not a terminal: set CONFIRM=yes to run the paid stages" >&2; exit 1; fi
  fi
  if has comparison; then banner "comparison (--run): held-out comparison checks, gpt-6.1-sol, seeds 0-2"
    step "$PY" "$HERE/checks/run_checks.py" --kind ab --out "$OUT/checks"; fi
  if has outcome; then banner "outcome (--run): held-out outcome checks, gpt-6.1-sol, seeds 0-2"
    step "$PY" "$HERE/checks/run_checks.py" --kind sequence --out "$OUT/checks"; fi
  if has judge; then banner "judge (--run): three-judge panel on the held-out checks"
    local kind=()
    if [[ ${#sim[@]} -eq 1 ]]; then [[ ${sim[0]} == comparison ]] && kind=(--kind ab) || kind=(--kind sequence); fi
    [[ ${#sim[@]} -gt 0 ]] || step "$PY" "$HERE/checks/run_checks.py" --out "$OUT/checks"   # resumable
    step "$PY" "$HERE/checks/judge.py" --split heldout --runs "$OUT/checks" "${kind[@]+"${kind[@]}"}"
    step "$PY" "$HERE/checks/score.py" --stage judge --results "$OUT/checks/judge" --splits heldout; fi
  if has replay; then banner "replay (--run): 20 test companies, gpt-5.1 medium, seed 0"
    echo $TEST_COMPANIES | tr ' ' '\n' | xargs -P "${REPLAY_WORKERS:-8}" -I{} \
      "$PY" "$HERE/replay/run.py" --company {} --out "$OUT/replay/test" --model gpt-5.1 \
      || FAILED=$((FAILED + 1))
    mixed_root "$OUT/replay/test" "$SCRATCH/run_root"
    score_replay "$SCRATCH/run_root" "$OUT/replay/results" || { FAILED=$((FAILED + 1)); echo "FAILED: scoring the new replay" >&2; }
  fi
}

if has human; then banner "human"; echo "  n/a for startup (no human study)"; fi
case "$MODE" in
  offline) offline ;;
  run) paid ;;
esac
if [[ $FAILED -gt 0 ]]; then echo; echo "$FAILED step(s) failed" >&2; exit 1; fi
echo; echo "all requested startup stages passed ($MODE)"
