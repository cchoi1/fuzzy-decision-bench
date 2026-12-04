#!/usr/bin/env bash
# One calibration (dev split) pass of the dynamics checks: predict -> sequences -> judge -> report
# on dynamics_cases_dev.yaml. Run after each dynamics-prompt edit. Makes paid API calls.
#
#   bash environments/career_planning/calibration/run.sh
#   bash environments/career_planning/calibration/run.sh --help
#
# Every variable read by checks/pipeline.sh works here too (RUN_ID, JUDGES, DYNAMICS_MODEL, ...).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ${1:-} == -h || ${1:-} == --help ]]; then
  sed -n '2,8p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  sed -n '7,10p' "$HERE/checks/pipeline.sh" | sed 's/^# \{0,1\}//'
  exit 0
fi
SPLIT=dev exec bash "$HERE/checks/pipeline.sh"
