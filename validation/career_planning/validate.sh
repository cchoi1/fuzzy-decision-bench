#!/usr/bin/env bash
# Career Planning validation.
#
#   bash validation/career_planning/validate.sh [--run]
#
# There is no offline input: the human-study items, responses and ratings are not released. With the study inputs
# in validation/career_planning/human/, --run plans the LLM-judge pass over the study items (prints the cost
# estimate) and then runs it (paid). The rating page is validation/career_planning/human/study/index.html.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

RUN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --run) RUN=1; shift ;;
    --stage|--stage=*) [[ $1 == --stage ]] && shift; shift ;;   # accepted for validation/validate.sh; one stage only
    -h|--help) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) printf 'unknown argument: %s\n' "$1" >&2; exit 2 ;;
  esac
done

if (( ! RUN )); then
  echo "career_planning: no offline input (the human-study items and ratings are not released); see --help"
  exit 0
fi
fuzzy-bench eval career_planning models --profile human-judges-plan
fuzzy-bench eval career_planning models --profile human-judges
fuzzy-bench eval career_planning models --profile human-judges-score
