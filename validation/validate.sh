#!/usr/bin/env bash
# Held-out validation for one environment.
#
#   bash validation/validate.sh <env> [--stage outcome|comparison|judge|human|replay]... [--run]
#
# Runs validation/<env>/validate.sh with the same arguments. With no flag it is offline (no API
# calls); --run regenerates the held-out evidence with paid API calls after a cost estimate.
# See validation/README.md for the commands.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
envs=$(cd "$HERE" && ls -d */ | tr -d / | tr '\n' ' ')
if [[ $# -lt 1 || $1 == -h || $1 == --help ]]; then
  sed -n '2,8p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  echo "environments: $envs"
  exit $([[ $# -lt 1 ]] && echo 2 || echo 0)
fi
env="$1"; shift
[[ -f "$HERE/$env/validate.sh" ]] || { echo "unknown environment: $env (have: $envs)" >&2; exit 2; }
exec bash "$HERE/$env/validate.sh" "$@"
