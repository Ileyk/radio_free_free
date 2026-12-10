#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
cd "$SCRIPT_DIR"

STEP_NAMES=()
STEP_SECONDS=()

run_timed() {
  local name="$1"
  shift
  local start end elapsed status

  start="$(perl -MTime::HiRes=clock_gettime,CLOCK_MONOTONIC \
    -e 'printf "%.9f", clock_gettime(CLOCK_MONOTONIC)')"
  if "$@"; then
    status=0
  else
    status=$?
  fi
  end="$(perl -MTime::HiRes=clock_gettime,CLOCK_MONOTONIC \
    -e 'printf "%.9f", clock_gettime(CLOCK_MONOTONIC)')"
  elapsed="$(awk -v start="$start" -v end="$end" \
    'BEGIN { printf "%.3f", end - start }')"
  STEP_NAMES+=("$name")
  STEP_SECONDS+=("$elapsed")
  return "$status"
}

print_timing_summary() {
  local i
  printf "\nTiming summary:\n"
  for ((i = 0; i < ${#STEP_NAMES[@]}; i++)); do
    printf "  %-24s %8.3f s\n" "${STEP_NAMES[i]}" "${STEP_SECONDS[i]}"
  done
}

finish() {
  local exit_status=$?
  trap - EXIT
  print_timing_summary
  exit "$exit_status"
}
trap finish EXIT

run_timed "Compute spectrum" "$REPO_ROOT/build/rff-transfer" \
  --config "$SCRIPT_DIR/parameters.ini"
run_timed "Plot spectrum" rff-plot "$SCRIPT_DIR/flow-spectrum.csv"
