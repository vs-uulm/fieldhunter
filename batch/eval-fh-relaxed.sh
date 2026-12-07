#!/usr/bin/env bash

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=batch/common.sh
source "${SCRIPT_DIR}/common.sh"

parse_common_flags "$@"

prefix="${REPORT_PREFIX:-fieldhunter}"
kind="${REPORT_KIND:-relaxed}"
seq_base="${REPORT_SEQ_BASE:-0}"
total_runs=${#input[@]}

init_output_dir "${prefix}" "${prefix}-*-${kind}-*" "${seq_base}" "${kind}"

print_banner "Mode               : relaxed (enhanced FieldHunter)"

build_eval_cmd() {
  local out_dir="$1"
  local fn="$2"

  cmd=( uv run scripts/fh_relaxed.py -o "${out_dir}" "${fn}" )
}

if [ "${DRY_RUN}" -eq 1 ]; then
  echo ""
  echo "Planned Execution Matrix:"
  idx=1
  for fn in "${input[@]}"; do
    bn=$(basename -- "${fn}")
    strippedname="${bn%.*}"
    trace_out="${report}/${strippedname}"
    log_file="${report}/${strippedname}.log"

    build_eval_cmd "${trace_out}" "${fn}"

    printf "[%3d/%-3d] trace=%s\n" "${idx}" "${total_runs}" "${fn}"
    printf "         cmd: %s >> %s 2>&1\n" "${cmd[*]}" "${log_file}"
    ((idx++))
  done
  echo ""
  echo "Dry run complete. 0 commands executed."
  exit 0
fi

setup_traps

for fn in "${input[@]}"; do
  bn=$(basename -- "${fn}")
  strippedname="${bn%.*}"
  trace_out="${report}/${strippedname}"
  log_file="${report}/${strippedname}.log"

  build_eval_cmd "${trace_out}" "${fn}"

  header="=== FieldHunter Relaxed Evaluation Run ===
Trace:       ${fn}"

  execute_step "${log_file}" "${fn} [log: ${log_file}]" "${header}" "${cmd[@]}"
done

wait_remaining_steps
report_failures

finish_report "nemesys-fms"
