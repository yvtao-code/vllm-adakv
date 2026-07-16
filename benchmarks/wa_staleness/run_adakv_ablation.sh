#!/usr/bin/env bash
# Run all methods in independent processes, then create the comparison summary.

set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/results/adakv}"
EXPECTED_REQUESTS="${EXPECTED_REQUESTS:-1000}"

for mode in stale fresh adakv-a adakv adaptive-zero; do
  "${SCRIPT_DIR}/run_adakv_common.sh" "${mode}" -1 "${EXPECTED_REQUESTS}"
  status=$?
  if [[ ${status} -ne 0 ]]; then
    echo "ablation stopped after ${mode}; completed run directories are preserved" >&2
    exit "${status}"
  fi
done

"${PYTHON}" "${SCRIPT_DIR}/summarize_adakv_results.py" \
  --results-dir "${OUTPUT_ROOT}" --output-dir "${OUTPUT_ROOT}/summary"
status=$?
if [[ ${status} -ne 0 ]]; then
  echo "result summarization failed" >&2
  exit "${status}"
fi
