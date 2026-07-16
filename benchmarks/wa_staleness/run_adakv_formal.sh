#!/usr/bin/env bash
# Run one cold-engine mode on the complete Evaluation B workload.

set -u
MODE="${1:-adakv}"
EXPECTED_REQUESTS="${EXPECTED_REQUESTS:-1000}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/run_adakv_common.sh" "${MODE}" -1 "${EXPECTED_REQUESTS}"
