#!/usr/bin/env bash
# Run one cold-engine mode on the first 32 Evaluation B requests.

set -u
MODE="${1:-adakv}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/run_adakv_common.sh" "${MODE}" 32 32
