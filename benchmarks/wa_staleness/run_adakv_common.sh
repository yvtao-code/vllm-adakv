#!/usr/bin/env bash
# Shared AdaKV runner. Invoke through run_adakv_smoke.sh/formal.sh/ablation.sh.

set -u

MODE="${1:?mode is required}"
WORKLOAD_REQUESTS="${2:?workload request selector is required}"
EXPECTED_REQUESTS="${3:-${WORKLOAD_REQUESTS}}"

PYTHON="${PYTHON:-python}"
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
TRACE="${TRACE:?set TRACE to the immutable Evaluation B trace}"
INITIAL_PROFILE="${INITIAL_PROFILE:?set INITIAL_PROFILE to Profile A}"
FRESH_PROFILE="${FRESH_PROFILE:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/results/adakv}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
NUM_GPU_BLOCKS="${NUM_GPU_BLOCKS:-3072}"
SEED="${SEED:-0}"
A_HALF_LIFE="${A_HALF_LIFE:-100}"
P_HALF_LIFE="${P_HALF_LIFE:-100}"
P_PRIOR_STRENGTH="${P_PRIOR_STRENGTH:-32}"
CHECKPOINTS="${CHECKPOINTS:-0,100,250,500,1000}"

case "${MODE}" in
  stale|adakv-a|adakv|adaptive-zero) PROFILE="${INITIAL_PROFILE}" ;;
  fresh)
    if [[ -z "${FRESH_PROFILE}" ]]; then
      echo "FRESH_PROFILE is required for fresh mode" >&2
      exit 2
    fi
    PROFILE="${FRESH_PROFILE}"
    ;;
  *) echo "unsupported mode: ${MODE}" >&2; exit 2 ;;
esac

for path in "${TRACE}" "${PROFILE}"; do
  if [[ ! -f "${path}" ]]; then
    echo "required input does not exist: ${path}" >&2
    exit 2
  fi
done

RUN_DIR="${OUTPUT_ROOT}/${MODE}"
if [[ -e "${RUN_DIR}" ]]; then
  echo "run directory already exists: ${RUN_DIR}" >&2
  exit 2
fi
mkdir -p "${RUN_DIR}"
LOG="${RUN_DIR}/run.log"
TRACE_SHA256="$(sha256sum "${TRACE}" | awk '{print $1}')"

export CUDA_HOME
export VLLM_KV_DIAGNOSTICS_ENABLED=1
export VLLM_KV_DIAGNOSTICS_PATH="${RUN_DIR}/diagnostics.jsonl"
export VLLM_KV_DIAGNOSTICS_POLICY="${MODE}"
export VLLM_KV_DIAGNOSTICS_EXPERIMENT_ID="${MODE}"

CMD=(
  "${PYTHON}" "${REPO_ROOT}/benchmarks/benchmark_wa.py"
  --model "${MODEL}"
  --tokenizer "${MODEL}"
  --qwen-trace-file "${TRACE}"
  --trace-block-size 16
  --block-size 128
  --workloads "[(\"qwen\",${WORKLOAD_REQUESTS})]"
  --prefill-mode
  --enable-prefix-caching
  --enable-wa-policy
  --wa-offline-param-path "${PROFILE}"
  --num-gpu-blocks-override "${NUM_GPU_BLOCKS}"
  --max-num-batched-tokens 16384
  --gpu-memory-utilization 0.9
  --seed "${SEED}"
  --filename "${RUN_DIR}/metrics.json"
)

case "${MODE}" in
  adakv-a)
    CMD+=(
      --enable-wa-adaptive-profile --wa-adaptive-mode a
      --wa-adaptive-a-half-life "${A_HALF_LIFE}"
      --wa-adaptive-p-prior-strength "${P_PRIOR_STRENGTH}"
      --wa-adaptive-output-dir "${RUN_DIR}/adaptive"
      --wa-adaptive-checkpoints "${CHECKPOINTS}"
      --wa-adaptive-source-trace-sha256 "${TRACE_SHA256}"
    )
    ;;
  adakv)
    CMD+=(
      --enable-wa-adaptive-profile --wa-adaptive-mode ap
      --wa-adaptive-a-half-life "${A_HALF_LIFE}"
      --wa-adaptive-p-half-life "${P_HALF_LIFE}"
      --wa-adaptive-p-prior-strength "${P_PRIOR_STRENGTH}"
      --wa-adaptive-output-dir "${RUN_DIR}/adaptive"
      --wa-adaptive-checkpoints "${CHECKPOINTS}"
      --wa-adaptive-source-trace-sha256 "${TRACE_SHA256}"
    )
    ;;
  adaptive-zero)
    CMD+=(
      --enable-wa-adaptive-profile --wa-adaptive-mode ap
      --wa-adaptive-a-alpha 0 --wa-adaptive-p-alpha 0
      --wa-adaptive-p-prior-strength "${P_PRIOR_STRENGTH}"
      --wa-adaptive-output-dir "${RUN_DIR}/adaptive"
      --wa-adaptive-checkpoints "${CHECKPOINTS}"
      --wa-adaptive-source-trace-sha256 "${TRACE_SHA256}"
    )
    ;;
esac

printf 'command:' >"${RUN_DIR}/command.txt"
printf ' %q' "${CMD[@]}" >>"${RUN_DIR}/command.txt"
printf '\n' >>"${RUN_DIR}/command.txt"

cd "${REPO_ROOT}" || exit 2
"${CMD[@]}" >"${LOG}" 2>&1
STATUS=$?
printf '%s\n' "${STATUS}" >"${RUN_DIR}/exit_code.txt"
if [[ ${STATUS} -ne 0 ]]; then
  echo "${MODE} failed with exit code ${STATUS}; see ${LOG}" >&2
  exit "${STATUS}"
fi

if [[ ! -f "${RUN_DIR}/metrics-raw.json" ]]; then
  echo "benchmark did not produce metrics-raw.json" >&2
  exit 3
fi
mv "${RUN_DIR}/metrics-raw.json" "${RUN_DIR}/raw.json"

VERIFY=(
  "${PYTHON}" "${REPO_ROOT}/benchmarks/wa_staleness/verify_adakv_run.py"
  --run-dir "${RUN_DIR}"
  --mode "${MODE}"
  --initial-profile "${PROFILE}"
  --source-trace "${TRACE}"
  --expected-requests "${EXPECTED_REQUESTS}"
)
if [[ "${MODE}" == "adaptive-zero" ]]; then
  VERIFY+=(--stale-run-dir "${OUTPUT_ROOT}/stale")
fi
"${VERIFY[@]}" >>"${LOG}" 2>&1
STATUS=$?
if [[ ${STATUS} -ne 0 ]]; then
  echo "${MODE} verification failed; see ${LOG}" >&2
  exit "${STATUS}"
fi
echo "completed and verified: ${RUN_DIR}"
