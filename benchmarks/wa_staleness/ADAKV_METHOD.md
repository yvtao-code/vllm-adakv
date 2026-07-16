# AdaKV: causal online adaptation of WA profiles

## 1. Problem definition

The original workload-aware (WA) eviction policy reads a fixed profile
`{"a": {workload: value}, "p": {workload: value}}`. In the non-stationary
A1-to-B2 experiment, WA-Stale uses Profile A throughout B2, while WA-Fresh
uses an independently constructed Profile B and is only a diagnostic oracle.
AdaKV starts from Profile A and adapts only from cache-resident reuse events
that have already occurred during B2. AdaKV never reads Profile B.

The long-lived state key remains the official WA `type_turn` workload (for
example, `text_1` or `api_2`). Block hashes are used only to correlate and
deduplicate request-local events; request IDs and block IDs are not parameter
keys.

The fixed block-size semantics are:

- source Trace hash blocks: 16 tokens;
- request reconstruction: 16 tokens;
- offline/adaptive WA profile blocks: 128 tokens;
- vLLM runtime KV blocks: 128 tokens.

No 16-token hash is reinterpreted as a 128-token hash, and the source Trace is
not modified.

## 2. Four isolated methods

- **WA-Stale**: `--enable-wa-policy --wa-offline-param-path profile_A.json`.
  Both `a` and `p` remain fixed.
- **WA-Fresh**: the same static path with Profile B. It is an oracle endpoint,
  never an AdaKV input.
- **AdaKV-a**: Profile A initializes the state; only `a` adapts. `p` remains
  byte-for-byte equal to the Profile A values in the active profile.
- **AdaKV**: Profile A initializes the state; both `a` and `p` adapt causally.

Setting both adaptive alphas to zero is the `adaptive-zero` control and must
produce the same decisions as WA-Stale.

## 3. Online estimate of `a`

The official meaning is `a = 1 / mean_reuse_delay`; AdaKV therefore never
computes an EMA of `1 / delay`. For a profile prior `a0 > 0`, the initial mean
is `1 / a0`; for `a0 = 0`, it is absent. For a committed batch with `n` valid
resident-hit delays:

```text
observed_mean = sum(delays) / n
effective_alpha = 1 - (1 - alpha_a) ** n
mean_new = (1 - effective_alpha) * mean_old
           + effective_alpha * observed_mean
a_new = 1 / mean_new
```

If there is no old mean, the observed mean initializes it. A valid delay must
come from a prefix block that is still resident, be a confirmed cache hit from
a different request, use the shared monotonic WA clock, be finite, exceed
0.3 seconds, and occur at most once per logical block in the request.
`reuse_after_eviction` diagnostics never update AdaKV.

`--wa-adaptive-a-half-life` is measured in accepted resident-reuse
observations and maps to `alpha_a = 1 - 0.5 ** (1 / half_life)`.

## 4. Online estimate of `p`

The official `p_w` is a count rate: reusable blocks sourced by workload `w`
divided by requests of workload `w`. One request may contribute several
reused blocks, so finite `p >= 0` is valid and `p` may exceed one.

Each workload maintains exponentially decayed `p_hit_mass` and
`p_request_mass`. At committed request step `s`, an involved workload is first
decayed lazily:

```text
delta = s - last_p_update_step
decay = (1 - alpha_p) ** delta
p_hit_mass *= decay
p_request_mass *= decay
p_hit_mass += source_workload_resident_hits
p_request_mass += int(request_workload == workload)
p = p_hit_mass / p_request_mass  (when the denominator is positive)
```

The denominator is incremented once per committed request. The numerator is
attributed to the workload that originally produced the resident block, not
the current request. `--wa-adaptive-p-half-life` is measured in committed
request steps.

## 5. Prior strength

`--wa-adaptive-p-prior-strength` is `kappa` (default 32). Profile prior `p0`
is represented as `p_request_mass = kappa` and
`p_hit_mass = p0 * kappa`. Thus checkpoint 0 exactly equals Profile A while
later evidence gradually outweighs the prior. `kappa` must be finite and
non-negative.

## 6. Unknown workloads

The first observation of a workload absent from Profile A registers the
official WA fallback: `a=0`, `p=1`, no mean delay, and prior masses
`kappa/kappa`. It is not present in checkpoint 0. In `ap` mode it enters the
active profile after its first committed request; in `a` mode it enters only
after a valid resident reuse initializes `a`.

## 7. Strict causality and request-local deduplication

For request `t`, cache lookup, all allocation, and victim selection use the
state produced by requests `< t`. Resident-hit events are accumulated in a
`PendingAdaptiveObservations` transaction and commit only after allocation and
victim selection finish. The committed state can first affect `t+1`.

Each request ID has one denominator and one idempotent commit. A logical block
hash is counted at most once across scheduler steps, chunked prefill, retries,
preemption, and KV groups. Cancellation removes an uncommitted transaction.
Same-request touches and newly allocated/active blocks cannot become reuse
observations.

## 8. Clock semantics

When adaptation is enabled, cached-block `last_accessed`, reuse delay, and the
WA priority current time all use the same injectable `time.monotonic` provider.
When adaptation is disabled, the baseline clock and static policy path remain
unchanged. Runtime tests use a fake clock and never initialize CUDA.

## 9. CLI

AdaKV-a example:

```bash
python benchmarks/benchmark_wa.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --qwen-trace-file /data/evaluation_B.jsonl \
  --workloads '[("qwen",1000)]' \
  --trace-block-size 16 --block-size 128 \
  --prefill-mode --enable-prefix-caching --enable-wa-policy \
  --wa-offline-param-path /data/profile_A.json \
  --enable-wa-adaptive-profile --wa-adaptive-mode a \
  --wa-adaptive-a-half-life 100 \
  --wa-adaptive-p-prior-strength 32 \
  --wa-adaptive-output-dir results/adakv-a/adaptive \
  --wa-adaptive-checkpoints 0,100,250,500,1000 \
  --num-gpu-blocks-override 3072 --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.9 --seed 0 \
  --filename results/adakv-a/metrics.json
```

For complete AdaKV, use `--wa-adaptive-mode ap` and add
`--wa-adaptive-p-half-life 100`. Alpha and the corresponding half-life are
mutually exclusive. Adaptation also requires WA, an initial offline profile,
and an output directory.

## 10. Reproducible Linux scripts

All scripts accept `PYTHON`, `REPO_ROOT`, `MODEL`, `TRACE`, `INITIAL_PROFILE`,
`FRESH_PROFILE`, `OUTPUT_ROOT`, `CUDA_HOME`, `NUM_GPU_BLOCKS`, `SEED`,
`A_HALF_LIFE`, `P_HALF_LIFE`, and `P_PRIOR_STRENGTH` as environment variables.
Each mode starts a new process and therefore a cold engine/cache.

```bash
export TRACE=/data/evaluation_B.jsonl
export INITIAL_PROFILE=/data/profile_A.json
export FRESH_PROFILE=/data/profile_B.json
export OUTPUT_ROOT=$PWD/results/adakv-smoke
bash benchmarks/wa_staleness/run_adakv_smoke.sh adakv
```

The smoke script uses 32 requests. A full 1000-request B2 run is:

```bash
export OUTPUT_ROOT=$PWD/results/adakv-formal
bash benchmarks/wa_staleness/run_adakv_formal.sh adakv
```

Run every control/method and summarize it with:

```bash
export OUTPUT_ROOT=$PWD/results/adakv-ablation
nohup bash benchmarks/wa_staleness/run_adakv_ablation.sh \
  >"$OUTPUT_ROOT.nohup.log" 2>&1 &
```

The scripts preserve logs and return non-zero on benchmark or verification
failure. Existing run directories are rejected rather than silently reused.

## 11. Outputs and finalization

The engine shutdown path explicitly calls `Scheduler.shutdown()`, then
`KVCacheManager.finalize_adaptive_profile()`. Output does not depend on
`__del__`, garbage collection, or interpreter shutdown. `finalize()` and
`flush()` are idempotent. Every JSON file is written to a temporary file,
flushed, `fsync`ed, and atomically renamed.

```text
adaptive/
  adaptive_profile.json
  manifest.json
  validity.json
  workload_stats.json
  observations_summary.json
  checkpoints/checkpoint_000000.json
  checkpoints/checkpoint_000100.json
```

Checkpoint units are committed requests, and checkpoint 0 is exactly Profile
A without future unknown workloads. The manifest contains input/output hashes,
rates and units, block sizes, observation counts, per-workload initial/final
values, causal semantics, and explicit `profile_B_loaded=false` /
`oracle_profile_loaded=false`. A pending request or runtime failure must yield
an incomplete validity record, not a successful manifest. A non-empty output
directory is rejected unless `--wa-adaptive-overwrite` is explicit; overwrite
removes only known AdaKV artifacts and preserves unrelated files.

## 12. Verification and summary

After a run:

```bash
python benchmarks/wa_staleness/verify_adakv_run.py \
  --run-dir results/adakv-formal/adakv \
  --mode adakv \
  --initial-profile /data/profile_A.json \
  --source-trace /data/evaluation_B.jsonl \
  --expected-requests 1000
```

The verifier checks benchmark artifacts and tokens, trace/profile hashes,
checkpoint 0, Profile B isolation, causal commit uniqueness, logical-block
deduplication, delay validity, replayed `a` and `p` state, output hashes, and
adaptive-zero equivalence when a stale directory is provided.

```bash
python benchmarks/wa_staleness/summarize_adakv_results.py \
  --results-dir results/adakv-ablation
```

It writes JSON and CSV for hit rate, total hit/recomputed tokens, and mean/P50/
P95/P99 QTTFT. Hit recovery is `(adaptive-stale)/(fresh-stale)`; QTTFT recovery
is `(stale-adaptive)/(stale-fresh)`. A zero denominator produces JSON `null`
with an explanation, never a fabricated zero.

## 13. Current limitations and experimental interpretation

AdaKV learns only from reuse while the block remains resident. It deliberately
does not use counterfactual reuse-after-eviction events because those would not
be available to the victim decision and have different semantics. WA-Fresh is
an upper diagnostic endpoint, not a deployable causal method. Recovery ratios
may fall outside `[0,1]`; they are normalized performance differences, not
probabilities. GPU results still require the documented Linux environment,
the immutable B manifest, fixed cache pressure, and per-method cold starts.
