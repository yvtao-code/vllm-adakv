# SPDX-License-Identifier: Apache-2.0
"""Summarize stale-vs-fresh outputs with explicit metric validity gates."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.wa_staleness.common import dump_json  # noqa: E402

METHOD_ORDER = ("LRU", "WA-Stale", "WA-Fresh")
SUMMARY_FIELDS = (
    "method",
    "request_count",
    "failed_request_count",
    "prompt_tokens",
    "cached_prompt_tokens",
    "recomputed_prefill_tokens",
    "token_cache_hit_rate",
    "block_cache_hit_rate",
    "total_evictions",
    "reused_within_10s",
    "reused_within_30s",
    "reused_within_60s",
    "reused_before_evaluation_end",
    "mean_queued_ttft_ms",
    "p50_queued_ttft_ms",
    "p95_queued_ttft_ms",
    "p99_queued_ttft_ms",
    "throughput",
)
DIAGNOSTIC_FIELDS = {
    "event_type",
    "timestamp",
    "block_id",
    "block_hash",
    "workload",
    "last_accessed",
    "eviction_timestamp",
    "reuse_timestamp",
    "reuse_delay_seconds",
    "policy",
    "experiment_id",
}
REQUIRED_AVAILABLE_METRICS = (
    "request_count",
    "failed_request_count",
    "prompt_tokens",
    "cached_prompt_tokens",
    "recomputed_prefill_tokens",
    "token_cache_hit_rate",
    "total_evictions",
    "reused_within_10s",
    "reused_within_30s",
    "reused_within_60s",
    "reused_before_evaluation_end",
    "mean_queued_ttft_ms",
    "p50_queued_ttft_ms",
    "p95_queued_ttft_ms",
    "p99_queued_ttft_ms",
    "throughput",
)


def _method_slug(method: str) -> str:
    return method.lower().replace("-", "_")


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _availability(
    available: bool, source: str, reason: Optional[str] = None
) -> dict[str, Any]:
    return {
        "metric_available": available,
        "source": source,
        "reason": None if available else reason,
    }


def _load_diagnostics(path: Path) -> tuple[list[dict[str, Any]], Optional[str]]:
    if not path.exists():
        return [], f"diagnostic file does not exist: {path}"
    events: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            return [], f"invalid diagnostic JSON at line {line_number}: {exc}"
        if not isinstance(event, dict) or set(event) != DIAGNOSTIC_FIELDS:
            return [], f"invalid diagnostic schema at line {line_number}"
        events.append(event)
    return events, None


def _raw_request_metrics(
    raw_requests: list[dict[str, Any]],
) -> tuple[dict[str, Optional[float]], dict[str, dict[str, Any]]]:
    availability: dict[str, dict[str, Any]] = {}
    prompt_values = [request.get("fixed_prompt_len") for request in raw_requests]
    prompt_valid = bool(raw_requests) and all(
        isinstance(value, (int, float)) and value >= 0 for value in prompt_values
    )
    prompt_tokens: Optional[float] = (
        sum(prompt_values) if prompt_valid else None  # type: ignore[arg-type]
    )
    availability["prompt_tokens"] = _availability(
        prompt_valid,
        "metrics-raw.json[*].fixed_prompt_len",
        "fixed_prompt_len is missing or non-numeric for at least one request",
    )

    hit_values: list[float] = []
    cached_valid = prompt_valid
    cached_reason = None
    for request, prompt in zip(raw_requests, prompt_values):
        request_metrics = request.get("metrics")
        hit = request_metrics.get("hit_tokens") if isinstance(request_metrics, dict) else None
        if not isinstance(hit, (int, float)):
            cached_valid = False
            cached_reason = (
                "metrics.hit_tokens is missing/non-numeric for at least one request"
            )
            break
        if not isinstance(prompt, (int, float)) or not 0 <= hit <= prompt:
            cached_valid = False
            cached_reason = "metrics.hit_tokens is outside [0, fixed_prompt_len]"
            break
        hit_values.append(float(hit))
    cached_tokens: Optional[float] = sum(hit_values) if cached_valid else None
    hit_source = (
        "benchmark_wa raw request metrics.hit_tokens, populated from "
        "first RequestOutput.num_cached_tokens"
    )
    availability["cached_prompt_tokens"] = _availability(
        cached_valid,
        hit_source,
        cached_reason or "cached prompt token source is unavailable",
    )
    recomputed: Optional[float] = None
    token_hit_rate: Optional[float] = None
    if cached_valid and prompt_tokens is not None and cached_tokens is not None:
        recomputed = sum(
            float(prompt) - hit
            for prompt, hit in zip(prompt_values, hit_values)
            if isinstance(prompt, (int, float))
        )
        token_hit_rate = cached_tokens / prompt_tokens if prompt_tokens else 0.0
    availability["recomputed_prefill_tokens"] = _availability(
        recomputed is not None,
        "sum(fixed_prompt_len - metrics.hit_tokens) over Evaluation B requests",
        "requires a valid cached prompt token value for every request",
    )
    availability["token_cache_hit_rate"] = _availability(
        token_hit_rate is not None,
        "cached_prompt_tokens / prompt_tokens",
        "requires valid prompt and cached prompt token totals",
    )
    return (
        {
            "prompt_tokens": prompt_tokens,
            "cached_prompt_tokens": cached_tokens,
            "recomputed_prefill_tokens": recomputed,
            "token_cache_hit_rate": token_hit_rate,
        },
        availability,
    )


def summarize_method(results_dir: Path, method: str) -> dict[str, Any]:
    method_dir = results_dir / "raw" / _method_slug(method)
    config_path = method_dir / "method_config.json"
    worker_path = method_dir / "worker_status.json"
    metrics_path = method_dir / "metrics.json"
    raw_path = method_dir / "metrics-raw.json"
    diagnostics_path = method_dir / "evictions.jsonl"
    availability: dict[str, dict[str, Any]] = {}
    row: dict[str, Any] = {field: None for field in SUMMARY_FIELDS}
    row["method"] = method
    blocking_reasons: list[str] = []

    try:
        method_config = _read_json(config_path)
        worker = _read_json(worker_path)
        metrics = _read_json(metrics_path)
        raw_value = json.loads(raw_path.read_text(encoding="utf-8"))
        if not isinstance(raw_value, list) or not all(
            isinstance(item, dict) for item in raw_value
        ):
            raise ValueError(f"Expected request list: {raw_path}")
        raw_requests: list[dict[str, Any]] = raw_value
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        reason = f"required method artifact unavailable: {type(exc).__name__}: {exc}"
        for field in SUMMARY_FIELDS[1:]:
            availability[field] = _availability(False, "method artifacts", reason)
        return {
            "metrics": row,
            "metric_availability": availability,
            "blocking_reasons": [reason],
            "method_config": None,
        }

    request_count = worker.get("request_count")
    completed_count = worker.get("completed_request_count")
    failed_count = worker.get("failed_request_count")
    request_counts_valid = (
        isinstance(request_count, int)
        and isinstance(completed_count, int)
        and isinstance(failed_count, int)
        and completed_count == len(raw_requests)
        and completed_count + failed_count == request_count
        and 0 <= failed_count <= request_count
    )
    row["request_count"] = request_count if isinstance(request_count, int) else None
    row["failed_request_count"] = (
        failed_count if isinstance(failed_count, int) else None
    )
    for field in ("request_count", "failed_request_count"):
        availability[field] = _availability(
            request_counts_valid,
            "worker_status.json cross-checked against metrics-raw.json",
            "worker/raw request counts are missing or inconsistent",
        )

    raw_metrics, raw_availability = _raw_request_metrics(raw_requests)
    row.update(raw_metrics)
    availability.update(raw_availability)

    all_metrics = metrics.get("all", {})
    queued_sources = {
        "mean_queued_ttft_ms": "mean_qttft_ms",
        "p50_queued_ttft_ms": "p50_qttft_ms",
        "p95_queued_ttft_ms": "p95_qttft_ms",
        "p99_queued_ttft_ms": "p99_qttft_ms",
    }
    for output_field, source_field in queued_sources.items():
        value = all_metrics.get(source_field) if isinstance(all_metrics, dict) else None
        valid = isinstance(value, (int, float))
        row[output_field] = float(value) if valid else None
        availability[output_field] = _availability(
            valid,
            f"metrics.json all.{source_field}",
            f"all.{source_field} is missing or non-numeric",
        )

    wall_time = worker.get("run_wall_time_seconds")
    throughput_valid = (
        isinstance(wall_time, (int, float))
        and wall_time > 0
        and isinstance(request_count, int)
        and isinstance(completed_count, int)
    )
    row["throughput"] = (
        completed_count / wall_time if throughput_valid else None
    )
    availability["throughput"] = _availability(
        throughput_valid,
        "completed requests / worker_status.run_wall_time_seconds",
        "positive run wall time or request counts are unavailable",
    )

    events, diagnostic_error = _load_diagnostics(diagnostics_path)
    diagnostic_valid = diagnostic_error is None
    evictions = [event for event in events if event["event_type"] == "eviction"]
    reuses = [
        event for event in events if event["event_type"] == "reuse_after_eviction"
    ]
    reuse_delays_valid = diagnostic_valid and all(
        isinstance(event.get("reuse_delay_seconds"), (int, float))
        for event in reuses
    )
    evaluation_end = worker.get("evaluation_end_timestamp")
    reuse_end_valid = diagnostic_valid and isinstance(evaluation_end, (int, float))
    row["total_evictions"] = len(evictions) if diagnostic_valid else None
    for seconds in (10, 30, 60):
        field = f"reused_within_{seconds}s"
        row[field] = (
            sum(event["reuse_delay_seconds"] <= seconds for event in reuses)
            if reuse_delays_valid
            else None
        )
        availability[field] = _availability(
            reuse_delays_valid,
            f"evictions.jsonl reuse_delay_seconds <= {seconds}",
            diagnostic_error or "reuse delay is missing or non-numeric",
        )
    row["reused_before_evaluation_end"] = (
        sum(
            isinstance(event.get("reuse_timestamp"), (int, float))
            and event["reuse_timestamp"] <= evaluation_end
            for event in reuses
        )
        if reuse_end_valid
        else None
    )
    availability["total_evictions"] = _availability(
        diagnostic_valid,
        "count(evictions.jsonl event_type == 'eviction')",
        diagnostic_error,
    )
    availability["reused_before_evaluation_end"] = _availability(
        reuse_end_valid,
        "reuse_timestamp <= worker_status.evaluation_end_timestamp",
        diagnostic_error or "evaluation end timestamp is unavailable",
    )

    row["block_cache_hit_rate"] = None
    availability["block_cache_hit_rate"] = _availability(
        False,
        "not emitted by the current baseline",
        "no reliable block lookup denominator is available; value is not inferred",
    )

    if not worker.get("valid"):
        blocking_reasons.append("worker status is invalid")
    if request_counts_valid and failed_count:
        blocking_reasons.append("one or more requests failed")
    if diagnostic_valid and not evictions:
        blocking_reasons.append("no eviction occurred during Evaluation B")
    for metric in REQUIRED_AVAILABLE_METRICS:
        if not availability[metric]["metric_available"]:
            blocking_reasons.append(f"required metric unavailable: {metric}")
    return {
        "metrics": row,
        "metric_availability": availability,
        "blocking_reasons": sorted(set(blocking_reasons)),
        "method_config": method_config,
    }


def summarize_results(results_dir: Path) -> dict[str, Any]:
    method_summaries = {
        method: summarize_method(results_dir, method) for method in METHOD_ORDER
    }
    rows = [method_summaries[method]["metrics"] for method in METHOD_ORDER]
    summary = {
        "schema_version": 1,
        "metric_definitions": {
            "cached_prompt_tokens": {
                "source": (
                    "benchmark_wa metrics.hit_tokens from first "
                    "RequestOutput.num_cached_tokens"
                ),
                "availability_rule": (
                    "numeric and within [0, fixed_prompt_len] for every request"
                ),
            },
            "recomputed_prefill_tokens": {
                "formula": (
                    "sum(fixed_prompt_len - metrics.hit_tokens) over Evaluation B"
                ),
                "inference_or_guess_used": False,
            },
            "queued_ttft_ms": {
                "source": "benchmark_wa all.*_qttft_ms metrics",
            },
            "block_cache_hit_rate": {
                "metric_available": False,
                "reason": "current baseline has no reliable block lookup denominator",
            },
        },
        "methods": method_summaries,
    }
    dump_json(results_dir / "summary.json", summary)
    with (results_dir / "summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.DictWriter(output, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    blocking_reasons: list[str] = []
    checks: dict[str, bool] = {}
    try:
        run_status = _read_json(results_dir / "experiment_run_status.json")
        spec = _read_json(results_dir / "experiment_spec.json")
        trials = _read_json(results_dir / "cache_pressure_trials.json")
        checks["experiment_runner_valid"] = bool(run_status.get("valid"))
        checks["profile_gate_valid"] = bool(
            spec.get("profile_gate", {}).get("profile_valid")
        )
        required_spec_checks = {
            "all_methods_use_identical_evaluation_B",
            "profile_B_is_exact_evaluation_B",
            "block_size_semantic_pairs_consistent",
            "wa_stale_fresh_only_profile_diff",
        }
        spec_checks = spec.get("consistency_checks", {})
        checks["request_and_config_consistency_valid"] = all(
            spec_checks.get(key) is True for key in required_spec_checks
        )
        checks["cache_pressure_selection_valid"] = bool(
            trials.get("selection_complete")
            and trials.get("selection_valid")
            and not trials.get("wa_results_consulted", True)
        )
        method_configs = {
            method: method_summaries[method]["method_config"]
            for method in METHOD_ORDER
        }
        request_hashes = {
            item["execution_config"]["request_stream"][
                "request_manifest_sha256"
            ]
            for item in method_configs.values()
            if isinstance(item, dict)
        }
        capacities = {
            item["execution_config"]["num_gpu_blocks_override"]
            for item in method_configs.values()
            if isinstance(item, dict)
        }
        checks["saved_method_request_streams_identical"] = (
            all(isinstance(item, dict) for item in method_configs.values())
            and len(request_hashes) == 1
        )
        checks["saved_method_cache_capacity_identical"] = (
            len(capacities) == 1
            and next(iter(capacities), None)
            == trials.get("selected_candidate")
        )
        audits = [
            _read_json(
                results_dir
                / "raw"
                / _method_slug(method)
                / "request_consistency.json"
            )
            for method in METHOD_ORDER
        ]
        checks["worker_request_audits_valid"] = all(
            audit.get("valid") is True for audit in audits
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        checks["required_control_artifacts_available"] = False
        blocking_reasons.append(
            f"required control artifact unavailable: {type(exc).__name__}: {exc}"
        )

    request_counts = {
        summary_item["metrics"]["request_count"]
        for summary_item in method_summaries.values()
    }
    checks["method_request_counts_identical"] = (
        len(request_counts) == 1 and None not in request_counts
    )
    for method, method_summary in method_summaries.items():
        blocking_reasons.extend(
            f"{method}: {reason}"
            for reason in method_summary["blocking_reasons"]
        )
    for check, passed in checks.items():
        if not passed:
            blocking_reasons.append(f"validity check failed: {check}")
    experiment_valid = not blocking_reasons
    validity = {
        "schema_version": 1,
        "experiment_valid": experiment_valid,
        "go_no_go_allowed": experiment_valid,
        "checks": checks,
        "blocking_reasons": sorted(set(blocking_reasons)),
        "known_metric_limitations": [
            "block_cache_hit_rate unavailable: no reliable block lookup denominator"
        ],
    }
    dump_json(results_dir / "experiment_validity.json", validity)
    return {"summary": summary, "validity": validity}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = summarize_results(args.results_dir)
    print(json.dumps(result["validity"], indent=2, sort_keys=True))
    if not result["validity"]["experiment_valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
