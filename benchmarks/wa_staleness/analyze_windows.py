# SPDX-License-Identifier: Apache-2.0
"""Build deterministic Profile-A and cold-start Evaluation-B manifests."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.wa_staleness.common import (  # noqa: E402
    REQUIRED_SOURCE_TRACE_BLOCK_SIZE,
    TraceRecord,
    canonical_sha256,
    dump_json,
    dump_jsonl,
    file_sha256,
    jensen_shannon_divergence,
    ks_statistic,
    load_json_or_jsonl,
    normalize_trace,
    prefix_keys,
    proportions,
    request_manifest_entry,
    workload_counts,
)


@dataclass(frozen=True)
class WindowConfig:
    source_trace_block_size: int
    request_reconstruction_block_size: int
    profile_requests: int = 1000
    evaluation_requests: int = 1000
    hour_seconds: float = 3600.0
    allow_midpoint_fallback: bool = False


def _reuse_intervals(records: list[TraceRecord], block_size: int) -> list[float]:
    last_seen: dict[str, float] = {}
    intervals: list[float] = []
    for record in records:
        for key in prefix_keys(record, block_size):
            if key in last_seen:
                intervals.append(record.timestamp - last_seen[key])
            last_seen[key] = record.timestamp
    return intervals


def _window_statistics(records: list[TraceRecord], block_size: int) -> dict[str, Any]:
    timestamps = [record.timestamp for record in records]
    turns = Counter(str(record.turn) for record in records)
    counts = workload_counts(records)
    intervals = _reuse_intervals(records, block_size)
    return {
        "request_count": len(records),
        "first_timestamp": min(timestamps),
        "last_timestamp": max(timestamps),
        "workload_distribution": counts,
        "workload_proportions": proportions(counts),
        "turn_distribution": dict(sorted(turns.items())),
        "mean_input_length": sum(record.input_length for record in records)
        / len(records),
        "prefix_reuse_interval_count": len(intervals),
        "prefix_reuse_intervals_seconds": intervals,
    }


def _write_window(path: Path, name: str, records: list[TraceRecord]) -> None:
    def values():
        for ordinal, record in enumerate(records):
            raw = dict(record.raw)
            raw["_wa_staleness"] = {
                "window": name,
                "ordinal": ordinal,
                "source_index": record.source_index,
                "request_id": record.chat_id,
            }
            yield raw

    dump_jsonl(path, values())


def _profile_reconstruction_records(
    all_records: list[TraceRecord], targets: list[TraceRecord]
) -> tuple[list[TraceRecord], list[TraceRecord]]:
    """Return context-only ancestors and a source-ordered reconstruction stream."""
    by_id = {record.chat_id: record for record in all_records}
    target_ids = {record.chat_id for record in targets}
    context_ids: set[str] = set()

    for target in targets:
        parent_id = str(target.parent_chat_id)
        seen: set[str] = set()
        while parent_id in by_id:
            if parent_id in seen:
                raise ValueError(f"Cycle detected in Profile-A ancestry at {parent_id}")
            seen.add(parent_id)
            ancestor = by_id[parent_id]
            if ancestor.chat_id not in target_ids:
                context_ids.add(ancestor.chat_id)
            parent_id = str(ancestor.parent_chat_id)

    reconstruction_ids = target_ids | context_ids
    reconstruction = [
        record for record in all_records if record.chat_id in reconstruction_ids
    ]
    context = [
        record for record in reconstruction if record.chat_id in context_ids
    ]
    if [record.chat_id for record in reconstruction if record.chat_id in target_ids] != [
        record.chat_id for record in targets
    ]:
        raise ValueError("Profile-A target order changed while building context closure")
    return context, reconstruction


def build_window_manifests(
    trace_path: Path, output_dir: Path, config: WindowConfig
) -> dict[str, Any]:
    if config.source_trace_block_size != REQUIRED_SOURCE_TRACE_BLOCK_SIZE:
        raise ValueError(
            "source_trace_block_size must be explicitly set to "
            f"{REQUIRED_SOURCE_TRACE_BLOCK_SIZE}"
        )
    if (
        config.request_reconstruction_block_size
        != config.source_trace_block_size
    ):
        raise ValueError(
            "source_trace_block_size must equal "
            "request_reconstruction_block_size"
        )
    raw_records = load_json_or_jsonl(trace_path)
    valid_records, rejection_counts = normalize_trace(
        raw_records, config.source_trace_block_size
    )
    if not valid_records:
        raise ValueError("Trace contains no valid requests")
    start = valid_records[0].timestamp
    end = valid_records[-1].timestamp
    span = end - start
    required_span = 2 * config.hour_seconds
    trace_end_tolerance_seconds = 1.0
    if span + trace_end_tolerance_seconds >= required_span:
        boundary_mode = "fixed_one_hour_boundary"
        boundary = start + config.hour_seconds
        profile_candidates = [record for record in valid_records if record.timestamp < boundary]
        evaluation_candidates = [
            record
            for record in valid_records
            if boundary <= record.timestamp < start + required_span
        ]
    else:
        if not config.allow_midpoint_fallback:
            raise ValueError(
                f"Trace span is {span:.3f}s, below two hours; midpoint fallback is disabled"
            )
        boundary_mode = "explicit_midpoint_fallback"
        boundary = start + span / 2
        profile_candidates = [record for record in valid_records if record.timestamp < boundary]
        evaluation_candidates = [
            record for record in valid_records if record.timestamp >= boundary
        ]

    if len(profile_candidates) < config.profile_requests:
        raise ValueError(
            f"Only {len(profile_candidates)} Profile-A candidates; "
            f"required {config.profile_requests}"
        )
    profile_a = profile_candidates[-config.profile_requests :]
    profile_a_context, profile_a_reconstruction = _profile_reconstruction_records(
        valid_records, profile_a
    )

    accepted_b: list[TraceRecord] = []
    accepted_ids: set[str] = set()
    excluded_b: list[TraceRecord] = []
    excluded_sessions: set[str] = set()
    for record in evaluation_candidates:
        if record.turn == 1 or str(record.parent_chat_id) in accepted_ids:
            accepted_b.append(record)
            accepted_ids.add(record.chat_id)
        else:
            excluded_b.append(record)
            excluded_sessions.add(record.session_root_id)
    if len(accepted_b) < config.evaluation_requests:
        raise ValueError(
            f"Only {len(accepted_b)} cold-start self-contained Evaluation-B requests; "
            f"required {config.evaluation_requests}"
        )
    evaluation_b = accepted_b[: config.evaluation_requests]

    candidate_count = len(evaluation_candidates)
    exclusion_ratio = len(excluded_b) / candidate_count if candidate_count else 0.0
    before_distribution = workload_counts(evaluation_candidates)
    after_distribution = workload_counts(accepted_b)

    output_dir.mkdir(parents=True, exist_ok=True)
    profile_path = output_dir / "profile_A_requests.jsonl"
    profile_reconstruction_path = output_dir / "profile_A_reconstruction.jsonl"
    evaluation_path = output_dir / "evaluation_B_requests.jsonl"
    _write_window(profile_path, "profile_A", profile_a)
    _write_window(
        profile_reconstruction_path,
        "profile_A_reconstruction",
        profile_a_reconstruction,
    )
    _write_window(evaluation_path, "evaluation_B", evaluation_b)

    profile_entries = [request_manifest_entry(record) for record in profile_a]
    profile_context_entries = [
        request_manifest_entry(record) for record in profile_a_context
    ]
    profile_reconstruction_entries = [
        request_manifest_entry(record) for record in profile_a_reconstruction
    ]
    evaluation_entries = [request_manifest_entry(record) for record in evaluation_b]
    profile_hash = canonical_sha256(profile_entries)
    profile_context_hash = canonical_sha256(profile_context_entries)
    profile_reconstruction_hash = canonical_sha256(profile_reconstruction_entries)
    evaluation_hash = canonical_sha256(evaluation_entries)
    profile_stats = _window_statistics(profile_a, config.source_trace_block_size)
    evaluation_stats = _window_statistics(
        evaluation_b, config.source_trace_block_size
    )

    manifest = {
        "schema_version": 2,
        "trace": {
            "path": str(trace_path.resolve()),
            "sha256": file_sha256(trace_path),
            "format": valid_records[0].trace_format,
            "source_requests": len(raw_records),
            "valid_requests": len(valid_records),
            "rejection_counts": rejection_counts,
            "start_timestamp": start,
            "end_timestamp": end,
            "span_seconds": span,
            "required_span_seconds": required_span,
            "coverage_shortfall_seconds": max(0.0, required_span - span),
            "fixed_boundary_tolerance_seconds": trace_end_tolerance_seconds,
            "source_trace_block_size": config.source_trace_block_size,
            "request_reconstruction_block_size": (
                config.request_reconstruction_block_size
            ),
        },
        "selection": {
            "boundary_mode": boundary_mode,
            "boundary_timestamp": boundary,
            "allow_midpoint_fallback": config.allow_midpoint_fallback,
            "profile_A_rule": (
                f"last {config.profile_requests} valid requests in first window"
            ),
            "evaluation_B_rule": (
                f"first {config.evaluation_requests} cold-start self-contained valid "
                "requests in second window"
            ),
            "source_order_preserved": True,
            "randomized": False,
        },
        "cross_boundary": {
            "candidate_requests": candidate_count,
            "accepted_requests": len(accepted_b),
            "selected_requests": len(evaluation_b),
            "excluded_cross_boundary_requests": len(excluded_b),
            "excluded_cross_boundary_sessions": len(excluded_sessions),
            "excluded_session_root_ids": sorted(excluded_sessions),
            "exclusion_ratio": exclusion_ratio,
            "representativeness_limited": exclusion_ratio > 0.10,
            "workload_distribution_before_exclusion": before_distribution,
            "workload_distribution_after_exclusion": after_distribution,
        },
        "windows": {
            "profile_A": {
                "request_count": len(profile_a),
                "target_request_count": len(profile_a),
                "context_request_count": len(profile_a_context),
                "reconstruction_request_count": len(profile_a_reconstruction),
                "request_manifest_sha256": profile_hash,
                "target_request_manifest_sha256": profile_hash,
                "context_request_manifest_sha256": profile_context_hash,
                "reconstruction_request_manifest_sha256": (
                    profile_reconstruction_hash
                ),
                "requests_file": str(profile_path.resolve()),
                "requests_file_sha256": file_sha256(profile_path),
                "reconstruction_requests_file": str(
                    profile_reconstruction_path.resolve()
                ),
                "reconstruction_requests_file_sha256": file_sha256(
                    profile_reconstruction_path
                ),
                "target_request_ids": [record.chat_id for record in profile_a],
                "context_request_ids": [
                    record.chat_id for record in profile_a_context
                ],
                "requests": profile_entries,
            },
            "evaluation_B": {
                "request_count": len(evaluation_b),
                "request_manifest_sha256": evaluation_hash,
                "requests_file": str(evaluation_path.resolve()),
                "requests_file_sha256": file_sha256(evaluation_path),
                "requests": evaluation_entries,
            },
            "profile_B": {
                "same_requests_as": "evaluation_B",
                "request_count": len(evaluation_b),
                "request_manifest_sha256": evaluation_hash,
            },
        },
    }
    dump_json(output_dir / "window_manifest.json", manifest)

    statistics = {
        "schema_version": 1,
        "profile_A": profile_stats,
        "evaluation_B": evaluation_stats,
        "distribution_shift": {
            "workload_js_divergence": jensen_shannon_divergence(
                profile_stats["workload_distribution"],
                evaluation_stats["workload_distribution"],
            ),
            "reuse_interval_ks_statistic": ks_statistic(
                profile_stats["prefix_reuse_intervals_seconds"],
                evaluation_stats["prefix_reuse_intervals_seconds"],
            ),
        },
    }
    dump_json(output_dir / "window_statistics.json", statistics)
    with (output_dir / "workload_distribution.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=["window", "workload", "count", "proportion"]
        )
        writer.writeheader()
        for window_name, stats in (
            ("profile_A", profile_stats),
            ("evaluation_B", evaluation_stats),
        ):
            for workload, count in stats["workload_distribution"].items():
                writer.writerow(
                    {
                        "window": window_name,
                        "workload": workload,
                        "count": count,
                        "proportion": stats["workload_proportions"][workload],
                    }
                )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-trace-block-size", type=int, required=True)
    parser.add_argument(
        "--request-reconstruction-block-size", type=int, required=True
    )
    parser.add_argument("--profile-requests", type=int, default=1000)
    parser.add_argument("--evaluation-requests", type=int, default=1000)
    parser.add_argument("--allow-midpoint-fallback", action="store_true")
    return parser.parse_args()


def json_summary(manifest: dict[str, Any]) -> str:
    cross = manifest["cross_boundary"]
    return (
        f"Profile A={manifest['windows']['profile_A']['request_count']}, "
        f"Evaluation B={manifest['windows']['evaluation_B']['request_count']}, "
        f"cross-boundary excluded={cross['excluded_cross_boundary_requests']}, "
        f"representativeness_limited={cross['representativeness_limited']}"
    )


def main() -> None:
    args = parse_args()
    manifest = build_window_manifests(
        args.trace,
        args.output_dir,
        WindowConfig(
            source_trace_block_size=args.source_trace_block_size,
            request_reconstruction_block_size=(
                args.request_reconstruction_block_size
            ),
            profile_requests=args.profile_requests,
            evaluation_requests=args.evaluation_requests,
            allow_midpoint_fallback=args.allow_midpoint_fallback,
        ),
    )
    print(json_summary(manifest))


if __name__ == "__main__":
    main()
