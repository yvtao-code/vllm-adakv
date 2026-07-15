# SPDX-License-Identifier: Apache-2.0
"""Build stale/fresh profiles while characterizing baseline profiler behavior."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import inspect
import json
import random
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.wa_staleness.common import (  # noqa: E402
    REQUIRED_KV_BLOCK_SIZE,
    REQUIRED_SOURCE_TRACE_BLOCK_SIZE,
    assert_kv_block_size,
    assert_source_trace_block_size,
    dump_json,
)

BASELINE_TTFT_MEAN = 2000.0
BASELINE_EXTRAS_OFFSET_SECONDS = BASELINE_TTFT_MEAN / 1000.0
BASELINE_EVENT_OFFSET_SECONDS = BASELINE_TTFT_MEAN
CORRECTED_EVENT_OFFSET_SECONDS = BASELINE_TTFT_MEAN / 1000.0


def validate_profile_payload(profile: dict[str, Any]) -> None:
    if not isinstance(profile, dict):
        raise ValueError("Profile must be a JSON object")
    if not isinstance(profile.get("a"), dict) or not isinstance(profile.get("p"), dict):
        raise ValueError("Profile must contain object-valued 'a' and 'p' fields")
    if set(profile["a"]) != set(profile["p"]):
        raise ValueError("Profile 'a' and 'p' workload keys differ")
    for name in ("a", "p"):
        for workload, value in profile[name].items():
            if not isinstance(value, (int, float)):
                raise ValueError(f"{name}[{workload!r}] is not numeric")
            if name == "a" and value < 0:
                raise ValueError(f"a[{workload!r}] must be non-negative")
            if name == "p" and not 0 <= value <= 1:
                raise ValueError(f"p[{workload!r}] must be in [0, 1]")


def characterize_profile_events(
    request_manifest: list[dict[str, Any]],
    *,
    processed_events: int,
    source_trace_block_size: int,
    request_reconstruction_block_size: int,
    profiler_block_size: int,
    runtime_block_size: int,
    get_hashs_default_block_size: int,
    build_error: Optional[str] = None,
    built_requests: Optional[int] = None,
    target_sequence_valid: bool = True,
    context_request_count: int = 0,
    corrected_profiler_adapter: bool = False,
) -> dict[str, Any]:
    assert_source_trace_block_size(
        source_trace_block_size, "source_trace_block_size"
    )
    assert_source_trace_block_size(
        request_reconstruction_block_size,
        "request_reconstruction_block_size",
    )
    assert_kv_block_size(profiler_block_size, "profiler_block_size")
    assert_kv_block_size(runtime_block_size, "runtime_block_size")

    event_offset_seconds = (
        CORRECTED_EVENT_OFFSET_SECONDS
        if corrected_profiler_adapter
        else BASELINE_EVENT_OFFSET_SECONDS
    )
    expected_timestamps: list[float] = []
    baseline_original_timestamps: list[float] = []
    for request in request_manifest:
        timestamp = float(request["timestamp"])
        expected_timestamps.extend(
            (timestamp, timestamp + event_offset_seconds)
        )
        baseline_original_timestamps.extend(
            (timestamp, timestamp + BASELINE_EVENT_OFFSET_SECONDS)
        )
    expected_events = 2 * len(request_manifest)
    unique_timestamps = len(set(expected_timestamps))
    collision_count = expected_events - unique_timestamps
    baseline_original_would_overwrite_count = (
        expected_events - len(set(baseline_original_timestamps))
    )
    dropped_events = max(0, expected_events - processed_events)
    resolved_built_requests = (
        len(request_manifest) if built_requests is None else built_requests
    )
    block_size_valid = (
        source_trace_block_size == request_reconstruction_block_size
        and profiler_block_size == runtime_block_size
        and get_hashs_default_block_size == REQUIRED_KV_BLOCK_SIZE
    )
    if corrected_profiler_adapter:
        profile_valid = (
            build_error is None
            and processed_events == expected_events
            and dropped_events == 0
            and block_size_valid
            and resolved_built_requests == len(request_manifest)
            and target_sequence_valid
        )
    else:
        profile_valid = (
            build_error is None
            and collision_count == 0
            and processed_events == expected_events
            and block_size_valid
        )

    blocking_reasons: list[str] = []
    if collision_count and not corrected_profiler_adapter:
        blocking_reasons.append(
            "profile event timestamps collide in baseline SortedDict"
        )
    if processed_events != expected_events:
        blocking_reasons.append(
            "processed profile events differ from expected events"
        )
    if resolved_built_requests != len(request_manifest):
        blocking_reasons.append(
            "built target requests differ from the target manifest"
        )
    if not target_sequence_valid:
        blocking_reasons.append("built target request order differs from manifest")
    if not block_size_valid:
        blocking_reasons.append("profile block-size semantics are inconsistent")
    if build_error is not None:
        blocking_reasons.append("profile build raised an exception")

    return {
        "schema_version": 2,
        "profile_input_requests": len(request_manifest),
        "profile_built_requests": resolved_built_requests,
        "profile_expected_events": expected_events,
        "profile_unique_event_timestamps": unique_timestamps,
        "profile_timestamp_collision_count": collision_count,
        "baseline_original_would_overwrite_count": (
            baseline_original_would_overwrite_count
        ),
        "profile_processed_events": processed_events,
        "profile_dropped_or_overwritten_events": dropped_events,
        "profile_block_size": profiler_block_size,
        "profile_source_trace_block_size": source_trace_block_size,
        "profile_request_reconstruction_block_size": (
            request_reconstruction_block_size
        ),
        "profile_runtime_block_size": runtime_block_size,
        "context_only_request_count": context_request_count,
        "target_sequence_valid": target_sequence_valid,
        "corrected_profiler_adapter": corrected_profiler_adapter,
        "collision_safe": corrected_profiler_adapter,
        "profile_block_size_semantics": {
            "trace_hash_granularity_tokens": source_trace_block_size,
            "request_reconstruction_granularity_tokens": (
                request_reconstruction_block_size
            ),
            "profile_kv_block_tokens": profiler_block_size,
            "runtime_kv_block_tokens": runtime_block_size,
            "source_matches_reconstruction": (
                source_trace_block_size == request_reconstruction_block_size
            ),
            "profile_matches_runtime": profiler_block_size == runtime_block_size,
            "trace_hash_ids_reinterpreted": False,
            "derived_trace_generated": False,
            "chat_template_reapplied": False,
        },
        "profile_ttft_semantics": {
            "ttft_mean_raw_value": BASELINE_TTFT_MEAN,
            "ttft_mean_unit": "milliseconds",
            "extras_prefilled_time_offset_seconds": (
                BASELINE_EXTRAS_OFFSET_SECONDS
            ),
            "event_queue_prefill_offset_seconds": event_offset_seconds,
            "semantics_consistent": (
                BASELINE_EXTRAS_OFFSET_SECONDS == event_offset_seconds
            ),
            "baseline_behavior_preserved": not corrected_profiler_adapter,
            "corrected_profiler_adapter": corrected_profiler_adapter,
        },
        "profile_get_hashs_semantics": {
            "explicit_profiler_block_size": profiler_block_size,
            "get_hashs_default_block_size": get_hashs_default_block_size,
            "sizes_match": profiler_block_size == get_hashs_default_block_size,
            "baseline_behavior_preserved": True,
        },
        "profile_valid": profile_valid,
        "blocking_reasons": blocking_reasons,
        "build_error": build_error,
    }

def _load_baseline_modules() -> tuple[Any, Any]:
    repository_root = Path(__file__).resolve().parents[2]
    benchmark_dir = repository_root / "benchmarks"
    sys.path.insert(0, str(benchmark_dir))
    benchmark_wa = importlib.import_module("benchmarks.benchmark_wa")
    profiler_utils = importlib.import_module("profiler_utils")
    return benchmark_wa, profiler_utils


def _collision_safe_profiler_class(benchmark_wa: Any) -> type:
    class CollisionSafeProfiler(benchmark_wa.Profiler):
        def _init_event_queue(self, data: list[Any]) -> None:
            ordinal = 0
            offset_seconds = self.ttft_mean / 1000.0
            for request in data:
                timestamp = float(request.relative_ts)
                self.event_queue[(timestamp, ordinal)] = benchmark_wa.Event(
                    benchmark_wa.EventType.added, request
                )
                ordinal += 1
                self.event_queue[(timestamp + offset_seconds, ordinal)] = (
                    benchmark_wa.Event(benchmark_wa.EventType.prefilled, request)
                )
                ordinal += 1

    return CollisionSafeProfiler


def _profile_manifest_entries(
    window_manifest: dict[str, Any], profile_name: str
) -> tuple[list[dict[str, Any]], Path, str, tuple[str, ...], int]:
    if profile_name == "A":
        window = window_manifest["windows"]["profile_A"]
        target_ids = tuple(
            str(request["request_id"]) for request in window["requests"]
        )
        requests_path = Path(
            window.get("reconstruction_requests_file", window["requests_file"])
        )
        return (
            window["requests"],
            requests_path,
            window["request_manifest_sha256"],
            target_ids,
            int(window.get("context_request_count", 0)),
        )
    evaluation = window_manifest["windows"]["evaluation_B"]
    profile_b = window_manifest["windows"]["profile_B"]
    if profile_b["request_manifest_sha256"] != evaluation["request_manifest_sha256"]:
        raise ValueError("Profile B request manifest differs from Evaluation B")
    target_ids = tuple(
        str(request["request_id"]) for request in evaluation["requests"]
    )
    return (
        evaluation["requests"],
        Path(evaluation["requests_file"]),
        evaluation["request_manifest_sha256"],
        target_ids,
        0,
    )

def build_one_profile(
    window_manifest: dict[str, Any],
    profile_name: str,
    output_dir: Path,
    *,
    profiler_block_size: int,
    runtime_block_size: int,
    seed: int,
) -> dict[str, Any]:
    assert_kv_block_size(profiler_block_size, "profiler_block_size")
    assert_kv_block_size(runtime_block_size, "runtime_block_size")
    trace_metadata = window_manifest["trace"]
    source_trace_block_size = trace_metadata["source_trace_block_size"]
    request_reconstruction_block_size = trace_metadata[
        "request_reconstruction_block_size"
    ]
    assert_source_trace_block_size(
        source_trace_block_size, "source_trace_block_size"
    )
    if source_trace_block_size != request_reconstruction_block_size:
        raise ValueError(
            "source_trace_block_size must equal "
            "request_reconstruction_block_size"
        )
    (
        entries,
        requests_path,
        request_hash,
        target_ids,
        context_request_count,
    ) = _profile_manifest_entries(window_manifest, profile_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"profile_{profile_name}.json"
    metadata_path = output_dir / f"profile_{profile_name}_validity.json"
    log_path = output_dir / f"profile_{profile_name}_build.log"
    processed_events = 0
    get_hashs_default = -1
    build_error: Optional[str] = None
    built_requests = 0
    reconstruction_built_requests = 0
    target_sequence_valid = False

    with log_path.open("w", encoding="utf-8") as log_file:
        with contextlib.redirect_stdout(log_file), contextlib.redirect_stderr(log_file):
            try:
                benchmark_wa, profiler_utils = _load_baseline_modules()
                default = inspect.signature(profiler_utils.get_hashs).parameters[
                    "block_size"
                ].default
                if not isinstance(default, int):
                    raise ValueError(
                        "baseline get_hashs block_size has no integer default"
                    )
                get_hashs_default = default
                assert_kv_block_size(
                    get_hashs_default, "get_hashs_default_block_size"
                )

                trace_format = window_manifest["trace"]["format"]
                benchmark_wa.PREFILL_MODE = True
                benchmark_wa.USE_RAW_TOKEN_IDS = trace_format == "raw"
                random.seed(seed)
                args = SimpleNamespace(
                    trace_block_size=request_reconstruction_block_size,
                    qwen_trace_file=str(requests_path),
                )
                reconstructed_requests = benchmark_wa.RequestsBuilder(
                    tokenizer=None, args=args
                ).build(workloads=[("qwen", -1)], model_ty="qwen")
                reconstruction_built_requests = len(reconstructed_requests)
                if trace_format != "raw":
                    for request in reconstructed_requests:
                        request.relative_ts = request.origin_ts
                for request in reconstructed_requests:
                    request.generate_token_now()

                requests_by_id: dict[str, Any] = {}
                for request in reconstructed_requests:
                    request_id = str(request.chat_id)
                    if request_id in requests_by_id:
                        raise ValueError(
                            f"Duplicate reconstructed request ID: {request_id}"
                        )
                    requests_by_id[request_id] = request
                missing_target_ids = [
                    request_id
                    for request_id in target_ids
                    if request_id not in requests_by_id
                ]
                if missing_target_ids:
                    raise ValueError(
                        "Missing target requests after context reconstruction: "
                        f"{missing_target_ids[:10]}"
                    )
                requests = [requests_by_id[request_id] for request_id in target_ids]
                built_requests = len(requests)
                actual_target_ids = tuple(str(request.chat_id) for request in requests)
                target_sequence_valid = actual_target_ids == target_ids
                if built_requests != len(entries) or not target_sequence_valid:
                    raise ValueError(
                        "Reconstructed Profile target sequence differs from manifest"
                    )

                CollisionSafeProfiler = _collision_safe_profiler_class(benchmark_wa)
                profiler = CollisionSafeProfiler(
                    data=requests,
                    block_size=profiler_block_size,
                    fitting_version="v1",
                    overwrite=True,
                )
                processed_events = len(profiler.event_queue)
                profiler.param_file_name = str(output_path)
                profiler.process()
                profile = json.loads(output_path.read_text(encoding="utf-8"))
                validate_profile_payload(profile)
            except Exception as exc:
                build_error = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()

    metadata = characterize_profile_events(
        entries,
        processed_events=processed_events,
        source_trace_block_size=source_trace_block_size,
        request_reconstruction_block_size=request_reconstruction_block_size,
        profiler_block_size=profiler_block_size,
        runtime_block_size=runtime_block_size,
        get_hashs_default_block_size=get_hashs_default,
        build_error=build_error,
        built_requests=built_requests,
        target_sequence_valid=target_sequence_valid,
        context_request_count=context_request_count,
        corrected_profiler_adapter=True,
    )
    metadata.update(
        {
            "profile_name": profile_name,
            "profile_source": (
                "Profile A" if profile_name == "A" else "Evaluation B"
            ),
            "profile_request_manifest_sha256": request_hash,
            "profile_requests_file": str(requests_path.resolve()),
            "profile_output_file": str(output_path.resolve()),
            "profile_log_file": str(log_path.resolve()),
            "profile_built_requests": built_requests,
            "profile_reconstruction_built_requests": (
                reconstruction_built_requests
            ),
            "context_only_request_count": context_request_count,
            "target_sequence_valid": target_sequence_valid,
            "corrected_profiler_adapter": True,
            "collision_safe": True,
            "seed": seed,
        }
    )
    dump_json(metadata_path, metadata)
    return metadata


def build_profiles(
    window_manifest_path: Path,
    output_dir: Path,
    *,
    profiler_block_size: int,
    runtime_block_size: int,
    seed: int = 42,
) -> dict[str, Any]:
    assert_kv_block_size(profiler_block_size, "profiler_block_size")
    assert_kv_block_size(runtime_block_size, "runtime_block_size")
    window_manifest = json.loads(window_manifest_path.read_text(encoding="utf-8"))
    metadata = {
        name: build_one_profile(
            window_manifest,
            name,
            output_dir,
            profiler_block_size=profiler_block_size,
            runtime_block_size=runtime_block_size,
            seed=seed,
        )
        for name in ("A", "B")
    }
    summary = {
        "schema_version": 1,
        "profiles": metadata,
        "all_profiles_valid": all(item["profile_valid"] for item in metadata.values()),
        "go_no_go_allowed": all(
            item["profile_valid"] for item in metadata.values()
        ),
    }
    if not summary["all_profiles_valid"]:
        summary["blocking_reason"] = (
            "At least one profile failed characterization; GPU execution and "
            "Go/No-Go inference are blocked"
        )
    dump_json(output_dir / "profile_validity.json", summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--profiler-block-size", type=int, required=True)
    parser.add_argument("--runtime-block-size", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_profiles(
        args.window_manifest,
        args.output_dir,
        profiler_block_size=args.profiler_block_size,
        runtime_block_size=args.runtime_block_size,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    if not summary["all_profiles_valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
