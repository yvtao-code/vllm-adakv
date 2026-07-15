# SPDX-License-Identifier: Apache-2.0
"""Generate (but never execute) reproducible WA staleness experiment specs."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.wa_staleness.common import (  # noqa: E402
    REQUIRED_KV_BLOCK_SIZE,
    REQUIRED_SOURCE_TRACE_BLOCK_SIZE,
    canonical_sha256,
    dump_json,
    dump_jsonl,
    file_sha256,
    load_json_or_jsonl,
)

METHOD_ORDER = ("LRU", "WA-Stale", "WA-Fresh")
WA_PROFILE_PATH = "/wa_offline_param_path"
DIAGNOSTIC_ENV_KEYS = (
    "VLLM_KV_DIAGNOSTICS_ENABLED",
    "VLLM_KV_DIAGNOSTICS_PATH",
    "VLLM_KV_DIAGNOSTICS_EXPERIMENT_ID",
    "VLLM_KV_DIAGNOSTICS_POLICY",
)


def load_json_compatible_yaml(path: Path) -> dict[str, Any]:
    """Load the checked-in config without adding a YAML dependency.

    JSON is a strict subset of YAML, so ``minimal.yaml`` deliberately uses
    JSON-compatible YAML syntax.
    """
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Configuration must be an object: {path}")
    return value


def _required(mapping: dict[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise ValueError(f"{context} must explicitly define {key}")
    return mapping[key]


def validate_experiment_config(config: dict[str, Any]) -> dict[str, int]:
    block_sizes = _required(config, "block_sizes", "configuration")
    if not isinstance(block_sizes, dict):
        raise ValueError("block_sizes must be an object")
    resolved: dict[str, int] = {}
    for key in (
        "source_trace_block_size",
        "request_reconstruction_block_size",
        "profiler_block_size",
        "runtime_block_size",
    ):
        value = _required(block_sizes, key, "block_sizes")
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{key} must be an integer")
        resolved[key] = value
    if (
        resolved["source_trace_block_size"]
        != resolved["request_reconstruction_block_size"]
        or resolved["source_trace_block_size"]
        != REQUIRED_SOURCE_TRACE_BLOCK_SIZE
    ):
        raise ValueError(
            "source_trace_block_size and request_reconstruction_block_size "
            f"must both be explicitly 16; got {resolved}"
        )
    if (
        resolved["profiler_block_size"] != resolved["runtime_block_size"]
        or resolved["profiler_block_size"] != REQUIRED_KV_BLOCK_SIZE
    ):
        raise ValueError(
            "profiler_block_size and runtime_block_size must both be "
            f"explicitly 128; got {resolved}"
        )

    windows = _required(config, "windows", "configuration")
    if windows.get("profile_requests") != 1000:
        raise ValueError("windows.profile_requests must be 1000")
    if windows.get("evaluation_requests") != 1000:
        raise ValueError("windows.evaluation_requests must be 1000")
    if not isinstance(windows.get("allow_midpoint_fallback"), bool):
        raise ValueError("windows.allow_midpoint_fallback must be explicit boolean")

    runtime = _required(config, "runtime", "configuration")
    for key in (
        "model",
        "model_revision",
        "tokenizer",
        "tokenizer_revision",
        "seed",
        "max_model_len",
        "max_num_seqs",
        "max_num_batched_tokens",
        "gpu_memory_utilization",
        "warmup_requests",
        "gpu",
        "enable_prefix_caching",
        "tensor_parallel_size",
        "prefill_mode",
        "trust_remote_code",
    ):
        _required(runtime, key, "runtime")
    if runtime["seed"] != 42:
        raise ValueError("runtime.seed must be 42 for this minimal experiment")
    return resolved


def _diff_paths(left: Any, right: Any, prefix: str = "") -> list[str]:
    if isinstance(left, dict) and isinstance(right, dict):
        paths: list[str] = []
        for key in sorted(set(left) | set(right)):
            child = f"{prefix}/{key}"
            if key not in left or key not in right:
                paths.append(child)
            else:
                paths.extend(_diff_paths(left[key], right[key], child))
        return paths
    if isinstance(left, list) and isinstance(right, list):
        paths = []
        if len(left) != len(right):
            paths.append(f"{prefix}/length")
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            paths.extend(
                _diff_paths(left_item, right_item, f"{prefix}/{index}")
            )
        return paths
    return [] if left == right else [prefix or "/"]


def _profile_validity(
    validity: dict[str, Any], name: str
) -> dict[str, Any]:
    profiles = _required(validity, "profiles", "profile validity")
    profile = _required(profiles, name, "profile validity profiles")
    if not isinstance(profile, dict):
        raise ValueError(f"Profile {name} validity must be an object")
    return profile


def _assert_artifact_consistency(
    config: dict[str, Any],
    manifest: dict[str, Any],
    validity: dict[str, Any],
    block_sizes: dict[str, int],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    trace_metadata = manifest["trace"]
    source_trace_size = trace_metadata["source_trace_block_size"]
    reconstruction_size = trace_metadata["request_reconstruction_block_size"]
    profile_a = _profile_validity(validity, "A")
    profile_b = _profile_validity(validity, "B")
    observed = {
        "source_trace_block_size": source_trace_size,
        "request_reconstruction_block_size": reconstruction_size,
        "profiler_block_size_A": profile_a["profile_block_size"],
        "profiler_block_size_B": profile_b["profile_block_size"],
        "runtime_block_size": block_sizes["runtime_block_size"],
    }
    expected = {
        "source_trace_block_size": block_sizes["source_trace_block_size"],
        "request_reconstruction_block_size": block_sizes[
            "request_reconstruction_block_size"
        ],
        "profiler_block_size_A": block_sizes["profiler_block_size"],
        "profiler_block_size_B": block_sizes["profiler_block_size"],
        "runtime_block_size": block_sizes["runtime_block_size"],
    }
    if observed != expected:
        raise ValueError(f"Artifact block-size consistency failed: {observed}")
    for name, profile in (("A", profile_a), ("B", profile_b)):
        profile_semantics = {
            "source_trace_block_size": profile[
                "profile_source_trace_block_size"
            ],
            "request_reconstruction_block_size": profile[
                "profile_request_reconstruction_block_size"
            ],
            "runtime_block_size": profile["profile_runtime_block_size"],
        }
        expected_semantics = {
            "source_trace_block_size": block_sizes[
                "source_trace_block_size"
            ],
            "request_reconstruction_block_size": block_sizes[
                "request_reconstruction_block_size"
            ],
            "runtime_block_size": block_sizes["runtime_block_size"],
        }
        if profile_semantics != expected_semantics:
            raise ValueError(
                f"Profile {name} block-size semantics differ: {profile_semantics}"
            )

    windows = config["windows"]
    selection = manifest["selection"]
    if selection["allow_midpoint_fallback"] != windows["allow_midpoint_fallback"]:
        raise ValueError("Config/manifest allow_midpoint_fallback values differ")
    profile_window = manifest["windows"]["profile_A"]
    evaluation = manifest["windows"]["evaluation_B"]
    profile_b_window = manifest["windows"]["profile_B"]
    if profile_window["request_count"] != windows["profile_requests"]:
        raise ValueError("Profile A request count is not exactly 1000")
    if evaluation["request_count"] != windows["evaluation_requests"]:
        raise ValueError("Evaluation B request count is not exactly 1000")
    evaluation_hash = evaluation["request_manifest_sha256"]
    if profile_b_window["request_manifest_sha256"] != evaluation_hash:
        raise ValueError("Profile B does not use the exact Evaluation B requests")
    if profile_a["profile_request_manifest_sha256"] != profile_window[
        "request_manifest_sha256"
    ]:
        raise ValueError("Profile A validity metadata refers to another request stream")
    if profile_b["profile_request_manifest_sha256"] != evaluation_hash:
        raise ValueError("Profile B validity metadata refers to another request stream")
    return profile_a, profile_b, evaluation


def build_experiment_spec(
    config: dict[str, Any],
    manifest: dict[str, Any],
    validity: dict[str, Any],
) -> dict[str, Any]:
    block_sizes = validate_experiment_config(config)
    profile_a, profile_b, evaluation = _assert_artifact_consistency(
        config, manifest, validity, block_sizes
    )
    runtime = config["runtime"]
    request_stream = {
        "requests_file": evaluation["requests_file"],
        "requests_file_sha256": evaluation["requests_file_sha256"],
        "request_manifest_sha256": evaluation["request_manifest_sha256"],
        "request_count": evaluation["request_count"],
        "identity_fields": [
            "request_id",
            "source_order",
            "timestamp",
            "input_length",
            "output_length",
        ],
        "cold_start_self_contained": True,
        "pre_window_requests_injected": False,
    }
    shared_execution_config = {
        "model": runtime["model"],
        "model_revision": runtime["model_revision"],
        "tokenizer": runtime["tokenizer"],
        "tokenizer_revision": runtime["tokenizer_revision"],
        "seed": runtime["seed"],
        "source_trace_block_size": block_sizes["source_trace_block_size"],
        "request_reconstruction_block_size": block_sizes[
            "request_reconstruction_block_size"
        ],
        "block_size": block_sizes["runtime_block_size"],
        "num_gpu_blocks_override": runtime.get("num_gpu_blocks_override"),
        "max_model_len": runtime["max_model_len"],
        "max_num_seqs": runtime["max_num_seqs"],
        "max_num_batched_tokens": runtime["max_num_batched_tokens"],
        "gpu_memory_utilization": runtime["gpu_memory_utilization"],
        "warmup_requests": runtime["warmup_requests"],
        "gpu": runtime["gpu"],
        "enable_prefix_caching": runtime["enable_prefix_caching"],
        "tensor_parallel_size": runtime["tensor_parallel_size"],
        "prefill_mode": runtime["prefill_mode"],
        "trust_remote_code": runtime["trust_remote_code"],
        "request_stream": request_stream,
    }

    stale_config = copy.deepcopy(shared_execution_config)
    stale_config.update(
        {
            "enable_wa": True,
            "wa_offline_param_path": profile_a["profile_output_file"],
        }
    )
    fresh_config = copy.deepcopy(stale_config)
    fresh_config["wa_offline_param_path"] = profile_b["profile_output_file"]
    lru_config = copy.deepcopy(shared_execution_config)
    lru_config.update({"enable_wa": False, "wa_offline_param_path": None})

    methods = {
        "LRU": {
            "profile_source": None,
            "diagnostic_oracle": False,
            "execution_config": lru_config,
        },
        "WA-Stale": {
            "profile_source": "Profile A",
            "diagnostic_oracle": False,
            "execution_config": stale_config,
        },
        "WA-Fresh": {
            "profile_source": "Evaluation B (test-stage data)",
            "diagnostic_oracle": True,
            "deployable_method": False,
            "execution_config": fresh_config,
        },
    }

    request_hashes = {
        name: canonical_sha256(methods[name]["execution_config"]["request_stream"])
        for name in METHOD_ORDER
    }
    stale_fresh_diff = _diff_paths(stale_config, fresh_config)
    checks = {
        "all_methods_use_identical_evaluation_B": len(set(request_hashes.values()))
        == 1,
        "request_stream_sha256_by_method": request_hashes,
        "profile_B_is_exact_evaluation_B": (
            profile_b["profile_request_manifest_sha256"]
            == evaluation["request_manifest_sha256"]
        ),
        "block_size_semantic_pairs_consistent": True,
        "wa_stale_fresh_diff_paths": stale_fresh_diff,
        "wa_stale_fresh_only_profile_diff": stale_fresh_diff
        == [WA_PROFILE_PATH],
        "shared_execution_config_sha256": canonical_sha256(
            shared_execution_config
        ),
    }
    if not checks["all_methods_use_identical_evaluation_B"]:
        raise ValueError("Methods do not use an identical Evaluation B stream")
    if not checks["wa_stale_fresh_only_profile_diff"]:
        raise ValueError(
            "WA-Stale/WA-Fresh configs differ outside wa_offline_param_path: "
            f"{stale_fresh_diff}"
        )

    profile_gate_passed = bool(
        validity.get("all_profiles_valid")
        and profile_a.get("profile_valid")
        and profile_b.get("profile_valid")
    )
    blocking_reasons: list[str] = []
    if not profile_gate_passed:
        for name, profile in (("A", profile_a), ("B", profile_b)):
            for reason in profile.get("blocking_reasons", []):
                blocking_reasons.append(f"Profile {name}: {reason}")
        if not blocking_reasons:
            blocking_reasons.append("At least one profile is invalid")

    return {
        "schema_version": 1,
        "experiment": config["experiment"],
        "generator_scope": "specification_only",
        "gpu_execution_implemented": False,
        "gpu_execution_performed": False,
        "block_sizes": block_sizes,
        "window_selection": {
            "boundary_mode": manifest["selection"]["boundary_mode"],
            "allow_midpoint_fallback": manifest["selection"][
                "allow_midpoint_fallback"
            ],
            "evaluation_request_manifest_sha256": evaluation[
                "request_manifest_sha256"
            ],
            "representativeness_limited": manifest["cross_boundary"][
                "representativeness_limited"
            ],
        },
        "profile_gate": {
            "profile_valid": profile_gate_passed,
            "blocking_reasons": blocking_reasons,
            "raw_results_and_logs_preserved": True,
            "result_comparison_allowed": profile_gate_passed,
        },
        "request_stream": request_stream,
        "methods": methods,
        "consistency_checks": checks,
        "go_no_go": {
            "profile_gate_passed": profile_gate_passed,
            "allowed_now": False,
            "reason": (
                "GPU experiment has not been run"
                if profile_gate_passed
                else "Profile validity gate failed"
            ),
        },
    }


def write_experiment_spec(
    config_path: Path,
    window_manifest_path: Path,
    profile_validity_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    config = load_json_compatible_yaml(config_path)
    manifest = json.loads(window_manifest_path.read_text(encoding="utf-8"))
    validity = json.loads(profile_validity_path.read_text(encoding="utf-8"))
    spec = build_experiment_spec(config, manifest, validity)
    output_dir.mkdir(parents=True, exist_ok=True)
    dump_json(output_dir / "experiment_spec.json", spec)
    dump_json(output_dir / "spec_consistency_checks.json", spec["consistency_checks"])
    dump_json(
        output_dir / "config.json",
        {
            "schema_version": 1,
            "block_sizes": spec["block_sizes"],
            "runtime": config["runtime"],
            "window_selection": spec["window_selection"],
            "gpu_execution_performed": False,
        },
    )
    return spec


def compare_request_sequences(
    expected: list[dict[str, Any]], actual: list[dict[str, Any]]
) -> dict[str, Any]:
    fields = (
        "request_id",
        "input_length",
        "output_length",
        "timestamp",
    )
    mismatches: list[dict[str, Any]] = []
    for index, (expected_item, actual_item) in enumerate(zip(expected, actual)):
        differences = {
            field: {
                "expected": expected_item.get(field),
                "actual": actual_item.get(field),
            }
            for field in fields
            if expected_item.get(field) != actual_item.get(field)
        }
        if differences:
            mismatches.append({"index": index, "differences": differences})
    if len(expected) != len(actual):
        mismatches.append(
            {
                "field": "request_count",
                "expected": len(expected),
                "actual": len(actual),
            }
        )
    checks = {
        field: (
            len(expected) == len(actual)
            and all(
                expected_item.get(field) == actual_item.get(field)
                for expected_item, actual_item in zip(expected, actual)
            )
        )
        for field in fields
    }
    return {
        "valid": not mismatches,
        "expected_request_count": len(expected),
        "actual_request_count": len(actual),
        "checks": checks,
        "mismatches": mismatches,
    }


def _method_slug(method: str) -> str:
    return method.lower().replace("-", "_")


def prepare_method_configs(
    spec: dict[str, Any],
    config: dict[str, Any],
    window_manifest_path: Path,
    output_dir: Path,
) -> dict[str, Path]:
    method_paths: dict[str, Path] = {}
    diagnostics_enabled = bool(config.get("diagnostics", {}).get("enabled", False))
    for method in METHOD_ORDER:
        method_dir = output_dir / "raw" / _method_slug(method)
        method_dir.mkdir(parents=True, exist_ok=True)
        method_config = {
            "schema_version": 1,
            "method": method,
            "diagnostic_oracle": spec["methods"][method]["diagnostic_oracle"],
            "experiment_id": f"{spec['experiment']['name']}:{method}",
            "execution_config": spec["methods"][method]["execution_config"],
            "trace_format": config.get("trace_format"),
            "window_manifest_path": str(window_manifest_path.resolve()),
            "diagnostics": {
                "enabled": diagnostics_enabled,
                "path": str((method_dir / "evictions.jsonl").resolve()),
            },
            "artifacts": {
                "metrics": str((method_dir / "metrics.json").resolve()),
                "request_audit": str(
                    (method_dir / "request_consistency.json").resolve()
                ),
                "worker_status": str((method_dir / "worker_status.json").resolve()),
                "log": str((method_dir / "stdout_stderr.log").resolve()),
            },
        }
        # Trace format is an artifact property rather than a user-tunable
        # runtime option; fill it from the generated spec when omitted.
        if method_config["trace_format"] is None:
            method_config["trace_format"] = spec["request_stream"].get(
                "trace_format"
            )
        method_path = method_dir / "method_config.json"
        dump_json(method_path, method_config)
        method_paths[method] = method_path
    return method_paths


def _worker_environment(method_config: dict[str, Any]) -> dict[str, str]:
    environment = dict(os.environ)
    for key in DIAGNOSTIC_ENV_KEYS:
        environment.pop(key, None)
    diagnostics = method_config["diagnostics"]
    if diagnostics["enabled"]:
        environment.update(
            {
                "VLLM_KV_DIAGNOSTICS_ENABLED": "1",
                "VLLM_KV_DIAGNOSTICS_PATH": diagnostics["path"],
                "VLLM_KV_DIAGNOSTICS_EXPERIMENT_ID": method_config[
                    "experiment_id"
                ],
                "VLLM_KV_DIAGNOSTICS_POLICY": method_config["method"],
            }
        )
    return environment


def log_indicates_oom(log_text: str) -> bool:
    lowered = log_text.lower()
    return any(
        marker in lowered
        for marker in (
            "cuda out of memory",
            "cuda error: out of memory",
            "torch.outofmemoryerror",
            "outofmemoryerror",
        )
    )


def log_indicates_python_traceback(log_text: str) -> bool:
    """Recognize the standard header emitted by Python's traceback module."""
    return "traceback (most recent call last):" in log_text.lower()


def classify_request_completion(
    requests: list[Any], accepted_request_count: int
) -> dict[str, Any]:
    """Apply benchmark_wa's finished-output contract without using partials."""
    finished = [request for request in requests if request.output is not None]
    unfinished = [request for request in requests if request.output is None]

    def external_id(request: Any) -> str:
        value = getattr(request, "chat_id", None)
        if value is None:
            value = getattr(request, "id", None)
        return str(value)

    unfinished_ids = [external_id(request) for request in unfinished]
    completed_count = len(finished)
    return {
        "valid": (
            len(requests) == accepted_request_count
            and completed_count == accepted_request_count
        ),
        "accepted_request_count": accepted_request_count,
        "request_count": len(requests),
        "completed_request_count": completed_count,
        "failed_request_count": accepted_request_count - completed_count,
        "failed_request_ids": list(unfinished_ids),
        "unfinished_request_ids": unfinished_ids,
        "finished_requests": finished,
    }


def validate_cache_pressure_config(config: dict[str, Any]) -> dict[str, Any]:
    pressure = _required(config, "cache_pressure", "configuration")
    candidates = _required(
        pressure, "ordered_num_gpu_blocks_override", "cache_pressure"
    )
    if (
        not isinstance(candidates, list)
        or not candidates
        or any(
            not isinstance(candidate, int)
            or isinstance(candidate, bool)
            or candidate <= 0
            for candidate in candidates
        )
    ):
        raise ValueError(
            "cache_pressure.ordered_num_gpu_blocks_override must be a "
            "non-empty list of positive integers"
        )
    if len(set(candidates)) != len(candidates):
        raise ValueError("cache pressure candidates must not contain duplicates")
    if pressure.get("smoke_requests") != 100:
        raise ValueError("cache_pressure.smoke_requests must be exactly 100")
    thresholds = {
        "minimum": pressure.get("minimum_token_hit_rate"),
        "maximum": pressure.get("maximum_token_hit_rate"),
        "preferred_minimum": pressure.get("preferred_token_hit_rate_minimum"),
        "preferred_maximum": pressure.get("preferred_token_hit_rate_maximum"),
    }
    if thresholds != {
        "minimum": 0.0,
        "maximum": 0.8,
        "preferred_minimum": 0.1,
        "preferred_maximum": 0.4,
    }:
        raise ValueError(
            "cache pressure hit-rate thresholds must explicitly be "
            "0.0, 0.8, 0.1, and 0.4"
        )
    return pressure


def choose_cache_pressure_trial(
    trials: list[dict[str, Any]],
) -> Optional[dict[str, Any]]:
    eligible = [
        trial
        for trial in trials
        if trial["eligible"] and not trial.get("oom", False)
    ]
    preferred = [trial for trial in eligible if trial["preferred_hit_rate"]]
    if preferred:
        return preferred[0]
    return eligible[0] if eligible else None


def _cache_pressure_result(
    *,
    pressure: dict[str, Any],
    smoke_evaluation: dict[str, Any],
    trials: list[dict[str, Any]],
    selection_complete: bool,
    selection_status: str,
    selection_valid: bool,
    selected: Optional[dict[str, Any]],
    selection_reason: str,
) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "selection_source": "LRU first-100 Evaluation B requests only",
        "wa_results_consulted": False,
        "ordered_candidates": pressure["ordered_num_gpu_blocks_override"],
        "smoke_request_count": pressure["smoke_requests"],
        "smoke_request_manifest_sha256": smoke_evaluation[
            "request_manifest_sha256"
        ],
        "trials": trials,
        "selection_complete": selection_complete,
        "selection_status": selection_status,
        "evaluated_candidate_count": len(trials),
        "total_candidate_count": len(
            pressure["ordered_num_gpu_blocks_override"]
        ),
        "selected_candidate": (
            selected["num_gpu_blocks_override"] if selected else None
        ),
        "selected_num_gpu_blocks_override": (
            selected["num_gpu_blocks_override"] if selected else None
        ),
        "selection_reason": selection_reason,
        "selection_valid": selection_valid,
        "selection_preferred": bool(
            selected and selected["preferred_hit_rate"]
        ),
    }


def _make_smoke_manifest(
    manifest: dict[str, Any], output_dir: Path, request_count: int
) -> tuple[dict[str, Any], Path]:
    evaluation = manifest["windows"]["evaluation_B"]
    expected = evaluation["requests"][:request_count]
    if len(expected) != request_count:
        raise ValueError(
            f"Evaluation B has only {len(expected)} requests; need {request_count}"
        )
    raw_requests = load_json_or_jsonl(Path(evaluation["requests_file"]))
    selected_raw = raw_requests[:request_count]
    if len(selected_raw) != request_count:
        raise ValueError("Evaluation B request file is shorter than its manifest")
    smoke_dir = output_dir / "cache_pressure"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    requests_path = smoke_dir / "evaluation_B_first_100.jsonl"
    dump_jsonl(requests_path, selected_raw)
    smoke_manifest = copy.deepcopy(manifest)
    smoke_evaluation = smoke_manifest["windows"]["evaluation_B"]
    smoke_evaluation.update(
        {
            "request_count": request_count,
            "request_manifest_sha256": canonical_sha256(expected),
            "requests_file": str(requests_path.resolve()),
            "requests_file_sha256": file_sha256(requests_path),
            "requests": expected,
        }
    )
    smoke_manifest["windows"]["profile_B"] = {
        "same_requests_as": "evaluation_B",
        "request_count": request_count,
        "request_manifest_sha256": canonical_sha256(expected),
    }
    manifest_path = smoke_dir / "smoke_window_manifest.json"
    dump_json(manifest_path, smoke_manifest)
    return smoke_manifest, manifest_path


def _count_evictions(path: Path) -> int:
    if not path.exists():
        return 0
    count = 0
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid diagnostic JSONL at line {line_number}") from exc
        if event.get("event_type") == "eviction":
            count += 1
    return count


def _read_token_hit_rate(path: Path) -> Optional[float]:
    if not path.exists():
        return None
    metrics = json.loads(path.read_text(encoding="utf-8"))
    value = metrics.get("all", {}).get("extras", {}).get("hit_rate")
    return float(value) if isinstance(value, (int, float)) else None


def run_cache_pressure_selection(
    config_path: Path,
    window_manifest_path: Path,
    profile_validity_path: Path,
    output_dir: Path,
    *,
    process_runner: Any = None,
) -> dict[str, Any]:
    config = load_json_compatible_yaml(config_path)
    pressure = validate_cache_pressure_config(config)
    manifest = json.loads(window_manifest_path.read_text(encoding="utf-8"))
    validity = json.loads(profile_validity_path.read_text(encoding="utf-8"))
    config["trace_format"] = manifest["trace"]["format"]
    spec = build_experiment_spec(config, manifest, validity)
    if not spec["profile_gate"]["profile_valid"]:
        raise ValueError("Profile validity gate failed before cache-pressure smoke test")
    smoke_manifest, smoke_manifest_path = _make_smoke_manifest(
        manifest, output_dir, pressure["smoke_requests"]
    )
    runner = subprocess.run if process_runner is None else process_runner
    repository_root = Path(__file__).resolve().parents[2]
    trials: list[dict[str, Any]] = []
    trials_path = output_dir / "cache_pressure_trials.json"
    fallback_candidate: Optional[dict[str, Any]] = None
    result = _cache_pressure_result(
        pressure=pressure,
        smoke_evaluation=smoke_manifest["windows"]["evaluation_B"],
        trials=trials,
        selection_complete=False,
        selection_status="searching",
        selection_valid=False,
        selected=None,
        selection_reason="candidate search has not completed",
    )
    dump_json(trials_path, result)

    try:
        candidates = pressure["ordered_num_gpu_blocks_override"]
        for ordinal, candidate in enumerate(candidates):
            trial_dir = output_dir / "cache_pressure" / f"candidate_{candidate}"
            trial_dir.mkdir(parents=True, exist_ok=True)
            execution = copy.deepcopy(spec["methods"]["LRU"]["execution_config"])
            execution["num_gpu_blocks_override"] = candidate
            smoke_evaluation = smoke_manifest["windows"]["evaluation_B"]
            execution["request_stream"] = {
                "requests_file": smoke_evaluation["requests_file"],
                "requests_file_sha256": smoke_evaluation[
                    "requests_file_sha256"
                ],
                "request_manifest_sha256": smoke_evaluation[
                    "request_manifest_sha256"
                ],
                "request_count": pressure["smoke_requests"],
            }
            method_config = {
                "schema_version": 1,
                "method": "LRU",
                "diagnostic_oracle": False,
                "experiment_id": (
                    f"{spec['experiment']['name']}:cache-pressure:{candidate}"
                ),
                "execution_config": execution,
                "trace_format": manifest["trace"]["format"],
                "window_manifest_path": str(smoke_manifest_path.resolve()),
                "diagnostics": {
                    "enabled": True,
                    "path": str((trial_dir / "evictions.jsonl").resolve()),
                },
                "artifacts": {
                    "metrics": str((trial_dir / "metrics.json").resolve()),
                    "request_audit": str(
                        (trial_dir / "request_consistency.json").resolve()
                    ),
                    "worker_status": str(
                        (trial_dir / "worker_status.json").resolve()
                    ),
                    "log": str((trial_dir / "stdout_stderr.log").resolve()),
                },
            }
            method_path = trial_dir / "method_config.json"
            dump_json(method_path, method_config)
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker-config",
                str(method_path.resolve()),
            ]
            log_path = Path(method_config["artifacts"]["log"])
            with log_path.open("w", encoding="utf-8") as log_file:
                completed = runner(
                    command,
                    cwd=repository_root,
                    env=_worker_environment(method_config),
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                )
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            oom = log_indicates_oom(log_text)
            traceback_detected = log_indicates_python_traceback(log_text)
            worker_status_path = Path(method_config["artifacts"]["worker_status"])
            worker_valid = False
            if worker_status_path.exists():
                worker_valid = bool(
                    json.loads(
                        worker_status_path.read_text(encoding="utf-8")
                    ).get("valid")
                )
            try:
                total_evictions = _count_evictions(
                    Path(method_config["diagnostics"]["path"])
                )
                token_hit_rate = _read_token_hit_rate(
                    Path(method_config["artifacts"]["metrics"])
                )
                artifact_error = None
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                total_evictions = 0
                token_hit_rate = None
                artifact_error = f"{type(exc).__name__}: {exc}"
            eligible = bool(
                completed.returncode == 0
                and worker_valid
                and not oom
                and not traceback_detected
                and total_evictions > 0
                and token_hit_rate is not None
                and pressure["minimum_token_hit_rate"] < token_hit_rate
                < pressure["maximum_token_hit_rate"]
            )
            preferred = bool(
                eligible
                and pressure["preferred_token_hit_rate_minimum"] <= token_hit_rate
                <= pressure["preferred_token_hit_rate_maximum"]
            )
            trial = {
                "ordinal": ordinal,
                "num_gpu_blocks_override": candidate,
                "returncode": completed.returncode,
                "oom": oom,
                "python_traceback_detected": traceback_detected,
                "worker_valid": worker_valid,
                "total_evictions": total_evictions,
                "lru_token_hit_rate": token_hit_rate,
                "eligible": eligible,
                "preferred_hit_rate": preferred,
                "artifact_error": artifact_error,
                "method_config": str(method_path.resolve()),
                "log": str(log_path.resolve()),
            }
            trials.append(trial)
            if eligible and fallback_candidate is None:
                fallback_candidate = trial
            if preferred:
                result = _cache_pressure_result(
                    pressure=pressure,
                    smoke_evaluation=smoke_evaluation,
                    trials=trials,
                    selection_complete=True,
                    selection_status="preferred_selected",
                    selection_valid=True,
                    selected=trial,
                    selection_reason=(
                        "first preferred candidate satisfied eviction, no-OOM, "
                        "and 0.1 <= LRU token hit rate <= 0.4"
                    ),
                )
                dump_json(trials_path, result)
                return result
            result = _cache_pressure_result(
                pressure=pressure,
                smoke_evaluation=smoke_evaluation,
                trials=trials,
                selection_complete=False,
                selection_status="searching",
                selection_valid=False,
                selected=None,
                selection_reason="preferred candidate not found; search continues",
            )
            dump_json(trials_path, result)
    except BaseException as exc:
        result = _cache_pressure_result(
            pressure=pressure,
            smoke_evaluation=smoke_manifest["windows"]["evaluation_B"],
            trials=trials,
            selection_complete=False,
            selection_status="search_interrupted",
            selection_valid=False,
            selected=None,
            selection_reason=f"{type(exc).__name__}: {exc}",
        )
        dump_json(trials_path, result)
        raise

    if fallback_candidate is not None:
        result = _cache_pressure_result(
            pressure=pressure,
            smoke_evaluation=smoke_manifest["windows"]["evaluation_B"],
            trials=trials,
            selection_complete=True,
            selection_status="fallback_selected_after_exhaustion",
            selection_valid=True,
            selected=fallback_candidate,
            selection_reason=(
                "all candidates exhausted; selected the first candidate with "
                "eviction, no OOM, and 0 < LRU token hit rate < 0.8"
            ),
        )
    else:
        result = _cache_pressure_result(
            pressure=pressure,
            smoke_evaluation=smoke_manifest["windows"]["evaluation_B"],
            trials=trials,
            selection_complete=False,
            selection_status="exhausted_without_eligible_candidate",
            selection_valid=False,
            selected=None,
            selection_reason="all candidates exhausted without an eligible selection",
        )
    dump_json(trials_path, result)
    return result


def _resolve_cache_pressure_selection(
    config: dict[str, Any], output_dir: Path
) -> dict[str, Any]:
    trials_path = output_dir / "cache_pressure_trials.json"
    if not trials_path.exists():
        return config
    trials = json.loads(trials_path.read_text(encoding="utf-8"))
    selected = trials.get("selected_candidate")
    if (
        trials.get("selection_complete") is True
        and trials.get("selection_valid") is True
        and isinstance(selected, int)
    ):
        config = copy.deepcopy(config)
        config["runtime"]["num_gpu_blocks_override"] = selected
        config["runtime"]["num_gpu_blocks_source"] = str(trials_path.resolve())
    return config


def execute_experiment(
    config_path: Path,
    window_manifest_path: Path,
    profile_validity_path: Path,
    output_dir: Path,
    *,
    process_runner: Any = None,
) -> dict[str, Any]:
    config = load_json_compatible_yaml(config_path)
    manifest = json.loads(window_manifest_path.read_text(encoding="utf-8"))
    config["trace_format"] = manifest["trace"]["format"]
    config = _resolve_cache_pressure_selection(config, output_dir)
    validity = json.loads(profile_validity_path.read_text(encoding="utf-8"))
    spec = build_experiment_spec(config, manifest, validity)
    output_dir.mkdir(parents=True, exist_ok=True)
    dump_json(output_dir / "experiment_spec.json", spec)
    dump_json(output_dir / "spec_consistency_checks.json", spec["consistency_checks"])
    dump_json(output_dir / "resolved_config.json", config)
    method_paths = prepare_method_configs(
        spec, config, window_manifest_path, output_dir
    )
    status: dict[str, Any] = {
        "schema_version": 1,
        "valid": False,
        "gpu_execution_performed": False,
        "methods": {},
        "blocking_reasons": [],
    }
    status_path = output_dir / "experiment_run_status.json"
    if not spec["profile_gate"]["profile_valid"]:
        status["blocking_reasons"].append("Profile validity gate failed")
        dump_json(status_path, status)
        return status
    trials_path = output_dir / "cache_pressure_trials.json"
    if not trials_path.exists():
        status["blocking_reasons"].append(
            "cache-pressure selection artifact is missing"
        )
        dump_json(status_path, status)
        return status
    trials = json.loads(trials_path.read_text(encoding="utf-8"))
    selection_ready = (
        trials.get("selection_complete") is True
        and trials.get("selection_valid") is True
    )
    if not selection_ready:
        status["blocking_reasons"].append(
            "cache-pressure selection is not complete and valid"
        )
        dump_json(status_path, status)
        return status
    if config["runtime"].get("num_gpu_blocks_override") is None:
        status["blocking_reasons"].append(
            "num_gpu_blocks_override is unset; run cache-pressure selection first"
        )
        dump_json(status_path, status)
        return status
    if (
        trials.get("selected_candidate")
        != config["runtime"]["num_gpu_blocks_override"]
    ):
        status["blocking_reasons"].append(
            "resolved cache capacity differs from selected_candidate"
        )
        dump_json(status_path, status)
        return status

    runner = subprocess.run if process_runner is None else process_runner
    repository_root = Path(__file__).resolve().parents[2]
    for method in METHOD_ORDER:
        method_path = method_paths[method]
        method_config = json.loads(method_path.read_text(encoding="utf-8"))
        log_path = Path(method_config["artifacts"]["log"])
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-config",
            str(method_path.resolve()),
        ]
        with log_path.open("w", encoding="utf-8") as log_file:
            completed = runner(
                command,
                cwd=repository_root,
                env=_worker_environment(method_config),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        oom = log_indicates_oom(log_text)
        traceback_detected = log_indicates_python_traceback(log_text)
        worker_status_path = Path(method_config["artifacts"]["worker_status"])
        worker_status = (
            json.loads(worker_status_path.read_text(encoding="utf-8"))
            if worker_status_path.exists()
            else {"valid": False, "blocking_reason": "worker status missing"}
        )
        method_status = {
            "returncode": completed.returncode,
            "oom": oom,
            "python_traceback_detected": traceback_detected,
            "log": str(log_path),
            "worker_status": worker_status,
            "valid": (
                completed.returncode == 0
                and not oom
                and not traceback_detected
                and worker_status["valid"]
            ),
        }
        status["methods"][method] = method_status
        status["gpu_execution_performed"] = True
        dump_json(status_path, status)
        if not method_status["valid"]:
            reason = (
                f"{method} encountered OOM; configuration was preserved and stopped"
                if oom
                else (
                    f"{method} emitted a Python traceback; remaining methods "
                    "were not run"
                    if traceback_detected
                    else f"{method} failed; remaining methods were not run"
                )
            )
            status["blocking_reasons"].append(reason)
            break

    status["valid"] = (
        len(status["methods"]) == len(METHOD_ORDER)
        and all(item["valid"] for item in status["methods"].values())
    )
    dump_json(status_path, status)
    return status


def _worker_argument_list(method_config: dict[str, Any]) -> list[str]:
    execution = method_config["execution_config"]
    request_stream = execution["request_stream"]
    arguments = [
        "--model",
        str(execution["model"]),
        "--tokenizer",
        str(execution["tokenizer"]),
        "--revision",
        str(execution["model_revision"]),
        "--tokenizer-revision",
        str(execution["tokenizer_revision"]),
        "--block-size",
        str(execution["block_size"]),
        "--max-model-len",
        str(execution["max_model_len"]),
        "--max-num-seqs",
        str(execution["max_num_seqs"]),
        "--max-num-batched-tokens",
        str(execution["max_num_batched_tokens"]),
        "--gpu-memory-utilization",
        str(execution["gpu_memory_utilization"]),
        "--seed",
        str(execution["seed"]),
        "--tensor-parallel-size",
        str(execution["tensor_parallel_size"]),
        "--qwen-trace-file",
        str(request_stream["requests_file"]),
        "--trace-block-size",
        str(execution["request_reconstruction_block_size"]),
        "--filename",
        method_config["artifacts"]["metrics"],
    ]
    if execution["enable_prefix_caching"]:
        arguments.append("--enable-prefix-caching")
    if execution["trust_remote_code"]:
        arguments.append("--trust-remote-code")
    if execution["prefill_mode"]:
        arguments.append("--prefill-mode")
    if method_config["trace_format"] == "raw":
        arguments.append("--use-raw-token-ids")
    if execution["num_gpu_blocks_override"] is not None:
        arguments.extend(
            [
                "--num-gpu-blocks-override",
                str(execution["num_gpu_blocks_override"]),
            ]
        )
    if execution["enable_wa"]:
        arguments.extend(
            [
                "--enable-wa-policy",
                "--wa-offline-param-path",
                str(execution["wa_offline_param_path"]),
            ]
        )
    return arguments


def _parse_worker_arguments(method_config: dict[str, Any]) -> Any:
    # Imports stay inside the GPU worker so spec generation and CPU tests do
    # not import torch/vLLM.
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils import FlexibleArgumentParser

    parser = FlexibleArgumentParser(add_help=False)
    parser.add_argument("--filename", required=True)
    parser.add_argument("--qwen-trace-file", required=True)
    parser.add_argument("--trace-block-size", type=int, required=True)
    parser.add_argument("--enable-wa-policy", action="store_true")
    parser.add_argument("--prefill-mode", action="store_true")
    parser.add_argument("--use-raw-token-ids", action="store_true")
    parser = EngineArgs.add_cli_args(parser)
    return parser.parse_args(_worker_argument_list(method_config))


def _built_request_records(requests: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "request_id": str(request.chat_id),
            "input_length": request.fixed_prompt_len,
            "output_length": request.output_len,
            "timestamp": float(request.origin_ts),
        }
        for request in requests
    ]


def run_worker(method_config_path: Path) -> int:
    method_config = json.loads(method_config_path.read_text(encoding="utf-8"))
    artifacts = method_config["artifacts"]
    status_path = Path(artifacts["worker_status"])
    try:
        from benchmarks import benchmark_wa

        args = _parse_worker_arguments(method_config)
        benchmark_wa.PREFILL_MODE = args.prefill_mode
        benchmark_wa.USE_RAW_TOKEN_IDS = args.use_raw_token_ids
        random.seed(args.seed)
        tokenizer = benchmark_wa.AutoTokenizer.from_pretrained(
            args.tokenizer,
            revision=args.tokenizer_revision,
            trust_remote_code=args.trust_remote_code,
        )
        model_type = "qwen" if "qwen" in args.model.lower() else "llama"
        requests = benchmark_wa.RequestsBuilder(tokenizer=tokenizer, args=args).build(
            workloads=[("qwen", -1)], model_ty=model_type
        )
        manifest = json.loads(
            Path(method_config["window_manifest_path"]).read_text(encoding="utf-8")
        )
        expected = manifest["windows"]["evaluation_B"]["requests"]
        request_audit = compare_request_sequences(
            expected, _built_request_records(requests)
        )
        dump_json(Path(artifacts["request_audit"]), request_audit)
        if not request_audit["valid"]:
            dump_json(
                status_path,
                {
                    "valid": False,
                    "blocking_reason": "Evaluation B request reconstruction mismatch",
                    "request_audit": artifacts["request_audit"],
                    "failed_request_ids": [],
                    "unfinished_request_ids": [],
                },
            )
            return 3

        evaluation_start_timestamp = time.time()
        run_start = time.perf_counter()
        outputs, prompt_durations, decode_durations, requests_each_step = (
            benchmark_wa.run_vllm(requests=requests, args=args)
        )
        run_wall_time_seconds = time.perf_counter() - run_start
        evaluation_end_timestamp = time.time()
        completion = classify_request_completion(requests, len(expected))
        finished_requests = completion.pop("finished_requests")
        finished_outputs = {
            request.id: outputs.get(request.id, []) for request in finished_requests
        }
        benchmark_wa.print_metrics(
            args=args,
            requests=finished_requests,
            outputs=finished_outputs,
            prompt_durations=prompt_durations,
            decode_durations=decode_durations,
            requests_each_step=requests_each_step,
            verbose=False,
            filename=args.filename,
        )
        worker_status = {
            **completion,
            "metrics": args.filename,
            "run_wall_time_seconds": run_wall_time_seconds,
            "evaluation_start_timestamp": evaluation_start_timestamp,
            "evaluation_end_timestamp": evaluation_end_timestamp,
        }
        if not worker_status["valid"]:
            worker_status["blocking_reason"] = (
                "Not all accepted requests produced a finished RequestOutput"
            )
        dump_json(status_path, worker_status)
        return 0 if worker_status["valid"] else 4
    except BaseException as exc:
        traceback.print_exc()
        dump_json(
            status_path,
            {
                "valid": False,
                "blocking_reason": f"{type(exc).__name__}: {exc}",
                "failed_request_ids": [],
                "unfinished_request_ids": [],
            },
        )
        return 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--window-manifest", type=Path)
    parser.add_argument("--profile-validity", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--select-cache-pressure", action="store_true")
    parser.add_argument("--worker-config", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.worker_config is not None:
        raise SystemExit(run_worker(args.worker_config))
    required = {
        "--config": args.config,
        "--window-manifest": args.window_manifest,
        "--profile-validity": args.profile_validity,
        "--output-dir": args.output_dir,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise SystemExit(f"Missing required arguments: {', '.join(missing)}")
    if args.execute and args.select_cache_pressure:
        raise SystemExit("--execute and --select-cache-pressure are mutually exclusive")
    if args.select_cache_pressure:
        result = run_cache_pressure_selection(
            args.config,
            args.window_manifest,
            args.profile_validity,
            args.output_dir,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        if not result["selection_valid"]:
            raise SystemExit(2)
        return
    if args.execute:
        status = execute_experiment(
            args.config,
            args.window_manifest,
            args.profile_validity,
            args.output_dir,
        )
        print(json.dumps(status, indent=2, sort_keys=True))
        if not status["valid"]:
            raise SystemExit(2)
        return
    spec = write_experiment_spec(
        args.config,
        args.window_manifest,
        args.profile_validity,
        args.output_dir,
    )
    print(json.dumps(spec["consistency_checks"], indent=2, sort_keys=True))
    if not spec["profile_gate"]["profile_valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
