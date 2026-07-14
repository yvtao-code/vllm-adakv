# SPDX-License-Identifier: Apache-2.0
"""Generate (but never execute) reproducible WA staleness experiment specs."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.wa_staleness.common import (  # noqa: E402
    REQUIRED_BLOCK_SIZE,
    canonical_sha256,
    dump_json,
)

METHOD_ORDER = ("LRU", "WA-Stale", "WA-Fresh")
WA_PROFILE_PATH = "/wa_offline_param_path"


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
        "trace_block_size",
        "profiler_block_size",
        "runtime_block_size",
    ):
        value = _required(block_sizes, key, "block_sizes")
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{key} must be an integer")
        resolved[key] = value
    if len(set(resolved.values())) != 1 or next(iter(resolved.values())) != 128:
        raise ValueError(
            "trace_block_size, profiler_block_size, and runtime_block_size "
            f"must all be explicitly 128; got {resolved}"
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
    trace_size = manifest["trace"]["trace_block_size"]
    profile_a = _profile_validity(validity, "A")
    profile_b = _profile_validity(validity, "B")
    observed = {
        "trace_block_size": trace_size,
        "profiler_block_size_A": profile_a["profile_block_size"],
        "profiler_block_size_B": profile_b["profile_block_size"],
        "runtime_block_size": block_sizes["runtime_block_size"],
    }
    if any(value != REQUIRED_BLOCK_SIZE for value in observed.values()):
        raise ValueError(f"Artifact block-size consistency failed: {observed}")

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
        "block_size": block_sizes["runtime_block_size"],
        "num_gpu_blocks_override": runtime.get("num_gpu_blocks_override"),
        "max_model_len": runtime["max_model_len"],
        "max_num_seqs": runtime["max_num_seqs"],
        "max_num_batched_tokens": runtime["max_num_batched_tokens"],
        "gpu_memory_utilization": runtime["gpu_memory_utilization"],
        "warmup_requests": runtime["warmup_requests"],
        "gpu": runtime["gpu"],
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
        "block_sizes_explicit_equal_128": True,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--window-manifest", type=Path, required=True)
    parser.add_argument("--profile-validity", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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
