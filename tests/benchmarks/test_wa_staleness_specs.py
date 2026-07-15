# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import unittest

from benchmarks.wa_staleness.run_minimal_experiment import (
    build_experiment_spec,
    validate_experiment_config,
)


def _config() -> dict:
    return {
        "schema_version": 1,
        "experiment": {"name": "test"},
        "block_sizes": {
            "source_trace_block_size": 16,
            "request_reconstruction_block_size": 16,
            "profiler_block_size": 128,
            "runtime_block_size": 128,
        },
        "windows": {
            "profile_requests": 1000,
            "evaluation_requests": 1000,
            "allow_midpoint_fallback": False,
        },
        "runtime": {
            "model": "model",
            "model_revision": "model-revision",
            "tokenizer": "tokenizer",
            "tokenizer_revision": "tokenizer-revision",
            "seed": 42,
            "max_model_len": 4096,
            "max_num_seqs": 16,
            "max_num_batched_tokens": 4096,
            "gpu_memory_utilization": 0.85,
            "num_gpu_blocks_override": 512,
            "warmup_requests": 0,
            "enable_prefix_caching": True,
            "tensor_parallel_size": 1,
            "prefill_mode": False,
            "trust_remote_code": False,
            "gpu": {"count": 1, "device": "test-gpu"},
        },
    }


def _manifest() -> dict:
    return {
        "trace": {
            "source_trace_block_size": 16,
            "request_reconstruction_block_size": 16,
        },
        "selection": {
            "boundary_mode": "fixed_one_hour_boundary",
            "allow_midpoint_fallback": False,
        },
        "cross_boundary": {"representativeness_limited": False},
        "windows": {
            "profile_A": {
                "request_count": 1000,
                "request_manifest_sha256": "profile-a-hash",
            },
            "evaluation_B": {
                "request_count": 1000,
                "request_manifest_sha256": "evaluation-b-hash",
                "requests_file": "evaluation_B_requests.jsonl",
                "requests_file_sha256": "evaluation-b-file-hash",
            },
            "profile_B": {
                "request_count": 1000,
                "request_manifest_sha256": "evaluation-b-hash",
            },
        },
    }


def _profile(
    name: str, request_hash: str, *, valid: bool = True
) -> dict:
    return {
        "profile_name": name,
        "profile_block_size": 128,
        "profile_source_trace_block_size": 16,
        "profile_request_reconstruction_block_size": 16,
        "profile_runtime_block_size": 128,
        "profile_valid": valid,
        "profile_request_manifest_sha256": request_hash,
        "profile_output_file": f"profile_{name}.json",
        "blocking_reasons": [] if valid else ["timestamp collision"],
    }


def _validity(*, valid: bool = True) -> dict:
    return {
        "all_profiles_valid": valid,
        "profiles": {
            "A": _profile("A", "profile-a-hash", valid=valid),
            "B": _profile("B", "evaluation-b-hash", valid=valid),
        },
    }


class ExperimentSpecTests(unittest.TestCase):
    def test_block_size_semantic_pairs_are_mandatory(self):
        config = _config()
        config["block_sizes"]["runtime_block_size"] = 16
        with self.assertRaisesRegex(ValueError, "both be explicitly 128"):
            validate_experiment_config(config)
        del config["block_sizes"]["runtime_block_size"]
        with self.assertRaisesRegex(ValueError, "runtime_block_size"):
            validate_experiment_config(config)
        config = _config()
        config["block_sizes"]["request_reconstruction_block_size"] = 128
        with self.assertRaisesRegex(ValueError, "both be explicitly 16"):
            validate_experiment_config(config)

    def test_stale_fresh_only_differ_by_profile_and_share_requests(self):
        spec = build_experiment_spec(_config(), _manifest(), _validity())
        checks = spec["consistency_checks"]
        self.assertTrue(checks["all_methods_use_identical_evaluation_B"])
        self.assertTrue(checks["wa_stale_fresh_only_profile_diff"])
        self.assertEqual(
            checks["wa_stale_fresh_diff_paths"],
            ["/wa_offline_param_path"],
        )
        methods = spec["methods"]
        self.assertTrue(methods["WA-Fresh"]["diagnostic_oracle"])
        self.assertFalse(methods["WA-Fresh"]["deployable_method"])
        self.assertEqual(
            methods["WA-Stale"]["execution_config"]["request_stream"],
            methods["WA-Fresh"]["execution_config"]["request_stream"],
        )
        self.assertFalse(spec["gpu_execution_implemented"])
        self.assertFalse(spec["gpu_execution_performed"])
        execution = methods["LRU"]["execution_config"]
        self.assertEqual(execution["request_reconstruction_block_size"], 16)
        self.assertEqual(execution["block_size"], 128)

    def test_invalid_profile_blocks_comparison_and_go_no_go(self):
        spec = build_experiment_spec(
            _config(), _manifest(), _validity(valid=False)
        )
        self.assertFalse(spec["profile_gate"]["profile_valid"])
        self.assertFalse(spec["profile_gate"]["result_comparison_allowed"])
        self.assertFalse(spec["go_no_go"]["allowed_now"])
        self.assertIn(
            "Profile A: timestamp collision",
            spec["profile_gate"]["blocking_reasons"],
        )

    def test_profile_b_must_be_exact_evaluation_b(self):
        manifest = copy.deepcopy(_manifest())
        manifest["windows"]["profile_B"][
            "request_manifest_sha256"
        ] = "different"
        with self.assertRaisesRegex(ValueError, "exact Evaluation B"):
            build_experiment_spec(_config(), manifest, _validity())

    def test_midpoint_fallback_cannot_change_implicitly(self):
        config = _config()
        config["windows"]["allow_midpoint_fallback"] = True
        with self.assertRaisesRegex(ValueError, "allow_midpoint_fallback"):
            build_experiment_spec(config, _manifest(), _validity())


if __name__ == "__main__":
    unittest.main()
