# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from benchmarks.wa_staleness.run_minimal_experiment import (
    _worker_argument_list,
    build_experiment_spec,
    classify_request_completion,
    choose_cache_pressure_trial,
    compare_request_sequences,
    execute_experiment,
    log_indicates_oom,
    log_indicates_python_traceback,
    run_cache_pressure_selection,
)


def _config() -> dict:
    return {
        "schema_version": 1,
        "experiment": {"name": "runner-test"},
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
        "diagnostics": {"enabled": True},
        "cache_pressure": {
            "smoke_requests": 100,
            "ordered_num_gpu_blocks_override": [100, 200, 300],
            "minimum_token_hit_rate": 0.0,
            "maximum_token_hit_rate": 0.8,
            "preferred_token_hit_rate_minimum": 0.1,
            "preferred_token_hit_rate_maximum": 0.4,
        },
    }


def _manifest() -> dict:
    return {
        "trace": {
            "source_trace_block_size": 16,
            "request_reconstruction_block_size": 16,
            "format": "hash",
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
                "requests": [],
            },
            "profile_B": {
                "request_count": 1000,
                "request_manifest_sha256": "evaluation-b-hash",
            },
        },
    }


def _validity() -> dict:
    return {
        "all_profiles_valid": True,
        "profiles": {
            "A": {
                "profile_block_size": 128,
                "profile_source_trace_block_size": 16,
                "profile_request_reconstruction_block_size": 16,
                "profile_runtime_block_size": 128,
                "profile_valid": True,
                "profile_request_manifest_sha256": "profile-a-hash",
                "profile_output_file": "profile_A.json",
                "blocking_reasons": [],
            },
            "B": {
                "profile_block_size": 128,
                "profile_source_trace_block_size": 16,
                "profile_request_reconstruction_block_size": 16,
                "profile_runtime_block_size": 128,
                "profile_valid": True,
                "profile_request_manifest_sha256": "evaluation-b-hash",
                "profile_output_file": "profile_B.json",
                "blocking_reasons": [],
            },
        },
    }


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_complete_selection(output_dir: Path, candidate: int = 512) -> None:
    _write(
        output_dir / "cache_pressure_trials.json",
        {
            "selection_complete": True,
            "selection_valid": True,
            "selected_candidate": candidate,
            "selected_num_gpu_blocks_override": candidate,
            "wa_results_consulted": False,
        },
    )


class MinimalExperimentRunnerTests(unittest.TestCase):
    def test_partial_output_only_is_invalid_and_excluded(self):
        request = SimpleNamespace(chat_id="partial", id="0", output=None)
        # A non-empty partial output list is deliberately irrelevant: the
        # baseline only sets request.output after RequestOutput.finished.
        partial_outputs = {"0": [object()]}
        self.assertTrue(partial_outputs["0"])
        result = classify_request_completion([request], 1)
        self.assertFalse(result["valid"])
        self.assertEqual(result["completed_request_count"], 0)
        self.assertEqual(result["failed_request_ids"], ["partial"])
        self.assertEqual(result["unfinished_request_ids"], ["partial"])
        self.assertEqual(result["finished_requests"], [])

    def test_finished_output_is_valid(self):
        request = SimpleNamespace(chat_id="finished", id="0", output=[1])
        result = classify_request_completion([request], 1)
        self.assertTrue(result["valid"])
        self.assertEqual(result["completed_request_count"], 1)
        self.assertEqual(result["finished_requests"], [request])

    def test_partial_success_invalidates_entire_method(self):
        finished = SimpleNamespace(chat_id="finished", id="0", output=[1])
        unfinished = SimpleNamespace(chat_id="unfinished", id="1", output=None)
        result = classify_request_completion([finished, unfinished], 2)
        self.assertFalse(result["valid"])
        self.assertEqual(result["finished_requests"], [finished])
        self.assertEqual(result["failed_request_count"], 1)
        self.assertEqual(result["unfinished_request_ids"], ["unfinished"])

    def test_worker_uses_16_for_reconstruction_and_128_for_runtime(self):
        spec = build_experiment_spec(_config(), _manifest(), _validity())
        method = dict(spec["methods"]["LRU"])
        method["trace_format"] = "hash"
        method["artifacts"] = {"metrics": "metrics.jsonl"}
        arguments = _worker_argument_list(method)
        self.assertEqual(arguments[arguments.index("--trace-block-size") + 1], "16")
        self.assertEqual(arguments[arguments.index("--block-size") + 1], "128")

    def test_request_identity_checks_all_required_fields(self):
        expected = [
            {
                "request_id": "r1",
                "input_length": 128,
                "output_length": 8,
                "timestamp": 3601.0,
            }
        ]
        self.assertTrue(compare_request_sequences(expected, expected)["valid"])
        for field in (
            "request_id",
            "input_length",
            "output_length",
            "timestamp",
        ):
            actual = [dict(expected[0])]
            actual[0][field] = "different"
            result = compare_request_sequences(expected, actual)
            self.assertFalse(result["valid"])
            self.assertFalse(result["checks"][field])

    def test_oom_log_detection(self):
        self.assertTrue(log_indicates_oom("torch.OutOfMemoryError: CUDA failed"))
        self.assertTrue(log_indicates_oom("CUDA out of memory"))
        self.assertFalse(log_indicates_oom("ordinary runtime error"))

    def test_python_traceback_detection(self):
        self.assertTrue(
            log_indicates_python_traceback(
                "Traceback (most recent call last):\nValueError: failed"
            )
        )
        self.assertFalse(log_indicates_python_traceback("ordinary runtime error"))

    def test_traceback_invalidates_method_even_if_worker_claims_valid(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.yaml"
            manifest_path = root / "manifest.json"
            validity_path = root / "validity.json"
            output_dir = root / "results"
            _write(config_path, _config())
            _write(manifest_path, _manifest())
            _write(validity_path, _validity())
            _write_complete_selection(output_dir)

            def fake_runner(command, **kwargs):
                method = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
                _write(Path(method["artifacts"]["worker_status"]), {"valid": True})
                kwargs["stdout"].write(
                    "Traceback (most recent call last):\nValueError: hidden failure\n"
                )
                kwargs["stdout"].flush()
                return SimpleNamespace(returncode=0)

            status = execute_experiment(
                config_path,
                manifest_path,
                validity_path,
                output_dir,
                process_runner=fake_runner,
            )
            self.assertFalse(status["valid"])
            self.assertTrue(status["methods"]["LRU"]["python_traceback_detected"])
            self.assertFalse(status["methods"]["LRU"]["valid"])

    def test_oom_preserves_log_and_stops_remaining_methods(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.yaml"
            manifest_path = root / "manifest.json"
            validity_path = root / "validity.json"
            output_dir = root / "results"
            _write(config_path, _config())
            _write(manifest_path, _manifest())
            _write(validity_path, _validity())
            _write_complete_selection(output_dir)
            calls: list[list[str]] = []

            def fake_runner(command, **kwargs):
                calls.append(command)
                kwargs["stdout"].write(
                    "Traceback (most recent call last):\n"
                    "torch.OutOfMemoryError: CUDA out of memory\n"
                )
                kwargs["stdout"].flush()
                return SimpleNamespace(returncode=1)

            status = execute_experiment(
                config_path,
                manifest_path,
                validity_path,
                output_dir,
                process_runner=fake_runner,
            )
            self.assertFalse(status["valid"])
            self.assertEqual(len(calls), 1)
            self.assertEqual(list(status["methods"]), ["LRU"])
            self.assertTrue(status["methods"]["LRU"]["oom"])
            log_path = Path(status["methods"]["LRU"]["log"])
            self.assertIn("OutOfMemoryError", log_path.read_text(encoding="utf-8"))

            stale = json.loads(
                (output_dir / "raw/wa_stale/method_config.json").read_text()
            )
            fresh = json.loads(
                (output_dir / "raw/wa_fresh/method_config.json").read_text()
            )
            self.assertEqual(
                stale["execution_config"]["request_stream"],
                fresh["execution_config"]["request_stream"],
            )
            self.assertNotEqual(
                stale["execution_config"]["wa_offline_param_path"],
                fresh["execution_config"]["wa_offline_param_path"],
            )
            self.assertTrue(fresh["diagnostic_oracle"])

    def test_cache_pressure_uses_first_preferred_lru_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.yaml"
            manifest_path = root / "manifest.json"
            validity_path = root / "validity.json"
            evaluation_path = root / "evaluation.jsonl"
            output_dir = root / "results"
            config = _config()
            manifest = _manifest()
            expected = []
            raw = []
            for index in range(100):
                expected.append(
                    {
                        "request_id": str(index),
                        "input_length": 128,
                        "output_length": 8,
                        "timestamp": 3601.0 + index,
                    }
                )
                raw.append(
                    {
                        "hash_ids": [index],
                        "timestamp": 3601.0 + index,
                        "input_length": 128,
                        "output_length": 8,
                        "type": "chat",
                        "chat_id": str(index),
                        "turn": 1,
                        "parent_chat_id": -1,
                    }
                )
            evaluation_path.write_text(
                "".join(json.dumps(item) + "\n" for item in raw),
                encoding="utf-8",
            )
            manifest["windows"]["evaluation_B"]["requests"] = expected
            manifest["windows"]["evaluation_B"]["requests_file"] = str(
                evaluation_path
            )
            _write(config_path, config)
            _write(manifest_path, manifest)
            _write(validity_path, _validity())
            attempts: list[int] = []

            def fake_runner(command, **kwargs):
                method_path = Path(command[-1])
                method = json.loads(method_path.read_text(encoding="utf-8"))
                candidate = method["execution_config"][
                    "num_gpu_blocks_override"
                ]
                attempts.append(candidate)
                outcomes = {
                    100: (1, 0.05),
                    200: (0, 0.20),
                    300: (2, 0.20),
                }
                evictions, hit_rate = outcomes[candidate]
                Path(method["artifacts"]["worker_status"]).write_text(
                    json.dumps({"valid": True}), encoding="utf-8"
                )
                Path(method["artifacts"]["metrics"]).write_text(
                    json.dumps({"all": {"extras": {"hit_rate": hit_rate}}}),
                    encoding="utf-8",
                )
                Path(method["diagnostics"]["path"]).write_text(
                    "".join(
                        json.dumps({"event_type": "eviction"}) + "\n"
                        for _ in range(evictions)
                    ),
                    encoding="utf-8",
                )
                kwargs["stdout"].write("smoke completed\n")
                kwargs["stdout"].flush()
                return SimpleNamespace(returncode=0)

            result = run_cache_pressure_selection(
                config_path,
                manifest_path,
                validity_path,
                output_dir,
                process_runner=fake_runner,
            )
            self.assertEqual(attempts, [100, 200, 300])
            self.assertEqual(result["selected_num_gpu_blocks_override"], 300)
            self.assertEqual(result["selected_candidate"], 300)
            self.assertTrue(result["selection_complete"])
            self.assertEqual(result["selection_status"], "preferred_selected")
            self.assertEqual(result["evaluated_candidate_count"], 3)
            self.assertEqual(result["total_candidate_count"], 3)
            self.assertTrue(result["selection_preferred"])
            self.assertFalse(result["wa_results_consulted"])
            saved = json.loads(
                (output_dir / "cache_pressure_trials.json").read_text()
            )
            self.assertEqual(len(saved["trials"]), 3)

    def test_cache_pressure_falls_back_to_first_eligible_trial(self):
        trials = [
            {"eligible": True, "preferred_hit_rate": False, "ordinal": 0},
            {"eligible": True, "preferred_hit_rate": False, "ordinal": 1},
        ]
        self.assertIs(choose_cache_pressure_trial(trials), trials[0])

    def test_fallback_is_published_only_after_all_candidates_are_exhausted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.yaml"
            manifest_path = root / "manifest.json"
            validity_path = root / "validity.json"
            evaluation_path = root / "evaluation.jsonl"
            output_dir = root / "results"
            config = _config()
            manifest = _manifest()
            expected = []
            raw = []
            for index in range(100):
                expected.append(
                    {
                        "request_id": str(index),
                        "input_length": 128,
                        "output_length": 8,
                        "timestamp": 3601.0 + index,
                    }
                )
                raw.append(
                    {
                        "hash_ids": [index],
                        "timestamp": 3601.0 + index,
                        "input_length": 128,
                        "output_length": 8,
                        "type": "chat",
                        "chat_id": str(index),
                        "turn": 1,
                        "parent_chat_id": -1,
                    }
                )
            evaluation_path.write_text(
                "".join(json.dumps(item) + "\n" for item in raw),
                encoding="utf-8",
            )
            manifest["windows"]["evaluation_B"]["requests"] = expected
            manifest["windows"]["evaluation_B"]["requests_file"] = str(
                evaluation_path
            )
            _write(config_path, config)
            _write(manifest_path, manifest)
            _write(validity_path, _validity())
            attempts: list[int] = []

            def fake_runner(command, **kwargs):
                method = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
                candidate = method["execution_config"]["num_gpu_blocks_override"]
                attempts.append(candidate)
                hit_rate = {100: 0.05, 200: 0.8, 300: 0.9}[candidate]
                _write(Path(method["artifacts"]["worker_status"]), {"valid": True})
                _write(
                    Path(method["artifacts"]["metrics"]),
                    {"all": {"extras": {"hit_rate": hit_rate}}},
                )
                Path(method["diagnostics"]["path"]).write_text(
                    json.dumps({"event_type": "eviction"}) + "\n",
                    encoding="utf-8",
                )
                kwargs["stdout"].write("smoke completed\n")
                kwargs["stdout"].flush()
                return SimpleNamespace(returncode=0)

            result = run_cache_pressure_selection(
                config_path,
                manifest_path,
                validity_path,
                output_dir,
                process_runner=fake_runner,
            )
            self.assertEqual(attempts, [100, 200, 300])
            self.assertTrue(result["selection_complete"])
            self.assertTrue(result["selection_valid"])
            self.assertEqual(result["selected_candidate"], 100)
            self.assertEqual(
                result["selection_status"], "fallback_selected_after_exhaustion"
            )

    def test_interrupted_search_does_not_publish_internal_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.yaml"
            manifest_path = root / "manifest.json"
            validity_path = root / "validity.json"
            evaluation_path = root / "evaluation.jsonl"
            output_dir = root / "results"
            manifest = _manifest()
            manifest["windows"]["evaluation_B"]["requests"] = [
                {
                    "request_id": str(index),
                    "input_length": 128,
                    "output_length": 8,
                    "timestamp": 3601.0 + index,
                }
                for index in range(100)
            ]
            evaluation_path.write_text(
                "".join(
                    json.dumps(
                        {
                            "hash_ids": [index],
                            "timestamp": 3601.0 + index,
                            "input_length": 128,
                            "output_length": 8,
                            "type": "chat",
                            "chat_id": str(index),
                            "turn": 1,
                            "parent_chat_id": -1,
                        }
                    )
                    + "\n"
                    for index in range(100)
                ),
                encoding="utf-8",
            )
            manifest["windows"]["evaluation_B"]["requests_file"] = str(
                evaluation_path
            )
            _write(config_path, _config())
            _write(manifest_path, manifest)
            _write(validity_path, _validity())
            calls = 0

            def fake_runner(command, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("interrupted")
                method = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
                _write(Path(method["artifacts"]["worker_status"]), {"valid": True})
                _write(
                    Path(method["artifacts"]["metrics"]),
                    {"all": {"extras": {"hit_rate": 0.05}}},
                )
                Path(method["diagnostics"]["path"]).write_text(
                    json.dumps({"event_type": "eviction"}) + "\n",
                    encoding="utf-8",
                )
                return SimpleNamespace(returncode=0)

            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                run_cache_pressure_selection(
                    config_path,
                    manifest_path,
                    validity_path,
                    output_dir,
                    process_runner=fake_runner,
                )
            saved = json.loads(
                (output_dir / "cache_pressure_trials.json").read_text()
            )
            self.assertFalse(saved["selection_complete"])
            self.assertFalse(saved["selection_valid"])
            self.assertIsNone(saved["selected_candidate"])
            self.assertEqual(saved["selection_status"], "search_interrupted")

    def test_executor_rejects_selected_candidate_when_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.yaml"
            manifest_path = root / "manifest.json"
            validity_path = root / "validity.json"
            output_dir = root / "results"
            _write(config_path, _config())
            _write(manifest_path, _manifest())
            _write(validity_path, _validity())
            _write(
                output_dir / "cache_pressure_trials.json",
                {
                    "selection_complete": False,
                    "selection_valid": True,
                    "selected_candidate": 512,
                },
            )
            calls = []

            def fake_runner(command, **kwargs):
                calls.append(command)
                return SimpleNamespace(returncode=0)

            status = execute_experiment(
                config_path,
                manifest_path,
                validity_path,
                output_dir,
                process_runner=fake_runner,
            )
            self.assertFalse(status["valid"])
            self.assertEqual(calls, [])
            self.assertIn("not complete and valid", status["blocking_reasons"][0])

    def test_oom_trial_cannot_be_fallback(self):
        trials = [
            {
                "eligible": True,
                "preferred_hit_rate": False,
                "oom": True,
            }
        ]
        self.assertIsNone(choose_cache_pressure_trial(trials))


if __name__ == "__main__":
    unittest.main()
