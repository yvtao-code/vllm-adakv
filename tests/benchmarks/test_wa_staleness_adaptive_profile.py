# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmarks.wa_staleness.adaptive_profile import (
    AdaptiveObservation,
    CausalEMAProfile,
    adapt_profile,
    load_observations,
    parse_observation_records,
    resolve_alpha,
)
from benchmarks.wa_staleness.build_adaptive_profile import (
    build_adaptive_profile,
)


BASELINE_COMMIT = "6b58005ce912207ff9774b41a06408e0f9096230"
PROTECTED_FILES = (
    "vllm/v1/core/kv_cache_utils.py",
    "benchmarks/benchmark_wa.py",
    "benchmarks/profiler_utils.py",
)


def _profile(a_chat: float = 0.4, p_chat: float = 0.5) -> dict:
    return {
        "a": {"chat_1": a_chat, "code_2": 0.2},
        "p": {"chat_1": p_chat, "code_2": 0.25},
    }


def _observation(
    timestamp: float,
    *,
    workload: str = "chat_1",
    a: float = 1.0,
    p: float = 0.0,
    count: int = 1,
) -> dict:
    return {
        "timestamp": timestamp,
        "workload": workload,
        "a": a,
        "p": p,
        "count": count,
    }


def _diagnostic(event_type: str, timestamp: float, delay=None) -> dict:
    eviction_timestamp = timestamp if delay is None else timestamp - delay
    return {
        "event_type": event_type,
        "timestamp": timestamp,
        "block_id": 7,
        "block_hash": "stable-hash",
        "workload": "chat_1",
        "last_accessed": eviction_timestamp - 1,
        "eviction_timestamp": eviction_timestamp,
        "reuse_timestamp": timestamp if delay is not None else None,
        "reuse_delay_seconds": delay,
        "policy": "WA-Stale",
        "experiment_id": "test",
    }


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


class AdaptiveProfileTests(unittest.TestCase):
    def test_half_life_to_alpha(self):
        alpha, half_life = resolve_alpha(half_life=1)
        self.assertEqual(alpha, 0.5)
        self.assertEqual(half_life, 1.0)
        alpha, _ = resolve_alpha(half_life=100)
        self.assertAlmostEqual(alpha, 1 - 0.5 ** (1 / 100))
        with self.assertRaisesRegex(ValueError, "exactly one"):
            resolve_alpha(alpha=0.1, half_life=10)

    def test_single_and_multiple_ema_updates(self):
        updater = CausalEMAProfile(_profile(), alpha=0.5)
        updater.update(AdaptiveObservation(1, "chat_1", 1.0, 0.0, 1, "test"))
        self.assertAlmostEqual(updater.snapshot()["a"]["chat_1"], 0.7)
        self.assertAlmostEqual(updater.snapshot()["p"]["chat_1"], 0.25)
        updater.update(AdaptiveObservation(2, "chat_1", 0.0, 1.0, 1, "test"))
        self.assertAlmostEqual(updater.snapshot()["a"]["chat_1"], 0.35)
        self.assertAlmostEqual(updater.snapshot()["p"]["chat_1"], 0.625)

    def test_zero_checkpoint_is_initial_profile_and_unseen_key_keeps_prior(self):
        initial = _profile()
        parsed = parse_observation_records([_observation(1)], initial)
        final, checkpoints = adapt_profile(
            initial, parsed.accepted, alpha=0.5, checkpoints=(0, 1)
        )
        self.assertEqual(checkpoints[0], initial)
        self.assertEqual(final["a"]["code_2"], initial["a"]["code_2"])
        self.assertEqual(final["p"]["code_2"], initial["p"]["code_2"])

    def test_diagnostics_schema_uses_workload_not_block_id(self):
        records = [
            _diagnostic("eviction", 1),
            _diagnostic("reuse_after_eviction", 11, delay=10),
        ]
        parsed = parse_observation_records(records, _profile())
        self.assertEqual(parsed.schema, "kv_cache_diagnostics_v1")
        self.assertEqual(parsed.input_count, 2)
        self.assertEqual(parsed.rejected_count, 1)
        self.assertEqual(len(parsed.accepted), 1)
        observation = parsed.accepted[0]
        self.assertEqual(observation.workload, "chat_1")
        self.assertEqual(observation.a, 0.1)
        self.assertIsNone(observation.p)

    def test_json_and_jsonl_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = [_observation(1), _observation(2, a=0.5, p=0.75)]
            json_path = root / "observations.json"
            jsonl_path = root / "observations.jsonl"
            _write(json_path, records)
            jsonl_path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            self.assertEqual(
                load_observations(json_path, _profile()),
                load_observations(jsonl_path, _profile()),
            )

    def test_invalid_inputs_fail_fast(self):
        invalid_cases = (
            [_observation(2), _observation(1)],
            [_observation(1, a=math.nan)],
            [_observation(1, count=-1)],
            [_observation(1, p=2)],
            [_observation(1, workload="unknown_1")],
            [{"timestamp": 1, "workload": "chat_1"}],
        )
        for records in invalid_cases:
            with self.subTest(records=records):
                with self.assertRaises(ValueError):
                    parse_observation_records(records, _profile())
        with self.assertRaises(ValueError):
            resolve_alpha(alpha=float("inf"))
        with self.assertRaises(ValueError):
            resolve_alpha(half_life=0)

    def test_empty_observation_stream(self):
        parsed = parse_observation_records([], _profile())
        final, checkpoints = adapt_profile(
            _profile(), parsed.accepted, alpha=0.5, checkpoints=(0,)
        )
        self.assertEqual(final, _profile())
        self.assertEqual(checkpoints, {0: _profile()})

    def test_checkpoints_capture_exact_prefix_state(self):
        parsed = parse_observation_records(
            [_observation(1, a=1), _observation(2, a=0)], _profile()
        )
        _, checkpoints = adapt_profile(
            _profile(), parsed.accepted, alpha=0.5, checkpoints=(0, 1, 2)
        )
        self.assertAlmostEqual(checkpoints[1]["a"]["chat_1"], 0.7)
        self.assertAlmostEqual(checkpoints[2]["a"]["chat_1"], 0.35)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            adapt_profile(
                _profile(), parsed.accepted, alpha=0.5, checkpoints=(3,)
            )

    def test_causality_equal_prefix_different_suffix(self):
        prefix = [_observation(1, a=1), _observation(2, a=0.5)]
        left = parse_observation_records(
            prefix + [_observation(3, a=0)], _profile()
        )
        right = parse_observation_records(
            prefix + [_observation(3, a=100)], _profile()
        )
        _, left_checkpoints = adapt_profile(
            _profile(), left.accepted, alpha=0.25, checkpoints=(2,)
        )
        _, right_checkpoints = adapt_profile(
            _profile(), right.accepted, alpha=0.25, checkpoints=(2,)
        )
        self.assertEqual(left_checkpoints[2], right_checkpoints[2])

    def test_outputs_are_deterministic_and_block_sizes_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profile_path = root / "profile_A.json"
            observations_path = root / "observations.jsonl"
            _write(profile_path, _profile())
            observations_path.write_text(
                json.dumps(_observation(1)) + "\n", encoding="utf-8"
            )
            first = build_adaptive_profile(
                profile_path,
                observations_path,
                root / "first",
                half_life=10,
                checkpoints=(0, 1),
                git_commit="fixed-commit",
            )
            second = build_adaptive_profile(
                profile_path,
                observations_path,
                root / "second",
                half_life=10,
                checkpoints=(0, 1),
                git_commit="fixed-commit",
            )
            self.assertEqual(first["adaptive_profile"], second["adaptive_profile"])
            self.assertEqual(
                first["manifest"]["output"]["sha256"],
                second["manifest"]["output"]["sha256"],
            )
            self.assertEqual(
                first["manifest"]["block_size_semantics"],
                {
                    "source_trace_block_size": 16,
                    "request_reconstruction_block_size": 16,
                    "profile_block_size": 128,
                    "runtime_block_size": 128,
                },
            )
            self.assertTrue(first["manifest"]["deterministic"])
            self.assertTrue(first["manifest"]["causal"])
            self.assertTrue(first["validity"]["block_size_semantics_valid"])

    def test_oracle_is_read_only_and_cannot_change_adaptive_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            initial = root / "profile_A.json"
            observations = root / "observations.jsonl"
            oracle_one = root / "profile_B_one.json"
            oracle_two = root / "profile_B_two.json"
            _write(initial, _profile())
            observations.write_text(
                json.dumps(_observation(1)) + "\n", encoding="utf-8"
            )
            _write(oracle_one, _profile(a_chat=1, p_chat=0))
            _write(oracle_two, _profile(a_chat=100, p_chat=1))
            one = build_adaptive_profile(
                initial,
                observations,
                root / "one",
                alpha=0.5,
                checkpoints=(0, 1),
                oracle_profile_path=oracle_one,
                git_commit="fixed",
            )
            two = build_adaptive_profile(
                initial,
                observations,
                root / "two",
                alpha=0.5,
                checkpoints=(0, 1),
                oracle_profile_path=oracle_two,
                git_commit="fixed",
            )
            self.assertEqual(one["adaptive_profile"], two["adaptive_profile"])
            self.assertFalse(one["manifest"]["oracle_used_for_updates"])
            self.assertTrue(one["manifest"]["oracle"]["oracle_only"])

    def test_imports_do_not_load_vllm_torch_or_cuda(self):
        repository_root = Path(__file__).resolve().parents[2]
        module_paths = (
            repository_root / "benchmarks/wa_staleness/adaptive_profile.py",
            repository_root / "benchmarks/wa_staleness/build_adaptive_profile.py",
        )
        forbidden = {"torch", "vllm", "cuda"}
        for module_path in module_paths:
            tree = ast.parse(module_path.read_text(encoding="utf-8"))
            imported_roots = {
                alias.name.split(".")[0]
                for node in ast.walk(tree)
                if isinstance(node, ast.Import)
                for alias in node.names
            } | {
                node.module.split(".")[0]
                for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom) and node.module
            }
            self.assertTrue(forbidden.isdisjoint(imported_roots))
        code = (
            "import sys; "
            "import benchmarks.wa_staleness.adaptive_profile; "
            "assert not any(n == 'torch' or n.startswith('torch.') or "
            "n == 'vllm' or n.startswith('vllm.') for n in sys.modules)"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=repository_root,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_protected_runtime_files_are_unchanged(self):
        git = shutil.which("git")
        if git is None:
            self.skipTest("git executable is unavailable")
        repository_root = Path(__file__).resolve().parents[2]
        completed = subprocess.run(
            [git, "diff", "--quiet", BASELINE_COMMIT, "--", *PROTECTED_FILES],
            cwd=repository_root,
            check=False,
        )
        self.assertEqual(completed.returncode, 0)


if __name__ == "__main__":
    unittest.main()
