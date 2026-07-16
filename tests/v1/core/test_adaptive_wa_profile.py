# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import json
import math
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from vllm.v1.core.adaptive_wa_profile import (
    AdaptiveWAProfile,
    resolve_adaptive_alpha,
)


def _write_profile(path: Path) -> None:
    path.write_text(
        json.dumps(
            {"a": {"chat_1": 0.2, "text_1": 0.1}, "p": {"chat_1": 0.4, "text_1": 0.8}},
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


class AdaptiveWAProfileTests(unittest.TestCase):
    def _profile(self, root: Path, **kwargs) -> AdaptiveWAProfile:
        path = root / "profile_A.json"
        _write_profile(path)
        return AdaptiveWAProfile.from_profile(path, **kwargs)

    def test_half_life_and_alpha_validation(self):
        self.assertEqual(resolve_adaptive_alpha(alpha=0, half_life=None), (0.0, None))
        alpha, half_life = resolve_adaptive_alpha(alpha=None, half_life=100)
        self.assertAlmostEqual(alpha, 1 - 0.5 ** (1 / 100))
        self.assertEqual(half_life, 100)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            resolve_adaptive_alpha(alpha=0.1, half_life=10)

    def test_checkpoint_zero_and_unobserved_prior(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profile = self._profile(root, alpha=0.5, checkpoints=(0,))
            self.assertEqual(profile._checkpoint_states[0], profile.snapshot())
            profile.register_workload("api_1")
            self.assertNotIn("api_1", profile._checkpoint_states[0]["a"])
            self.assertEqual(profile.get_parameters("text_1"), (0.1, 0.8))

    def test_updates_mean_delay_then_inverts(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self._profile(Path(directory), alpha=0.5)
            profile.observe_reuse("chat_1", 10.0)
            # Initial mean=1/0.2=5; new mean=.5*5+.5*10=7.5.
            self.assertAlmostEqual(profile.get_parameters("chat_1")[0], 1 / 7.5)
            self.assertNotAlmostEqual(profile.get_parameters("chat_1")[0], 0.15)

    def test_effective_alpha_count(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self._profile(Path(directory), alpha=0.25)
            profile.observe_reuse("chat_1", 9.0, count=3)
            effective = 1 - (1 - 0.25) ** 3
            expected_mean = (1 - effective) * 5 + effective * 9
            self.assertAlmostEqual(
                profile.get_parameters("chat_1")[0], 1 / expected_mean
            )

    def test_batch_uses_arithmetic_mean_delay(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self._profile(Path(directory), alpha=0.5)
            profile.observe_reuse("chat_1", [4.0, 8.0], count=2)
            effective = 1 - (1 - 0.5) ** 2
            expected_mean = (1 - effective) * 5 + effective * 6
            self.assertAlmostEqual(
                profile.get_parameters("chat_1")[0], 1 / expected_mean
            )

    def test_alpha_zero_is_stale_for_known_workloads_and_p_never_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self._profile(Path(directory), alpha=0)
            before = profile.snapshot()
            profile.observe_reuse("chat_1", 20)
            self.assertEqual(profile.snapshot(), before)

    def test_unknown_workload_fallback_then_first_observation(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self._profile(Path(directory), alpha=0.5)
            profile.register_workload("api_1")
            self.assertEqual(profile.get_parameters("api_1"), (0.0, 1.0))
            profile.observe_reuse("api_1", 4.0)
            self.assertEqual(profile.get_parameters("api_1"), (0.25, 1.0))

    def test_threshold_invalid_values_and_ordering(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self._profile(Path(directory), alpha=0.5)
            self.assertFalse(profile.observe_reuse("chat_1", 0.3, timestamp=1))
            with self.assertRaises(ValueError):
                profile.observe_reuse("chat_1", math.nan)
            with self.assertRaises(ValueError):
                profile.observe_reuse("chat_1", -1)
            with self.assertRaises(ValueError):
                profile.observe_reuse("chat_1", 1, count=-1)
            with self.assertRaisesRegex(ValueError, "time ordered"):
                profile.observe_reuse("chat_1", 1, timestamp=0)

    def test_outputs_are_byte_deterministic_and_never_load_oracle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self._profile(
                root, alpha=0.5, output_dir=root / "first", checkpoints=(0, 1)
            )
            second = AdaptiveWAProfile.from_profile(
                root / "profile_A.json",
                alpha=0.5,
                output_dir=root / "second",
                checkpoints=(0, 1),
            )
            for profile in (first, second):
                profile.observe_reuse("chat_1", 5, timestamp=1)
                profile.finalize(git_commit="fixed")
            for relative in (
                "adaptive_profile.json",
                "manifest.json",
                "validity.json",
                "checkpoints/checkpoint_000000.json",
                "checkpoints/checkpoint_000001.json",
            ):
                self.assertEqual(
                    (root / "first" / relative).read_bytes(),
                    (root / "second" / relative).read_bytes(),
                )
            manifest = json.loads((root / "first/manifest.json").read_text())
            self.assertFalse(manifest["oracle_profile_loaded"])
            self.assertEqual(
                manifest["block_size_semantics"],
                {
                    "source_trace_block_size": 16,
                    "request_reconstruction_block_size": 16,
                    "profile_block_size": 128,
                    "runtime_block_size": 128,
                },
            )

    def test_adaptive_disabled_priority_matches_baseline(self):
        root = Path(__file__).resolve().parents[3]
        current = (root / "vllm/v1/core/kv_cache_utils.py").read_text(encoding="utf-8")
        baseline = subprocess.run(
            [
                "git",
                "show",
                "6c48ae6852b98cd4db36bbb9586231be688858f8:vllm/v1/core/kv_cache_utils.py",
            ],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout

        def load_priority(source):
            tree = ast.parse(source)
            wa = next(
                node
                for node in tree.body
                if isinstance(node, ast.ClassDef) and node.name == "WAFreeQueue"
            )
            method = next(
                node
                for node in wa.body
                if isinstance(node, ast.FunctionDef) and node.name == "_get_priority"
            )
            module = ast.Module(body=[method], type_ignores=[])
            ast.fix_missing_locations(module)
            namespace = {"math": math}
            exec(compile(module, "<priority>", "exec"), namespace)
            return namespace["_get_priority"]

        class Queue:
            offline_params = {
                "a": {"chat_1": 0.2},
                "p": {"chat_1": 0.4},
            }
            parameter_provider = None

        self.assertEqual(
            load_priority(current)(Queue(), "chat_1", 100, 90, 5),
            load_priority(baseline)(Queue(), "chat_1", 100, 90, 5),
        )

    def test_resident_hit_is_committed_only_after_causal_boundary(self):
        root = Path(__file__).resolve().parents[3]
        manager = (root / "vllm/v1/core/kv_cache_manager.py").read_text(
            encoding="utf-8"
        )
        allocate = manager.index("new_blocks = self.coordinator.allocate_new_blocks(")
        commit = manager.index("self.block_pool.commit_adaptive_reuse_observations(")
        self.assertLess(allocate, commit)
        pool = (root / "vllm/v1/core/block_pool.py").read_text(encoding="utf-8")
        previous = pool.index("previous_last_accessed = block.last_accessed")
        overwrite = pool.index("block.last_accessed = current_time")
        self.assertLess(previous, overwrite)

    def test_protected_selection_formula_and_loop_remain_present(self):
        path = Path(__file__).resolve().parents[3] / "vllm/v1/core/kv_cache_utils.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        wa = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "WAFreeQueue"
        )
        methods = {
            node.name: ast.unparse(node)
            for node in wa.body
            if isinstance(node, ast.FunctionDef)
        }
        self.assertIn(
            "math.exp(-a * (cur_time - last_accessed))", methods["_get_priority"]
        )
        self.assertIn(
            "math.exp(-a * (cur_time - last_accessed + time_range))",
            methods["_get_priority"],
        )
        self.assertIn("if cur_priority < min_prioirty", methods["popleft"])
        self.assertIn("selected_block = list_head", methods["popleft"])

    def test_runtime_state_import_does_not_initialize_gpu_or_cuda(self):
        root = Path(__file__).resolve().parents[3]
        code = (
            "import vllm.v1.core.adaptive_wa_profile; import torch; "
            "assert not torch.cuda.is_initialized()"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_cli_and_runtime_gates_are_wired_without_profile_b(self):
        root = Path(__file__).resolve().parents[3]
        args_source = (root / "vllm/engine/arg_utils.py").read_text(encoding="utf-8")
        for flag in (
            "--enable-wa-adaptive-profile",
            "--wa-adaptive-alpha",
            "--wa-adaptive-half-life",
            "--wa-adaptive-output-dir",
            "--wa-adaptive-checkpoints",
        ):
            self.assertIn(flag, args_source)
        self.assertIn("add_mutually_exclusive_group", args_source)

        scheduler = (root / "vllm/v1/core/sched/scheduler.py").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "--enable-wa-adaptive-profile requires --wa-offline-param-path",
            scheduler,
        )
        runtime_sources = "".join(
            (root / relative).read_text(encoding="utf-8").lower()
            for relative in (
                "vllm/v1/core/adaptive_wa_profile.py",
                "vllm/v1/core/block_pool.py",
                "vllm/v1/core/kv_cache_manager.py",
                "vllm/v1/core/kv_cache_utils.py",
            )
        )
        self.assertIsNone(re.search(r"\bprofile[_ -]?b\b", runtime_sources))
        self.assertNotIn("reuse_after_eviction", runtime_sources)


if __name__ == "__main__":
    unittest.main()
