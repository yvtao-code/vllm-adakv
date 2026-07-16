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
    DEFAULT_P_PRIOR_STRENGTH,
    AdaptiveWAProfile,
    resolve_adaptive_alpha,
)

BASELINE_COMMIT = "06cd936b17d54f85e28a3a794e90ed1221589840"


def _profile_payload() -> dict:
    return {
        "a": {"chat_1": 0.2, "text_1": 0.1},
        "p": {"chat_1": 0.5, "text_1": 2.0},
    }


def _write_profile(path: Path, profile: dict | None = None) -> None:
    path.write_text(
        json.dumps(profile or _profile_payload(), sort_keys=True) + "\n",
        encoding="utf-8",
    )


class AdaptiveWAProfileTests(unittest.TestCase):
    def make_profile(
        self,
        root: Path,
        *,
        mode: str = "ap",
        alpha_a: float | None = 0.5,
        half_life_a: float | None = None,
        alpha_p: float | None = 0.25,
        half_life_p: float | None = None,
        prior: float = DEFAULT_P_PRIOR_STRENGTH,
        output: bool = False,
        checkpoints: tuple[int, ...] = (0,),
        overwrite: bool = False,
    ) -> AdaptiveWAProfile:
        path = root / "profile_A.json"
        if not path.exists():
            _write_profile(path)
        return AdaptiveWAProfile.from_profile(
            path,
            mode=mode,
            alpha_a=alpha_a,
            half_life_a=half_life_a,
            alpha_p=alpha_p if mode == "ap" else None,
            half_life_p=half_life_p if mode == "ap" else None,
            p_prior_strength=prior,
            output_dir=root / "out" if output else None,
            checkpoints=checkpoints,
            overwrite=overwrite,
            source_trace_sha256="trace-sha",
        )

    @staticmethod
    def commit(
        profile: AdaptiveWAProfile,
        request_id: str,
        workload: str,
        hits: tuple[tuple[bytes, str, float, str | None], ...] = (),
    ) -> None:
        profile.begin_request(request_id, workload)
        for logical_block, source, delay, source_request in hits:
            profile.record_reuse(
                request_id,
                logical_block,
                source,
                delay,
                source_request_id=source_request,
            )
        profile.commit_request(request_id)

    def test_initial_profile_read_and_p_can_exceed_one(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory))
            self.assertEqual(profile.get_parameters("chat_1"), (0.2, 0.5))
            self.assertEqual(profile.get_parameters("text_1"), (0.1, 2.0))

    def test_checkpoint_zero_semantically_equals_profile_a(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory), checkpoints=(0,))
            self.assertEqual(profile._checkpoint_states[0], _profile_payload())

    def test_a_initial_mean_delay(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory))
            self.assertEqual(profile._states["chat_1"].mean_reuse_delay, 5.0)

    def test_first_a_reuse_initializes_zero_prior(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_profile(root / "profile_A.json", {"a": {"x_1": 0}, "p": {"x_1": 1}})
            profile = self.make_profile(root)
            self.commit(profile, "r1", "x_1", ((b"a", "x_1", 4.0, "old"),))
            self.assertEqual(profile.get_parameters("x_1")[0], 0.25)

    def test_a_batch_mean_and_effective_alpha(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory), alpha_a=0.25)
            self.commit(
                profile,
                "r1",
                "text_1",
                ((b"a", "chat_1", 4.0, "old"), (b"b", "chat_1", 8.0, "old")),
            )
            effective = 1 - (1 - 0.25) ** 2
            mean = (1 - effective) * 5 + effective * 6
            self.assertAlmostEqual(profile.get_parameters("chat_1")[0], 1 / mean)

    def test_a_is_not_ema_of_inverse_delay(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory), alpha_a=0.5)
            self.commit(profile, "r1", "text_1", ((b"a", "chat_1", 10, "old"),))
            self.assertAlmostEqual(profile.get_parameters("chat_1")[0], 1 / 7.5)
            self.assertNotAlmostEqual(profile.get_parameters("chat_1")[0], 0.15)

    def test_p_prior_mass(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory), prior=32)
            state = profile._states["chat_1"]
            self.assertEqual(state.p_request_mass, 32)
            self.assertEqual(state.p_hit_mass, 16)

    def test_p_request_denominator(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory), alpha_p=0.25, prior=32)
            self.commit(profile, "r1", "chat_1")
            state = profile._states["chat_1"]
            self.assertEqual(state.p_request_mass, 32 * 0.75 + 1)
            self.assertEqual(profile.accepted_p_request_events, 1)

    def test_p_hit_numerator_belongs_to_source_workload(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory), prior=32)
            before = profile._states["chat_1"].p_hit_mass
            self.commit(profile, "r1", "text_1", ((b"a", "chat_1", 2, "old"),))
            self.assertGreater(profile._states["chat_1"].p_hit_mass, before * 0.75)
            self.assertEqual(profile.accepted_p_hit_events, 1)

    def test_p_lazy_decay_uses_committed_request_steps(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory), alpha_p=0.5, prior=10)
            self.commit(profile, "r1", "text_1")
            self.commit(profile, "r2", "text_1")
            self.commit(profile, "r3", "chat_1")
            state = profile._states["chat_1"]
            self.assertEqual(state.last_p_update_step, 3)
            self.assertAlmostEqual(state.p_hit_mass, 5 * (0.5**3))
            self.assertAlmostEqual(state.p_request_mass, 10 * (0.5**3) + 1)

    def test_p_can_be_greater_than_one(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory), prior=0)
            hits = tuple((bytes([index]), "chat_1", 1.0, "old") for index in range(3))
            self.commit(profile, "r1", "chat_1", hits)
            self.assertEqual(profile.get_parameters("chat_1")[1], 3.0)

    def test_alpha_a_zero_disables_a_update(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory), alpha_a=0)
            self.commit(profile, "r1", "text_1", ((b"a", "chat_1", 10, "old"),))
            self.assertEqual(profile.get_parameters("chat_1")[0], 0.2)

    def test_alpha_p_zero_disables_p_update(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory), alpha_p=0)
            self.commit(profile, "r1", "chat_1", ((b"a", "chat_1", 1, "old"),))
            self.assertEqual(profile.get_parameters("chat_1")[1], 0.5)

    def test_both_alpha_zero_degrade_to_stale_parameters(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory), alpha_a=0, alpha_p=0)
            before = profile.snapshot()
            self.commit(profile, "r1", "chat_1", ((b"a", "chat_1", 8, "old"),))
            self.assertEqual(profile.snapshot(), before)

    def test_adakv_a_keeps_p_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory), mode="a")
            self.commit(profile, "r1", "chat_1", ((b"a", "chat_1", 3, "old"),))
            self.assertEqual(profile.get_parameters("chat_1")[1], 0.5)
            self.assertEqual(profile.accepted_p_request_events, 0)

    def test_full_adakv_updates_a_and_p(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory))
            self.commit(profile, "r1", "chat_1", ((b"a", "chat_1", 3, "old"),))
            self.assertNotEqual(profile.get_parameters("chat_1"), (0.2, 0.5))

    def test_unknown_workload_fallback_and_ap_activation(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory))
            profile.begin_request("r1", "api_1")
            self.assertEqual(profile.get_parameters("api_1"), (0.0, 1.0))
            self.assertNotIn("api_1", profile._checkpoint_states[0]["a"])
            profile.commit_request("r1")
            self.assertIn("api_1", profile.snapshot()["a"])

    def test_unknown_a_mode_not_active_until_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory), mode="a")
            self.commit(profile, "r1", "api_1")
            self.assertNotIn("api_1", profile.snapshot()["a"])
            self.commit(profile, "r2", "text_1", ((b"a", "api_1", 2, "r1"),))
            self.assertIn("api_1", profile.snapshot()["a"])

    def test_request_denominator_and_commit_are_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory))
            self.commit(profile, "r1", "chat_1")
            self.assertFalse(profile.commit_request("r1"))
            self.assertEqual(profile.accepted_p_request_events, 1)

    def test_logical_block_dedup_across_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory))
            profile.begin_request("r1", "text_1")
            self.assertTrue(
                profile.record_reuse(
                    "r1", b"same", "chat_1", 2, source_request_id="old"
                )
            )
            self.assertFalse(
                profile.record_reuse(
                    "r1", b"same", "chat_1", 2, source_request_id="old"
                )
            )
            profile.commit_request("r1")
            self.assertEqual(profile.accepted_a_observations, 1)
            self.assertEqual(profile.duplicate_events_suppressed, 1)

    def test_chunked_retry_preemption_do_not_recommit(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory))
            self.commit(profile, "r1", "chat_1")
            for _ in range(3):
                self.assertFalse(profile.begin_request("r1", "chat_1"))
                self.assertFalse(profile.commit_request("r1"))
            self.assertEqual(profile.committed_requests, 1)

    def test_duplicate_committed_request_cannot_register_another_workload(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory))
            self.commit(profile, "r1", "chat_1")
            self.assertFalse(profile.begin_request("r1", "api_1"))
            self.assertNotIn("api_1", profile._states)

    def test_same_request_source_block_is_not_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory))
            profile.begin_request("r1", "chat_1")
            self.assertFalse(
                profile.record_reuse("r1", b"a", "chat_1", 2, source_request_id="r1")
            )
            profile.commit_request("r1")
            self.assertEqual(profile.accepted_a_observations, 0)

    def test_cancelled_request_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory))
            profile.begin_request("r1", "chat_1")
            self.assertTrue(profile.discard_request("r1"))
            self.assertEqual(profile.get_diagnostics()["pending_request_count"], 0)

    def test_request_t_observation_is_invisible_until_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory))
            before = profile.get_parameters("chat_1")
            profile.begin_request("r1", "text_1")
            profile.record_reuse("r1", b"a", "chat_1", 10, source_request_id="old")
            self.assertEqual(profile.get_parameters("chat_1"), before)
            profile.commit_request("r1")
            self.assertNotEqual(profile.get_parameters("chat_1"), before)

    def test_delay_threshold_nan_inf_and_negative(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory))
            profile.begin_request("r1", "chat_1")
            self.assertFalse(
                profile.record_reuse("r1", b"a", "chat_1", 0.3, source_request_id="old")
            )
            for index, delay in enumerate((math.nan, math.inf, -1.0), 1):
                with self.subTest(delay=delay), self.assertRaises(ValueError):
                    profile.record_reuse(
                        "r1", bytes([index]), "chat_1", delay, source_request_id="old"
                    )

    def test_invalid_alpha_half_life_mode_and_prior(self):
        with self.assertRaises(ValueError):
            resolve_adaptive_alpha(alpha=0.1, half_life=10, name="alpha_a")
        with self.assertRaises(ValueError):
            resolve_adaptive_alpha(alpha=None, half_life=0, name="alpha_a")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for kwargs in ({"mode": "bad"}, {"prior": -1}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    self.make_profile(root, **kwargs)

    def test_output_dir_pollution_requires_overwrite_and_preserves_unrelated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "out"
            output.mkdir()
            unrelated = output / "keep.txt"
            unrelated.write_text("keep", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-empty"):
                self.make_profile(root, output=True)
            profile = self.make_profile(root, output=True, overwrite=True)
            self.assertTrue(unrelated.exists())
            self.commit(profile, "r1", "chat_1")
            profile.finalize(git_commit="fixed")

    def test_atomic_complete_outputs_hashes_and_finalize_idempotence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profile = self.make_profile(root, output=True, checkpoints=(0, 1))
            self.commit(profile, "r1", "chat_1")
            profile.finalize(git_commit="fixed")
            before = {
                path: path.read_bytes()
                for path in (root / "out").rglob("*")
                if path.is_file()
            }
            profile.flush(git_commit="different")
            after = {path: path.read_bytes() for path in before}
            self.assertEqual(before, after)
            self.assertFalse(list((root / "out").rglob("*.tmp")))
            manifest = json.loads((root / "out/manifest.json").read_text())
            for relative, digest in manifest["output_sha256"].items():
                import hashlib

                actual = hashlib.sha256(
                    (root / "out" / relative).read_bytes()
                ).hexdigest()
                self.assertEqual(actual, digest)

    def test_incomplete_pending_does_not_write_complete_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profile = self.make_profile(root, output=True)
            profile.begin_request("r1", "chat_1")
            with self.assertRaisesRegex(RuntimeError, "uncommitted"):
                profile.finalize(git_commit="fixed")
            validity = json.loads((root / "out/validity.json").read_text())
            self.assertFalse(validity["valid"])
            self.assertFalse((root / "out/manifest.json").exists())

    def test_explicit_runtime_failure_cannot_be_finalized_as_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profile = self.make_profile(root, output=True)
            profile.mark_incomplete(RuntimeError("engine failed"))
            profile.finalize(git_commit="fixed")
            validity = json.loads((root / "out/validity.json").read_text())
            self.assertFalse(validity["valid"])
            self.assertEqual(validity["status"], "incomplete")
            self.assertFalse((root / "out/manifest.json").exists())

    def test_checkpoint_unit_is_committed_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = self.make_profile(Path(directory), checkpoints=(0, 2))
            self.commit(profile, "r1", "chat_1")
            self.commit(profile, "r2", "text_1")
            self.assertIn(2, profile._checkpoint_states)

    def test_runtime_sources_do_not_load_profile_b_or_eviction_reuse(self):
        root = Path(__file__).resolve().parents[3]
        sources = "".join(
            (root / relative).read_text(encoding="utf-8").lower()
            for relative in (
                "vllm/v1/core/adaptive_wa_profile.py",
                "vllm/v1/core/block_pool.py",
                "vllm/v1/core/kv_cache_manager.py",
            )
        )
        self.assertIsNone(re.search(r"\bprofile[_ -]?b\b", sources))
        self.assertNotIn("reuse_after_eviction", sources)

    def test_cli_chain_contains_all_required_flags(self):
        root = Path(__file__).resolve().parents[3]
        source = (root / "vllm/engine/arg_utils.py").read_text(encoding="utf-8")
        for flag in (
            "--enable-wa-adaptive-profile",
            "--wa-adaptive-mode",
            "--wa-adaptive-a-alpha",
            "--wa-adaptive-a-half-life",
            "--wa-adaptive-p-alpha",
            "--wa-adaptive-p-half-life",
            "--wa-adaptive-p-prior-strength",
            "--wa-adaptive-output-dir",
            "--wa-adaptive-checkpoints",
            "--wa-adaptive-overwrite",
        ):
            self.assertIn(flag, source)
        self.assertGreaterEqual(source.count("add_mutually_exclusive_group"), 2)
        benchmark = (root / "benchmarks/benchmark_wa.py").read_text(
            encoding="utf-8"
        )
        scheduler = (root / "vllm/v1/core/sched/scheduler.py").read_text(
            encoding="utf-8"
        )
        cache = (root / "vllm/config/cache.py").read_text(encoding="utf-8")
        block_pool = (root / "vllm/v1/core/block_pool.py").read_text(
            encoding="utf-8"
        )
        for field in (
            "wa_adaptive_mode",
            "wa_adaptive_a_alpha",
            "wa_adaptive_a_half_life",
            "wa_adaptive_p_alpha",
            "wa_adaptive_p_half_life",
            "wa_adaptive_p_prior_strength",
            "wa_adaptive_output_dir",
            "wa_adaptive_checkpoints",
            "wa_adaptive_overwrite",
        ):
            self.assertIn(field, cache)
            self.assertIn(field, source)
            self.assertIn(field, scheduler)
        for provider_argument in (
            "mode=adaptive_wa_config.get",
            "alpha_a=adaptive_wa_config.get",
            "alpha_p=adaptive_wa_config.get",
            "p_prior_strength=adaptive_wa_config.get",
        ):
            self.assertIn(provider_argument, block_pool)
        self.assertIn("args.trace_block_size != 16", benchmark)
        self.assertIn("args.block_size != 128", benchmark)
        self.assertIn("self.cache_config.block_size != 128", scheduler)

    def test_runtime_causal_hook_order_and_cancel_cleanup(self):
        root = Path(__file__).resolve().parents[3]
        manager = (root / "vllm/v1/core/kv_cache_manager.py").read_text(
            encoding="utf-8"
        )
        begin = manager.index("begin_adaptive_request(")
        allocate = manager.index("new_blocks = self.coordinator.allocate_new_blocks(")
        commit = manager.index("commit_adaptive_request(request.request_id)")
        self.assertLess(begin, allocate)
        self.assertLess(allocate, commit)
        self.assertIn("discard_adaptive_request(request.request_id)", manager)

    def test_monotonic_clock_is_shared_only_in_adaptive_mode(self):
        root = Path(__file__).resolve().parents[3]
        pool = (root / "vllm/v1/core/block_pool.py").read_text(encoding="utf-8")
        queue = (root / "vllm/v1/core/kv_cache_utils.py").read_text(encoding="utf-8")
        self.assertIn("self._wa_clock = time.time", pool)
        self.assertIn("self._wa_clock = time.monotonic", pool)
        self.assertIn("clock=self._wa_clock", pool)
        self.assertIn("cur_time = self._clock()", queue)

    def test_priority_formula_and_popleft_structure_are_protected(self):
        root = Path(__file__).resolve().parents[3]
        current = (root / "vllm/v1/core/kv_cache_utils.py").read_text(encoding="utf-8")
        baseline = subprocess.run(
            ["git", "show", f"{BASELINE_COMMIT}:vllm/v1/core/kv_cache_utils.py"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout

        def method(source: str, name: str) -> ast.FunctionDef:
            tree = ast.parse(source)
            wa = next(
                node
                for node in tree.body
                if isinstance(node, ast.ClassDef) and node.name == "WAFreeQueue"
            )
            return next(
                node
                for node in wa.body
                if isinstance(node, ast.FunctionDef) and node.name == name
            )

        priority = ast.unparse(method(current, "_get_priority"))
        self.assertIn("math.exp(-a * (cur_time - last_accessed))", priority)
        self.assertIn(
            "math.exp(-a * (cur_time - last_accessed + time_range))", priority
        )
        self.assertIn("return (priority - pt) * p", priority)

        baseline_pop = method(baseline, "popleft")
        current_pop = method(current, "popleft")

        self.assertEqual(
            ast.dump(baseline_pop, include_attributes=False),
            ast.dump(current_pop, include_attributes=False),
        )

    def test_runtime_module_import_does_not_initialize_cuda(self):
        root = Path(__file__).resolve().parents[3]
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                "import vllm.v1.core.adaptive_wa_profile; import torch; "
                "assert not torch.cuda.is_initialized()",
            ],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
