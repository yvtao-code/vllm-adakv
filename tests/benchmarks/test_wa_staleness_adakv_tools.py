# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.wa_staleness.summarize_adakv_results import summarize
from benchmarks.wa_staleness.verify_adakv_run import verify_run
from vllm.v1.core.adaptive_wa_profile import AdaptiveWAProfile, file_sha256


class AdaKVToolsTests(unittest.TestCase):
    def write_metrics(
        self,
        directory: Path,
        *,
        hit_rate: float,
        hits: int,
        qttft: float,
    ) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "all": {
                "total_requests": 1,
                "total_input_tokens": 100,
                "total_output_tokens": 1,
                "mean_qttft_ms": qttft,
                "p50_qttft_ms": qttft,
                "p95_qttft_ms": qttft,
                "p99_qttft_ms": qttft,
                "extras": {"hit_rate": hit_rate, "total_hit_tokens": hits},
            }
        }
        (directory / "metrics.json").write_text(json.dumps(payload))

    def test_summary_metrics_and_recovery_ratios(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_metrics(root / "stale", hit_rate=0.1, hits=10, qttft=100)
            self.write_metrics(root / "adakv-a", hit_rate=0.2, hits=20, qttft=80)
            self.write_metrics(root / "adakv", hit_rate=0.3, hits=30, qttft=60)
            self.write_metrics(root / "fresh", hit_rate=0.5, hits=50, qttft=50)
            result = summarize(root)
            self.assertAlmostEqual(result["recovery_ratio"]["adakv"]["hit_rate"], 0.5)
            self.assertAlmostEqual(
                result["recovery_ratio"]["adakv"]["mean_qttft_ms"], 0.8
            )
            self.assertEqual(result["methods"][2]["recomputed_tokens"], 70)

    def test_zero_recovery_denominator_is_null_with_explanation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for slug in ("stale", "adakv-a", "adakv", "fresh"):
                self.write_metrics(root / slug, hit_rate=0.2, hits=20, qttft=70)
            result = summarize(root)
            self.assertIsNone(result["recovery_ratio"]["adakv"]["hit_rate"])
            self.assertIn("hit_rate", result["recovery_ratio_explanations"]["adakv"])

    def test_verifier_replays_complete_adakv_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "adakv"
            run.mkdir()
            initial = root / "profile_A.json"
            initial.write_text(json.dumps({"a": {"chat_1": 0.5}, "p": {"chat_1": 1.5}}))
            trace = root / "evaluation_B.jsonl"
            trace.write_text("{}\n")
            state = AdaptiveWAProfile.from_profile(
                initial,
                mode="ap",
                alpha_a=0.5,
                alpha_p=0.25,
                p_prior_strength=2,
                output_dir=run / "adaptive",
                checkpoints=(0, 1),
                source_trace_sha256=file_sha256(trace),
            )
            state.begin_request("r1", "chat_1")
            state.record_reuse(
                "r1",
                "hash-1",
                "chat_1",
                2.0,
                source_request_id="older",
            )
            state.commit_request("r1")
            state.finalize(git_commit="fixed")
            self.write_metrics(run, hit_rate=0.5, hits=50, qttft=10)
            (run / "raw.json").write_text(
                '[{"metrics":{"qttft":0.01,"hit_tokens":64}}]\n'
            )
            (run / "run.log").write_text("completed\n")

            result = verify_run(
                run,
                mode="adakv",
                initial_profile_path=initial,
                expected_requests=1,
                source_trace_path=trace,
            )
            self.assertTrue(result["valid"], result["failures"])

    def test_verifier_rejects_traceback(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            self.write_metrics(run, hit_rate=0, hits=0, qttft=1)
            (run / "raw.json").write_text(
                '[{"metrics":{"qttft":0.01,"hit_tokens":0}}]\n'
            )
            (run / "run.log").write_text("Traceback (most recent call last)\n")
            initial = run / "profile.json"
            initial.write_text('{"a":{},"p":{}}')
            result = verify_run(
                run,
                mode="stale",
                initial_profile_path=initial,
                expected_requests=1,
            )
            self.assertFalse(result["valid"])
            self.assertIn("run log has traceback", result["failures"])


if __name__ == "__main__":
    unittest.main()
