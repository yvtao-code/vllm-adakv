# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.wa_staleness.summarize_results import summarize_results


METHODS = ("LRU", "WA-Stale", "WA-Fresh")


def _slug(method: str) -> str:
    return method.lower().replace("-", "_")


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _event(event_type: str, *, delay=None, reuse_timestamp=None) -> dict:
    return {
        "event_type": event_type,
        "timestamp": reuse_timestamp if reuse_timestamp is not None else 100.0,
        "block_id": 1,
        "block_hash": "abcd",
        "workload": "chat_1",
        "last_accessed": 90.0,
        "eviction_timestamp": 100.0,
        "reuse_timestamp": reuse_timestamp,
        "reuse_delay_seconds": delay,
        "policy": "LRU",
        "experiment_id": "test",
    }


def _build_results(root: Path) -> None:
    _write(root / "experiment_run_status.json", {"valid": True})
    _write(
        root / "experiment_spec.json",
        {
            "profile_gate": {"profile_valid": True},
            "consistency_checks": {
                "all_methods_use_identical_evaluation_B": True,
                "profile_B_is_exact_evaluation_B": True,
                "block_size_semantic_pairs_consistent": True,
                "wa_stale_fresh_only_profile_diff": True,
            },
        },
    )
    _write(
        root / "cache_pressure_trials.json",
        {
            "selection_complete": True,
            "selection_valid": True,
            "wa_results_consulted": False,
            "selected_candidate": 512,
            "selected_num_gpu_blocks_override": 512,
        },
    )
    for method in METHODS:
        method_dir = root / "raw" / _slug(method)
        _write(
            method_dir / "method_config.json",
            {
                "method": method,
                "execution_config": {
                    "request_stream": {
                        "request_manifest_sha256": "same-evaluation-b"
                    },
                    "num_gpu_blocks_override": 512,
                },
            },
        )
        _write(method_dir / "request_consistency.json", {"valid": True})
        _write(
            method_dir / "worker_status.json",
            {
                "valid": True,
                "request_count": 2,
                "completed_request_count": 2,
                "failed_request_count": 0,
                "run_wall_time_seconds": 2.0,
                "evaluation_end_timestamp": 200.0,
            },
        )
        _write(
            method_dir / "metrics.json",
            {
                "all": {
                    "mean_qttft_ms": 10.0,
                    "p50_qttft_ms": 8.0,
                    "p95_qttft_ms": 15.0,
                    "p99_qttft_ms": 20.0,
                }
            },
        )
        _write(
            method_dir / "metrics-raw.json",
            [
                {"fixed_prompt_len": 100, "metrics": {"hit_tokens": 40}},
                {"fixed_prompt_len": 200, "metrics": {"hit_tokens": 50}},
            ],
        )
        events = [
            _event("eviction"),
            _event("eviction"),
            _event(
                "reuse_after_eviction", delay=5.0, reuse_timestamp=105.0
            ),
            _event(
                "reuse_after_eviction", delay=20.0, reuse_timestamp=120.0
            ),
        ]
        (method_dir / "evictions.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in events),
            encoding="utf-8",
        )


class ResultSummaryTests(unittest.TestCase):
    def test_unfinished_request_is_excluded_from_metric_aggregation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _build_results(root)
            worker_path = root / "raw/lru/worker_status.json"
            _write(
                worker_path,
                {
                    "valid": False,
                    "request_count": 2,
                    "completed_request_count": 1,
                    "failed_request_count": 1,
                    "failed_request_ids": ["unfinished"],
                    "unfinished_request_ids": ["unfinished"],
                    "run_wall_time_seconds": 2.0,
                    "evaluation_end_timestamp": 200.0,
                },
            )
            _write(
                root / "raw/lru/metrics-raw.json",
                [{"fixed_prompt_len": 100, "metrics": {"hit_tokens": 40}}],
            )
            result = summarize_results(root)
            lru = result["summary"]["methods"]["LRU"]
            self.assertEqual(lru["metrics"]["prompt_tokens"], 100)
            self.assertEqual(lru["metrics"]["cached_prompt_tokens"], 40)
            self.assertEqual(lru["metrics"]["throughput"], 0.5)
            self.assertFalse(result["validity"]["experiment_valid"])

    def test_summary_uses_documented_token_formula_and_reuse_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _build_results(root)
            result = summarize_results(root)
            lru = result["summary"]["methods"]["LRU"]
            metrics = lru["metrics"]
            self.assertEqual(metrics["prompt_tokens"], 300)
            self.assertEqual(metrics["cached_prompt_tokens"], 90)
            self.assertEqual(metrics["recomputed_prefill_tokens"], 210)
            self.assertEqual(metrics["token_cache_hit_rate"], 0.3)
            self.assertEqual(metrics["total_evictions"], 2)
            self.assertEqual(metrics["reused_within_10s"], 1)
            self.assertEqual(metrics["reused_within_30s"], 2)
            self.assertEqual(metrics["reused_within_60s"], 2)
            self.assertEqual(metrics["reused_before_evaluation_end"], 2)
            self.assertEqual(metrics["throughput"], 1.0)
            self.assertIsNone(metrics["block_cache_hit_rate"])
            self.assertFalse(
                lru["metric_availability"]["block_cache_hit_rate"][
                    "metric_available"
                ]
            )
            self.assertTrue(result["validity"]["experiment_valid"])
            with (root / "summary.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([row["method"] for row in rows], list(METHODS))

    def test_missing_cached_prompt_source_blocks_validity_without_guessing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _build_results(root)
            stale_raw = root / "raw/wa_stale/metrics-raw.json"
            raw = json.loads(stale_raw.read_text(encoding="utf-8"))
            raw[1]["metrics"] = {}
            _write(stale_raw, raw)
            result = summarize_results(root)
            stale = result["summary"]["methods"]["WA-Stale"]
            self.assertIsNone(stale["metrics"]["cached_prompt_tokens"])
            self.assertIsNone(stale["metrics"]["recomputed_prefill_tokens"])
            self.assertFalse(
                stale["metric_availability"]["cached_prompt_tokens"][
                    "metric_available"
                ]
            )
            self.assertFalse(result["validity"]["experiment_valid"])
            self.assertFalse(result["validity"]["go_no_go_allowed"])
            self.assertTrue(
                any(
                    "cached_prompt_tokens" in reason
                    for reason in result["validity"]["blocking_reasons"]
                )
            )


if __name__ == "__main__":
    unittest.main()
