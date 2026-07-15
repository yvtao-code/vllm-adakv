# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.wa_staleness.analyze_windows import (
    WindowConfig,
    build_window_manifests,
)


def _request(
    index: int,
    timestamp: float,
    *,
    turn: int = 1,
    parent: int | str = -1,
    workload: str = "chat",
) -> dict:
    return {
        "hash_ids": [index + 1],
        "timestamp": timestamp,
        "input_length": 128,
        "output_length": 8,
        "type": workload,
        "chat_id": str(index),
        "turn": turn,
        "parent_chat_id": str(parent) if parent != -1 else -1,
    }


def _write_trace(path: Path, records: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n")


class WindowManifestTests(unittest.TestCase):
    def test_fixed_windows_and_cold_start_exclusion(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            records = [
                _request(0, 0),
                _request(1, 100),
                _request(2, 3500),
                _request(3, 3600, turn=2, parent=2, workload="cross"),
                _request(4, 3610, workload="eval"),
                _request(5, 3620, turn=2, parent=4, workload="eval"),
                _request(6, 7200),
            ]
            trace = tmp_path / "trace.jsonl"
            _write_trace(trace, records)
            manifest = build_window_manifests(
                trace,
                tmp_path / "out",
                WindowConfig(
                    source_trace_block_size=16,
                    request_reconstruction_block_size=16,
                    profile_requests=2,
                    evaluation_requests=2,
                ),
            )
            self.assertEqual(
                [
                    request["request_id"]
                    for request in manifest["windows"]["profile_A"]["requests"]
                ],
                ["1", "2"],
            )
            self.assertEqual(
                [
                    request["request_id"]
                    for request in manifest["windows"]["evaluation_B"]["requests"]
                ],
                ["4", "5"],
            )
            cross = manifest["cross_boundary"]
            self.assertEqual(cross["candidate_requests"], 3)
            self.assertEqual(cross["accepted_requests"], 2)
            self.assertEqual(cross["excluded_cross_boundary_requests"], 1)
            self.assertEqual(cross["excluded_cross_boundary_sessions"], 1)
            self.assertTrue(cross["representativeness_limited"])
            self.assertEqual(
                manifest["windows"]["profile_B"]["request_manifest_sha256"],
                manifest["windows"]["evaluation_B"]["request_manifest_sha256"],
            )

    def test_midpoint_fallback_is_disabled_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            trace = tmp_path / "short.jsonl"
            _write_trace(trace, [_request(0, 0), _request(1, 100), _request(2, 200)])
            with self.assertRaisesRegex(ValueError, "midpoint fallback is disabled"):
                build_window_manifests(
                    trace,
                    tmp_path / "out",
                    WindowConfig(
                        source_trace_block_size=16,
                        request_reconstruction_block_size=16,
                        profile_requests=1,
                        evaluation_requests=1,
                    ),
                )
            manifest = build_window_manifests(
                trace,
                tmp_path / "fallback",
                WindowConfig(
                    source_trace_block_size=16,
                    request_reconstruction_block_size=16,
                    profile_requests=1,
                    evaluation_requests=1,
                    allow_midpoint_fallback=True,
                ),
            )
            self.assertEqual(
                manifest["selection"]["boundary_mode"],
                "explicit_midpoint_fallback",
            )

    def test_source_and_reconstruction_block_sizes_must_be_16_and_equal(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            trace = tmp_path / "trace.jsonl"
            _write_trace(trace, [_request(0, 0), _request(1, 7200)])
            with self.assertRaisesRegex(ValueError, "source_trace_block_size"):
                build_window_manifests(
                    trace,
                    tmp_path / "out",
                    WindowConfig(
                        source_trace_block_size=128,
                        request_reconstruction_block_size=128,
                        profile_requests=1,
                        evaluation_requests=1,
                    ),
                )
            with self.assertRaisesRegex(ValueError, "must equal"):
                build_window_manifests(
                    trace,
                    tmp_path / "mismatch",
                    WindowConfig(
                        source_trace_block_size=16,
                        request_reconstruction_block_size=128,
                        profile_requests=1,
                        evaluation_requests=1,
                    ),
                )

    def test_invalid_jsonl_is_not_silently_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            trace = tmp_path / "trace.jsonl"
            trace.write_text("{not-json}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid JSON"):
                build_window_manifests(
                    trace,
                    tmp_path / "out",
                    WindowConfig(
                        source_trace_block_size=16,
                        request_reconstruction_block_size=16,
                        profile_requests=1,
                        evaluation_requests=1,
                    ),
                )


if __name__ == "__main__":
    unittest.main()
