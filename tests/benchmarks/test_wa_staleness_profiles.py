# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest

from benchmarks.wa_staleness.build_profile import (
    characterize_profile_events,
    validate_profile_payload,
)


def _manifest(timestamps: list[float]) -> list[dict]:
    return [
        {"request_id": str(index), "timestamp": timestamp}
        for index, timestamp in enumerate(timestamps)
    ]


class ProfileCharacterizationTests(unittest.TestCase):
    def test_valid_profile_event_characterization(self):
        result = characterize_profile_events(
            _manifest([0.0, 1.0]),
            processed_events=4,
            source_trace_block_size=16,
            request_reconstruction_block_size=16,
            profiler_block_size=128,
            runtime_block_size=128,
            get_hashs_default_block_size=128,
        )
        self.assertEqual(result["profile_input_requests"], 2)
        self.assertEqual(result["profile_expected_events"], 4)
        self.assertEqual(result["profile_unique_event_timestamps"], 4)
        self.assertEqual(result["profile_timestamp_collision_count"], 0)
        self.assertEqual(result["profile_processed_events"], 4)
        self.assertEqual(result["profile_dropped_or_overwritten_events"], 0)
        self.assertEqual(result["profile_block_size"], 128)
        self.assertEqual(result["profile_source_trace_block_size"], 16)
        self.assertEqual(result["profile_request_reconstruction_block_size"], 16)
        self.assertEqual(result["profile_runtime_block_size"], 128)
        semantics = result["profile_block_size_semantics"]
        self.assertEqual(semantics["trace_hash_granularity_tokens"], 16)
        self.assertEqual(semantics["profile_kv_block_tokens"], 128)
        self.assertFalse(semantics["trace_hash_ids_reinterpreted"])
        self.assertTrue(result["profile_valid"])
        self.assertFalse(result["profile_ttft_semantics"]["semantics_consistent"])

    def test_timestamp_collision_invalidates_profile(self):
        # Request 1 arrives exactly when request 0's baseline +2000 prefill event
        # is scheduled, so SortedDict can retain only one of the two events.
        result = characterize_profile_events(
            _manifest([0.0, 2000.0]),
            processed_events=3,
            source_trace_block_size=16,
            request_reconstruction_block_size=16,
            profiler_block_size=128,
            runtime_block_size=128,
            get_hashs_default_block_size=128,
        )
        self.assertEqual(result["profile_timestamp_collision_count"], 1)
        self.assertEqual(result["profile_dropped_or_overwritten_events"], 1)
        self.assertFalse(result["profile_valid"])

    def test_processed_event_mismatch_invalidates_profile(self):
        result = characterize_profile_events(
            _manifest([0.0, 1.0]),
            processed_events=2,
            source_trace_block_size=16,
            request_reconstruction_block_size=16,
            profiler_block_size=128,
            runtime_block_size=128,
            get_hashs_default_block_size=128,
        )
        self.assertFalse(result["profile_valid"])
        self.assertIn(
            "processed profile events differ from expected events",
            result["blocking_reasons"],
        )

    def test_profiler_block_size_is_mandatory_128(self):
        with self.assertRaisesRegex(ValueError, "profiler_block_size"):
            characterize_profile_events(
                _manifest([0.0]),
                processed_events=2,
                source_trace_block_size=16,
                request_reconstruction_block_size=16,
                profiler_block_size=16,
                runtime_block_size=128,
                get_hashs_default_block_size=128,
            )

    def test_profile_payload_validation(self):
        validate_profile_payload({"a": {"chat_1": 0.5}, "p": {"chat_1": 0.25}})
        validate_profile_payload({"a": {"chat_1": 0.5}, "p": {"chat_1": 2.0}})
        with self.assertRaisesRegex(ValueError, "workload keys differ"):
            validate_profile_payload({"a": {"chat_1": 0.5}, "p": {}})
        with self.assertRaisesRegex(ValueError, "non-negative"):
            validate_profile_payload({"a": {"chat_1": 0.5}, "p": {"chat_1": -1}})


if __name__ == "__main__":
    unittest.main()
