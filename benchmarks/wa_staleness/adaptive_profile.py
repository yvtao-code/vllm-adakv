# SPDX-License-Identifier: Apache-2.0
"""Deterministic, causal offline adaptation of WA workload profiles."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from benchmarks.wa_staleness.build_profile import validate_profile_payload
from benchmarks.wa_staleness.common import load_json_or_jsonl

SOURCE_TRACE_BLOCK_SIZE = 16
REQUEST_RECONSTRUCTION_BLOCK_SIZE = 16
PROFILE_BLOCK_SIZE = 128
RUNTIME_BLOCK_SIZE = 128

DIAGNOSTIC_FIELDS = {
    "event_type",
    "timestamp",
    "block_id",
    "block_hash",
    "workload",
    "last_accessed",
    "eviction_timestamp",
    "reuse_timestamp",
    "reuse_delay_seconds",
    "policy",
    "experiment_id",
}
OBSERVATION_FIELDS = {"timestamp", "workload", "a", "p", "count"}


@dataclass(frozen=True)
class AdaptiveObservation:
    timestamp: float
    workload: str
    a: Optional[float]
    p: Optional[float]
    count: int
    source: str


@dataclass(frozen=True)
class ParsedObservations:
    accepted: tuple[AdaptiveObservation, ...]
    input_count: int
    rejected_count: int
    schema: str


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def validate_profile(profile: dict[str, Any], name: str = "profile") -> None:
    validate_profile_payload(profile)
    for section in ("a", "p"):
        for workload, value in profile[section].items():
            if not isinstance(workload, str) or not workload:
                raise ValueError(f"{name}.{section} contains an invalid workload key")
            _finite_number(value, f"{name}.{section}[{workload!r}]")


def resolve_alpha(
    *, alpha: Optional[float] = None, half_life: Optional[float] = None
) -> tuple[float, Optional[float]]:
    if (alpha is None) == (half_life is None):
        raise ValueError("exactly one of alpha or half_life must be specified")
    if half_life is not None:
        resolved_half_life = _finite_number(half_life, "half_life")
        if resolved_half_life <= 0:
            raise ValueError("half_life must be positive")
        # One observation contributes this fraction of new information:
        # alpha = 1 - 0.5 ** (1 / half_life)
        return 1.0 - 0.5 ** (1.0 / resolved_half_life), resolved_half_life
    resolved_alpha = _finite_number(alpha, "alpha")
    if not 0 <= resolved_alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    return resolved_alpha, None


def normalize_checkpoints(checkpoints: list[int]) -> tuple[int, ...]:
    if any(
        isinstance(checkpoint, bool)
        or not isinstance(checkpoint, int)
        or checkpoint < 0
        for checkpoint in checkpoints
    ):
        raise ValueError("checkpoints must be non-negative integers")
    return tuple(sorted(set(checkpoints)))


def _validate_workload(workload: Any, profile_keys: set[str]) -> str:
    if not isinstance(workload, str) or not workload:
        raise ValueError("workload must be a non-empty string")
    return workload


def _parse_direct_observation(
    record: dict[str, Any], profile_keys: set[str]
) -> AdaptiveObservation:
    if set(record) != OBSERVATION_FIELDS:
        raise ValueError(
            "observation schema must contain exactly timestamp, workload, a, p, count"
        )
    timestamp = _finite_number(record["timestamp"], "timestamp")
    workload = _validate_workload(record["workload"], profile_keys)
    a = _finite_number(record["a"], "a")
    p = _finite_number(record["p"], "p")
    count = record["count"]
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("count must be a positive integer")
    if a <= 0:
        raise ValueError("observed a must be positive")
    if not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1]")
    return AdaptiveObservation(timestamp, workload, a, p, count, "observation")


def _parse_diagnostic_record(
    record: dict[str, Any], profile_keys: set[str]
) -> Optional[AdaptiveObservation]:
    if set(record) != DIAGNOSTIC_FIELDS:
        raise ValueError("diagnostics record does not match the exact JSONL schema")
    timestamp = _finite_number(record["timestamp"], "timestamp")
    _validate_workload(record["workload"], profile_keys)
    if isinstance(record["block_id"], bool) or not isinstance(record["block_id"], int):
        raise ValueError("block_id must be an integer")
    if not isinstance(record["block_hash"], str) or not record["block_hash"]:
        raise ValueError("block_hash must be a non-empty string")
    _finite_number(record["last_accessed"], "last_accessed")
    eviction_timestamp = _finite_number(
        record["eviction_timestamp"], "eviction_timestamp"
    )
    if not isinstance(record["policy"], str) or not isinstance(
        record["experiment_id"], str
    ):
        raise ValueError("policy and experiment_id must be strings")

    event_type = record["event_type"]
    if event_type == "eviction":
        if timestamp != eviction_timestamp:
            raise ValueError("eviction timestamp fields differ")
        if (
            record["reuse_timestamp"] is not None
            or record["reuse_delay_seconds"] is not None
        ):
            raise ValueError("eviction must not contain reuse values")
        return None
    if event_type != "reuse_after_eviction":
        raise ValueError(f"unsupported diagnostics event_type: {event_type!r}")
    reuse_timestamp = _finite_number(record["reuse_timestamp"], "reuse_timestamp")
    reuse_delay = _finite_number(record["reuse_delay_seconds"], "reuse_delay_seconds")
    if reuse_delay <= 0:
        raise ValueError("reuse_delay_seconds must be positive")
    if timestamp != reuse_timestamp:
        raise ValueError("reuse timestamp fields differ")
    if not math.isclose(
        reuse_timestamp - eviction_timestamp,
        reuse_delay,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ValueError("reuse_delay_seconds does not match its timestamps")
    # reuse_after_eviction remains diagnostics-only. AdaKV-a is trained only
    # from cache-resident hits captured before last_accessed is overwritten.
    return None


def parse_observation_records(
    records: list[dict[str, Any]], initial_profile: dict[str, Any]
) -> ParsedObservations:
    validate_profile(initial_profile, "initial_profile")
    profile_keys = set(initial_profile["a"])
    if not records:
        return ParsedObservations((), 0, 0, "empty")
    first_fields = set(records[0])
    if first_fields == OBSERVATION_FIELDS:
        schema = "wa_profile_observation_v1"
        parser = _parse_direct_observation
    elif first_fields == DIAGNOSTIC_FIELDS:
        schema = "kv_cache_diagnostics_v1"
        parser = _parse_diagnostic_record
    else:
        raise ValueError("unrecognized observation schema")

    accepted: list[AdaptiveObservation] = []
    rejected = 0
    previous_timestamp: Optional[float] = None
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"observation {index} must be an object")
        if set(record) != first_fields:
            raise ValueError("mixed observation schemas are not allowed")
        parsed = parser(record, profile_keys)
        timestamp = _finite_number(record["timestamp"], "timestamp")
        if previous_timestamp is not None and timestamp < previous_timestamp:
            raise ValueError(
                f"observation timestamps are out of order at index {index}"
            )
        previous_timestamp = timestamp
        if parsed is None:
            rejected += 1
        else:
            accepted.append(parsed)
    return ParsedObservations(tuple(accepted), len(records), rejected, schema)


def load_observations(
    path: Path, initial_profile: dict[str, Any]
) -> ParsedObservations:
    return parse_observation_records(load_json_or_jsonl(path), initial_profile)


class CausalEMAProfile:
    """Update a WA profile using only each observation available so far."""

    def __init__(self, initial_profile: dict[str, Any], alpha: float) -> None:
        validate_profile(initial_profile, "initial_profile")
        self.alpha, _ = resolve_alpha(alpha=alpha)
        self._state = copy.deepcopy(initial_profile)
        self._mean_delay = {
            workload: (1.0 / value if value > 0 else None)
            for workload, value in self._state["a"].items()
        }
        self.observation_count = 0

    def snapshot(self) -> dict[str, dict[str, float]]:
        return {
            section: {
                key: self._state[section][key] for key in sorted(self._state[section])
            }
            for section in ("a", "p")
        }

    def update(self, observation: AdaptiveObservation) -> None:
        if observation.workload not in self._state["a"]:
            self._state["a"][observation.workload] = 0.0
            self._state["p"][observation.workload] = 1.0
            self._mean_delay[observation.workload] = None
        effective_alpha = 1.0 - (1.0 - self.alpha) ** observation.count
        if observation.a is not None:
            observed_mean_delay = 1.0 / observation.a
            previous_mean_delay = self._mean_delay[observation.workload]
            if previous_mean_delay is None:
                mean_delay = observed_mean_delay
            else:
                mean_delay = (
                    1.0 - effective_alpha
                ) * previous_mean_delay + effective_alpha * observed_mean_delay
            self._mean_delay[observation.workload] = mean_delay
            self._state["a"][observation.workload] = 1.0 / mean_delay
        # AdaKV-a deliberately preserves Profile A p (unknown fallback p=1).
        self.observation_count += 1


def adapt_profile(
    initial_profile: dict[str, Any],
    observations: tuple[AdaptiveObservation, ...],
    *,
    alpha: float,
    checkpoints: tuple[int, ...],
) -> tuple[dict[str, dict[str, float]], dict[int, dict[str, dict[str, float]]]]:
    normalized = normalize_checkpoints(list(checkpoints))
    if normalized and normalized[-1] > len(observations):
        raise ValueError("checkpoint exceeds the accepted observation count")
    updater = CausalEMAProfile(initial_profile, alpha)
    states: dict[int, dict[str, dict[str, float]]] = {}
    if 0 in normalized:
        states[0] = updater.snapshot()
    for observation in observations:
        updater.update(observation)
        if updater.observation_count in normalized:
            states[updater.observation_count] = updater.snapshot()
    return updater.snapshot(), states
