# SPDX-License-Identifier: Apache-2.0
"""Optional, observation-only KV-cache eviction diagnostics."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

DIAGNOSTICS_ENABLED_ENV = "VLLM_KV_DIAGNOSTICS_ENABLED"
DIAGNOSTICS_PATH_ENV = "VLLM_KV_DIAGNOSTICS_PATH"
DIAGNOSTICS_EXPERIMENT_ID_ENV = "VLLM_KV_DIAGNOSTICS_EXPERIMENT_ID"
DIAGNOSTICS_POLICY_ENV = "VLLM_KV_DIAGNOSTICS_POLICY"

EVENT_FIELDS = (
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
)


@dataclass(frozen=True)
class _PendingEviction:
    block_id: int
    block_hash: str
    workload: str
    last_accessed: float
    eviction_timestamp: float
    policy: str
    experiment_id: str


def _env_enabled(value: Optional[str]) -> bool:
    return value is not None and value.strip().lower() in {"1", "true", "yes"}


def _serialize_hash(block_hash: Any) -> str:
    if isinstance(block_hash, bytes):
        return block_hash.hex()
    if isinstance(block_hash, int):
        return str(block_hash)
    return str(block_hash)


class KVCacheDiagnostics:
    """Append-only JSONL recorder that never selects or mutates a victim."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        path: Optional[Path] = None,
        policy: str = "unknown",
        experiment_id: str = "unspecified",
    ) -> None:
        self.enabled = enabled
        self.path = path
        self.policy = policy
        self.experiment_id = experiment_id
        self._pending: dict[str, list[_PendingEviction]] = {}
        self._lock = threading.Lock()
        if not enabled:
            return
        if path is None:
            raise ValueError(
                f"{DIAGNOSTICS_PATH_ENV} is required when diagnostics are enabled"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=True)

    @classmethod
    def from_env(cls, *, default_policy: str) -> "KVCacheDiagnostics":
        enabled = _env_enabled(os.environ.get(DIAGNOSTICS_ENABLED_ENV))
        if not enabled:
            return cls(enabled=False, policy=default_policy)
        raw_path = os.environ.get(DIAGNOSTICS_PATH_ENV)
        return cls(
            enabled=True,
            path=Path(raw_path) if raw_path else None,
            policy=os.environ.get(DIAGNOSTICS_POLICY_ENV, default_policy),
            experiment_id=os.environ.get(
                DIAGNOSTICS_EXPERIMENT_ID_ENV, "unspecified"
            ),
        )

    def _write(self, event: dict[str, Any]) -> None:
        if not self.enabled:
            return
        assert self.path is not None
        if tuple(event) != EVENT_FIELDS:
            raise ValueError("KV diagnostic event schema/order is invalid")
        encoded = json.dumps(event, separators=(",", ":"), sort_keys=False)
        with self.path.open("a", encoding="utf-8") as output:
            output.write(encoded + "\n")

    def record_eviction(
        self,
        *,
        block_id: int,
        block_hash: Any,
        workload: str,
        last_accessed: float,
        timestamp: Optional[float] = None,
    ) -> None:
        if not self.enabled:
            return
        eviction_timestamp = time.time() if timestamp is None else timestamp
        serialized_hash = _serialize_hash(block_hash)
        pending = _PendingEviction(
            block_id=block_id,
            block_hash=serialized_hash,
            workload=workload,
            last_accessed=last_accessed,
            eviction_timestamp=eviction_timestamp,
            policy=self.policy,
            experiment_id=self.experiment_id,
        )
        event = {
            "event_type": "eviction",
            "timestamp": eviction_timestamp,
            "block_id": block_id,
            "block_hash": serialized_hash,
            "workload": workload,
            "last_accessed": last_accessed,
            "eviction_timestamp": eviction_timestamp,
            "reuse_timestamp": None,
            "reuse_delay_seconds": None,
            "policy": self.policy,
            "experiment_id": self.experiment_id,
        }
        with self._lock:
            self._pending.setdefault(serialized_hash, []).append(pending)
            self._write(event)

    def record_hash_lookup(
        self, block_hash: Any, *, timestamp: Optional[float] = None
    ) -> None:
        """Record first reuse of every pending eviction for this exact hash."""
        if not self.enabled:
            return
        serialized_hash = _serialize_hash(block_hash)
        reuse_timestamp = time.time() if timestamp is None else timestamp
        with self._lock:
            pending_evictions = self._pending.pop(serialized_hash, [])
            for pending in pending_evictions:
                self._write(
                    {
                        "event_type": "reuse_after_eviction",
                        "timestamp": reuse_timestamp,
                        "block_id": pending.block_id,
                        "block_hash": pending.block_hash,
                        "workload": pending.workload,
                        "last_accessed": pending.last_accessed,
                        "eviction_timestamp": pending.eviction_timestamp,
                        "reuse_timestamp": reuse_timestamp,
                        "reuse_delay_seconds": (
                            reuse_timestamp - pending.eviction_timestamp
                        ),
                        "policy": pending.policy,
                        "experiment_id": pending.experiment_id,
                    }
                )
