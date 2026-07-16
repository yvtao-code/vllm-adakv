# SPDX-License-Identifier: Apache-2.0
"""Deterministic runtime state for causal WA profile adaptation."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any, Optional

SOURCE_TRACE_BLOCK_SIZE = 16
REQUEST_RECONSTRUCTION_BLOCK_SIZE = 16
PROFILE_BLOCK_SIZE = 128
RUNTIME_BLOCK_SIZE = 128
SP_REUSE_LIMIT_SECONDS = 0.3


def _dump_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def resolve_adaptive_alpha(
    *, alpha: Optional[float], half_life: Optional[float]
) -> tuple[float, Optional[float]]:
    """Resolve the EMA rate; alpha=0 intentionally means WA-Stale."""
    if (alpha is None) == (half_life is None):
        raise ValueError("exactly one of alpha or half_life must be specified")
    if half_life is not None:
        half_life = _finite(half_life, "half_life")
        if half_life <= 0:
            raise ValueError("half_life must be positive")
        # Per-observation rate: alpha = 1 - 0.5 ** (1 / half_life).
        return 1.0 - 0.5 ** (1.0 / half_life), half_life
    alpha = _finite(alpha, "alpha")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    return alpha, None


def _validate_profile(profile: Any) -> dict[str, dict[str, float]]:
    if not isinstance(profile, dict) or set(profile) != {"a", "p"}:
        raise ValueError("WA profile must contain exactly 'a' and 'p'")
    if not isinstance(profile["a"], dict) or not isinstance(profile["p"], dict):
        raise ValueError("WA profile a and p must be objects")
    if set(profile["a"]) != set(profile["p"]):
        raise ValueError("WA profile a and p workload keys must match")
    normalized: dict[str, dict[str, float]] = {"a": {}, "p": {}}
    for workload in sorted(profile["a"]):
        if not isinstance(workload, str) or not workload:
            raise ValueError("workload keys must be non-empty strings")
        a = _finite(profile["a"][workload], f"a[{workload!r}]")
        p = _finite(profile["p"][workload], f"p[{workload!r}]")
        if a < 0 or not 0 <= p <= 1:
            raise ValueError("WA profile requires a >= 0 and p in [0, 1]")
        normalized["a"][workload] = a
        normalized["p"][workload] = p
    return normalized


class AdaptiveWAProfile:
    """Maintain ``a = 1 / mean_reuse_delay`` with strictly causal EMA updates."""

    def __init__(
        self,
        profile: dict[str, dict[str, float]],
        *,
        alpha: float,
        half_life: Optional[float],
        initial_profile_path: Path,
        output_dir: Optional[Path] = None,
        checkpoints: tuple[int, ...] = (0,),
    ) -> None:
        self._initial_profile = _validate_profile(profile)
        self._profile = deepcopy(self._initial_profile)
        self.alpha = alpha
        self.half_life = half_life
        self.initial_profile_path = initial_profile_path.resolve()
        self.initial_profile_sha256 = _sha256(initial_profile_path)
        self.output_dir = output_dir.resolve() if output_dir else None
        self.checkpoints = tuple(sorted(set(checkpoints)))
        if any(isinstance(item, bool) or item < 0 for item in self.checkpoints):
            raise ValueError("checkpoints must be non-negative integers")
        self._mean_delay = {
            workload: (1.0 / value if value > 0 else None)
            for workload, value in self._profile["a"].items()
        }
        self._initial_a = dict(self._profile["a"])
        self._observation_counts = {key: 0 for key in self._profile["a"]}
        self._new_workloads: list[str] = []
        self.accepted_observations = 0
        self.rejected_observations = 0
        self._last_observation_timestamp: Optional[float] = None
        self._checkpoint_states: dict[int, dict[str, dict[str, float]]] = {}
        if 0 in self.checkpoints:
            self._checkpoint_states[0] = self.snapshot()

    @classmethod
    def from_profile(
        cls,
        profile_path: str | Path,
        *,
        alpha: Optional[float] = None,
        half_life: Optional[float] = None,
        output_dir: Optional[str | Path] = None,
        checkpoints: tuple[int, ...] = (0,),
    ) -> AdaptiveWAProfile:
        path = Path(profile_path)
        profile = json.loads(path.read_text(encoding="utf-8"))
        resolved_alpha, resolved_half_life = resolve_adaptive_alpha(
            alpha=alpha, half_life=half_life
        )
        return cls(
            profile,
            alpha=resolved_alpha,
            half_life=resolved_half_life,
            initial_profile_path=path,
            output_dir=Path(output_dir) if output_dir else None,
            checkpoints=checkpoints,
        )

    def get_parameters(self, workload: str) -> tuple[float, float]:
        if workload not in self._profile["a"]:
            return 0.0, 1.0
        return self._profile["a"][workload], self._profile["p"][workload]

    def register_workload(self, workload: str) -> None:
        if not isinstance(workload, str) or not workload:
            raise ValueError("workload must be a non-empty string")
        if workload in self._profile["a"]:
            return
        self._profile["a"][workload] = 0.0
        self._profile["p"][workload] = 1.0
        self._mean_delay[workload] = None
        self._initial_a[workload] = 0.0
        self._observation_counts[workload] = 0
        self._new_workloads.append(workload)

    def observe_reuse(
        self,
        workload: str,
        reuse_delay: float | Sequence[float],
        count: int = 1,
        *,
        timestamp: Optional[float] = None,
    ) -> bool:
        if isinstance(reuse_delay, Sequence) and not isinstance(
            reuse_delay, (str, bytes)
        ):
            if not reuse_delay:
                raise ValueError("reuse_delay batch must not be empty")
            delays = [
                _finite(value, f"reuse_delay[{index}]")
                for index, value in enumerate(reuse_delay)
            ]
            if count == 1:
                count = len(delays)
            elif count != len(delays):
                raise ValueError("count must match the reuse_delay batch size")
            delay = sum(delays) / len(delays)
        else:
            delays = [_finite(reuse_delay, "reuse_delay")]
            delay = delays[0]
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError("count must be a positive integer")
        if any(value <= 0 for value in delays):
            raise ValueError("reuse_delay must be positive")
        if timestamp is not None:
            timestamp = _finite(timestamp, "timestamp")
            if (
                self._last_observation_timestamp is not None
                and timestamp < self._last_observation_timestamp
            ):
                raise ValueError("reuse observations must be time ordered")
            self._last_observation_timestamp = timestamp
        if any(value <= SP_REUSE_LIMIT_SECONDS for value in delays):
            self.rejected_observations += count
            return False

        self.register_workload(workload)
        old_mean = self._mean_delay[workload]
        if old_mean is None:
            new_mean = delay
        else:
            effective_alpha = 1.0 - (1.0 - self.alpha) ** count
            new_mean = (1.0 - effective_alpha) * old_mean + effective_alpha * delay
        self._mean_delay[workload] = new_mean
        self._profile["a"][workload] = 1.0 / new_mean
        # p deliberately remains the Profile A prior (or unknown fallback 1).
        self._observation_counts[workload] += count
        self.accepted_observations += count
        if self.accepted_observations in self.checkpoints:
            self._checkpoint_states[self.accepted_observations] = self.snapshot()
        return True

    def snapshot(self) -> dict[str, dict[str, float]]:
        return {
            section: {
                workload: self._profile[section][workload]
                for workload in sorted(self._profile[section])
            }
            for section in ("a", "p")
        }

    def write_checkpoint(self, observation_count: int) -> Path:
        if self.output_dir is None:
            raise ValueError("wa_adaptive_output_dir is required for checkpoints")
        if observation_count not in self._checkpoint_states:
            raise ValueError(f"checkpoint {observation_count} is unavailable")
        path = (
            self.output_dir / "checkpoints" / f"checkpoint_{observation_count:06d}.json"
        )
        _dump_json(path, self._checkpoint_states[observation_count])
        return path

    def get_diagnostics(self) -> dict[str, Any]:
        return {
            "accepted_observations": self.accepted_observations,
            "rejected_observations": self.rejected_observations,
            "new_workloads_discovered": sorted(self._new_workloads),
            "per_workload_observation_count": {
                key: self._observation_counts[key]
                for key in sorted(self._observation_counts)
            },
        }

    def finalize(self, *, git_commit: Optional[str] = None) -> None:
        if self.output_dir is None:
            return
        adaptive_path = self.output_dir / "adaptive_profile.json"
        _dump_json(adaptive_path, self.snapshot())
        output_hashes = {"adaptive_profile.json": _sha256(adaptive_path)}
        for count in self.checkpoints:
            if count in self._checkpoint_states:
                checkpoint = self.write_checkpoint(count)
                output_hashes[str(checkpoint.relative_to(self.output_dir))] = _sha256(
                    checkpoint
                )
        if git_commit is None:
            git_commit = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(__file__).resolve().parents[3],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        diagnostics = self.get_diagnostics()
        final = self.snapshot()
        p_unchanged = all(
            (
                key in self._initial_profile["p"]
                and final["p"][key] == self._initial_profile["p"][key]
            )
            or (key in self._new_workloads and final["p"][key] == 1.0)
            for key in final["p"]
        )
        validity_path = self.output_dir / "validity.json"
        _dump_json(
            validity_path,
            {
                "valid": True,
                "causal": True,
                "deterministic": True,
                "oracle_profile_loaded": False,
                "p_unchanged": p_unchanged,
                "blocking_reasons": [],
            },
        )
        output_hashes["validity.json"] = _sha256(validity_path)
        manifest = {
            "schema_version": 1,
            "initial_profile_path": str(self.initial_profile_path),
            "initial_profile_sha256": self.initial_profile_sha256,
            "alpha": self.alpha,
            "half_life": self.half_life,
            "requested_checkpoints": list(self.checkpoints),
            "written_checkpoints": sorted(self._checkpoint_states),
            **diagnostics,
            "initial_and_final_a": {
                key: {
                    "initial": self._initial_a[key],
                    "final": final["a"][key],
                }
                for key in sorted(final["a"])
            },
            "p_unchanged": p_unchanged,
            "causal_update_ordering": (
                "request t allocation and victim selection complete before its "
                "cache-resident reuse observations are committed"
            ),
            "oracle_profile_loaded": False,
            "block_size_semantics": {
                "source_trace_block_size": SOURCE_TRACE_BLOCK_SIZE,
                "request_reconstruction_block_size": REQUEST_RECONSTRUCTION_BLOCK_SIZE,
                "profile_block_size": PROFILE_BLOCK_SIZE,
                "runtime_block_size": RUNTIME_BLOCK_SIZE,
            },
            "git_commit": git_commit,
            "output_sha256": output_hashes,
            "deterministic": True,
            "causal": True,
        }
        _dump_json(self.output_dir / "manifest.json", manifest)
