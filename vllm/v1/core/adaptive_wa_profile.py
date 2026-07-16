# SPDX-License-Identifier: Apache-2.0
"""Deterministic, strictly causal runtime adaptation for WA profiles."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from collections import defaultdict
from collections.abc import Hashable, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

SOURCE_TRACE_BLOCK_SIZE = 16
REQUEST_RECONSTRUCTION_BLOCK_SIZE = 16
PROFILE_BLOCK_SIZE = 128
RUNTIME_BLOCK_SIZE = 128
SP_REUSE_LIMIT_SECONDS = 0.3
DEFAULT_P_PRIOR_STRENGTH = 32.0
AdaptiveMode = Literal["a", "ap"]

_KNOWN_OUTPUT_FILES = (
    "adaptive_profile.json",
    "manifest.json",
    "validity.json",
    "workload_stats.json",
    "observations_summary.json",
)


def _canonical_json(value: Any) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def _atomic_dump_json(path: Path, value: Any) -> None:
    """Write deterministic JSON with fsync and atomic replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as file:
        file.write(_canonical_json(value))
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def file_sha256(path: Path) -> str:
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
    *, alpha: Optional[float], half_life: Optional[float], name: str = "alpha"
) -> tuple[float, Optional[float]]:
    """Resolve one EMA rate from exactly one of alpha or half-life."""
    if (alpha is None) == (half_life is None):
        raise ValueError(f"exactly one of {name} or {name}_half_life is required")
    if half_life is not None:
        half_life = _finite(half_life, f"{name}_half_life")
        if half_life <= 0:
            raise ValueError(f"{name}_half_life must be positive")
        return 1.0 - 0.5 ** (1.0 / half_life), half_life
    alpha = _finite(alpha, name)
    if not 0 <= alpha <= 1:
        raise ValueError(f"{name} must be in [0, 1]")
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
        if a < 0 or p < 0:
            raise ValueError("WA profile requires finite a >= 0 and p >= 0")
        normalized["a"][workload] = a
        normalized["p"][workload] = p
    return normalized


@dataclass
class WorkloadAdaptiveState:
    """Long-lived AdaKV state keyed only by WA ``type_turn`` workload."""

    initial_a: float
    initial_p: float
    mean_reuse_delay: Optional[float]
    a: float
    p: float
    p_hit_mass: float
    p_request_mass: float
    reuse_observation_count: int = 0
    request_observation_count: int = 0
    last_p_update_step: int = 0
    is_new_workload: bool = False


@dataclass
class PendingAdaptiveObservations:
    """Request-local observations that become visible only at commit."""

    request_id: str
    request_workload: str
    request_denominator_recorded: bool = False
    seen_logical_blocks: set[Hashable] = field(default_factory=set)
    reuse_delays_by_source_workload: dict[str, list[float]] = field(
        default_factory=lambda: defaultdict(list)
    )
    hit_count_by_source_workload: dict[str, int] = field(
        default_factory=lambda: defaultdict(int)
    )
    committed: bool = False


class AdaptiveWAProfile:
    """Online WA parameter provider with request-transactional causal updates."""

    def __init__(
        self,
        profile: dict[str, dict[str, float]],
        *,
        mode: AdaptiveMode,
        alpha_a: float,
        half_life_a: Optional[float],
        alpha_p: float,
        half_life_p: Optional[float],
        p_prior_strength: float,
        initial_profile_path: Path,
        output_dir: Optional[Path] = None,
        checkpoints: tuple[int, ...] = (0,),
        overwrite: bool = False,
        source_trace_sha256: Optional[str] = None,
    ) -> None:
        if mode not in ("a", "ap"):
            raise ValueError("adaptive mode must be 'a' or 'ap'")
        self.mode = mode
        self.alpha_a = _finite(alpha_a, "alpha_a")
        if not 0 <= self.alpha_a <= 1:
            raise ValueError("alpha_a must be in [0, 1]")
        self.half_life_a = half_life_a
        self.alpha_p = _finite(alpha_p, "alpha_p")
        if not 0 <= self.alpha_p <= 1:
            raise ValueError("alpha_p must be in [0, 1]")
        self.half_life_p = half_life_p
        self.p_prior_strength = _finite(p_prior_strength, "p_prior_strength")
        if self.p_prior_strength < 0:
            raise ValueError("p_prior_strength must be non-negative")

        self._initial_profile = _validate_profile(profile)
        self.initial_profile_path = initial_profile_path.resolve()
        self.initial_profile_sha256 = file_sha256(initial_profile_path)
        self.source_trace_sha256 = source_trace_sha256
        self.output_dir = output_dir.resolve() if output_dir else None
        self.overwrite = overwrite
        # Checkpoint 0 is a mandatory semantic proof that no future workload
        # or observation leaked into the Profile A prior.
        self.checkpoints = tuple(sorted({0, *checkpoints}))
        if any(
            isinstance(item, bool) or not isinstance(item, int) or item < 0
            for item in self.checkpoints
        ):
            raise ValueError("checkpoints must be non-negative integers")
        self._prepare_output_dir()

        self._states: dict[str, WorkloadAdaptiveState] = {}
        for workload in sorted(self._initial_profile["a"]):
            initial_a = self._initial_profile["a"][workload]
            initial_p = self._initial_profile["p"][workload]
            self._states[workload] = WorkloadAdaptiveState(
                initial_a=initial_a,
                initial_p=initial_p,
                mean_reuse_delay=(1.0 / initial_a if initial_a > 0 else None),
                a=initial_a,
                p=initial_p,
                p_hit_mass=initial_p * self.p_prior_strength,
                p_request_mass=self.p_prior_strength,
            )

        self._pending: dict[str, PendingAdaptiveObservations] = {}
        self._committed_request_ids: set[str] = set()
        self.committed_requests = 0
        self.accepted_a_observations = 0
        self.rejected_a_observations = 0
        self.accepted_p_hit_events = 0
        self.accepted_p_request_events = 0
        self.duplicate_events_suppressed = 0
        self._new_workloads: list[str] = []
        self._commit_summaries: list[dict[str, Any]] = []
        self._checkpoint_states: dict[int, dict[str, dict[str, float]]] = {}
        if 0 in self.checkpoints:
            self._checkpoint_states[0] = deepcopy(self._initial_profile)
        self._finalized = False
        self._incomplete_error: Optional[str] = None

    @classmethod
    def from_profile(
        cls,
        profile_path: str | Path,
        *,
        mode: AdaptiveMode = "a",
        alpha_a: Optional[float] = None,
        half_life_a: Optional[float] = None,
        alpha_p: Optional[float] = None,
        half_life_p: Optional[float] = None,
        p_prior_strength: float = DEFAULT_P_PRIOR_STRENGTH,
        output_dir: Optional[str | Path] = None,
        checkpoints: tuple[int, ...] = (0,),
        overwrite: bool = False,
        source_trace_sha256: Optional[str] = None,
        # Compatibility aliases for the completed AdaKV-a prototype.
        alpha: Optional[float] = None,
        half_life: Optional[float] = None,
    ) -> AdaptiveWAProfile:
        if alpha_a is None and half_life_a is None:
            alpha_a, half_life_a = alpha, half_life
        resolved_a, resolved_a_half_life = resolve_adaptive_alpha(
            alpha=alpha_a, half_life=half_life_a, name="alpha_a"
        )
        if mode == "a":
            if alpha_p is not None or half_life_p is not None:
                raise ValueError("AdaKV-a mode does not accept p update rates")
            resolved_p, resolved_p_half_life = 0.0, None
        else:
            resolved_p, resolved_p_half_life = resolve_adaptive_alpha(
                alpha=alpha_p, half_life=half_life_p, name="alpha_p"
            )
        path = Path(profile_path)
        profile = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            profile,
            mode=mode,
            alpha_a=resolved_a,
            half_life_a=resolved_a_half_life,
            alpha_p=resolved_p,
            half_life_p=resolved_p_half_life,
            p_prior_strength=p_prior_strength,
            initial_profile_path=path,
            output_dir=Path(output_dir) if output_dir else None,
            checkpoints=checkpoints,
            overwrite=overwrite,
            source_trace_sha256=source_trace_sha256,
        )

    def _prepare_output_dir(self) -> None:
        if self.output_dir is None:
            return
        if self.output_dir.exists() and any(self.output_dir.iterdir()):
            if not self.overwrite:
                raise ValueError(
                    "wa_adaptive_output_dir is non-empty; use "
                    "--wa-adaptive-overwrite to replace known AdaKV outputs"
                )
            for filename in _KNOWN_OUTPUT_FILES:
                path = self.output_dir / filename
                if path.is_file():
                    path.unlink()
                temporary = path.with_name(f".{path.name}.tmp")
                if temporary.is_file():
                    temporary.unlink()
            checkpoint_dir = self.output_dir / "checkpoints"
            if checkpoint_dir.is_dir():
                for path in checkpoint_dir.glob("checkpoint_*.json"):
                    path.unlink()
                for path in checkpoint_dir.glob(".checkpoint_*.json.tmp"):
                    path.unlink()
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _assert_mutable(self) -> None:
        if self._finalized:
            raise RuntimeError("adaptive profile is already finalized")

    def register_workload(self, workload: str) -> WorkloadAdaptiveState:
        """Register an unknown workload with the official WA fallback prior."""
        self._assert_mutable()
        if not isinstance(workload, str) or not workload:
            raise ValueError("workload must be a non-empty string")
        if workload not in self._states:
            self._states[workload] = WorkloadAdaptiveState(
                initial_a=0.0,
                initial_p=1.0,
                mean_reuse_delay=None,
                a=0.0,
                p=1.0,
                p_hit_mass=self.p_prior_strength,
                p_request_mass=self.p_prior_strength,
                is_new_workload=True,
            )
            self._new_workloads.append(workload)
        return self._states[workload]

    def get_parameters(self, workload: str) -> tuple[float, float]:
        state = self._states.get(workload)
        return (state.a, state.p) if state is not None else (0.0, 1.0)

    def begin_request(self, request_id: str, workload: str) -> bool:
        """Open one request-local transaction without changing parameters."""
        self._assert_mutable()
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a non-empty string")
        if not isinstance(workload, str) or not workload:
            raise ValueError("workload must be a non-empty string")
        if request_id in self._committed_request_ids:
            self.duplicate_events_suppressed += 1
            return False
        pending = self._pending.get(request_id)
        if pending is not None:
            if pending.request_workload != workload:
                raise ValueError("request workload changed before commit")
            return False
        self.register_workload(workload)
        self._pending[request_id] = PendingAdaptiveObservations(
            request_id=request_id, request_workload=workload
        )
        return True

    def record_reuse(
        self,
        request_id: str,
        logical_block: Hashable,
        source_workload: str,
        reuse_delay: float,
        *,
        source_request_id: Optional[str],
    ) -> bool:
        """Record one cache-resident logical-block hit in a pending request."""
        self._assert_mutable()
        pending = self._pending.get(request_id)
        if pending is None:
            if request_id in self._committed_request_ids:
                self.duplicate_events_suppressed += 1
                return False
            raise ValueError(f"request {request_id!r} has no pending transaction")
        if source_request_id == request_id:
            self.duplicate_events_suppressed += 1
            return False
        if logical_block in pending.seen_logical_blocks:
            self.duplicate_events_suppressed += 1
            return False
        delay = _finite(reuse_delay, "reuse_delay")
        if delay <= 0:
            raise ValueError("reuse_delay must be positive")
        pending.seen_logical_blocks.add(logical_block)
        if delay <= SP_REUSE_LIMIT_SECONDS:
            self.rejected_a_observations += 1
            return False
        self.register_workload(source_workload)
        pending.reuse_delays_by_source_workload[source_workload].append(delay)
        pending.hit_count_by_source_workload[source_workload] += 1
        return True

    def _update_a(self, workload: str, delays: Sequence[float]) -> None:
        state = self._states[workload]
        count = len(delays)
        self.accepted_a_observations += count
        state.reuse_observation_count += count
        if self.alpha_a == 0:
            return
        observed_mean = sum(delays) / count
        if state.mean_reuse_delay is None:
            state.mean_reuse_delay = observed_mean
        else:
            effective_alpha = 1.0 - (1.0 - self.alpha_a) ** count
            state.mean_reuse_delay = (
                1.0 - effective_alpha
            ) * state.mean_reuse_delay + effective_alpha * observed_mean
        state.a = 1.0 / state.mean_reuse_delay

    def _update_p(
        self,
        workload: str,
        *,
        current_step: int,
        request_increment: int,
        hit_increment: int,
    ) -> None:
        state = self._states[workload]
        if self.alpha_p == 0:
            return
        delta = current_step - state.last_p_update_step
        if delta < 0:
            raise RuntimeError("p update step moved backwards")
        decay = (1.0 - self.alpha_p) ** delta
        state.p_hit_mass *= decay
        state.p_request_mass *= decay
        state.p_hit_mass += hit_increment
        state.p_request_mass += request_increment
        state.p = (
            state.p_hit_mass / state.p_request_mass
            if state.p_request_mass > 0
            else state.initial_p
        )
        state.last_p_update_step = current_step

    def commit_request(self, request_id: str) -> bool:
        """Atomically expose one request's observations to future requests."""
        self._assert_mutable()
        if request_id in self._committed_request_ids:
            self.duplicate_events_suppressed += 1
            return False
        pending = self._pending.get(request_id)
        if pending is None:
            raise ValueError(f"request {request_id!r} has no pending transaction")
        if pending.committed:
            self.duplicate_events_suppressed += 1
            return False

        next_step = self.committed_requests + 1
        for workload in sorted(pending.reuse_delays_by_source_workload):
            self._update_a(workload, pending.reuse_delays_by_source_workload[workload])

        if self.mode == "ap":
            involved = set(pending.hit_count_by_source_workload)
            involved.add(pending.request_workload)
            for workload in sorted(involved):
                request_increment = int(workload == pending.request_workload)
                hit_increment = pending.hit_count_by_source_workload.get(workload, 0)
                self._update_p(
                    workload,
                    current_step=next_step,
                    request_increment=request_increment,
                    hit_increment=hit_increment,
                )
            pending.request_denominator_recorded = True
            self.accepted_p_request_events += 1
            self.accepted_p_hit_events += sum(
                pending.hit_count_by_source_workload.values()
            )

        request_state = self._states[pending.request_workload]
        request_state.request_observation_count += 1
        pending.committed = True
        self.committed_requests = next_step
        self._committed_request_ids.add(request_id)
        del self._pending[request_id]
        self._commit_summaries.append(
            {
                "step": next_step,
                "request_id": request_id,
                "request_workload": pending.request_workload,
                "request_denominator_recorded": (pending.request_denominator_recorded),
                "unique_logical_block_count": len(pending.seen_logical_blocks),
                "reuse_delays_by_source_workload": {
                    key: pending.reuse_delays_by_source_workload[key]
                    for key in sorted(pending.reuse_delays_by_source_workload)
                },
                "hit_count_by_source_workload": {
                    key: pending.hit_count_by_source_workload[key]
                    for key in sorted(pending.hit_count_by_source_workload)
                },
            }
        )
        if next_step in self.checkpoints:
            self._checkpoint_states[next_step] = self.snapshot()
        return True

    def discard_request(self, request_id: str) -> bool:
        """Remove an uncommitted transaction on cancellation/error."""
        pending = self._pending.pop(request_id, None)
        return pending is not None

    def _is_active(self, workload: str, state: WorkloadAdaptiveState) -> bool:
        if not state.is_new_workload:
            return True
        if self.mode == "ap":
            return state.request_observation_count > 0
        return state.reuse_observation_count > 0

    def snapshot(self) -> dict[str, dict[str, float]]:
        active = [
            workload
            for workload, state in self._states.items()
            if self._is_active(workload, state)
        ]
        return {
            "a": {key: self._states[key].a for key in sorted(active)},
            "p": {key: self._states[key].p for key in sorted(active)},
        }

    def get_diagnostics(self) -> dict[str, Any]:
        return {
            "committed_requests": self.committed_requests,
            "accepted_a_observations": self.accepted_a_observations,
            "rejected_a_observations": self.rejected_a_observations,
            "accepted_p_hit_events": self.accepted_p_hit_events,
            "accepted_p_request_events": self.accepted_p_request_events,
            "duplicate_events_suppressed": self.duplicate_events_suppressed,
            "new_workloads_discovered": sorted(self._new_workloads),
            "pending_request_count": len(self._pending),
        }

    def write_checkpoint(self, committed_requests: int) -> Path:
        if self.output_dir is None:
            raise ValueError("wa_adaptive_output_dir is required for checkpoints")
        if committed_requests not in self._checkpoint_states:
            raise ValueError(f"checkpoint {committed_requests} is unavailable")
        path = (
            self.output_dir
            / "checkpoints"
            / f"checkpoint_{committed_requests:06d}.json"
        )
        _atomic_dump_json(path, self._checkpoint_states[committed_requests])
        return path

    def mark_incomplete(self, error: BaseException | str) -> None:
        """Write only an explicit incomplete validity file after failure."""
        if self._finalized:
            return
        message = str(error)
        self._incomplete_error = message
        if self.output_dir is None:
            return
        _atomic_dump_json(
            self.output_dir / "validity.json",
            {
                "valid": False,
                "status": "incomplete",
                "causal": True,
                "profile_B_loaded": False,
                "oracle_profile_loaded": False,
                "blocking_reasons": [message],
            },
        )

    def finalize(self, *, git_commit: Optional[str] = None) -> None:
        """Atomically write all final outputs; repeated calls are no-ops."""
        if self._finalized:
            return
        if self.output_dir is None:
            self._finalized = True
            return
        if self._incomplete_error is not None:
            self.mark_incomplete(self._incomplete_error)
            self._finalized = True
            return
        if self._pending:
            error = RuntimeError("cannot finalize with uncommitted requests")
            self.mark_incomplete(error)
            raise error

        adaptive_path = self.output_dir / "adaptive_profile.json"
        workload_stats_path = self.output_dir / "workload_stats.json"
        observations_path = self.output_dir / "observations_summary.json"
        validity_path = self.output_dir / "validity.json"
        _atomic_dump_json(adaptive_path, self.snapshot())
        _atomic_dump_json(
            workload_stats_path,
            {key: asdict(self._states[key]) for key in sorted(self._states)},
        )
        _atomic_dump_json(
            observations_path,
            {
                **self.get_diagnostics(),
                "commits": self._commit_summaries,
            },
        )
        output_hashes = {
            "adaptive_profile.json": file_sha256(adaptive_path),
            "workload_stats.json": file_sha256(workload_stats_path),
            "observations_summary.json": file_sha256(observations_path),
        }
        for count in self.checkpoints:
            if count in self._checkpoint_states:
                checkpoint = self.write_checkpoint(count)
                output_hashes[str(checkpoint.relative_to(self.output_dir))] = (
                    file_sha256(checkpoint)
                )

        _atomic_dump_json(
            validity_path,
            {
                "valid": True,
                "status": "complete",
                "causal": True,
                "deterministic": True,
                "profile_B_loaded": False,
                "oracle_profile_loaded": False,
                "pending_request_count": 0,
                "blocking_reasons": [],
            },
        )
        output_hashes["validity.json"] = file_sha256(validity_path)
        if git_commit is None:
            git_commit = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(__file__).resolve().parents[3],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        diagnostics = self.get_diagnostics()
        manifest = {
            "schema_version": 2,
            "method_name": "AdaKV-a" if self.mode == "a" else "AdaKV",
            "adaptive_mode": self.mode,
            "initial_profile_path": str(self.initial_profile_path),
            "initial_profile_sha256": self.initial_profile_sha256,
            "source_trace_sha256": self.source_trace_sha256,
            "alpha_a": self.alpha_a,
            "half_life_a": self.half_life_a,
            "alpha_p": self.alpha_p,
            "half_life_p": self.half_life_p,
            "a_half_life_unit": "accepted cache-resident reuse observations",
            "p_half_life_unit": "committed request steps",
            "p_prior_strength": self.p_prior_strength,
            **diagnostics,
            "per_workload_request_count": {
                key: self._states[key].request_observation_count
                for key in sorted(self._states)
            },
            "per_workload_reuse_count": {
                key: self._states[key].reuse_observation_count
                for key in sorted(self._states)
            },
            "initial_a": {
                key: self._states[key].initial_a for key in sorted(self._states)
            },
            "final_a": {key: self._states[key].a for key in sorted(self._states)},
            "initial_p": {
                key: self._states[key].initial_p for key in sorted(self._states)
            },
            "final_p": {key: self._states[key].p for key in sorted(self._states)},
            "requested_checkpoints": list(self.checkpoints),
            "written_checkpoints": sorted(self._checkpoint_states),
            "checkpoint_unit": "committed requests",
            "causal_commit_ordering": (
                "request t cache lookup, allocation, and victim selection use "
                "state from requests < t; t observations commit afterward"
            ),
            "profile_B_loaded": False,
            "oracle_profile_loaded": False,
            "block_size_semantics": {
                "source_trace_block_size": SOURCE_TRACE_BLOCK_SIZE,
                "request_reconstruction_block_size": (
                    REQUEST_RECONSTRUCTION_BLOCK_SIZE
                ),
                "profile_block_size": PROFILE_BLOCK_SIZE,
                "runtime_block_size": RUNTIME_BLOCK_SIZE,
            },
            "git_commit": git_commit,
            "output_sha256": output_hashes,
            "deterministic": True,
            "causal": True,
            "atomic_writes": True,
            "finalize_idempotent": True,
        }
        _atomic_dump_json(self.output_dir / "manifest.json", manifest)
        self._finalized = True

    def flush(self, *, git_commit: Optional[str] = None) -> None:
        """Explicit idempotent alias for :meth:`finalize`."""
        self.finalize(git_commit=git_commit)
