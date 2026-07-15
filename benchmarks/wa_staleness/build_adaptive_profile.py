# SPDX-License-Identifier: Apache-2.0
"""Build a deterministic, causal offline AdaKV profile prototype."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.wa_staleness.adaptive_profile import (  # noqa: E402
    PROFILE_BLOCK_SIZE,
    REQUEST_RECONSTRUCTION_BLOCK_SIZE,
    RUNTIME_BLOCK_SIZE,
    SOURCE_TRACE_BLOCK_SIZE,
    adapt_profile,
    load_observations,
    normalize_checkpoints,
    resolve_alpha,
    validate_profile,
)
from benchmarks.wa_staleness.common import (  # noqa: E402
    canonical_sha256,
    dump_json,
    file_sha256,
)


def _load_profile(path: Path, name: str) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    validate_profile(value, name)
    return value


def _git_commit(repository_root: Path) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def build_adaptive_profile(
    initial_profile_path: Path,
    observations_path: Path,
    output_dir: Path,
    *,
    alpha: Optional[float] = None,
    half_life: Optional[float] = None,
    checkpoints: tuple[int, ...] = (0,),
    oracle_profile_path: Optional[Path] = None,
    git_commit: Optional[str] = None,
) -> dict[str, Any]:
    resolved_alpha, resolved_half_life = resolve_alpha(
        alpha=alpha, half_life=half_life
    )
    normalized_checkpoints = normalize_checkpoints(list(checkpoints))
    initial_profile = _load_profile(initial_profile_path, "initial_profile")
    parsed = load_observations(observations_path, initial_profile)
    adaptive, checkpoint_states = adapt_profile(
        initial_profile,
        parsed.accepted,
        alpha=resolved_alpha,
        checkpoints=normalized_checkpoints,
    )

    oracle: Optional[dict[str, Any]] = None
    if oracle_profile_path is not None:
        oracle_profile = _load_profile(oracle_profile_path, "oracle_profile")
        if set(oracle_profile["a"]) != set(initial_profile["a"]):
            raise ValueError("oracle and initial profile workload keys differ")
        oracle = {
            "path": str(oracle_profile_path.resolve()),
            "sha256": file_sha256(oracle_profile_path),
            "oracle_only": True,
            "oracle_used_for_updates": False,
            "mean_absolute_error": {
                section: sum(
                    abs(adaptive[section][key] - oracle_profile[section][key])
                    for key in adaptive[section]
                )
                / len(adaptive[section])
                for section in ("a", "p")
            },
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    adaptive_path = output_dir / "adaptive_profile.json"
    dump_json(adaptive_path, adaptive)
    checkpoint_outputs = []
    for checkpoint in normalized_checkpoints:
        checkpoint_path = checkpoint_dir / f"checkpoint_{checkpoint:06d}.json"
        dump_json(checkpoint_path, checkpoint_states[checkpoint])
        checkpoint_outputs.append(
            {
                "observation_count": checkpoint,
                "path": str(checkpoint_path.resolve()),
                "sha256": file_sha256(checkpoint_path),
            }
        )

    repository_root = Path(__file__).resolve().parents[2]
    manifest = {
        "schema_version": 1,
        "inputs": {
            "initial_profile": {
                "path": str(initial_profile_path.resolve()),
                "sha256": file_sha256(initial_profile_path),
                "canonical_sha256": canonical_sha256(initial_profile),
            },
            "observations": {
                "path": str(observations_path.resolve()),
                "sha256": file_sha256(observations_path),
                "schema": parsed.schema,
            },
        },
        "observation_count": len(parsed.accepted),
        "input_record_count": parsed.input_count,
        "accepted_count": len(parsed.accepted),
        "rejected_count": parsed.rejected_count,
        "alpha": resolved_alpha,
        "half_life": resolved_half_life,
        "checkpoints": list(normalized_checkpoints),
        "checkpoint_outputs": checkpoint_outputs,
        "block_size_semantics": {
            "source_trace_block_size": SOURCE_TRACE_BLOCK_SIZE,
            "request_reconstruction_block_size": (
                REQUEST_RECONSTRUCTION_BLOCK_SIZE
            ),
            "profile_block_size": PROFILE_BLOCK_SIZE,
            "runtime_block_size": RUNTIME_BLOCK_SIZE,
        },
        "profile_key_semantics": (
            "WA workload/type_turn key; values aggregate observations from "
            "128-token KV blocks"
        ),
        "observation_semantics": {
            "wa_profile_observation_v1": (
                "exact fields timestamp, workload, a, p, count; count applies "
                "the same causal EMA observation repeatedly"
            ),
            "kv_cache_diagnostics_v1": (
                "exact diagnostics schema; reuse_after_eviction supplies "
                "a=1/reuse_delay_seconds; eviction is rejected for updates; "
                "p is unchanged because diagnostics has no causal denominator"
            ),
        },
        "state_key_uses_block_id": False,
        "git_commit": git_commit or _git_commit(repository_root),
        "output": {
            "path": str(adaptive_path.resolve()),
            "sha256": file_sha256(adaptive_path),
            "canonical_sha256": canonical_sha256(adaptive),
        },
        "deterministic": True,
        "causal": True,
        "oracle_used_for_updates": False,
        "oracle": oracle,
    }
    dump_json(output_dir / "manifest.json", manifest)
    validity = {
        "schema_version": 1,
        "valid": True,
        "deterministic": True,
        "causal": True,
        "oracle_only": oracle is not None,
        "oracle_used_for_updates": False,
        "accepted_count": len(parsed.accepted),
        "rejected_count": parsed.rejected_count,
        "block_size_semantics_valid": (
            SOURCE_TRACE_BLOCK_SIZE == REQUEST_RECONSTRUCTION_BLOCK_SIZE == 16
            and PROFILE_BLOCK_SIZE == RUNTIME_BLOCK_SIZE == 128
        ),
        "blocking_reasons": [],
    }
    dump_json(output_dir / "validity.json", validity)
    return {
        "adaptive_profile": adaptive,
        "checkpoints": checkpoint_states,
        "manifest": manifest,
        "validity": validity,
    }


def _parse_checkpoints(value: str) -> tuple[int, ...]:
    if not value.strip():
        return ()
    try:
        return normalize_checkpoints(
            [int(item.strip()) for item in value.split(",")]
        )
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-profile", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    rate = parser.add_mutually_exclusive_group(required=True)
    rate.add_argument("--alpha", type=float)
    rate.add_argument("--half-life", type=float)
    parser.add_argument(
        "--checkpoints", type=_parse_checkpoints, default=(0,)
    )
    parser.add_argument("--oracle-profile", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        result = build_adaptive_profile(
            args.initial_profile,
            args.observations,
            args.output_dir,
            alpha=args.alpha,
            half_life=args.half_life,
            checkpoints=args.checkpoints,
            oracle_profile_path=args.oracle_profile,
        )
    except Exception as exc:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        dump_json(
            args.output_dir / "validity.json",
            {
                "schema_version": 1,
                "valid": False,
                "blocking_reasons": [f"{type(exc).__name__}: {exc}"],
            },
        )
        print(f"adaptive profile build failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    print(json.dumps(result["manifest"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
