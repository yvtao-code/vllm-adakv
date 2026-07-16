# SPDX-License-Identifier: Apache-2.0
"""Validate one completed WA/AdaKV benchmark run without loading vLLM."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

ADAPTIVE_MODES = {"adakv-a", "adakv", "adaptive-zero"}
REQUIRED_ADAPTIVE_FILES = (
    "adaptive_profile.json",
    "manifest.json",
    "validity.json",
    "workload_stats.json",
    "observations_summary.json",
    "checkpoints/checkpoint_000000.json",
)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-12)


def _diagnostic_signature(path: Path) -> list[tuple[Any, ...]]:
    if not path.exists():
        return []
    result = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        result.append(
            (
                event.get("event_type"),
                event.get("block_id"),
                event.get("block_hash"),
                event.get("workload"),
            )
        )
    return result


def _replay_a(manifest: dict, observations: dict) -> dict[str, float]:
    means = {
        key: (1.0 / value if value > 0 else None)
        for key, value in manifest["initial_a"].items()
    }
    alpha = manifest["alpha_a"]
    for commit in observations["commits"]:
        for workload, delays in commit["reuse_delays_by_source_workload"].items():
            if any(
                not isinstance(delay, (int, float))
                or not math.isfinite(delay)
                or delay <= 0.3
                for delay in delays
            ):
                raise ValueError("reuse delays must all be finite and > 0.3")
            means.setdefault(workload, None)
            if alpha == 0:
                continue
            observed = sum(delays) / len(delays)
            if means[workload] is None:
                means[workload] = observed
            else:
                effective = 1 - (1 - alpha) ** len(delays)
                means[workload] = (1 - effective) * means[
                    workload
                ] + effective * observed
    return {
        key: (1.0 / value if value is not None else 0.0) for key, value in means.items()
    }


def _replay_p(manifest: dict, observations: dict) -> dict[str, dict[str, float]]:
    kappa = manifest["p_prior_strength"]
    state = {
        key: {
            "hit": value * kappa,
            "request": kappa,
            "p": value,
            "last": 0,
            "initial": value,
        }
        for key, value in manifest["initial_p"].items()
    }
    alpha = manifest["alpha_p"]
    for commit in observations["commits"]:
        step = commit["step"]
        request_workload = commit["request_workload"]
        hits = commit["hit_count_by_source_workload"]
        involved = set(hits) | {request_workload}
        for workload in involved:
            item = state.setdefault(
                workload,
                {
                    "hit": kappa,
                    "request": kappa,
                    "p": 1.0,
                    "last": 0,
                    "initial": 1.0,
                },
            )
            if alpha == 0:
                continue
            decay = (1 - alpha) ** (step - item["last"])
            item["hit"] *= decay
            item["request"] *= decay
            item["hit"] += hits.get(workload, 0)
            item["request"] += int(workload == request_workload)
            item["p"] = (
                item["hit"] / item["request"]
                if item["request"] > 0
                else item["initial"]
            )
            item["last"] = step
    return state


def verify_run(
    run_dir: Path,
    *,
    mode: str,
    initial_profile_path: Path,
    expected_requests: int,
    source_trace_path: Path | None = None,
    stale_run_dir: Path | None = None,
) -> dict[str, Any]:
    failures: list[str] = []

    def require(condition: bool, message: str) -> None:
        if not condition:
            failures.append(message)

    metrics_path = run_dir / "metrics.json"
    raw_path = run_dir / "raw.json"
    log_path = run_dir / "run.log"
    for path in (metrics_path, raw_path, log_path):
        require(path.is_file(), f"missing {path.name}")
    if failures:
        return {"valid": False, "failures": failures}

    metrics = _load_json(metrics_path)
    raw = _load_json(raw_path)
    log = log_path.read_text(encoding="utf-8", errors="replace")
    require("Traceback (most recent call last)" not in log, "run log has traceback")
    all_metrics = metrics.get("all", {})
    require(
        all_metrics.get("total_requests") == expected_requests,
        "metrics total_requests mismatch",
    )
    require(len(raw) == expected_requests, "raw request count mismatch")
    require(all_metrics.get("total_input_tokens", 0) > 0, "invalid input tokens")
    require(all_metrics.get("total_output_tokens", 0) >= 0, "invalid output tokens")
    for index, request in enumerate(raw):
        request_metrics = request.get("metrics") if isinstance(request, dict) else None
        require(isinstance(request_metrics, dict), f"request {index} has no metrics")
        if isinstance(request_metrics, dict):
            for field in ("qttft", "hit_tokens"):
                value = request_metrics.get(field)
                require(
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(value),
                    f"request {index} has invalid {field}",
                )

    if mode in ADAPTIVE_MODES:
        adaptive_dir = run_dir / "adaptive"
        for relative in REQUIRED_ADAPTIVE_FILES:
            require((adaptive_dir / relative).is_file(), f"missing adaptive/{relative}")
        if not failures:
            manifest = _load_json(adaptive_dir / "manifest.json")
            validity = _load_json(adaptive_dir / "validity.json")
            profile = _load_json(adaptive_dir / "adaptive_profile.json")
            checkpoint_zero = _load_json(
                adaptive_dir / "checkpoints/checkpoint_000000.json"
            )
            initial_profile = _load_json(initial_profile_path)
            workload_stats = _load_json(adaptive_dir / "workload_stats.json")
            observations = _load_json(adaptive_dir / "observations_summary.json")
            require(validity.get("valid") is True, "adaptive validity is not true")
            require(
                manifest.get("initial_profile_sha256") == _sha256(initial_profile_path),
                "initial profile SHA256 mismatch",
            )
            if source_trace_path is not None:
                require(
                    manifest.get("source_trace_sha256") == _sha256(source_trace_path),
                    "source trace SHA256 mismatch",
                )
            require(
                checkpoint_zero == initial_profile,
                "checkpoint 0 differs from Profile A",
            )
            require(not manifest.get("profile_B_loaded"), "Profile B was loaded")
            require(
                not manifest.get("oracle_profile_loaded"), "oracle profile was loaded"
            )
            require(
                manifest.get("finalize_idempotent") is True, "finalize marker missing"
            )
            require(
                observations.get("committed_requests") == expected_requests,
                "committed request count mismatch",
            )
            require(
                observations.get("duplicate_events_suppressed")
                == manifest.get("duplicate_events_suppressed"),
                "duplicate suppression count is inconsistent",
            )
            require(
                isinstance(manifest.get("duplicate_events_suppressed"), int)
                and manifest["duplicate_events_suppressed"] >= 0,
                "duplicate suppression count is invalid",
            )
            commits = observations.get("commits", [])
            request_ids = [commit["request_id"] for commit in commits]
            require(
                len(request_ids) == len(set(request_ids)), "duplicate request commit"
            )
            require(
                [commit["step"] for commit in commits]
                == list(range(1, len(commits) + 1)),
                "committed request steps are not contiguous",
            )
            for commit in commits:
                hit_count = sum(commit["hit_count_by_source_workload"].values())
                require(
                    hit_count <= commit["unique_logical_block_count"],
                    "request/logical-block reuse was counted more than once",
                )
                if manifest["adaptive_mode"] == "ap":
                    require(
                        commit["request_denominator_recorded"] is True,
                        "request denominator missing",
                    )
            require(
                sum(manifest["per_workload_request_count"].values())
                == expected_requests,
                "per-workload request counts do not sum to committed requests",
            )
            require(
                sum(manifest["per_workload_reuse_count"].values())
                == manifest["accepted_a_observations"],
                "per-workload reuse counts do not match accepted a observations",
            )
            committed_hits = sum(
                sum(commit["hit_count_by_source_workload"].values())
                for commit in commits
            )
            expected_p_hits = committed_hits if manifest["adaptive_mode"] == "ap" else 0
            require(
                expected_p_hits == manifest["accepted_p_hit_events"],
                "committed hit counts do not match accepted p events",
            )
            for workload in manifest["new_workloads_discovered"]:
                require(
                    manifest["initial_a"].get(workload) == 0
                    and manifest["initial_p"].get(workload) == 1,
                    f"unknown workload fallback is invalid for {workload}",
                )
                require(
                    workload not in checkpoint_zero["a"]
                    and workload not in checkpoint_zero["p"],
                    f"unknown workload leaked into checkpoint 0: {workload}",
                )
            replayed_a = _replay_a(manifest, observations)
            for workload, expected in replayed_a.items():
                require(
                    workload in manifest["final_a"]
                    and _close(manifest["final_a"][workload], expected),
                    f"a replay mismatch for {workload}",
                )
            if manifest["adaptive_mode"] == "a":
                for workload, value in profile["p"].items():
                    require(
                        _close(value, manifest["initial_p"][workload]),
                        f"AdaKV-a changed p for {workload}",
                    )
            else:
                replayed_p = _replay_p(manifest, observations)
                for workload, expected in replayed_p.items():
                    stats = workload_stats[workload]
                    require(stats["p"] >= 0 and math.isfinite(stats["p"]), "invalid p")
                    require(
                        _close(stats["p"], expected["p"]),
                        f"p replay mismatch for {workload}",
                    )
                    require(
                        _close(stats["p_hit_mass"], expected["hit"]),
                        f"p hit mass mismatch for {workload}",
                    )
                    require(
                        _close(stats["p_request_mass"], expected["request"]),
                        f"p request mass mismatch for {workload}",
                    )
            for workload, value in profile["a"].items():
                require(
                    math.isfinite(value) and value >= 0, f"invalid a for {workload}"
                )
            for workload, value in profile["p"].items():
                require(
                    math.isfinite(value) and value >= 0, f"invalid p for {workload}"
                )
            for relative, digest in manifest["output_sha256"].items():
                require(
                    _sha256(adaptive_dir / relative) == digest,
                    f"output SHA256 mismatch: {relative}",
                )

    if mode == "adaptive-zero" and stale_run_dir is not None:
        stale_metrics = _load_json(stale_run_dir / "metrics.json")["all"]
        for key in ("total_requests", "total_input_tokens", "total_output_tokens"):
            require(
                all_metrics.get(key) == stale_metrics.get(key),
                f"zero/stale {key} mismatch",
            )
        for key in ("total_hit_tokens", "hit_rate"):
            require(
                all_metrics.get("extras", {}).get(key)
                == stale_metrics.get("extras", {}).get(key),
                f"zero/stale {key} mismatch",
            )
        require(
            _diagnostic_signature(run_dir / "diagnostics.jsonl")
            == _diagnostic_signature(stale_run_dir / "diagnostics.jsonl"),
            "zero/stale victim diagnostics mismatch",
        )

    return {"valid": not failures, "mode": mode, "failures": failures}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("stale", "fresh", "adakv-a", "adakv", "adaptive-zero"),
        required=True,
    )
    parser.add_argument("--initial-profile", type=Path, required=True)
    parser.add_argument("--source-trace", type=Path)
    parser.add_argument("--expected-requests", type=int, required=True)
    parser.add_argument("--stale-run-dir", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = verify_run(
        args.run_dir,
        mode=args.mode,
        initial_profile_path=args.initial_profile,
        expected_requests=args.expected_requests,
        source_trace_path=args.source_trace,
        stale_run_dir=args.stale_run_dir,
    )
    output = args.output or args.run_dir / "verification.json"
    output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
