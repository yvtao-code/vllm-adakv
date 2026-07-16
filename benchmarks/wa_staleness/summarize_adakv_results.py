# SPDX-License-Identifier: Apache-2.0
"""Summarize comparable WA-Stale, AdaKV-a, AdaKV, and WA-Fresh runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Optional

METHODS = (
    ("WA-Stale", "stale"),
    ("AdaKV-a", "adakv-a"),
    ("AdaKV", "adakv"),
    ("WA-Fresh", "fresh"),
)
METRICS = (
    "hit_rate",
    "total_hit_tokens",
    "recomputed_tokens",
    "mean_qttft_ms",
    "p50_qttft_ms",
    "p95_qttft_ms",
    "p99_qttft_ms",
)


def _load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _number(value: Any, source: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{source} is not numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{source} is not finite")
    return result


def summarize_run(run_dir: Path) -> dict[str, float]:
    """Read benchmark metrics without substituting zero for missing data."""
    metrics = _load_object(run_dir / "metrics.json")
    all_metrics = metrics.get("all")
    if not isinstance(all_metrics, dict):
        raise ValueError(f"metrics.json has no all object: {run_dir}")
    extras = all_metrics.get("extras")
    if not isinstance(extras, dict):
        raise ValueError(f"metrics.json has no all.extras object: {run_dir}")
    total_input = _number(
        all_metrics.get("total_input_tokens"), "all.total_input_tokens"
    )
    total_hits = _number(extras.get("total_hit_tokens"), "all.extras.total_hit_tokens")
    return {
        "hit_rate": _number(extras.get("hit_rate"), "all.extras.hit_rate"),
        "total_hit_tokens": total_hits,
        "recomputed_tokens": total_input - total_hits,
        "mean_qttft_ms": _number(all_metrics.get("mean_qttft_ms"), "all.mean_qttft_ms"),
        "p50_qttft_ms": _number(all_metrics.get("p50_qttft_ms"), "all.p50_qttft_ms"),
        "p95_qttft_ms": _number(all_metrics.get("p95_qttft_ms"), "all.p95_qttft_ms"),
        "p99_qttft_ms": _number(all_metrics.get("p99_qttft_ms"), "all.p99_qttft_ms"),
    }


def _recovery(
    *, method: float, stale: float, fresh: float, lower_is_better: bool
) -> tuple[Optional[float], Optional[str]]:
    denominator = stale - fresh if lower_is_better else fresh - stale
    if denominator == 0:
        return None, (
            "undefined because WA-Fresh and WA-Stale have the same endpoint "
            "metric (zero denominator)"
        )
    numerator = stale - method if lower_is_better else method - stale
    return numerator / denominator, None


def summarize(results_dir: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    by_slug: dict[str, dict[str, float]] = {}
    for display, slug in METHODS:
        values = summarize_run(results_dir / slug)
        by_slug[slug] = values
        rows.append({"method": display, **values})

    recovery: dict[str, dict[str, Any]] = {}
    explanations: dict[str, dict[str, str]] = {}
    for method_slug in ("adakv-a", "adakv"):
        method_recovery: dict[str, Optional[float]] = {}
        method_explanations: dict[str, str] = {}
        for metric in METRICS:
            value, explanation = _recovery(
                method=by_slug[method_slug][metric],
                stale=by_slug["stale"][metric],
                fresh=by_slug["fresh"][metric],
                lower_is_better=metric.endswith("qttft_ms"),
            )
            method_recovery[metric] = value
            if explanation is not None:
                method_explanations[metric] = explanation
        recovery[method_slug] = method_recovery
        explanations[method_slug] = method_explanations
    return {
        "methods": rows,
        "recovery_ratio": recovery,
        "recovery_ratio_explanations": explanations,
        "formulas": {
            "hit_metrics": "(adaptive - stale) / (fresh - stale)",
            "qttft_metrics": "(stale - adaptive) / (stale - fresh)",
            "recomputed_tokens": "total_input_tokens - total_hit_tokens",
        },
    }


def write_summary(results_dir: Path, output_dir: Path) -> dict[str, Any]:
    result = summarize(results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    fields = ("method", *METRICS)
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result["methods"])
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Directory containing stale/, adakv-a/, adakv/, and fresh/",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Destination (default: RESULTS_DIR/summary)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or args.results_dir / "summary"
    result = write_summary(args.results_dir, output_dir)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
