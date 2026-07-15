# SPDX-License-Identifier: Apache-2.0
"""Shared, dependency-free helpers for WA staleness experiments."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional

REQUIRED_SOURCE_TRACE_BLOCK_SIZE = 16
REQUIRED_KV_BLOCK_SIZE = 128
ROOT_PARENT_IDS = {None, "", -1, 0, "-1", "0"}


@dataclass(frozen=True)
class TraceRecord:
    source_index: int
    raw: dict[str, Any]
    timestamp: float
    chat_id: str
    parent_chat_id: Any
    turn: int
    workload: str
    input_length: int
    output_length: int
    prefix_values: tuple[Any, ...]
    trace_format: str
    session_root_id: str

    @property
    def type_info(self) -> str:
        return f"{self.workload}_{self.turn}"


def assert_source_trace_block_size(value: int, name: str) -> None:
    if value != REQUIRED_SOURCE_TRACE_BLOCK_SIZE:
        raise ValueError(
            f"{name} must be explicitly set to "
            f"{REQUIRED_SOURCE_TRACE_BLOCK_SIZE}, got {value}"
        )


def assert_kv_block_size(value: int, name: str) -> None:
    if value != REQUIRED_KV_BLOCK_SIZE:
        raise ValueError(
            f"{name} must be explicitly set to {REQUIRED_KV_BLOCK_SIZE}, got {value}"
        )


def load_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as file:
        if path.suffix.lower() == ".jsonl":
            records: list[dict[str, Any]] = []
            for line_number, line in enumerate(file, 1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
                if not isinstance(value, dict):
                    raise ValueError(f"Expected a JSON object at {path}:{line_number}")
                records.append(value)
            return records
        if path.suffix.lower() == ".json":
            value = json.load(file)
            if isinstance(value, dict):
                return [value]
            if isinstance(value, list) and all(isinstance(item, dict) for item in value):
                return value
            raise ValueError(f"Expected a JSON object or object list in {path}")
    raise ValueError(f"Trace must use .json or .jsonl: {path}")


def dump_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def dump_jsonl(path: Path, values: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for value in values:
            file.write(json.dumps(value, sort_keys=True, ensure_ascii=False) + "\n")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def parse_timestamp(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        raise ValueError(f"Unsupported timestamp value: {value!r}")
    stripped = value.strip()
    try:
        return float(stripped)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(stripped, fmt).timestamp()
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(stripped.replace("Z", "+00:00")).timestamp()
    except ValueError as exc:
        raise ValueError(f"Unsupported timestamp value: {value!r}") from exc


def detect_trace_format(records: list[dict[str, Any]]) -> str:
    if not records:
        raise ValueError("Trace contains no requests")
    formats = {
        "raw" if "no_sp_sw_token_ids" in record else "hash"
        if "hash_ids" in record
        else "unknown"
        for record in records
    }
    if "unknown" in formats or len(formats) != 1:
        raise ValueError(f"Trace has missing or mixed prefix formats: {sorted(formats)}")
    return formats.pop()


def _required(record: dict[str, Any], key: str, source_index: int) -> Any:
    if key not in record:
        raise ValueError(f"Trace request {source_index} is missing {key!r}")
    return record[key]


def normalize_trace(
    records: list[dict[str, Any]], source_trace_block_size: int
) -> tuple[list[TraceRecord], dict[str, int]]:
    assert_source_trace_block_size(
        source_trace_block_size, "source_trace_block_size"
    )
    trace_format = detect_trace_format(records)
    prefix_key = "no_sp_sw_token_ids" if trace_format == "raw" else "hash_ids"
    timestamp_key = "relative_ts" if trace_format == "raw" else "timestamp"
    input_key = "input_token_length" if trace_format == "raw" else "input_length"
    output_key = "output_token_length" if trace_format == "raw" else "output_length"

    normalized: list[TraceRecord] = []
    roots: dict[str, str] = {}
    rejection_counts: Counter[str] = Counter()
    valid_ids: set[str] = set()
    previous_timestamp: Optional[float] = None

    for index, raw in enumerate(records):
        timestamp = parse_timestamp(_required(raw, timestamp_key, index))
        if previous_timestamp is not None and timestamp < previous_timestamp:
            raise ValueError(
                f"Trace timestamps are not monotonic at source indices {index - 1}/{index}"
            )
        previous_timestamp = timestamp
        prefix_values = _required(raw, prefix_key, index)
        if not isinstance(prefix_values, list):
            rejection_counts["prefix_not_list"] += 1
            continue
        input_length = int(_required(raw, input_key, index))
        output_length = int(_required(raw, output_key, index))
        chat_id = str(_required(raw, "chat_id", index))
        parent_chat_id = _required(raw, "parent_chat_id", index)
        turn = int(_required(raw, "turn", index))
        workload = str(_required(raw, "type", index))

        error: Optional[str] = None
        if not prefix_values:
            error = "empty_prefix"
        elif input_length <= 0:
            error = "non_positive_input_length"
        elif output_length <= 0:
            error = "non_positive_output_length"
        elif trace_format == "raw" and len(prefix_values) > 32768:
            error = "prompt_too_long"
        elif (
            trace_format == "hash"
            and len(prefix_values) * source_trace_block_size > 32768
        ):
            error = "prompt_too_long"
        elif turn > 1 and str(parent_chat_id) not in valid_ids:
            error = "parent_not_previously_valid"
        if error is not None:
            rejection_counts[error] += 1
            continue

        if turn == 1:
            session_root_id = chat_id
        else:
            session_root_id = roots[str(parent_chat_id)]
        roots[chat_id] = session_root_id
        valid_ids.add(chat_id)
        normalized.append(
            TraceRecord(
                source_index=index,
                raw=raw,
                timestamp=timestamp,
                chat_id=chat_id,
                parent_chat_id=parent_chat_id,
                turn=turn,
                workload=workload,
                input_length=input_length,
                output_length=output_length,
                prefix_values=tuple(prefix_values),
                trace_format=trace_format,
                session_root_id=session_root_id,
            )
        )
    return normalized, dict(sorted(rejection_counts.items()))


def request_manifest_entry(record: TraceRecord) -> dict[str, Any]:
    return {
        "source_index": record.source_index,
        "request_id": record.chat_id,
        "parent_request_id": record.parent_chat_id,
        "session_root_id": record.session_root_id,
        "turn": record.turn,
        "workload": record.workload,
        "type_info": record.type_info,
        "timestamp": record.timestamp,
        "input_length": record.input_length,
        "output_length": record.output_length,
        "prefix_value_count": len(record.prefix_values),
    }


def workload_counts(records: Iterable[TraceRecord]) -> dict[str, int]:
    return dict(sorted(Counter(record.workload for record in records).items()))


def proportions(counts: dict[str, int]) -> dict[str, float]:
    total = sum(counts.values())
    return {
        key: (count / total if total else 0.0) for key, count in sorted(counts.items())
    }


def jensen_shannon_divergence(left: dict[str, int], right: dict[str, int]) -> float:
    keys = sorted(set(left) | set(right))
    left_total = sum(left.values())
    right_total = sum(right.values())
    if not left_total or not right_total:
        return 0.0
    p = [left.get(key, 0) / left_total for key in keys]
    q = [right.get(key, 0) / right_total for key in keys]
    midpoint = [(a + b) / 2 for a, b in zip(p, q)]

    def kl(values: list[float], reference: list[float]) -> float:
        return sum(
            value * math.log2(value / ref)
            for value, ref in zip(values, reference)
            if value and ref
        )

    return (kl(p, midpoint) + kl(q, midpoint)) / 2


def ks_statistic(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    points = sorted(set(left) | set(right))
    a = b = 0
    left_sorted = sorted(left)
    right_sorted = sorted(right)
    result = 0.0
    for point in points:
        while a < len(left_sorted) and left_sorted[a] <= point:
            a += 1
        while b < len(right_sorted) and right_sorted[b] <= point:
            b += 1
        result = max(result, abs(a / len(left_sorted) - b / len(right_sorted)))
    return result


def prefix_keys(record: TraceRecord, block_size: int) -> tuple[str, ...]:
    assert_source_trace_block_size(block_size, "source_trace_block_size")
    complete_blocks = record.input_length // block_size
    if record.trace_format == "raw":
        values = list(record.prefix_values[: complete_blocks * block_size])
        blocks = [values[i : i + block_size] for i in range(0, len(values), block_size)]
    else:
        blocks = [[value] for value in record.prefix_values[:complete_blocks]]
    parent = b""
    keys: list[str] = []
    for block in blocks:
        encoded = json.dumps(block, separators=(",", ":"), sort_keys=True).encode()
        parent = hashlib.sha256(parent + b"\0" + encoded).digest()
        keys.append(parent.hex())
    return tuple(keys)
