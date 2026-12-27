"""Count the free GPUs per cluster and GPU model in ``oarnodes`` output.

A GPU is free when it is Alive, has no running job, and is neither drained nor in maintenance.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

PROPERTY = re.compile(r"(\w+)=([^,]*)")


def records(text: str) -> Iterator[list[str]]:
    """Blank-line separated blocks, one per resource."""
    block: list[str] = []
    for line in text.splitlines():
        if line.strip():
            block.append(line)
        elif block:
            yield block
            block = []
    if block:
        yield block


def parse_record(lines: Sequence[str]) -> dict[str, Any]:
    """The fields of one resource that decide whether it is a free GPU."""
    fields: dict[str, str] = {}
    for line in lines:
        key, separator, value = line.partition(": ")
        if separator:
            fields[key.strip()] = value.strip()
    props = dict(PROPERTY.findall(fields.get("properties", "")))  # pragma: no mutate (no "=": no property)
    return {
        "state": fields.get("state", ""),
        "busy": "jobs" in fields,
        "cluster": props.get("cluster", ""),
        "gpu_model": props.get("gpu_model", ""),
        "drain": props.get("drain", ""),
        "maintenance": props.get("maintenance", ""),
    }


def is_free_gpu(record: dict[str, Any]) -> bool:
    """True for a GPU that is alive, idle, and neither drained nor in maintenance."""
    return bool(
        record["state"] == "Alive"
        and not record["busy"]
        and record["gpu_model"]
        and record["drain"] == "NO"
        and record["maintenance"] == "NO"
    )


def count_free(text: str) -> Counter[str]:
    """Free GPUs per ``cluster|gpu_model`` in ``oarnodes`` output."""
    counts: Counter[str] = Counter()
    for block in records(text):
        record = parse_record(block)
        if is_free_gpu(record):
            counts[f"{record['cluster']}|{record['gpu_model']}"] += 1
    return counts
