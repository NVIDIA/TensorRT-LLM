# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The record format the harness prints, and the datasets the gates know.

Standard library only at import time, because this module runs on both
sides: imported by the orchestrator (a login-node interpreter without numpy)
to parse a gate's output, and by the harness scripts under the measured
tree's interpreter.

RECORDS. A harness prints one line per result, ``<MARKER> <json>``, the JSON
on one line with ASCII escapes. A gate reads ONLY those lines -- never the
engine's log -- so a log line is never taken for generated text, and a prefix
added by ``srun -l`` or a logger does not hide a record.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

#: One per request the serve driver sent.
RECORD_MARKER = "MV2FLOW_RECORD"
#: What the driver imported, once, before the engine starts.
DRIVER_MARKER = "MV2FLOW_DRIVER"

#: Benchmarks whose dataset the gates know without a declaration. The source
#: is a Hugging Face id, read from the local cache only.
KNOWN_DATASETS: dict[str, dict[str, Any]] = {
    "gsm8k": {
        "source": "openai/gsm8k",
        "config": "main",
        "split": "test",
        "text_field": "question",
    },
}
KNOWN_DATASETS["gsm8k_inferencex"] = KNOWN_DATASETS["gsm8k"]


# ------------------------------------------------------------------- records


def emit(marker: str, payload: Mapping[str, Any]) -> None:
    """Print ``<marker> <json>`` on one line and flush."""
    line = json.dumps(dict(payload), ensure_ascii=True, sort_keys=True)
    print(f"{marker} {line}", flush=True)


def parse_marked(output: str, marker: str) -> list[dict[str, Any]]:
    """Every ``<marker> <json>`` record in ``output``, in order.

    Anything may precede the marker on its line (a rank tag, a logger
    prefix). A line whose JSON does not parse is skipped rather than raised:
    a torn last line of a killed job must not hide the records before it.
    """
    pattern = re.compile(rf"{re.escape(marker)} (\{{.*\}})\s*$")
    records: list[dict[str, Any]] = []
    for line in output.splitlines():
        found = pattern.search(line)
        if not found:
            continue
        try:
            data = json.loads(found.group(1))
        except ValueError:
            continue
        if isinstance(data, dict):
            records.append(data)
    return records


def is_lfs_pointer(path: str | Path) -> bool:
    """Whether ``path`` is a git-lfs pointer file rather than the content it names."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(64)
    except OSError:
        return False
    return head.startswith(b"version https://git-lfs")


__all__ = [
    "DRIVER_MARKER",
    "KNOWN_DATASETS",
    "RECORD_MARKER",
    "emit",
    "is_lfs_pointer",
    "parse_marked",
]
