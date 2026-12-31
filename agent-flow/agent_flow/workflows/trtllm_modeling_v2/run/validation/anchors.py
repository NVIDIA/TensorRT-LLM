# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A unit's measured anchor: its own first benchmark score, once its reference is a placeholder.

A model with no written score and no oracle that can run it starts from a low placeholder
(e.g. 10 on GSM8K), which lets a working target integrate and catches one that answers
nothing. The first time the unit's benchmark passes on it at a member, the score it
measured there becomes the unit's anchor at that member: every later benchmark of the
unit there (on a later tree, after a fix) is held to it, as a variant is to its unit's own
score (``anchor: relative``). ``anchors.json`` in the workspace keeps them.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from ...checks import accuracy, check_config
from ...infra.files import read_json, write_json_atomic
from ...spec.verification import Test

FILENAME = "anchors.json"
#: Per benchmark: an anchor below this cannot tell a working target from a broken one.
PLAUSIBLE_ANCHOR: dict[str, float] = {"gsm8k": 60.0}


@dataclass(frozen=True)
class Anchor:
    score: float
    #: The tree the score was measured on (``git describe``).
    tree: str


def _key(unit: str, gate: str, member: str | None, protocol: Mapping[str, Any] | None) -> str:
    encoded = json.dumps(protocol or {}, sort_keys=True).encode()
    return f"{unit}:{gate}@{member or ''}#{hashlib.sha256(encoded).hexdigest()[:16]}"


def placeholders(
    workspace: Path, spec: Mapping[str, Any], test: Test, member: str, datasets: Iterable[str]
) -> Iterator[tuple[str, float, Anchor | None]]:
    """Low reference rows and the graph's first passing score, if already measured."""
    for dataset in datasets:
        plausible = PLAUSIBLE_ANCHOR.get(dataset)
        if plausible is None:
            continue
        try:
            row = accuracy.lookup_reference_row(spec, test.feature, dataset).score
        except (KeyError, OSError, TypeError, ValueError):
            continue  # The gate judges missing or invalid rows, not the placeholder heuristic.
        if row < plausible:
            yield (
                dataset,
                row,
                measured(
                    workspace,
                    test.feature,
                    f"{test.name}[{dataset}]",
                    member,
                    protocol=check_config.evaluator_kwargs(spec, test.evaluator_kwargs),
                ),
            )


def measured(
    workspace: Path,
    unit: str,
    gate: str,
    member: str | None,
    *,
    protocol: Mapping[str, Any] | None = None,
) -> Anchor | None:
    """The unit's measured anchor for ``gate`` at ``member``, if it has one."""
    entry = (read_json(workspace / FILENAME) or {}).get(_key(unit, gate, member, protocol))
    if not isinstance(entry, dict) or not isinstance(entry.get("score"), (int, float)):
        return None
    return Anchor(float(entry["score"]), str(entry.get("tree") or ""))


def record(
    workspace: Path,
    unit: str,
    gate: str,
    member: str | None,
    score: float,
    tree: str,
    *,
    protocol: Mapping[str, Any] | None = None,
) -> bool:
    """Keep ``score`` as the anchor, unless one is kept already; whether it was kept now."""
    data = read_json(workspace / FILENAME) or {}
    key = _key(unit, gate, member, protocol)
    if key in data:
        return False
    data[key] = {"score": float(score), "tree": tree}
    write_json_atomic(workspace / FILENAME, data)
    return True


__all__ = ["FILENAME", "Anchor", "measured", "placeholders", "record"]
