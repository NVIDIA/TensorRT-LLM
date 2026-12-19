# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Module case -> e2e target join key (``e2e_map.csv``).

The e2e id is a modeling_v2 target directory name such as
``inkling_2_small_nvfp4__sm_103__tep4``.  A non-empty CSV ``e2e_case_id`` cell
wins; the map supplies the value when the cell is empty.
"""

from __future__ import annotations

import csv
import functools
from pathlib import Path
from typing import Any, Mapping, Optional

E2E_MAP_PATH = Path(__file__).resolve().parent / "e2e_map.csv"
E2E_MAP_COLUMNS = ("case_id", "e2e_case_id", "notes")


def load_e2e_map(path: str | Path = E2E_MAP_PATH) -> dict[str, str]:
    """Load and validate the closed-header map; duplicate case ids are errors."""
    mapping: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != E2E_MAP_COLUMNS:
            raise ValueError(f"{path}: header must be {','.join(E2E_MAP_COLUMNS)}")
        for line_number, row in enumerate(reader, start=2):
            case_id = (row.get("case_id") or "").strip()
            e2e_case_id = (row.get("e2e_case_id") or "").strip()
            if not case_id or not e2e_case_id:
                raise ValueError(f"{path}:{line_number}: case_id and e2e_case_id are required")
            if case_id in mapping:
                raise ValueError(f"{path}:{line_number}: duplicate case_id {case_id!r}")
            mapping[case_id] = e2e_case_id
    return mapping


@functools.lru_cache(maxsize=1)
def _default_map() -> Mapping[str, str]:
    return load_e2e_map(E2E_MAP_PATH)


def resolve_e2e_case_id(case: Any) -> tuple[Optional[str], dict[str, str]]:
    """Return ``(e2e_case_id, instrumentation)`` for one case.

    ``instrumentation`` holds ``e2e_case_id_source`` (``csv``, ``e2e_map`` or
    None) and, when the CSV cell and the map disagree, ``e2e_case_id_conflict``.
    """
    provenance = getattr(case, "provenance", None)
    explicit = provenance.get("e2e_case_id") if isinstance(provenance, Mapping) else None
    explicit = explicit.strip() if isinstance(explicit, str) and explicit.strip() else None
    mapped = _default_map().get(str(getattr(case, "case_id", ""))) or None
    if explicit:
        fields = {"e2e_case_id_source": "csv"}
        if mapped and mapped != explicit:
            fields["e2e_case_id_conflict"] = f"csv={explicit} e2e_map={mapped}"
        return explicit, fields
    if mapped:
        return mapped, {"e2e_case_id_source": "e2e_map"}
    return None, {"e2e_case_id_source": None}


__all__ = ["E2E_MAP_COLUMNS", "E2E_MAP_PATH", "load_e2e_map", "resolve_e2e_case_id"]
