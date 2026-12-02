# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Reader for post-merge `native_build_record_<arch>.json` artifacts."""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

FORMAT = 2
ARCHS = ("x86_64", "SBSA")
RECORD_ENV = "CBTS_NATIVE_BUILD_RECORDS"

_RECORDS_OVERRIDE: tuple[Path, ...] | None = None


def record_name(arch: str) -> str:
    """Return the canonical filename for `arch`'s post-merge build record."""
    return f"native_build_record_{arch}.json"


def records_beside(db_path: Path | str) -> list[Path]:
    """Return existing `native_build_record_<arch>.json` files beside `db_path`."""
    parent = Path(db_path).parent
    return [p for arch in ARCHS if (p := parent / record_name(arch)).is_file()]


@contextlib.contextmanager
def use_records(paths: Sequence[Path | str] | None) -> Iterator[None]:
    """Override build record paths within this context."""
    global _RECORDS_OVERRIDE
    prev = _RECORDS_OVERRIDE
    _RECORDS_OVERRIDE = tuple(Path(p) for p in paths) if paths is not None else None
    try:
        yield
    finally:
        _RECORDS_OVERRIDE = prev


@dataclass
class BuildRecords:
    """Merged view over x86_64 and SBSA post-merge build records."""

    loaded: bool = False
    generated_files: dict[str, str] = field(default_factory=dict)
    outside_words: frozenset[str] | None = None

    @classmethod
    def load(cls, paths: Sequence[Path | str] | None = None) -> BuildRecords:
        if paths is None:
            if _RECORDS_OVERRIDE is not None:
                resolved = list(_RECORDS_OVERRIDE)
            else:
                env = os.environ.get(RECORD_ENV, "").strip()
                resolved = [Path(p) for p in env.split(os.pathsep) if p.strip()] if env else []
        else:
            resolved = [Path(p) for p in paths]

        rec = cls()
        outside_sets: list[set[str]] = []
        for path in resolved:
            if not path.is_file():
                continue
            with contextlib.suppress(OSError, json.JSONDecodeError):
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or data.get("format") != FORMAT:
                    continue
                if data.get("arch") not in ARCHS:
                    continue
                rec.loaded = True
                for k, v in (data.get("generated_files") or {}).items():
                    if isinstance(v, str):
                        rec.generated_files[k] = v
                if data.get("outside_names"):
                    outside_sets.append(set(data["outside_names"]))
        if outside_sets:
            rec.outside_words = frozenset(set.union(*outside_sets))
        return rec

    def spelled_outside(self, name: str) -> bool | None:
        """Whether `name` appears in any header outside the checkout (`None` if unknown)."""
        if self.outside_words is None:
            return None
        return name in self.outside_words
