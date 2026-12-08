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
        outside_archs: set[str] = set()
        has_db_meta = False
        compatible = True
        for path in resolved:
            if not path.is_file():
                continue
            db_meta_path = path.parent / "cbts_coverage_db.json"
            db_meta: dict[str, object] = {}
            if db_meta_path.is_file():
                has_db_meta = True
                with contextlib.suppress(OSError, json.JSONDecodeError):
                    raw_meta = json.loads(db_meta_path.read_text(encoding="utf-8"))
                    if isinstance(raw_meta, dict):
                        db_meta = raw_meta
            with contextlib.suppress(OSError, json.JSONDecodeError):
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or data.get("format") != FORMAT:
                    continue
                arch = data.get("arch")
                if arch not in ARCHS:
                    continue
                gen_raw = data.get("generated_files")
                if gen_raw is not None and (
                    not isinstance(gen_raw, dict)
                    or not all(
                        isinstance(k, str) and isinstance(v, str) for k, v in gen_raw.items()
                    )
                ):
                    continue
                out_raw = data.get("outside_names")
                if out_raw is not None and (
                    not isinstance(out_raw, list) or not all(isinstance(x, str) for x in out_raw)
                ):
                    continue
                rec_compat = not (
                    (db_meta.get("build") is not None and data.get("build") != db_meta.get("build"))
                    or (
                        db_meta.get("commit") is not None
                        and data.get("commit") is not None
                        and data.get("commit") != db_meta.get("commit")
                    )
                )
                if not rec_compat:
                    compatible = False
                    continue
                rec.loaded = True
                if gen_raw:
                    rec.generated_files.update(gen_raw)
                if out_raw is not None:
                    outside_archs.add(arch)
                    outside_sets.append(set(out_raw))
        if outside_archs and compatible and (not has_db_meta or outside_archs == set(ARCHS)):
            rec.outside_words = frozenset(set.union(*outside_sets))
        return rec

    def spelled_outside(self, name: str) -> bool | None:
        """Whether `name` appears in any header outside the checkout (`None` if unknown)."""
        if self.outside_words is None:
            return None
        return name in self.outside_words
