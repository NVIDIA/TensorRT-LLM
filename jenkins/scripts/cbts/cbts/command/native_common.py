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
"""Shared CLI helpers for CBTS Native commands and report formatting."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterator, Sequence
from pathlib import Path

from cbts.coverage.selection.native_build import records_beside, use_records
from cbts.coverage.selection.native_prebuilt import MANIFEST_NAME, use_manifest
from cbts.coverage.selection.native_selection import NativeFileImpact


def native_inputs(
    coverage_db: str | Path | None = None,
    build_records: Sequence[str | Path] = (),
    prebuilt_imports: str | Path | None = None,
) -> tuple[list[Path] | None, Path | None]:
    """Resolve `(build_record_paths, prebuilt_manifest_path)` from CLI args, DB dir, or env."""
    rec_paths: list[Path] | None = None
    if build_records:
        rec_paths = [Path(p) for p in build_records]
    elif coverage_db:
        beside = records_beside(coverage_db)
        if beside:
            rec_paths = beside

    manifest_path: Path | None = None
    if prebuilt_imports:
        manifest_path = Path(prebuilt_imports)
    elif coverage_db:
        cand = Path(coverage_db).parent / MANIFEST_NAME
        if cand.is_file():
            manifest_path = cand

    return rec_paths, manifest_path


@contextlib.contextmanager
def use_native_inputs(
    coverage_db: str | Path | None = None,
    build_records: Sequence[str | Path] = (),
    prebuilt_imports: str | Path | None = None,
) -> Iterator[None]:
    rec_paths, manifest_path = native_inputs(coverage_db, build_records, prebuilt_imports)
    with contextlib.ExitStack() as stack:
        if rec_paths is not None:
            stack.enter_context(use_records(rec_paths))
        if manifest_path is not None:
            stack.enter_context(use_manifest(manifest_path))
        yield


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.partial")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def native_impact_lines(impact: NativeFileImpact | dict[str, object]) -> list[str]:
    """Format one `NativeFileImpact` as human-readable diagnostic lines."""
    data = impact.to_json() if isinstance(impact, NativeFileImpact) else impact
    path = data.get("path", "")
    status = data.get("status", "")
    category = data.get("category", "")
    cat_str = f" [{category}]" if category else ""
    cc = data.get("case_count")
    cc_str = f", {cc} case(s)" if cc is not None else ""
    lines = [f"{path}: {status}{cat_str}{cc_str}"]
    if data.get("reason"):
        lines.append(f"  reason: {data['reason']}")
    if status in ("mapped", "no_op"):
        lines.append("  other C++ changes: none — every effective changed line is attributed")
    count_keys = {"consumers": "consumer_count", "box_fallbacks": "box_fallback_count"}
    for key in ("entries", "consumers", "test_refs", "box_fallbacks"):
        items = data.get(key) or []
        if items:
            total = data.get(count_keys.get(key, ""), len(items))
            lines.append(f"  {key} ({total}): {', '.join(str(x) for x in items[:10])}")
    return lines
