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
"""Writer for `native_prebuilt_imports.json` in post-merge builds."""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
from pathlib import Path

from cbts.coverage.selection.native_prebuilt import FORMAT, lfs_oid


def build_manifest(
    repo_root: Path,
    *,
    previous_path: Path | None = None,
) -> dict[str, object]:
    """Build the format-3 prebuilt imports manifest for `repo_root`."""
    prev_objects: dict[str, object] = {}
    prev_tp: dict[str, object] = {}
    prev_tp_inputs = ""
    if previous_path and previous_path.is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            prev = json.loads(previous_path.read_text(encoding="utf-8"))
            if isinstance(prev, dict) and prev.get("format") == FORMAT:
                prev_objects = dict(prev.get("objects") or {})
                prev_tp = dict(prev.get("third_party") or {})
                prev_tp_inputs = str(prev.get("third_party_inputs") or "")

    objects: dict[str, object] = dict(prev_objects)
    paths: dict[str, list[str]] = {}
    for p in sorted(repo_root.rglob("*")):
        if not p.is_file() or ".git" in p.parts:
            continue
        rel = str(p.relative_to(repo_root))
        if not rel.startswith("cpp/"):
            continue
        with contextlib.suppress(OSError):
            head = p.read_bytes()[:200].decode("utf-8", errors="ignore")
            oid = lfs_oid(head)
            if oid:
                paths.setdefault(rel, []).append(oid)
            elif p.suffix in (".h", ".hpp", ".cuh", ".cu", ".cpp") and p.stat().st_size > 0:
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
                if digest in prev_objects:
                    paths.setdefault(rel, []).append(digest)

    out: dict[str, object] = {
        "format": FORMAT,
        "objects": objects,
        "paths": paths,
    }
    if prev_tp:
        out["third_party"] = prev_tp
    if prev_tp_inputs:
        out["third_party_inputs"] = prev_tp_inputs
    return out


def add_third_party(
    manifest_path: Path,
    deps_dir: Path,
) -> None:
    """Scan third-party headers under `deps_dir` for root namespaces and update `manifest_path`."""
    if not manifest_path.is_file():
        return
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    tp: dict[str, dict[str, object]] = dict(data.get("third_party") or {})
    if deps_dir.is_dir():
        for child in sorted(deps_dir.iterdir()):
            if not child.is_dir() or not child.name.endswith("-src"):
                continue
            dep_name = child.name[: -len("-src")]
            namespaces: set[str] = set()
            for hdr in child.rglob("*"):
                if hdr.is_file() and hdr.suffix in (".h", ".hpp", ".cuh"):
                    with contextlib.suppress(OSError):
                        text = hdr.read_text(encoding="utf-8", errors="ignore")
                        namespaces.update(re.findall(r"(?m)^\s*namespace\s+([A-Za-z_]\w*)", text))
            tp.setdefault(dep_name, {"namespaces": sorted(namespaces), "version": ""})
    data["third_party"] = tp
    manifest_path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
