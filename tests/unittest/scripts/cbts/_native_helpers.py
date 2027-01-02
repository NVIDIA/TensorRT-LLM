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
"""Shared clean-subprocess helpers for CBTS native runtime and reducer tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.coverage.collection.native_runtime import NATIVE_PORTAL_SENTINEL

_REPO_ROOT = Path(__file__).resolve().parents[4]
_CBTS_OUTER_DIR = _REPO_ROOT / "jenkins" / "scripts" / "cbts"
_CBTS_INJECTORS_DIR = _CBTS_OUTER_DIR / "cbts_injectors"
_JSON_MARKER = "__CBTS_CHILD_JSON__="


def isolate_cbts_ci_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "gitlabCommit",
        "GIT_COMMIT",
        "CBTS_EXTERNAL_WHEEL",
        "CBTS_EXPECTED_COMMIT",
        "CBTS_NATIVE_COLLECTION_FLAG",
        "CBTS_DISABLE_CUDA_HOOK",
        "CBTS_STAGE",
        "CBTS_NATIVE_ROSTER_DIR",
        "CBTS_NATIVE_ROSTER_FILE",
        "CBTS_NATIVE_DIR",
        "CBTS_PREBUILT_NATIVE_DIR",
        "CBTS_IMAGE_NATIVE_DIR",
        "CBTS_TORCH_DISPATCH_SO",
        "resourcePathNode",
    ):
        monkeypatch.delenv(var, raising=False)
    for k in [m for m in sys.modules if m == "tensorrt_llm" or m.startswith("tensorrt_llm.")]:
        monkeypatch.delitem(sys.modules, k, raising=False)


def _sanitized_child_env(
    *,
    extra_env: Mapping[str, str] | None = None,
    preload_libs: Sequence[str | Path] = (),
    include_injector: bool = False,
) -> dict[str, str]:
    """Build a clean child environment preserving `cbts` and unrelated `LD_PRELOAD` entries."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("CBTS_")}

    raw_py_path = env.get("PYTHONPATH", "")
    kept_py: list[str] = []
    if include_injector:
        kept_py.append(str(_CBTS_INJECTORS_DIR))
    kept_py.append(str(_CBTS_OUTER_DIR))
    for entry in raw_py_path.split(os.pathsep):
        if not entry:
            continue
        norm = os.path.normpath(entry)
        if not include_injector and os.path.basename(norm) == "cbts_injectors":
            continue
        if norm not in kept_py:
            kept_py.append(norm)
    env["PYTHONPATH"] = os.pathsep.join(kept_py)

    raw_preload = env.get("LD_PRELOAD", "")
    unrelated_preloads = [
        item
        for tok in raw_preload.split(":")
        for item in tok.split()
        if item and "libcbts_cuda_hook" not in os.path.basename(item)
    ]
    merged_preloads = [str(p) for p in preload_libs if p] + unrelated_preloads
    if merged_preloads:
        env["LD_PRELOAD"] = ":".join(merged_preloads)
    else:
        env.pop("LD_PRELOAD", None)

    if extra_env:
        env.update(extra_env)
    return env


def run_isolated_python(
    script: str,
    *,
    payload: Mapping[str, Any] | None = None,
    extra_env: Mapping[str, str] | None = None,
    preload_libs: Sequence[str | Path] = (),
    include_injector: bool = False,
    cwd: str | Path | None = None,
    python_args: Sequence[str] = (),
) -> dict[str, Any]:
    """Execute `script` in a fresh Python interpreter and decode its `emit(...)` JSON dict."""
    env = _sanitized_child_env(
        extra_env=extra_env,
        preload_libs=preload_libs,
        include_injector=include_injector,
    )
    if payload is not None:
        env["TEST_PAYLOAD_JSON"] = json.dumps(payload)

    prelude = textwrap.dedent(
        f"""
        import json as _cbts_json, os as _cbts_os, sqlite3 as _cbts_sql
        PAYLOAD = _cbts_json.loads(_cbts_os.environ.get("TEST_PAYLOAD_JSON", "{{}}"))
        def emit(data):
            print({_JSON_MARKER!r} + _cbts_json.dumps(data), flush=True)
        def portals_of(tr, ctx):
            return sorted(q for f, q in tr._data.get(ctx, set()) if f == {NATIVE_PORTAL_SENTINEL!r})
        def portal_rows_by_test(db_path):
            q_sql = (
                "SELECT test, qualname FROM touch_rows WHERE file = ? "
                "UNION SELECT CASE WHEN s.name='' THEN cs.test ELSE s.name || '/' || cs.test END, nt.target "
                "FROM native_touch nt JOIN case_stage cs ON cs.id=nt.case_stage_id "
                "JOIN stage s ON s.id=cs.stage_id WHERE nt.kind = 'portal'"
            )
            with _cbts_sql.connect(db_path) as con:
                rows = con.execute(q_sql, ({NATIVE_PORTAL_SENTINEL!r},)).fetchall()
            out = {{}}
            for t, q in rows:
                out.setdefault(t, []).append(q)
            return {{k: sorted(v) for k, v in out.items()}}
        """
    )
    full_code = prelude + "\n" + textwrap.dedent(script)
    proc = subprocess.run(
        [sys.executable, *python_args, "-c", full_code],
        env=env,
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, (
        f"Child failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(_JSON_MARKER):
            return json.loads(line[len(_JSON_MARKER) :])
    raise AssertionError(
        f"Child exited 0 without emitting {_JSON_MARKER!r}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
