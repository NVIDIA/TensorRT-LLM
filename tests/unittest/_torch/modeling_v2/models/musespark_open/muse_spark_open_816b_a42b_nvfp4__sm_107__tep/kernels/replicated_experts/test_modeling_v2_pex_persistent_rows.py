# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""Which kernel a TEP8 ring-buddy NVFP4 MoE call takes, by row count (``weights.persistent_rows_for`` +
``ring_buddy._will_persist`` + ``pex_experts.takes``).

With the tile-8 pex band on (``MUSESPARK_OPEN_TEP8_PEX_EXPERTS``), the 17..64-row calls must reach pex (prerouted
meta, P-A'1K finalize inside pex), not ``persistent_experts_compact16``: the persistent kernel keeps 1..8 rows (and
9..16 under ``wide_persistent_experts``, whose 9..16 rows still stay prerouted). With pex off, ``persistent_experts``
keeps the compact16 build up to ``COMPACT_MAX_ROWS``.

Source-level checks executed from the modules' text with stand-ins: no torch, no GPU.
"""

import ast
from pathlib import Path
from typing import Optional

import pytest

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[9]
_M = (
    _ROOT / "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open/"
    "muse_spark_open_816b_a42b_nvfp4__sm_107__tep"
)


def _exec(path, names, extra=None):
    if not path.is_file():
        pytest.skip(f"{path} not in this tree")
    tree = ast.parse(path.read_text())
    wanted = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            wanted.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in names for t in node.targets
        ):
            wanted.append(node)
    namespace = {"Optional": Optional}
    namespace.update(extra or {})
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(path), "exec"), namespace)
    missing = [n for n in names if n not in namespace]
    assert not missing, f"{path.name}: {missing} not found"
    return namespace


@pytest.fixture(scope="module")
def ns():
    persistent = _exec(
        _M / "ops/moe/persistent_experts.py", ["MAX_ROWS", "WIDE_MAX_ROWS", "COMPACT_MAX_ROWS"]
    )
    weights = _exec(_M / "weights.py", ["persistent_rows_for"])
    ring = _exec(_M / "kernels/replicated_experts/ring_buddy.py", ["_will_persist"])
    return persistent, weights["persistent_rows_for"], ring["_will_persist"]


def _pex(mode: bool):
    return _exec(
        _M / "ops/moe/pex_experts.py",
        [
            "MIN_ROWS",
            "MAX_ROWS",
            "STAGES",
            "MIN_ROWS16",
            "MAX_ROWS16",
            "STAGES16",
            "WINDOWS",
            "_band",
            "takes",
        ],
        {"MODE": mode, "FC2K": 128, "_MODE16_SERVED": False},
    )


def _path(rows, persistent_rows, will_persist, pex):
    if will_persist(persistent_rows, rows):
        return "persistent_compact16" if rows > 16 else "persistent"
    if pex["takes"](rows, 64):
        return "pex"
    return "other"


@pytest.mark.parametrize("wide", [False, True])
def test_pex_on_serves_17_to_64_rows(ns, wide):
    persistent, rows_for, will_persist = ns
    pex = _pex(True)
    c, w = persistent["COMPACT_MAX_ROWS"], persistent["WIDE_MAX_ROWS"]
    prows = rows_for(True, wide, True, c, w)
    assert prows == (persistent["WIDE_MAX_ROWS"] if wide else None)
    prows = 8 if prows is None else prows  # ring_buddy.install's default
    for rows in range(1, 9):
        assert _path(rows, prows, will_persist, pex) == "persistent", rows
    for rows in range(9, 65):
        assert _path(rows, prows, will_persist, pex) == "pex", rows


def test_pex_off_keeps_compact16(ns):
    persistent, rows_for, will_persist = ns
    pex = _pex(False)
    c, w = persistent["COMPACT_MAX_ROWS"], persistent["WIDE_MAX_ROWS"]
    prows = rows_for(True, False, False, c, w)
    assert prows == persistent["COMPACT_MAX_ROWS"] == 64
    for rows in range(1, 9):
        assert _path(rows, prows, will_persist, pex) == "persistent", rows
    for rows in range(9, 17):
        assert _path(rows, prows, will_persist, pex) == "other", rows
    for rows in range(17, 65):
        assert _path(rows, prows, will_persist, pex) == "persistent_compact16", rows


def test_wide_only_and_off(ns):
    persistent, rows_for, _ = ns
    c, w = persistent["COMPACT_MAX_ROWS"], persistent["WIDE_MAX_ROWS"]
    assert rows_for(False, True, False, c, w) == w
    assert rows_for(False, True, True, c, w) == w
    assert rows_for(False, False, True, c, w) is None
    assert rows_for(False, False, False, c, w) is None
