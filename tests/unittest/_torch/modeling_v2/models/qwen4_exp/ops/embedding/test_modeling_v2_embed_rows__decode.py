# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the `embed_rows__decode` entry: its certified cells."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.embedding.embed_rows__decode import (  # noqa: E501
    embed_rows,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import (  # noqa: E402,F401 — path above; fixture by name
    ULP,
    assert_within_ulp,
    certifying,
)

assert torch.cuda.is_available(), "the MoE and dense entries require a CUDA device"

DEV = "cuda"


def _seed(text: str) -> int:
    return zlib.crc32(text.encode())


# ------------------------------------------------------------------ embed_rows__decode ---


def _check_embed_rows(cell):
    """Bitwise the reference over int32 and int64 ids (-1 clamped); a captured launch replays."""
    rows, copies, clamp = cell.spec["rows"], cell.spec["copies"], cell.spec["clamp"]
    g = torch.Generator(device=DEV).manual_seed(_seed(cell.why))
    table = torch.randn(1000, cell.spec.get("hidden", 2560), device=DEV, generator=g)
    table = table.to(torch.bfloat16)
    for dtype in (torch.int32, torch.int64):
        ids = torch.randint(0, 1000, (rows,), device=DEV, generator=g).to(dtype)
        if clamp:
            ids[-1] = -1
        got = embed_rows(ids, table, copies, clamp)
        assert torch.equal(
            got.view(torch.int16), embed_rows.reference(ids, table, copies, clamp).view(torch.int16)
        )
    static = ids.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = embed_rows(static, table, copies, clamp)
    static.copy_(torch.randint(0, 1000, (rows,), device=DEV, generator=g).to(static.dtype))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, embed_rows.reference(static, table, copies, clamp))


# ------------------------------------------------------------------ certified cells ---

#: The Qwen4 ModelCores' embedding rows (hidden 2048): the trunk's four streams, and the draft
#: layer's one copy with negative ids clamped.
_QWEN4_CELLS = tuple(
    Cell(why=why, spec=dict(rows=rows, copies=copies, clamp=clamp, hidden=2048))
    for why, rows, copies, clamp in (
        ("Qwen4 MTP-3 verify of 1 request, every layout: 4 rows x 4 streams of 2048", 4, 4, False),
        ("Qwen4 tp1 largest verify step: 640 rows x 4 streams of 2048", 640, 4, False),
        ("Qwen4 draft step at every layout: 1 row of 2048, clamped", 1, 1, True),
        ("Qwen4 tp1 draft over a 32768-row prefill step: rows of 2048, clamped", 32768, 1, True),
    )
)  # fmt: skip

#: The shapes each Qwen4 ModelCore calls this entry with, by ModelCore directory.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_CELLS,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_CELLS,
}

CELLS = certified_cells(embed_rows, TARGET_CELLS)

#: Each entry, its cells (its own and the ModelCores'), and its checker, which builds a cell's
#: operands and compares entry and `reference`.
_CELL_CHECKS = ((embed_rows, CELLS, _check_embed_rows),)
CASES = [(entry, check, cell) for entry, cells, check in _CELL_CHECKS for cell in cells]


@pytest.mark.parametrize(
    "entry, check, cell", CASES, ids=[f"{type(e).__name__}-{c.why[:40]}" for e, _, c in CASES]
)
def test_certified_cells(entry, check, cell, certifying):  # noqa: F811 — fixture by name
    certifying(entry)
    check(cell)
