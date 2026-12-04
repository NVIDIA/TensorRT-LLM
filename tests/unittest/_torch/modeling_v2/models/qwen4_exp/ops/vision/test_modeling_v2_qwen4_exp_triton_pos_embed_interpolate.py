# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the vision tower's `triton_pos_embed_interpolate` entry: every certified cell
against the entry's `reference`."""

from __future__ import annotations

import zlib

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.vision.triton_pos_embed_interpolate import (  # noqa: E501
    triton_pos_embed_interpolate,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import (  # noqa: E402,F401 — path above; fixture by name
    ULP,
    assert_within_ulp,
    certifying,
)

_needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


NUM_GRID = 48
VISION_HIDDEN = 1152


def _pos_embed_compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """4 bf16 ulp per element, 1 ulp relative RMS: the op rounds its corner weights to bf16 and
    multiply-adds in bf16, against the exact value (measured worst 3.5 / 0.75)."""
    assert out.dtype == torch.bfloat16, out.dtype
    assert_within_ulp(out.float(), ref, element_ulp=4.0, rms_ulp=1.0, ulp=ULP[torch.bfloat16])


def _pos_table(seed: int, num_grid: int = NUM_GRID, hidden: int = VISION_HIDDEN) -> torch.Tensor:
    """A smooth `[num_grid**2, hidden]` bf16 table, as a learned 2-D position table is."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    coarse = torch.randn(1, hidden, 12, 12, generator=g, device="cuda")
    up = F.interpolate(coarse, size=(num_grid, num_grid), mode="bicubic", align_corners=True)
    up = up[0].permute(1, 2, 0) + 0.1 * torch.randn(
        num_grid, num_grid, hidden, generator=g, device="cuda"
    )
    return up.reshape(num_grid * num_grid, hidden).to(torch.bfloat16).contiguous()


def _resize64(table, t, h, w, m_size, *, align=True, raster=False, swap=False):
    """torch's bilinear resize in fp64, in merge order unless `raster`."""
    num_grid = int(round(table.shape[0] ** 0.5))
    grid = table.double().view(num_grid, num_grid, -1)
    if swap:
        grid = grid.transpose(0, 1)
    src = grid.permute(2, 0, 1).unsqueeze(0).contiguous()
    out = F.interpolate(src, size=(h, w), mode="bilinear", align_corners=align)[0].permute(1, 2, 0)
    if raster:
        rows = out.reshape(h * w, -1)
    else:
        rows = (
            out.reshape(h // m_size, m_size, w // m_size, m_size, -1)
            .permute(0, 2, 1, 3, 4)
            .reshape(h * w, -1)
        )
    return rows.repeat(t, 1) if t > 1 else rows


def _pos_embed_args(spec, table):
    return (table, *(spec[k] for k in ("t", "h", "w", "num_grid_per_side", "m_size", "dtype")))


def _check_pos_embed(cell) -> None:
    spec = cell.spec
    t, h, w, m_size = spec["t"], spec["h"], spec["w"], spec["m_size"]
    table = _pos_table(
        zlib.crc32(cell.why.encode()) % 2**31, spec["num_grid_per_side"], spec["hidden"]
    )
    before = table.clone()

    out = triton_pos_embed_interpolate(*_pos_embed_args(spec, table))
    assert out.shape == (t * h * w, spec["hidden"]) and out.dtype == spec["dtype"]
    assert torch.equal(table, before) and out.data_ptr() != table.data_ptr()

    ref = triton_pos_embed_interpolate.reference(*_pos_embed_args(spec, table))
    _pos_embed_compare(out, ref)

    # An independent fp64 implementation confirms the reference.
    torch.testing.assert_close(ref, _resize64(table, t, h, w, m_size).float())

    # The band refuses each wrong variant of the function.
    for wrong in (dict(align=False), dict(raster=True), dict(swap=True)):
        with pytest.raises(AssertionError):
            _pos_embed_compare(out, _resize64(table, t, h, w, m_size, **wrong).float())


#: The Qwen4 vision tower's calls: its 48 x 48 table of 1152 (the entry's own geometry), merge 2;
#: the same at every layout, shared by the FP8 and the BF16 ModelCore.
_QWEN4_CELLS = (
    Cell(
        why="Qwen4 every layout, one 4x4 image grid: 16 rows",
        spec=dict(
            t=1,
            h=4,
            w=4,
            num_grid_per_side=NUM_GRID,
            m_size=2,
            dtype=torch.bfloat16,
            hidden=VISION_HIDDEN,
        ),
    ),
)

#: The shapes each ModelCore calls this entry with beyond its own cells, by ModelCore directory.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_CELLS,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_CELLS,
}

CELLS = certified_cells(triton_pos_embed_interpolate, TARGET_CELLS)

_ENTRIES = ((triton_pos_embed_interpolate, _check_pos_embed),)
CASES = [(op, check, cell) for op, check in _ENTRIES for cell in CELLS]


@_needs_gpu
@pytest.mark.parametrize(
    "entry,check,cell",
    CASES,
    ids=[f"{type(op).__name__}-{i}" for op, _ in _ENTRIES for i in range(len(CELLS))],
)
def test_certified_cells(entry, check, cell, certifying) -> None:  # noqa: F811 — fixture by name
    """Every certified cell against the entry's own reference."""
    certifying(entry)
    check(cell)
