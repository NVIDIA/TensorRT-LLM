# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the kda_mtp_decode_fp8 catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.attention.kda_mtp_decode_fp8 import (
    kda_mtp_decode_fp8 as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401
from test_modeling_v2_kda_mtp_decode import _make_inputs  # noqa: E402

assert torch.cuda.is_available(), "kda_mtp_decode_fp8 requires a CUDA device"


def _pad_up(x: int, m: int) -> int:
    return (x + m - 1) // m * m


def _dequant_mxfp8_r128c4(q: torch.Tensor, sf_flat: torch.Tensor) -> torch.Tensor:
    rows, k = q.shape
    cols = k // 32
    pr, pc = _pad_up(rows, 128), _pad_up(cols, 4)
    byte = (
        sf_flat.view(torch.uint8)
        .reshape(pr // 128, pc // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(pr, pc)[:rows, :cols]
    )
    sf = torch.where(byte > 0, (byte.to(torch.int32) << 23).view(torch.float32), 2.0**-127)
    return q.float() * sf.repeat_interleave(32, dim=1)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args = _make_inputs(cell.spec, zlib.crc32(cell.why.encode()) % 2**31)
    ref_q, ref_sf, ref_state, *_ = op.reference(*args)
    q_out, sf_out = op(*args)
    got_f = _dequant_mxfp8_r128c4(q_out, sf_out)
    ref_f = _dequant_mxfp8_r128c4(ref_q, ref_sf)
    rel = ((got_f - ref_f).norm() / ref_f.norm().clamp_min(1e-6)).item()
    assert rel < 0.05, f"MXFP8 output rel err {rel:.3e}"
    torch.testing.assert_close(args[13].float(), ref_state.float(), rtol=2e-2, atol=2e-2)


def test_guards_refuse_out_of_bounds_slot() -> None:
    args = list(_make_inputs(op.CELLS[0].spec, 31))
    args[18][0] = 999
    with pytest.raises(AssertionError, match="out of recurrent_state bounds"):
        with validating(op):
            op(*args)
