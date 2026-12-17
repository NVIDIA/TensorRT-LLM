# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DRAFT_MERGE_MXFP8 on an SM107 GPU, at the DSpark drafter's shapes (64 query / 4 KV heads of 128, o_proj 8192 ->
6144, 7-row draft blocks).

``mv2_minimax_m3::minimax_m31_dflash_merge_later_keys_mxfp8`` writes the merged rows of
``minimax_m31_dflash_merge_later_keys`` and the E4M3 rows + whole swizzled scale buffer of ``mxfp8_quantize(out, True)``
bit for bit (padding rows' scales zeroed over a 0xFF-filled buffer), for every window and row count incl. rows without a
later key and two 128-row tiles; the merge hook + MXDRAFT-routed o_proj is the stock merge + o_proj bit for bit (eager
and replayed from a CUDA graph); rows outside the band publish nothing and run the stock merge; a perturbed lse changes
the output (negative control)."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    draft_merge_mxfp8 as dmm,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops


def _sm107() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


pytestmark = pytest.mark.skipif(
    not _sm107() or dmm.merge_op() is None,
    reason="needs an SM107 GPU and the native MXFP8 DFlash merge op",
)

HQ, HKV, D, HIDDEN = 64, 4, 128, 6144
SCALE = D**-0.5


def _operands(B, blk, gen, hq=HQ, hkv=HKV):
    rows = B * blk
    qkv = torch.randn((rows, (hq + 2 * hkv) * D), generator=gen, device="cuda").bfloat16()
    q = torch.randn((B, blk, hq, D), generator=gen, device="cuda").bfloat16()
    k = torch.randn((B, blk, hkv, D), generator=gen, device="cuda").bfloat16()
    v = qkv[:, (hq + hkv) * D :].reshape(B, blk, hkv, D)
    lse = (8.0 + torch.randn((rows, hq), generator=gen, device="cuda")).float()
    out0 = (torch.randn((rows, hq, D), generator=gen, device="cuda") * 0.5).bfloat16()
    return out0, lse, q, k, v


def _same(a, b):
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


@pytest.mark.parametrize("window_right", [-1, 0, 2, 127])
@pytest.mark.parametrize(
    "B,blk,hq,hkv", [(1, 7, 64, 4), (5, 7, 64, 4), (18, 7, 64, 4), (9, 16, 64, 4), (8, 16, 16, 2)]
)
def test_the_op_is_the_merge_and_the_quantize_bit_for_bit(B, blk, hq, hkv, window_right):
    gen = torch.Generator(device="cuda").manual_seed(B * 100 + blk + window_right)
    out0, lse, q, k, v = _operands(B, blk, gen, hq, hkv)
    rows = B * blk
    out0[0, 1, :32] = 0  # an all-zero K32 block
    want = out0.clone()
    family_ops().minimax_m31_dflash_merge_later_keys(want, lse, q, k, v, SCALE, window_right)
    want_q8, want_sf = torch.ops.trtllm.mxfp8_quantize(want.view(rows, -1), True)
    got = out0.clone()
    q8 = torch.empty((rows, hq * D), dtype=torch.float8_e4m3fn, device="cuda")
    sf = torch.full((dmm.scale_bytes(rows, hq * D),), 0xFF, dtype=torch.uint8, device="cuda")
    family_ops().minimax_m31_dflash_merge_later_keys_mxfp8(
        got, lse, q, k, v, SCALE, window_right, q8, sf
    )
    assert _same(got, want)
    assert _same(q8, want_q8)
    assert _same(sf, want_sf.view(-1))
