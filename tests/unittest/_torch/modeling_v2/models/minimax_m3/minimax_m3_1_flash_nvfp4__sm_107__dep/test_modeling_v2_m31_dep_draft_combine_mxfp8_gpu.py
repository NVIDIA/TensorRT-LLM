# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DRAFT_COMBINE_MXFP8 on an SM107 GPU, at the DSpark drafter's shapes (64 query / 4 KV heads
of 128, window 4095, page 64, o_proj 8192 -> 6144, 7-row draft blocks).

``fa4_combine_mxfp8.combine_mxfp8`` in place of FlashAttention-4's split-KV combine writes FlashAttention-4's BF16
output bit for bit, and the E4M3 rows + whole swizzled scale buffer of ``trtllm::mxfp8_quantize(out, True)`` bit for
bit (pad rows' scales zeroed over a 0xFF-filled buffer), and zero-fills the given buffer, at FlashAttention-4's split
heuristic and forced split counts."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    draft_attn_fa4,
)


def _sm107() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


pytestmark = pytest.mark.skipif(
    not _sm107()
    or draft_attn_fa4.fa4_forward() is None
    or draft_attn_fa4._combine_kernels() is None,
    reason="needs an SM107 GPU with flash_attn.cute",
)

HQ, HKV, D, PS, BLK, LEFT, HIDDEN = 64, 4, 128, 64, 7, 4095, 6144


def _case(batch, ctx, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    seq = (ctx + torch.randint(0, 300, (batch,), generator=gen, device="cuda")).to(torch.int32)
    width = int(seq.max()) // PS + 2
    pages = batch * width + 1
    cache = torch.randn(pages, 2, HKV, PS, D, generator=gen, device="cuda").to(torch.bfloat16)
    tables = (1 + torch.arange(batch * width, device="cuda", dtype=torch.int32)).view(batch, width)
    query = (torch.randn(batch, BLK, HQ, D, generator=gen, device="cuda") * 2).to(torch.bfloat16)
    if batch >= 3:
        query[1] *= 40.0
        query[2] *= 1e-3
    return query, cache, tables, seq


def _same(a, b):
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


def _forward(query, cache, tables, seq, out, splits):
    draft_attn_fa4.fa4_forward()(
        query,
        cache[:, 0].transpose(1, 2),
        cache[:, 1].transpose(1, 2),
        seqused_k=seq,
        page_table=tables,
        softmax_scale=D**-0.5,
        causal=False,
        window_size_left=LEFT,
        window_size_right=LEFT,
        num_splits=splits,
        pack_gqa=True,
        tile_mn=(128, PS),
        out=out,
    )


@pytest.mark.parametrize("with_zero", [True, False])
@pytest.mark.parametrize("splits", [0, 2, 3, 6, 16])
@pytest.mark.parametrize("batch, ctx", [(1, 300), (5, 5000), (10, 9000), (19, 7000)])
def test_the_fused_combine_is_fa4_and_the_quantize_bit_for_bit(batch, ctx, splits, with_zero):
    kernels = draft_attn_fa4._combine_kernels()
    query, cache, tables, seq = _case(batch, ctx, seed=batch * 10 + splits)
    rows = batch * BLK
    want = torch.empty_like(query)
    _forward(query, cache, tables, seq, want, splits)
    want_q8, want_sf = torch.ops.trtllm.mxfp8_quantize(want.view(rows, -1), True)
    got = torch.full_like(query, float("nan"))
    q8 = torch.empty((rows, HQ * D), dtype=torch.float8_e4m3fn, device="cuda")
    sf = torch.full((kernels.scale_bytes(rows, HQ * D),), 0xFF, dtype=torch.uint8, device="cuda")
    zero = torch.full((rows, HIDDEN), float("nan"), dtype=torch.bfloat16, device="cuda")
    globals_ = draft_attn_fa4.fa4_forward().__globals__
    stock = globals_["_flash_attn_fwd_combine"]
    taken = []

    def combine(out_partial, lse_partial, out, lse=None, cu_seqlens=None, seqused=None):
        assert lse is None and cu_seqlens is None and seqused is None
        assert kernels.supported(out_partial, lse_partial, out)
        kernels.combine_mxfp8(
            out_partial, lse_partial, out, q8, sf, enable_pdl=True, zero=zero if with_zero else None
        )
        taken.append(out_partial.shape[0])

    globals_["_flash_attn_fwd_combine"] = combine
    try:
        _forward(query, cache, tables, seq, got, splits)
    finally:
        globals_["_flash_attn_fwd_combine"] = stock
    torch.cuda.synchronize()
    if not taken:
        pytest.skip("FlashAttention-4 ran this call without a split-KV combine")
    assert _same(got, want)
    assert _same(q8, want_q8)
    assert _same(sf, want_sf.view(-1))
    assert bool((zero == 0).all()) if with_zero else bool(zero.isnan().all())
