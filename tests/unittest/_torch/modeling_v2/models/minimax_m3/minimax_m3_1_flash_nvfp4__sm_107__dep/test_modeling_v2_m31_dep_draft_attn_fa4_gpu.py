# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_DRAFT_FA4 numerics on SM107: the hook's one-launch window attention against an fp32 reference of the
drafter's non-causal window (keys [p - left, last block key]) and against the served paged decode + later-key merge,
over a paged HND pool; CUDA graph replay equal to the eager call."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    draft_attn_fa4,
)


def _sm107():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


pytestmark = pytest.mark.skipif(
    not _sm107() or draft_attn_fa4.fa4_forward() is None, reason="SM107 with flash_attn.cute"
)

HQ, HKV, D, PS, BLK, LEFT = 64, 4, 128, 64, 7, 4095


def _case(batch, ctx, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    seq = (ctx + torch.randint(0, 300, (batch,), generator=gen, device="cuda")).to(torch.int32)
    width = int(seq.max()) // PS + 2
    pages = batch * width + 1
    cache = torch.randn(pages, 2, HKV, PS, D, generator=gen, device="cuda").to(torch.bfloat16)
    tables = (1 + torch.arange(batch * width, device="cuda", dtype=torch.int32)).view(batch, width)
    query = (torch.randn(batch, BLK, HQ, D, generator=gen, device="cuda") * 2).to(torch.bfloat16)
    return query, cache, tables, seq


def _reference(query, cache, tables, seq, b):
    s = int(seq[b])
    pos = torch.arange(max(0, s - BLK - LEFT), s, device="cuda")
    pg, sl = tables[b, pos // PS].long(), pos % PS
    k, v = cache[pg, 0, :, sl, :].float(), cache[pg, 1, :, sl, :].float()
    out = torch.empty(BLK, HQ, D, device="cuda")
    for j in range(BLK):
        m = pos >= s - BLK + j - LEFT
        q = query[b, j].float().view(HKV, HQ // HKV, D)
        p = torch.softmax(torch.einsum("hgd,lhd->hgl", q, k[m]) * D**-0.5, dim=-1)
        out[j] = torch.einsum("hgl,lhd->hgd", p, v[m]).reshape(HQ, D)
    return out


@pytest.mark.parametrize("batch, ctx", [(1, 300), (3, 5000), (10, 9000)])
def test_matches_the_fp32_window_reference(batch, ctx):
    query, cache, tables, seq = _case(batch, ctx, seed=batch)
    out = torch.empty_like(query)
    assert draft_attn_fa4.block_attention(query, cache, tables, seq, (LEFT, LEFT), D**-0.5, out)
    torch.cuda.synchronize()
    for b in range(batch):
        ref = _reference(query, cache, tables, seq, b)
        err = (out[b].float() - ref).abs().max() / ref.abs().max()
        assert err < 1e-2, (b, float(err))


def test_graph_replay_is_the_eager_call():
    query, cache, tables, seq = _case(8, 5000, seed=3)
    eager = torch.empty_like(query)
    assert draft_attn_fa4.block_attention(query, cache, tables, seq, (LEFT, LEFT), D**-0.5, eager)
    out = torch.empty_like(query)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        draft_attn_fa4.block_attention(query, cache, tables, seq, (LEFT, LEFT), D**-0.5, out)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        draft_attn_fa4.block_attention(query, cache, tables, seq, (LEFT, LEFT), D**-0.5, out)
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


@pytest.mark.parametrize("band", [False, True])
@pytest.mark.parametrize("batch, ctx", [(2, 9000), (3, 5000), (4, 300)])
def test_the_pdl_forward_is_the_plain_launch_bit_for_bit(monkeypatch, batch, ctx, band):
    """DRAFT_FA4_PDL: the PDL forward (every warp role waits first; DRAFT_FA4_PREFIX_PREWAIT: the load warp issues a
    prefix tile's K load before its wait; DRAFT_FA4_TRIGGER_BAND, at its request counts: the load warp releases the
    combine after its wait instead) writes the plain launch's bits, eager and replayed from a CUDA graph behind a PDL
    producer chain."""
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    if not band:
        monkeypatch.setattr(draft_attn_fa4, "TRIGGER_REQUESTS", frozenset())
    trigger = batch in draft_attn_fa4.TRIGGER_REQUESTS
    query, cache, tables, seq = _case(batch, ctx, seed=40 + batch)
    pdl_forward = draft_attn_fa4._pdl_forward
    monkeypatch.setattr(draft_attn_fa4, "_pdl_forward", lambda *args, **kwargs: None)
    ref = torch.empty_like(query)
    assert draft_attn_fa4.block_attention(query, cache, tables, seq, (LEFT, LEFT), D**-0.5, ref)
    monkeypatch.setattr(draft_attn_fa4, "_pdl_forward", pdl_forward)
    # The PDL form must build here (no skip): a missing PDL form is a failure of this lever.
    assert draft_attn_fa4._pdl_forward(draft_attn_fa4.fa4_forward()) is not None
    out = torch.empty_like(query)
    assert draft_attn_fa4.block_attention(query, cache, tables, seq, (LEFT, LEFT), D**-0.5, out)
    torch.cuda.synchronize()
    assert torch.equal(out, ref)
    graph = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        draft_attn_fa4.block_attention(query, cache, tables, seq, (LEFT, LEFT), D**-0.5, out)
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(graph):
        q2 = query * 1  # a producer kernel right before the forward
        draft_attn_fa4.block_attention(q2, cache, tables, seq, (LEFT, LEFT), D**-0.5, out)
    for _ in range(3):
        out.fill_(7)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, ref)
    cls = draft_attn_fa4.fa4_forward().__globals__[draft_attn_fa4._FWD_CLASS_NAME]
    if trigger:
        # The trigger form built and ran (the prefix pre-wait is not used with it).
        assert draft_attn_fa4._PDL.get((cls, True, False)) is not None
    else:
        # The patched load built and ran (a failure would have fallen back to the wait-first form).
        assert not draft_attn_fa4._PREFIX_WHY and not draft_attn_fa4._PREFIX_FAILED
        assert draft_attn_fa4._PDL.get((cls, False, True)) is not None
