# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.native_decode_page_metadata import (
    form_pages,
)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)
@pytest.mark.parametrize("encoded,index_scale", [(1, 1), (24, 32)])
def test_physical_pages_sizes_and_slot_vectors_change_in_a_replayed_graph(encoded, index_scale):
    d = torch.device("cuda")
    width = 1027
    source = (torch.arange(width, device=d, dtype=torch.int32) * 6 - 3) * encoded
    bounds = torch.tensor([width, 1020], device=d, dtype=torch.int32)
    idx = torch.zeros((1, width), device=d, dtype=torch.int32)
    latent = torch.zeros_like(idx)
    seq = torch.full((1,), 8, device=d, dtype=torch.int32)
    kv = torch.full_like(seq, 66)
    req = torch.empty(8, device=d, dtype=torch.int32)
    fp = req.long()
    sf = fp.clone()
    ptr = fp[:2].clone()
    cache = ptr.clone()

    def step():
        form_pages(
            source,
            bounds,
            idx,
            latent,
            seq,
            kv,
            req,
            fp,
            sf,
            ptr,
            cache,
            encoded_scale=encoded,
            index_scale=index_scale,
            slots=793,
            page_size=64,
            dim=128,
            quant=128,
        )

    step()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    for end, ia, ib, nq in [
        (66, 1027, 1020, 8),
        (64, 7, 5, 8),
        (0, 31, 0, 8),
        (315, 66, 4, 4),
        (64001, 1023, 1021, 8),
    ]:
        idx.fill_(113)
        latent.fill_(-9)
        req.fill_(-1)
        fp.fill_(-3)
        sf.fill_(-5)
        kv.fill_(end)
        seq.fill_(nq)
        bounds.copy_(torch.tensor([ia, ib], device=d, dtype=torch.int32))
        source[1] = 57 * encoded
        g.replay()
        expected = (source // encoded).clamp(0, 792)
        assert torch.equal(idx[0, :ia], expected[:ia] * index_scale) and torch.all(
            idx[0, ia:] == 113
        )
        assert torch.equal(latent[0, :ib], expected[:ib]) and torch.all(latent[0, ib:] == -9)
        assert ptr.tolist() == [0, end] and cache.tolist() == [0, end - nq]
        p = torch.arange(nq, device=d, dtype=torch.int64) + end - nq
        b = (p // 64).clamp(0, width - 1)
        page = torch.where(b < ia, expected[b].long() * index_scale, 113)
        assert torch.equal(fp[:nq], page * 64 * 132 + (p % 64) * 128)
        assert torch.equal(sf[:nq], page * 64 * 132 + 64 * 128 + (p % 64) * 4)
        assert torch.all(req[:nq] == 0) and torch.all(req[nq:] == -1)
        assert torch.all(fp[nq:] == -3) and torch.all(sf[nq:] == -5)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)
@pytest.mark.parametrize("rank", [0, 7, 15])
def test_native_key_stripes_use_current_pages_and_the_scheduler_matches(rank):
    from types import SimpleNamespace

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.dsa_key_shard import (
        key_shard_prepare_rows,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.paged_mqa_schedule import (
        paged_mqa_schedule,
    )

    d = torch.device("cuda")
    w = 16448
    ns = 152
    sizes = torch.tensor([w, w], device=d, dtype=torch.int32)
    src = torch.arange(w, dtype=torch.int32, device=d) * 24
    idx = torch.zeros((1, w), device=d, dtype=torch.int32)
    bt = idx.clone()
    seq = torch.tensor([8], device=d, dtype=torch.int32)
    kv = seq.clone()
    req = torch.empty(8, dtype=torch.int32, device=d)
    fp = req.long()
    scale = fp.clone()
    a = fp[:2].clone()
    b = a.clone()

    def state():
        return SimpleNamespace(
            world=16,
            rank=rank,
            num_sms=ns,
            ctx_lens=seq.clone(),
            row_lens=req.clone(),
            kv_lens=seq.clone(),
            block_table=torch.full((1, 1032), -91, device=d, dtype=torch.int32),
            sched=torch.zeros((ns + 1, 2), device=d, dtype=torch.int32),
        )

    x, y = state(), state()

    def fused():
        form_pages(
            src,
            sizes,
            idx,
            bt,
            seq,
            kv,
            req,
            fp,
            scale,
            a,
            b,
            encoded_scale=24,
            index_scale=32,
            slots=w,
            page_size=64,
            dim=128,
            quant=128,
            shard=x,
            index_lens=kv,
        )

    fused()
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        fused()
    for length in (0, 6, 63, 64, 65, 1025, 147456, 196591, 206085, 600000):
        src[15] = (length % w) * 24
        kv.fill_(length)
        x.block_table.fill_(-91)
        y.block_table.fill_(-91)
        cg.replay()
        key_shard_prepare_rows(
            kv, idx, y.block_table, y.ctx_lens, y.row_lens, rank, 16, 8, y.kv_lens
        )
        paged_mqa_schedule(y.ctx_lens.reshape(1, 1), 64, ns, y.sched)
        for k in ("block_table", "row_lens", "ctx_lens", "kv_lens", "sched"):
            assert torch.equal(getattr(x, k), getattr(y, k)), (length, rank, k)
