# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ops/dspark/dspark_drafter_inputs through the MiniMax-M3.1-Flash targets' drafter-inputs entry: the drafter's step
inputs (bonus, query / ctx positions, noise block) are bit for bit what the stock lines of
DFlashWorker.prepare_1st_drafter_inputs compute, with the target's own embedding (M3EmbedTokens), eager and in a CUDA
graph."""

import importlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.speculative.dflash import dflash_noise_block_embedding
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107,
    reason="the MiniMax-M3.1-Flash targets' drafter inputs run on sm_107 (Rubin) only",
)

_ROOT = "tensorrt_llm._torch.modeling_v2.models.minimax_m3"
VOCAB, HIDDEN, MASK_ID, SLOTS = 1000, 6144, 997, 20


def _target(tp):
    return importlib.import_module(f"{_ROOT}.minimax_m3_1_flash_nvfp4__sm_107__{tp}.dspark")


def _stock(embed, accepted, nacc, slots, ctx_len, max_ctx, trained, block, kp1):
    """The stock lines of prepare_1st_drafter_inputs' generation branch, verbatim."""
    bonus_idx = (nacc - 1).clamp_min(0).long().unsqueeze(1)
    bonus = accepted.gather(1, bonus_idx).squeeze(1).long()
    ctx_len_gen = ctx_len[slots]
    j_block = torch.arange(0, block, dtype=torch.long, device="cuda")
    offsets_kp1 = torch.arange(0, kp1, dtype=torch.long, device="cuda")
    ctx_len_now = (ctx_len_gen + nacc.long()).clamp_(max=max_ctx)
    query_position_ids = ctx_len_now.unsqueeze(1) + j_block.unsqueeze(0)
    ctx_position_ids = ctx_len_gen.unsqueeze(1) + offsets_kp1.unsqueeze(0)
    noise = dflash_noise_block_embedding(embed, bonus, MASK_ID, block, trained)
    return bonus, query_position_ids, ctx_position_ids, noise


def _case(n, k, acc_dtype, seed, max_ctx):
    g = torch.Generator(device="cuda").manual_seed(seed)
    kp1 = k + 1
    accepted = torch.randint(0, VOCAB, (n, kp1), generator=g, device="cuda").to(acc_dtype)
    accepted[0, :] = -1  # a padding request: its bonus id is outside the table
    nacc = torch.randint(1, kp1 + 1, (n,), generator=g, device="cuda").int()
    slots = torch.randperm(SLOTS, generator=g, device="cuda")[:n]
    ctx_len = torch.randint(0, max_ctx + 1, (SLOTS,), generator=g, device="cuda").long()
    ctx_len[slots[-1]] = max_ctx - 1  # runs into the clamp
    return accepted, nacc, slots, ctx_len


def _embed(tp):
    g = torch.Generator(device="cuda").manual_seed(7)
    table = torch.randn(VOCAB, HIDDEN, generator=g, device="cuda").bfloat16()
    return _target(tp).M3EmbedTokens(SimpleNamespace(w={"embed": table}))


def _equal(a, b):
    assert len(a) == len(b) == 4, f"expected 4 drafter inputs, got {len(a)} and {len(b)}"
    return all(
        x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y) for x, y in zip(a, b)
    )


@pytest.mark.parametrize("tp", ["tp2", "tp8"])
@pytest.mark.parametrize("k", [3, 7])
@pytest.mark.parametrize("acc_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("trained", [True])
def test_inputs_are_the_stock_inputs_bit_for_bit(tp, k, acc_dtype, trained):
    embed = _embed(tp)
    mask_row = (torch.randn(HIDDEN, device="cuda") * 3).bfloat16() if trained else None
    for n in (1, 8):
        for seed in range(2):
            accepted, nacc, slots, ctx_len = _case(n, k, acc_dtype, seed, max_ctx=4096)
            args = (embed, accepted, nacc, slots, ctx_len, 4096)
            ref = _stock(*args, mask_row, k, k + 1)
            got = _target(tp).s10c_c_drafter_inputs(*args, MASK_ID, mask_row, k, k + 1)
            assert got is not None
            torch.cuda.synchronize()
            assert _equal(ref, got), (n, seed)


def test_inputs_in_a_cuda_graph():
    embed = _embed("tp8")
    accepted, nacc, slots, ctx_len = _case(8, 3, torch.int32, 0, max_ctx=4096)
    fn = _target("tp8").s10c_c_drafter_inputs
    fn(embed, accepted, nacc, slots, ctx_len, 4096, MASK_ID, None, 3, 4)  # compile outside capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            got = fn(embed, accepted, nacc, slots, ctx_len, 4096, MASK_ID, None, 3, 4)
    torch.cuda.current_stream().wait_stream(s)
    a2, n2, s2, c2 = _case(8, 3, torch.int32, 1, max_ctx=4096)
    accepted.copy_(a2), nacc.copy_(n2), slots.copy_(s2), ctx_len.copy_(c2)
    g.replay()
    ref = _stock(embed, accepted, nacc, slots, ctx_len, 4096, None, 3, 4)
    torch.cuda.synchronize()
    assert _equal(ref, got)


def _dsi():
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import (
        dspark_drafter_inputs as dsi,
    )

    if dsi.bookkeep_op() is None:
        pytest.skip("this build has no minimax_m31_dspark_drafter_inputs_bookkeep")
    return dsi


def _ctx_len_refresh():
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import spec_bookkeep

    if not spec_bookkeep.available():
        pytest.skip("this build has no minimax_m31_ctx_len_refresh")
    return spec_bookkeep.ctx_len_refresh


def _bk_case(n, nacc_dtype, pos_dtype, kv_dtype, seed, num_slots):
    g = torch.Generator(device="cuda").manual_seed(seed)
    kp1 = 8
    accepted = torch.randint(0, VOCAB, (n, kp1), generator=g, device="cuda").int()
    accepted[0, :] = -1
    nacc = torch.randint(1, kp1 + 1, (n,), generator=g, device="cuda").to(nacc_dtype)
    # few distinct slots on odd seeds: duplicate slots, where the last request naming a slot sets it
    hi = num_slots if seed % 2 == 0 else 3
    slots = torch.randint(0, hi, (n,), generator=g, device="cuda")
    stored = torch.rand(num_slots, generator=g, device="cuda") < 0.6
    ctx_len = torch.randint(0, 4096, (num_slots,), generator=g, device="cuda").long()
    nct = seed % 3
    pos = torch.randint(0, 5200, (nct + kp1 * n + 2,), generator=g, device="cuda").to(pos_dtype)
    kv_lens = torch.randint(0, 1 << 20, (n + 3,), generator=g, device="cuda").to(kv_dtype)
    kv_lens[-4] = torch.iinfo(kv_dtype).max  # wraps on the increment, as the in-place add does
    seq_lens = torch.randint(0, 9, (n + 2,), generator=g, device="cuda").int()
    return accepted, nacc, slots, stored, ctx_len, nct, pos, kv_lens, seq_lens


def _separate(dsi, refresh, table, mask_row, case, n, max_ctx=5000):
    """The launches the bookkeeping launch replaces, in their order: the KV-length rewind lines, the stored-context
    length refresh op, the inputs op and the sequence-length fill."""
    accepted, nacc, slots, stored, ctx_len, nct, pos, kv_lens, seq_lens = case
    rewind = 1 - nacc
    kv_lens[:n] += 1
    refresh(ctx_len, stored, slots, pos, n, nct, 8, max_ctx, True)
    out = dsi.drafter_inputs(accepted, nacc, slots, ctx_len, max_ctx, table, mask_row, 7, 8)
    seq_lens[:n] = 8
    return out, rewind


def _fused(dsi, table, mask_row, case, n, rewind, max_ctx=5000):
    accepted, nacc, slots, stored, ctx_len, nct, pos, kv_lens, seq_lens = case
    return dsi.drafter_inputs_bookkeep(
        accepted,
        nacc,
        slots,
        ctx_len,
        max_ctx,
        table,
        mask_row,
        7,
        8,
        stored,
        pos,
        nct,
        8,
        max_ctx,
        kv_lens=kv_lens,
        rewind=rewind,
        seq_lens=seq_lens,
        seq_value=8,
    )


@pytest.mark.parametrize("n", [1, 8, 10, 33])
@pytest.mark.parametrize(
    "nacc_dtype,pos_dtype,kv_dtype",
    [
        (torch.int32, torch.int32, torch.int32),
        (torch.int64, torch.int64, torch.int64),
        (torch.int32, torch.int64, torch.int64),
    ],
)
def test_bookkeep_launch_is_the_separate_launches_bit_for_bit(n, nacc_dtype, pos_dtype, kv_dtype):
    dsi, refresh = _dsi(), _ctx_len_refresh()
    g = torch.Generator(device="cuda").manual_seed(11)
    table = torch.randn(VOCAB, HIDDEN, generator=g, device="cuda").bfloat16()
    mask_row = table[MASK_ID]
    for seed in range(6):
        case_a = _bk_case(n, nacc_dtype, pos_dtype, kv_dtype, seed, SLOTS)
        case_b = tuple(t.clone() if isinstance(t, torch.Tensor) else t for t in case_a)
        ref, rewind_ref = _separate(dsi, refresh, table, mask_row, case_a, n)
        rewind = torch.full((n + 4,), -7, dtype=nacc_dtype, device="cuda")
        got = _fused(dsi, table, mask_row, case_b, n, rewind)
        torch.cuda.synchronize()
        assert got is not None and _equal(ref, got), (n, seed)
        assert torch.equal(case_a[4], case_b[4]), ("ctx_len", n, seed)
        assert torch.equal(case_a[7], case_b[7]), ("kv_lens", n, seed)
        assert torch.equal(case_a[8], case_b[8]), ("seq_lens", n, seed)
        assert torch.equal(rewind[:n], rewind_ref) and bool((rewind[n:] == -7).all())


def test_bookkeep_launch_in_a_cuda_graph():
    dsi, refresh = _dsi(), _ctx_len_refresh()
    g = torch.Generator(device="cuda").manual_seed(12)
    table = torch.randn(VOCAB, HIDDEN, generator=g, device="cuda").bfloat16()
    mask_row = table[MASK_ID]
    n = 10
    case_b = _bk_case(n, torch.int32, torch.int32, torch.int32, 1, SLOTS)
    rewind = torch.zeros(n, dtype=torch.int32, device="cuda")
    _fused(dsi, table, mask_row, case_b, n, rewind)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(graph, stream=s):
            got = _fused(dsi, table, mask_row, case_b, n, rewind)
    torch.cuda.current_stream().wait_stream(s)
    for seed in (4, 7):  # the captured context-token count (seed % 3 == 1)
        new = _bk_case(n, torch.int32, torch.int32, torch.int32, seed, SLOTS)
        for dst, src in zip(case_b, new):
            if isinstance(dst, torch.Tensor):
                dst.copy_(src)
        case_a = tuple(t.clone() if isinstance(t, torch.Tensor) else t for t in case_b)
        ref, rewind_ref = _separate(dsi, refresh, table, mask_row, case_a, n)
        graph.replay()
        torch.cuda.synchronize()
        assert _equal(ref, got) and torch.equal(rewind, rewind_ref)
        assert all(torch.equal(case_a[i], case_b[i]) for i in (4, 7, 8))
