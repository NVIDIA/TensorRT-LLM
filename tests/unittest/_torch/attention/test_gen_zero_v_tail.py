# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TRTLLM_FP8_GEN_ZERO_V_TAIL / TRTLLM_DFLASH_ZERO_V_TAIL: ``zero_v_tails`` zeroes the V rows at and past each
sequence's KV length in its last page, and nothing else (target FP8 sub-page pool and the DFlash drafter's BF16
``[pages, K/V, heads, page, dim]`` pool). The decode-kernel end-to-end check (NaN without, finite and bitwise-clean
with) is run outside this suite."""

import pytest
import torch

import tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen as fg

PAGE, HEADS, DIM = 32, 4, 16
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
LENS = [[6], [157158 % 4096 + 1], [32], [64, 1], [33, 31, 96, 7], [4097, 0, 65, 2048]]


def _target(lens, device):
    """Sub-page pool ``[2 * blocks + spare, H, page, D]`` (no zero bytes) and its ``[B, 2, pages]`` table."""
    nb = [max(-(-n // PAGE), 1) for n in lens]
    pool = torch.randint(
        1, 256, (2 * sum(nb) + 3, HEADS, PAGE, DIM), dtype=torch.uint8, device=device
    )
    tables = torch.zeros(len(lens), 2, max(nb), dtype=torch.int32, device=device)
    nxt = 0
    for r, k in enumerate(nb):
        for b in range(k):
            tables[r, 0, b], tables[r, 1, b] = nxt, nxt + 1
            nxt += 2
    return pool.view(torch.float8_e4m3fn), tables


def _expected(before_v, v_table, lens):
    exp = before_v.clone()
    for r, n in enumerate(lens):
        if n > 0 and n % PAGE:
            exp[int(v_table[r, (n - 1) // PAGE]), :, n % PAGE :, :] = 0
    return exp


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lens", LENS)
def test_target_only_the_v_tail_of_the_last_page_is_zeroed(device, lens):
    pool, tables = _target(lens, device)
    before = pool.view(torch.uint8).clone()
    kv_lens = torch.tensor(lens, dtype=torch.int32, device=device)
    fg.zero_v_tails(pool, tables[:, 1, :], kv_lens, len(lens), PAGE)
    assert torch.equal(pool.view(torch.uint8), _expected(before, tables[:, 1, :], lens))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lens", LENS)
def test_dflash_layout_only_the_v_tail_is_zeroed(device, lens):
    nb = [max(-(-n // PAGE), 1) for n in lens]
    cache = torch.randint(
        1, 1 << 15, (sum(nb) + 2, 2, HEADS, PAGE, DIM), dtype=torch.int16, device=device
    )
    cache = cache.view(torch.bfloat16)
    table = torch.zeros(len(lens), max(nb), dtype=torch.int32, device=device)
    nxt = 0
    for r, k in enumerate(nb):
        table[r, :k] = torch.arange(nxt, nxt + k, dtype=torch.int32)
        nxt += k
    before = cache.view(torch.int16).clone()
    kv_lens = torch.tensor(lens, dtype=torch.int32, device=device)
    fg.zero_v_tails(cache[:, 1], table, kv_lens, len(lens), PAGE)
    after = cache.view(torch.int16)
    assert torch.equal(after[:, 0], before[:, 0])  # K untouched
    assert torch.equal(after[:, 1], _expected(before[:, 1], table, lens))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_triton_matches_the_torch_reference_bitwise():
    g = torch.Generator().manual_seed(7)
    lens = torch.randint(0, 3000, (29,), generator=g).tolist()
    pool, tables = _target(lens, "cuda")
    ref = pool.clone()
    kv_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    fg.zero_v_tails(pool, tables[:, 1, :], kv_lens, len(lens), PAGE)
    fg._zero_v_tails_reference(ref, tables[:, 1, :], kv_lens, len(lens), PAGE)
    assert torch.equal(pool.view(torch.uint8), ref.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_batch_prefix_only_and_cuda_graph_replay(monkeypatch):
    lens = [5, 40, 77]
    pool, tables = _target(lens, "cuda")
    kv_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    before = pool.view(torch.uint8).clone()
    fg.zero_v_tails(
        pool, tables[:, 1, :], kv_lens, 2, PAGE
    )  # the third sequence is outside the batch
    assert torch.equal(pool.view(torch.uint8), _expected(before, tables[:, 1, :], lens[:2]))
    # Captured once, replayed on refreshed bytes / lengths: the graph reads both at replay time.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fg.zero_v_tails(pool, tables[:, 1, :], kv_lens, 3, PAGE)
    pool.view(torch.uint8).copy_(before)
    kv_lens.copy_(torch.tensor([6, 41, 70], dtype=torch.int32))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(pool.view(torch.uint8), _expected(before, tables[:, 1, :], [6, 41, 70]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_audit_counts_the_nonfinite_values_it_removes(monkeypatch):
    monkeypatch.setattr(fg, "_GEN_V_TAIL_AUDIT_S", 3600.0)
    monkeypatch.setattr(fg, "_GEN_V_TAIL_AUDIT", {})
    # The first audit slot starts the audit's daemon logging thread unless one is registered. pytest-threadleak checks
    # for new threads right after the test call (before any teardown), and this test reads the counters directly, so
    # register a placeholder: no thread starts here.
    monkeypatch.setattr(
        fg, "_GEN_V_TAIL_AUDIT_THREAD", ["placeholder: no audit thread in this test"]
    )
    lens = [6, 64, 33, 100]
    pool, tables = _target(lens, "cuda")
    u8 = pool.view(torch.uint8)
    u8[(u8 & 0x7F) == 0x7F] = 1  # no NaN bytes except the planted ones
    v = tables[:, 1, :]
    u8[int(v[0, 0]), 1, 10, 3] = 0x7F  # in sequence 0's tail
    u8[int(v[0, 0]), 2, 31, 0] = 0xFF  # another head of the same tail
    u8[int(v[2, 1]), 0, 1, 5] = 0x7F  # sequence 2's tail (row 1 >= 33 % 32)
    u8[int(v[2, 1]), 0, 0, 5] = 0x7F  # row 0 of that page is valid: kept and not counted
    u8[int(v[1, 1]), 0, 5, 5] = 0x7F  # sequence 1 fills its page: no tail, kept
    kv_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    fg.zero_v_tails(pool, v, kv_lens, len(lens), PAGE, site="t", key=0)
    torch.cuda.synchronize()
    slot = fg._GEN_V_TAIL_AUDIT["t"]
    assert slot["counts"].tolist() == [3, 3]  # 3 elements in 3 (sequence, head) tails
    assert slot["host"].tolist() == [3, 3]
    assert int(u8[int(v[2, 1]), 0, 0, 5]) == 0x7F and int(u8[int(v[1, 1]), 0, 5, 5]) == 0x7F


def test_batch_size_zero_is_a_no_op():
    pool, tables = _target([5], "cpu")
    before = pool.view(torch.uint8).clone()
    fg.zero_v_tails(pool, tables[:, 1, :], torch.tensor([5], dtype=torch.int32), 0, PAGE)
    assert torch.equal(pool.view(torch.uint8), before)
