# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TRTLLM_FP8_CTX_ZERO_V_TAIL_FUSED: the one-launch context V-tail zeroing leaves the KV pool bitwise equal to the torch
path's (``_zero_context_v_tails``) and adds the same audit totals (TRTLLM_FP8_CTX_V_TAIL_AUDIT), on pools that hold e4m3
NaN bytes (0x7F / 0xFF) in and out of the tails; layouts the kernel does not address fall back to the torch path."""

import pytest
import torch

import tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen as fg

PAGE = 32
CUDA = torch.cuda.is_available()
LENS = [
    [6],
    [157158 % 4096 + 1],
    [32],
    [64, 1],
    [33, 31, 96, 7],
    [4097, 0, 65, 2048],
    [8192, 8163, 29],
    [5 + 32 * k for k in range(24)],
]


def _pool_and_tables(lens, heads, dim, device, nan_share=0.05, seed=0):
    """``[2 * blocks + spare, heads, PAGE, dim]`` e4m3 pool (no zero bytes, ``nan_share`` of them NaN) and its
    ``[B, 2, pages]`` table; pages are handed out in a shuffled order."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    nb = [max(-(-n // PAGE), 1) for n in lens]
    total = 2 * sum(nb) + 5
    pool = torch.randint(1, 256, (total, heads, PAGE, dim), dtype=torch.uint8, generator=g)
    nan = torch.rand(pool.shape, generator=g) < nan_share
    pool[nan] = torch.where(torch.rand(pool.shape, generator=g) < 0.5, 0x7F, 0xFF).to(torch.uint8)[
        nan
    ]
    order = torch.randperm(total, generator=g)
    tables = torch.zeros(len(lens), 2, max(nb), dtype=torch.int32)
    nxt = 0
    for r, k in enumerate(nb):
        for b in range(k):
            tables[r, 0, b], tables[r, 1, b] = int(order[nxt]), int(order[nxt + 1])
            nxt += 2
    return pool.to(device).view(torch.float8_e4m3fn), tables.to(device)


def _audit_reset(monkeypatch, every):
    monkeypatch.setattr(fg, "_FP8_CTX_V_TAIL_AUDIT_EVERY", every)
    monkeypatch.setattr(fg, "_V_TAIL_AUDIT", {"calls": 0, "nan_bytes": None, "pages_hit": None})


def _audit_totals():
    a = fg._V_TAIL_AUDIT
    if a["nan_bytes"] is None:
        return a["calls"], 0, 0
    return a["calls"], int(a["nan_bytes"].item()), int(a["pages_hit"].item())


@pytest.mark.skipif(not CUDA, reason="needs a GPU")
@pytest.mark.parametrize("lens", LENS)
@pytest.mark.parametrize("heads,dim", [(16, 64), (4, 16), (1, 128)])
@pytest.mark.parametrize("audit", [0, 3])
def test_fused_equals_torch_path(monkeypatch, lens, heads, dim, audit):
    pool, tables = _pool_and_tables(lens, heads, dim, "cuda", seed=len(lens) * 31 + heads)
    kv_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    ref = pool.view(torch.uint8).clone().view(torch.float8_e4m3fn)
    _audit_reset(monkeypatch, audit)
    for _ in range(2):  # a second call finds the tails zeroed: no new NaN bytes, the same bytes
        fg._zero_context_v_tails(ref, tables, kv_lens, len(lens), PAGE)
    ref_audit = _audit_totals()
    _audit_reset(monkeypatch, audit)
    for _ in range(2):
        fg._zero_context_v_tails_fused(pool, tables, kv_lens, len(lens), PAGE)
    torch.cuda.synchronize()
    assert torch.equal(pool.view(torch.uint8), ref.view(torch.uint8))
    assert _audit_totals() == ref_audit
    if audit:
        assert ref_audit[0] == 2


@pytest.mark.skipif(not CUDA, reason="needs a GPU")
def test_fused_writes_only_the_tail_rows():
    lens = [33, 31, 96, 7, 0, 8192, 8163]
    pool, tables = _pool_and_tables(lens, 16, 64, "cuda", nan_share=0.0)
    before = pool.view(torch.uint8).clone()
    fg._zero_context_v_tails_fused(
        pool, tables, torch.tensor(lens, dtype=torch.int32, device="cuda"), len(lens), PAGE
    )
    expected = before.clone()
    for r, n in enumerate(lens):
        if n > 0 and n % PAGE:
            expected[int(tables[r, 1, (n - 1) // PAGE]), :, n % PAGE :, :] = 0
    assert torch.equal(pool.view(torch.uint8), expected)


@pytest.mark.skipif(not CUDA, reason="needs a GPU")
def test_fused_uses_only_the_first_batch_size_requests():
    lens = [33, 45, 77]
    pool, tables = _pool_and_tables(lens, 4, 16, "cuda", nan_share=0.0)
    before = pool.view(torch.uint8).clone()
    fg._zero_context_v_tails_fused(
        pool, tables, torch.tensor(lens, dtype=torch.int32, device="cuda"), 2, PAGE
    )
    expected = before.clone()
    for r, n in enumerate(lens[:2]):
        expected[int(tables[r, 1, (n - 1) // PAGE]), :, n % PAGE :, :] = 0
    assert torch.equal(pool.view(torch.uint8), expected)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if CUDA else []))
def test_unaddressable_layouts_fall_back_to_the_torch_path(monkeypatch, device):
    lens = [33, 31, 96, 7]
    kv_lens = torch.tensor(lens, dtype=torch.int32, device=device)
    _audit_reset(monkeypatch, 0)
    # rows of a head not contiguous: a pool whose head dim is a slice of a wider one
    wide, tables = _pool_and_tables(lens, 4, 32, device)
    pool = wide.view(torch.uint8)[..., :16].view(torch.float8_e4m3fn)
    ref = wide.view(torch.uint8).clone()
    fg._zero_context_v_tails(
        ref.view(torch.float8_e4m3fn)[..., :16], tables, kv_lens, len(lens), PAGE
    )
    fg._zero_context_v_tails_fused(pool, tables, kv_lens, len(lens), PAGE)
    assert torch.equal(wide.view(torch.uint8), ref)


def test_batch_size_zero_is_a_no_op():
    pool, tables = _pool_and_tables([5], 4, 16, "cpu")
    before = pool.view(torch.uint8).clone()
    fg._zero_context_v_tails_fused(pool, tables, torch.tensor([5], dtype=torch.int32), 0, PAGE)
    assert torch.equal(pool.view(torch.uint8), before)
