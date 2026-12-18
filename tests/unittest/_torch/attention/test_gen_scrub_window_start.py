# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TRTLLM_FP8_GEN_SCRUB_WINDOW_START: ``scrub_window_start`` replaces the non-finite bytes of the rows BEFORE the
window start in the page holding each sequence's first in-window key, and writes nothing else (finite caches are
bitwise unchanged). The decode-kernel check (one NaN byte in those rows makes the row NaN; scrubbed -> bitwise clean)
is run outside this suite."""

import pytest
import torch

import tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen as fg

PAGE, HEADS, DIM, WINDOW = 32, 4, 16, 100
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
# (kv lens, per-sequence query lengths); 90 - 8 + 1 - 100 < 0 (shorter than the window): untouched
CASES = [
    ([250, 233, 90, 165, 400], [8, 8, 8, 8, 8]),
    ([250, 233, 90, 165, 400], [8, 3, 8, 1, 5]),
    ([132], [1]),
    ([164, 196], [1, 1]),
]


def _pool(lens, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    nb = [-(-n // PAGE) for n in lens]
    pool = torch.randint(0, 256, (sum(nb) + 2, HEADS, PAGE, DIM), dtype=torch.uint8, generator=g)
    pool[(pool & 0x7F) == 0x7F] = 1  # all finite e4m3
    table = torch.full((len(lens), max(nb)), -1, dtype=torch.int32)
    nxt = 0
    for r, k in enumerate(nb):
        table[r, :k] = torch.arange(nxt, nxt + k, dtype=torch.int32)
        nxt += k
    return pool.to(device), table.to(device)


def _expected(pool_u8, table, lens, qs):
    exp = pool_u8.clone()
    for b, (n, q) in enumerate(zip(lens, qs)):
        ws = n - q + 1 - WINDOW
        if ws <= 0 or ws % PAGE == 0:
            continue
        rows = exp[int(table[b, ws // PAGE]), :, : ws % PAGE, :]
        rows[(rows & 0x7F) == 0x7F] = 0
    return exp


def _run(pool, table, lens, qs, device, uniform):
    kv = torch.tensor(lens, dtype=torch.int32, device=device)
    cu = torch.tensor([0] + torch.tensor(qs).cumsum(0).tolist(), dtype=torch.int32, device=device)
    fg.scrub_window_start(
        pool.view(torch.float8_e4m3fn),
        table,
        kv,
        len(lens),
        PAGE,
        WINDOW,
        q_len=qs[0] if uniform else None,
        cu_seqlens=None if uniform else cu,
        site=None,
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", CASES)
def test_finite_pages_bitwise_untouched(device, case):
    lens, qs = case
    pool, table = _pool(lens, device)
    before = pool.clone()
    _run(pool, table, lens, qs, device, uniform=len(set(qs)) == 1)
    assert torch.equal(pool, before)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", CASES)
def test_only_nonfinite_leading_bytes_are_cleared(device, case):
    lens, qs = case
    pool, table = _pool(lens, device, seed=1)
    flat = pool.view(-1)
    g = torch.Generator().manual_seed(2)
    flat[torch.randint(0, flat.numel(), (flat.numel() // 20,), generator=g).to(device)] = (
        0xFF  # NaN everywhere
    )
    expected = _expected(pool, table, lens, qs)
    _run(pool, table, lens, qs, device, uniform=len(set(qs)) == 1)
    assert torch.equal(pool, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_audit_counts_scrubbed_and_in_window(monkeypatch):
    monkeypatch.setattr(fg, "_GEN_V_TAIL_AUDIT_S", 3600.0)
    monkeypatch.setattr(fg, "_GEN_V_TAIL_AUDIT", {})
    monkeypatch.setattr(fg, "_GEN_V_TAIL_AUDIT_THREAD", [object()])
    lens = [250]  # ws = 143: page 4, 15 leading rows
    pool, table = _pool(lens, "cuda")
    page = int(table[0, 143 // PAGE])
    pool[page, 1, 3, 5] = 0x7F  # masked leading row -> scrubbed
    pool[page, 2, 14, :2] = 0xFF  # masked leading row -> scrubbed
    pool[page, 0, 20, 0] = 0x7F  # in-window row -> counted, left
    kv = torch.tensor(lens, dtype=torch.int32, device="cuda")
    fg.scrub_window_start(
        pool.view(torch.float8_e4m3fn), table, kv, 1, PAGE, WINDOW, q_len=8, key=0
    )
    torch.cuda.synchronize()
    assert fg._GEN_V_TAIL_AUDIT["target_ws"]["counts"].tolist() == [3, 2, 1, 1]
    assert int(pool[page, 0, 20, 0]) == 0x7F and int(pool[page, 1, 3, 5]) == 0
