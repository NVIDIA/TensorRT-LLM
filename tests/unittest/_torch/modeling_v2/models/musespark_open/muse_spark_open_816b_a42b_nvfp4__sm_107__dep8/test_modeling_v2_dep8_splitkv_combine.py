# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""multi_request_split_kv's row combine (MUSESPARK_OPEN_DEP8_SPLITKV_COMBINE=rows) against the stock combine.

Same partials, same maximum, weights and scale, the slot sums in slot order: the outputs agree with the stock
combine except in the last BF16 bit of a few elements (fp32 summation order), and the error against the op's fp32
reference is the stock combine's. Batches from 2 to 30 requests (1 to many slots per request), full attention and
the 2,048-key window, plus graph replay with changing lengths.
"""

import math

import pytest
import torch

D8 = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_107__dep8"
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 3), (10, 7)),
    reason="needs sm_103 / sm_107",
)


def _case(B, lens, window, g):
    P, KVH, D, Q = 32, 16, 64, 8
    firsts = [max(L - Q - window + 1, 0) // P if window > 0 else 0 for L in lens]
    npages = [-(-L // P) - f for L, f in zip(lens, firsts)]
    n_used = 2 * sum(npages)
    pool = (torch.randn(n_used + 1, KVH, P, D, device="cuda", generator=g) * 0.7).to(
        torch.float8_e4m3fn
    )
    bt = torch.full((B, 2, -(-max(lens) // P)), n_used, dtype=torch.int32, device="cuda")
    perm = torch.randperm(n_used, device="cuda", generator=g).to(torch.int32)
    nxt = 0
    for b in range(B):
        n = npages[b]
        bt[b, 0, firsts[b] : firsts[b] + n] = perm[nxt : nxt + n]
        bt[b, 1, firsts[b] : firsts[b] + n] = perm[nxt + n : nxt + 2 * n]
        nxt += 2 * n
    q = (torch.randn(B * Q, KVH * 8, D, device="cuda", generator=g) * 0.7).to(torch.float8_e4m3fn)
    raw = 1.0 / math.sqrt(D)
    bmm1 = torch.tensor([raw, raw * math.log2(math.e)], dtype=torch.float32, device="cuda")
    bmm2 = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    return q, pool, bt, torch.tensor(lens, dtype=torch.int32, device="cuda"), bmm1, bmm2


def _run(mr, monkeypatch, variant, q, pool, bt, sl, bmm1, bmm2, window):
    if variant:
        monkeypatch.setenv(mr.COMBINE_ENV, variant)
    else:
        monkeypatch.delenv(mr.COMBINE_ENV, raising=False)
    out = torch.empty(q.shape[0], q.shape[1] * q.shape[2], dtype=torch.bfloat16, device="cuda")
    mr.multi_request_split_kv(
        q.view(q.shape[0], -1), pool, bt, sl, bmm1, bmm2, out, window=window, enable_pdl=True
    )
    torch.cuda.synchronize()
    return out


@pytest.mark.parametrize("B,base", [(2, 9000), (5, 30000), (12, 20000), (22, 6000), (30, 3000)])
@pytest.mark.parametrize("window", [0, 2048])
def test_rows_combine_is_the_stock_combine_up_to_summation_order(monkeypatch, B, base, window):
    import importlib

    mr = importlib.import_module(D8 + ".ops.attention.multi_request_split_kv")
    g = torch.Generator(device="cuda")
    g.manual_seed(B * 131 + window)
    lens = [base + 37 * b + (b % 3) * 1500 for b in range(B)]
    args = _case(B, lens, window, g)
    stock = _run(mr, monkeypatch, "", *args, window)
    rows = _run(mr, monkeypatch, "rows", *args, window)
    ref = mr.multi_request_split_kv.reference(
        args[0].view(args[0].shape[0], -1), *args[1:], None, window=window
    )
    assert torch.isfinite(rows.float()).all()
    diff = rows.view(torch.int16) != stock.view(torch.int16)
    assert diff.float().mean() < 1e-3
    assert (rows.float() - stock.float()).abs().max() <= 2.0**-6 * stock.float().abs().max()
    e_stock = (stock.double() - ref.double()).norm() / ref.double().norm()
    e_rows = (rows.double() - ref.double()).norm() / ref.double().norm()
    assert e_rows <= e_stock * 1.001 + 1e-7


def test_rows_combine_graph_replay(monkeypatch):
    import importlib

    mr = importlib.import_module(D8 + ".ops.attention.multi_request_split_kv")
    g = torch.Generator(device="cuda")
    g.manual_seed(5)
    B = 12
    lens = [20000 + 600 * b for b in range(B)]
    q, pool, bt, sl, bmm1, bmm2 = _case(B, lens, 0, g)
    monkeypatch.setenv(mr.COMBINE_ENV, "rows")
    out = torch.empty(q.shape[0], q.shape[1] * q.shape[2], dtype=torch.bfloat16, device="cuda")
    mr.multi_request_split_kv(
        q.view(q.shape[0], -1), pool, bt, sl, bmm1, bmm2, out, window=0, enable_pdl=True
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mr.multi_request_split_kv(
            q.view(q.shape[0], -1), pool, bt, sl, bmm1, bmm2, out, window=0, enable_pdl=True
        )
    for shrink in (0, 3000, 9000):
        sl.copy_(
            torch.tensor(
                [L - shrink + 13 * b for b, L in enumerate(lens)], dtype=torch.int32, device="cuda"
            )
        )
        graph.replay()
        torch.cuda.synchronize()
        eager = torch.empty_like(out)
        mr.multi_request_split_kv(
            q.view(q.shape[0], -1), pool, bt, sl, bmm1, bmm2, eager, window=0, enable_pdl=True
        )
        torch.cuda.synchronize()
        assert torch.equal(eager, out)
