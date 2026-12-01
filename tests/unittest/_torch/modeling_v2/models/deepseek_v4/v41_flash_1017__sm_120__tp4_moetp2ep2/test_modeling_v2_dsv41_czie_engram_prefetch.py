# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The czie Engram and L2-prefetch ports (ops/engram, ops/prefetch) against this target's kernels.

* engram_gate_onepass: the torch reference within the reordered class, and this target's engram_gate;
* decode_hash_all_layers: bitwise the per-layer ``_decode_hash_kernel`` launches (outputs and history);
* L2 prefetch kernels: run eagerly and inside a CUDA graph, write nothing.
"""

import pytest
import torch

_needs_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the target's kernels are tuned for SM120",
)

_PKG = "tensorrt_llm._torch._experimental.modeling_v2.models.deepseek_v4.v41_flash_1017__sm_120__tp4_moetp2ep2"


def _import(name):
    import importlib

    return importlib.import_module(f"{_PKG}.{name}")


def _gate_ref(h, kv, q, k, eps):
    hc, d = h.shape[1], h.shape[2]
    key = kv[:, : hc * d].float().unflatten(-1, (hc, d))
    weight = q.float() * k.float()
    hf = h.float()
    rstd = torch.rsqrt(hf.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
    dot = (hf * weight * key).sum(-1) * rstd * d**-0.5
    g = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    return (hf + g.unsqueeze(-1) * kv[:, hc * d :].float().unsqueeze(-2)).to(h.dtype)


@_needs_sm120
@pytest.mark.parametrize("t", [1, 8, 33])
def test_engram_gate_onepass(t):
    from tensorrt_llm._torch.modules.engram import engram_gate

    eg = _import("ops.engram.engram_gate")
    g = torch.Generator(device="cuda").manual_seed(t)
    hc, d, eps = 4, 5120, 1e-6
    h = torch.randn((t, hc, d), generator=g, device="cuda").to(torch.bfloat16)
    kv = torch.randn((t, (hc + 1) * d), generator=g, device="cuda").to(torch.bfloat16)
    q = (1 + 0.1 * torch.randn((hc, d), generator=g, device="cuda")).to(torch.bfloat16)
    k = (1 + 0.1 * torch.randn((hc, d), generator=g, device="cuda")).to(torch.bfloat16)
    out = eg.engram_gate_onepass(h, kv, q, k, eps)
    ref = _gate_ref(h, kv, q, k, eps)
    torch.testing.assert_close(out.float(), ref.float(), rtol=1e-2, atol=1e-2)
    assert float((out != ref).float().mean()) < 1e-2
    trt = engram_gate(h, kv, q, k, eps, add_residual=True)
    torch.testing.assert_close(out.float(), trt.float(), rtol=1e-2, atol=1e-2)
    delta = eg.engram_gate_onepass(h, kv, q, k, eps, add_residual=False)
    torch.testing.assert_close(
        delta.float(), engram_gate(h, kv, q, k, eps).float(), rtol=1e-2, atol=1e-2
    )


@_needs_sm120
@pytest.mark.parametrize("aliased, masked", [(False, False), (False, True), (True, False)])
def test_decode_hash_all_layers_bitwise_per_layer(aliased, masked):
    from tensorrt_llm._torch.modules.engram._decode_hash import _decode_hash_kernel

    eh = _import("ops.engram.engram_hash")
    g = torch.Generator(device="cuda").manual_seed(7 + 2 * aliased + masked)
    n_layers, ngram, n_head, vocab, cols, t = 2, 3, 8, 1000, 64, 12
    lookup = torch.randint(0, 500, (vocab,), generator=g, device="cuda", dtype=torch.int64)
    hist0 = torch.randint(0, 500, (t + 4, cols), generator=g, device="cuda", dtype=torch.int32)
    ids = torch.randint(0, vocab, (t,), generator=g, device="cuda", dtype=torch.int64)
    pos = torch.randint(0, cols, (t,), generator=g, device="cuda", dtype=torch.int64)
    rows = torch.randperm(t + 4, generator=g, device="cuda")[:t].to(torch.int64)
    mask = torch.rand((t,), generator=g, device="cuda") > 0.2 if masked else None
    mult = torch.randint(1, 2**20, (n_layers, ngram), generator=g, device="cuda", dtype=torch.int64) * 2 + 1
    moduli = [[[1009 + 2 * (l * 100 + i * 10 + j) for j in range(n_head)] for i in range(ngram - 1)]
              for l in range(n_layers)]
    pad, dead, t_out = 3, -1, t + 4  # padded output rows exercise `real`
    # this target's provider: one launch per layer, layer 0 writes the history
    hist_a = hist0.clone()
    ref = torch.empty((n_layers, t_out, (ngram - 1) * n_head), dtype=torch.int64, device="cuda")
    for i in range(n_layers):
        _decode_hash_kernel[(t_out,)](
            ids, pos, rows, None if aliased else mask, lookup, hist_a, mult[i], ref[i], t, cols,
            VOCAB_SIZE=vocab, PAD_ID=pad, DEAD=dead, MODULI=tuple(tuple(m) for m in moduli[i]), N_HEAD=n_head,
            MAX_NGRAM=ngram, WRITE_HISTORY=i == 0 and not aliased, READ_CURRENT_HISTORY=aliased,
            HAS_MASK=mask is not None and not aliased, BLOCK_HEAD=8, num_warps=1,
        )
    hist_b = hist0.clone()
    out = torch.empty_like(ref)
    eh.decode_hash_all_layers(ids, pos, rows, mask, lookup, hist_b, mult.contiguous(), moduli, out, t, pad, dead,
                              aliased)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    torch.testing.assert_close(hist_b, hist_a, rtol=0, atol=0)


@_needs_sm120
def test_l2_prefetch_kernels_write_nothing_and_capture():
    pf = _import("ops.prefetch.l2_prefetch")
    g = torch.Generator(device="cuda").manual_seed(11)
    w1 = torch.randn((4096, 1024), generator=g, device="cuda").to(torch.bfloat16)
    w2 = torch.randn((3000,), generator=g, device="cuda")
    view = w1[:, 128:384]  # row-strided K slice
    experts = torch.randint(0, 255, (8, 256, 512), generator=g, device="cuda", dtype=torch.uint8)
    scales = torch.randint(0, 255, (8, 256, 16), generator=g, device="cuda", dtype=torch.uint8)
    pool = torch.randint(0, 255, (1000, 528), generator=g, device="cuda", dtype=torch.uint8)
    idx = torch.tensor([3, -1, 999, 5000, 0], dtype=torch.int32, device="cuda")
    rec = torch.tensor([1, 1, 2, 9, -1, 5, 1], dtype=torch.int32, device="cuda")
    before = [t.clone() for t in (w1, w2, experts, scales, pool)]
    table = pf.build_table([w1, w2, view])
    assert pf.table_bytes(table) >= w1.numel() * 2 + w2.numel() * 4

    def run():
        pf.prefetch(table, 16)
        pf.prefetch_experts(rec, rec.numel(), 0, (experts, scales), 3, (scales,))
        pf.prefetch_rows([pf.rows_segment(pool, idx)], 16)

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    graph.replay()
    torch.cuda.synchronize()
    for a, b in zip(before, (w1, w2, experts, scales, pool)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
