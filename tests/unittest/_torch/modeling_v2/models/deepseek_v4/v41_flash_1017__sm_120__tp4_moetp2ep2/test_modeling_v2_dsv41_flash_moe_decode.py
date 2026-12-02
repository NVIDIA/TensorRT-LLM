# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode routed MoE (ops/moe pairs / persist), its routing (route_decode_q) and the router (gate_bf16 /
gate_route) against plain-torch references, plus the engine's bitwise invariants.

Mirrors cz-inference-engine 04989526 tests/deepseek_v41/check_ops.py (moe_experts pairs / fp4_decode /
fp4_decode_persist, layout=half, dsv41.gate bf16_f32out) and experiments/czeo/persist_check_175.py:
  * every decode path within rel_l2 1e-3 of the reference with FP32 w2 rows (class reordered; the K-partial rows
    of sharded experts are not rounded to BF16, so the reference keeps them FP32 too);
  * persist: repeat-bitwise, TMA on == off, PDL launch == plain launch, swizzled scales (served: TRT-LLM's 128x4
    blocks read in place) == raw [E, rows, K/32] scales (built only here) on the pointer and TMA paths, routing folded
    into the router == route_decode_q, deferred reduce == reduce, pad rows == indices -1, add == y + add, counters
    left at zero; pairs: cvt decode / 8 warps == ALU decode / 4 warps;
  * route_decode_q: tile tables, positions, rows, weights and the activation quant bitwise a torch reference;
  * router: index sets equal the reference except at near-ties, weights within FP32 rounding; the gate GEMM's
    wave-tail split (czie landing 415) bitwise the plain grid.
"""

import pytest
import torch

_needs_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the ported czie kernels target SM120",
)

H, I_LOCAL, E_LOCAL, E0, N_TOTAL, TOPK, LIMIT = 5120, 1152, 16, 16, 48, 6, 10.0
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _moe():
    """The ops.moe package with the submodules these tests use imported (the package imports none itself)."""
    import importlib

    pkg = "tensorrt_llm._torch._experimental.modeling_v2.models.deepseek_v4.v41_flash_1017__sm_120__tp4_moetp2ep2.ops.moe"
    for name in ("weights", "router", "route", "persist", "pairs", "decode", "combine", "shared_tp"):
        importlib.import_module(f"{pkg}.{name}")
    return importlib.import_module(pkg)


# ---- plain-torch references ------------------------------------------------------------------------------

def pow2_ceil(v):
    bits = v.float().contiguous().view(torch.int32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).int()
    return (e << 23).view(torch.float32)


def quant_fp8(x):
    """1x32 UE8M0 / E4M3 quant (the reference act_quant): (codes E4M3 [.., K], exponent bytes uint8 [.., K/32])."""
    xf = x.float().unflatten(-1, (-1, 32))
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    s = pow2_ceil(amax * torch.tensor(1.0 / 448.0, dtype=torch.float32))
    q = (xf / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    e = ((s.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
    return q.flatten(-2), e.squeeze(-1)


def qdq_fp8(x):
    q, e = quant_fp8(x)
    s = (e.to(torch.int32) << 23).view(torch.float32)
    return (q.float().unflatten(-1, (-1, 32)) * s[..., None]).flatten(-2)


def deq_fp4(w, s):
    """Packed E2M1 uint8 [N, K/2] (low nibble = even k) + UE8M0 [N, K/32] -> FP32 [N, K]."""
    lut = torch.tensor(_E2M1 + [-v for v in _E2M1], device=w.device)
    u = w.view(torch.uint8)
    nib = torch.stack((u & 0xF, u >> 4), dim=-1).view(u.shape[0], -1).long()
    sc = torch.pow(2.0, s.float() - 127.0)
    return (lut[nib].view(u.shape[0], -1, 32) * sc[..., None]).view(u.shape[0], -1)


def swiglu(g, u, limit, wt):
    g, u = g.float(), u.float()
    if limit > 0:
        u = u.clamp(-limit, limit)
        g = g.clamp(max=limit)
    return (wt * (torch.nn.functional.silu(g) * u)).to(torch.bfloat16)


def moe_reference(x, wts, ids, ws):
    """This rank's routed partial with FP32 w2 rows (no BF16 rounding of each expert's K-partial), in FP64."""
    w1, s1, w3, s3, w2, s2 = ws
    y = torch.zeros(x.shape, dtype=torch.float64, device=x.device)
    xq = qdq_fp8(x).double()
    local = ids.long() - E0
    for e in range(w1.shape[0]):
        rows, top = torch.where(local == e)
        if rows.numel() == 0:
            continue
        g = (xq[rows] @ deq_fp4(w1[e], s1[e]).double().t()).float().to(torch.bfloat16)
        u = (xq[rows] @ deq_fp4(w3[e], s3[e]).double().t()).float().to(torch.bfloat16)
        h = swiglu(g, u, LIMIT, wts[rows, top, None].float())
        y.index_add_(0, rows, qdq_fp8(h).double() @ deq_fp4(w2[e], s2[e]).double().t())
    return y


def rel_l2(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-300))


# ---- fixtures ---------------------------------------------------------------------------------------------

_W = {}


def experts(swizzle=True):
    """Synthetic MXFP4 experts at the target's per-rank shapes (16 of the 192 local experts) -> (raw stacks,
    RoutedExpertWeights). swizzle: scales in TRT-LLM's 128x4 swizzle (served); False: raw (the bitwise check)."""
    if "raw" not in _W:
        g = torch.Generator(device="cuda").manual_seed(0)

        def fp4(*shape):
            return torch.randint(0, 256, shape, generator=g, device="cuda", dtype=torch.uint8)

        def sc(*shape):
            return torch.randint(118, 124, shape, generator=g, device="cuda", dtype=torch.uint8)

        w1, w3 = fp4(E_LOCAL, I_LOCAL, H // 2), fp4(E_LOCAL, I_LOCAL, H // 2)
        s1, s3 = sc(E_LOCAL, I_LOCAL, H // 32), sc(E_LOCAL, I_LOCAL, H // 32)
        w2, s2 = fp4(E_LOCAL, H, I_LOCAL // 2), sc(E_LOCAL, H, I_LOCAL // 32)
        _W["raw"] = (w1, s1, w3, s3, w2, s2)
    key = "swz" if swizzle else "raw_obj"
    if key not in _W:
        _W[key] = _moe().weights.RoutedExpertWeights.from_raw(*_W["raw"], e0=E0, limit=LIMIT, swizzle=swizzle)
    return _W["raw"], _W[key]


def inputs(t, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(t, H, generator=g, device="cuda") * 0.5).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(N_TOTAL, generator=g, device="cuda")[:TOPK] for _ in range(t)])
    wts = torch.rand(t, TOPK, generator=g, device="cuda")
    return x, wts, ids.to(torch.int32)


# ---- tests ------------------------------------------------------------------------------------------------

@_needs_sm120
@pytest.mark.parametrize("t", [1, 4, 7, 8, 16, 32, 64, 128, 341])
def test_routed_decode_matches_reference(t):
    moe = _moe()
    raw, w = experts()
    x, wts, ids = inputs(t, t)
    y = moe.decode.routed_moe_decode(x, ids, wts, w)
    assert y is not None and y.dtype == torch.float32 and y.shape == x.shape
    assert moe.decode.impl_for(t, TOPK) == ("pairs" if t * TOPK <= 47 else "persist")
    assert rel_l2(y, moe_reference(x, wts, ids, raw)) <= 1e-3
    assert torch.equal(y, moe.decode.routed_moe_decode(x, ids, wts, w))


@_needs_sm120
@pytest.mark.parametrize("t", [8, 32, 64, 128])  # 64 / 128: captured TMA since czie landing 447 (TMA_MAX_T 128)
def test_persist_bitwise_variants(t):
    from tensorrt_llm._torch._experimental.modeling_v2.models.deepseek_v4.v41_flash_1017__sm_120__tp4_moetp2ep2.ops.common import (  # noqa: E501
        counters,
    )

    moe = _moe()
    P = moe.persist
    _, w = experts()
    _, wr = experts(swizzle=False)
    x, wts, ids = inputs(t, 100 + t)
    base = P.routed_decode_persist(x, ids, wts, w, enable_pdl=False, tma=False, capturing=False)
    assert base is not None
    for kw in (dict(tma=True), dict(capturing=True), dict(capturing=True, tma=True)):
        assert torch.equal(P.routed_decode_persist(x, ids, wts, w, **kw), base), kw
    for kw in (dict(tma=False), dict(capturing=True, tma=True)):     # raw scales: the same bytes reach every MMA
        assert torch.equal(P.routed_decode_persist(x, ids, wts, wr, **kw), base), kw
    add = torch.randn(x.shape, device="cuda")
    assert torch.equal(P.routed_decode_persist(x, ids, wts, w, add=add), base + add)
    assert torch.equal(P.routed_decode_persist(x, ids, wts, w, out_dtype=torch.bfloat16), base.to(torch.bfloat16))
    rows = P.routed_decode_persist_rows(x, ids, wts, w)
    assert torch.equal(P.reduce_rows(rows), base)
    # pad rows (CUDA-graph padding): routed nowhere; the real rows bitwise the call with those rows' ids = -1
    tag = torch.zeros(t, dtype=torch.int32, device="cuda")
    tag[t // 2:] = 7
    yp = P.routed_decode_persist(x, ids, wts, w, pad=(tag, 7))
    ids_m = ids.clone()
    ids_m[t // 2:] = -1
    assert torch.equal(yp, P.routed_decode_persist(x, ids_m, wts, w))
    assert not bool(yp[t // 2:].any())
    torch.cuda.synchronize()
    assert counters.counters_all_zero()


@_needs_sm120
@pytest.mark.parametrize("t", [1, 4, 7])
def test_pairs_bitwise_alu_decode(t):
    moe = _moe()
    raw, w = experts()
    _, wr = experts(swizzle=False)
    x, wts, ids = inputs(t, 200 + t)
    y = moe.pairs.routed_decode_pairs(x, ids, wts, w)
    alu = moe.pairs.routed_decode_pairs(x, ids, wts, w, cfg={"dec": 0, "nw1": 4, "nw2": 4})
    assert torch.equal(y, alu)
    assert torch.equal(moe.pairs.routed_decode_pairs(x, ids, wts, wr), y)
    add = torch.randn(x.shape, device="cuda")
    assert torch.equal(moe.pairs.routed_decode_pairs(x, ids, wts, w, add=add), y + add)


@_needs_sm120
@pytest.mark.parametrize("t", [1, 8, 37, 128])
def test_route_decode_q_matches_reference(t):
    moe = _moe()
    R = moe.route
    x, wts, ids = inputs(t, 300 + t)
    bm = R.SMALL_BM
    rd = R.route_decode_q(ids, wts, E0, E_LOCAL, bm, bm, x)
    torch.cuda.synchronize()
    q, e = quant_fp8(x)
    assert torch.equal(rd.xq.view(torch.uint8), q.view(torch.uint8)) and torch.equal(rd.xs, e)
    flat = ids.reshape(-1).long() - E0
    key = torch.where((flat >= 0) & (flat < E_LOCAL), flat, torch.full_like(flat, E_LOCAL))
    order = torch.sort(key, stable=True).indices
    n = int((key < E_LOCAL).sum())
    assert int(rd.n_pairs) == n
    assert torch.equal(rd.rows[:n].long(), order[:n] // TOPK)
    assert torch.equal(rd.wsel[:n], wts.reshape(-1)[order[:n]].float())
    pos = torch.full_like(flat, -1)
    pos[order[:n]] = torch.arange(n, device="cuda")
    assert torch.equal(rd.pos.long(), pos)
    tiles = []
    cnt = torch.bincount(key[key < E_LOCAL], minlength=E_LOCAL).tolist()
    start = 0
    for ex, c in enumerate(cnt):
        for r0 in range(start, start + c, bm):
            tiles.append((ex, r0, min(r0 + bm, start + c)))
        start += c
    ref = torch.zeros(rd.mt13, 3, dtype=torch.int32)
    ref[:len(tiles)] = torch.tensor(tiles, dtype=torch.int32).reshape(-1, 3)
    assert torch.equal(rd.tiles13.view(-1, 3).cpu(), ref) and torch.equal(rd.tiles2.view(-1, 3).cpu(), ref)


def router_reference(x, w, bias, scale):
    scores = torch.nn.functional.softplus(x.double() @ w.double().t()).sqrt()
    biased = scores + bias.double()
    idx = biased.topk(TOPK, dim=-1)[1]
    wv = scores.gather(1, idx)
    return wv / (wv.sum(-1, keepdim=True) + 1e-20) * scale, idx, biased


@_needs_sm120
@pytest.mark.parametrize("t", [1, 8, 16, 32, 128, 300])
def test_router_matches_reference(t):
    moe = _moe()
    g = torch.Generator(device="cuda").manual_seed(400 + t)
    x = torch.randn(t, H, generator=g, device="cuda").to(torch.bfloat16)
    w = (torch.randn(384, H, generator=g, device="cuda") * 0.02).to(torch.bfloat16)
    bias = torch.randn(384, generator=g, device="cuda") * 0.01
    wts, idx = moe.router.gate_bf16(x, w, bias, TOPK, 1.5)
    rw, ri, biased = router_reference(x, w, bias, 1.5)
    srt = biased.sort(-1, descending=True).values[:, :TOPK + 1]
    clear = (srt[:, :-1] - srt[:, 1:]).min(-1).values > 1e-5     # rows without a near-tie among the picks
    assert float(clear.float().mean()) > 0.5
    same = (idx.sort(-1).values == ri.sort(-1).values).all(-1)
    assert bool(same[clear].all())
    assert torch.equal(idx[clear], ri[clear])
    torch.testing.assert_close(wts[clear].double(), rw[clear], rtol=1e-5, atol=1e-6)
    w2_, i2_ = moe.router.gate_bf16(x, w, bias, TOPK, 1.5, capturing=True)
    assert torch.equal(w2_, wts) and torch.equal(i2_, idx)


@_needs_sm120
@pytest.mark.parametrize("t", [8, 16, 32, 128])
def test_gate_route_fold_is_bitwise(t):
    moe = _moe()
    _, ex = experts()
    g = torch.Generator(device="cuda").manual_seed(500 + t)
    x = torch.randn(t, H, generator=g, device="cuda").to(torch.bfloat16)
    w = (torch.randn(N_TOTAL, H, generator=g, device="cuda") * 0.02).to(torch.bfloat16)
    bias = torch.randn(N_TOTAL, generator=g, device="cuda") * 0.01
    r = moe.router.gate_route(x, w, bias, TOPK, 1.5, e0=E0, n_local=E_LOCAL, capturing=True)
    assert r is not None
    wts, idx, rd = r
    w0, i0 = moe.router.gate_bf16(x, w, bias, TOPK, 1.5)
    assert torch.equal(wts, w0) and torch.equal(idx, i0)
    bm = moe.route.SMALL_BM
    rd0 = moe.route.route_decode_q(i0, w0, E0, E_LOCAL, bm, bm, x)
    n = int(rd0.n_pairs)
    assert int(rd.n_pairs) == n and torch.equal(rd.pos, rd0.pos)
    assert torch.equal(rd.rows[:n], rd0.rows[:n]) and torch.equal(rd.wsel[:n], rd0.wsel[:n])
    assert torch.equal(rd.tiles13, rd0.tiles13) and torch.equal(rd.tiles2, rd0.tiles2)
    assert torch.equal(rd.xq.view(torch.uint8), rd0.xq.view(torch.uint8)) and torch.equal(rd.xs, rd0.xs)
    y = moe.decode.routed_moe_decode(x, idx, wts, ex, routing=rd, capturing=True)
    assert torch.equal(y, moe.decode.routed_moe_decode(x, idx, wts, ex))
    assert moe.router.gate_route(x, w, bias, TOPK, 1.5, e0=E0, n_local=E_LOCAL) is None     # eager: not served


@_needs_sm120
@pytest.mark.parametrize("t", [1600, 2048, 8222])  # 1600: < 2 SM waves, plain grid (control)
def test_router_wave_tail_is_bitwise(t):
    moe = _moe()
    R = moe.router
    g = torch.Generator(device="cuda").manual_seed(600 + t)
    x = torch.randn(t, H, generator=g, device="cuda").to(torch.bfloat16)
    w = (torch.randn(384, H, generator=g, device="cuda") * 0.02).to(torch.bfloat16)
    cfg = R.gate_gemm_config(t)
    assert torch.equal(R._partials(x, w, cfg, False), R._partials(x, w, cfg, False, tail=False))
