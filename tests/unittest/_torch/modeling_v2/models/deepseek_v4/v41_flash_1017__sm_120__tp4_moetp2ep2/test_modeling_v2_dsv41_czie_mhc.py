# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The czie hyper-connection ports (ops/mhc/czie_*.py) against this target's mhc ops and torch references.

Claims checked (ops/mhc/INTEGRATION_CZIE.md):
* the lane Sinkhorn is bitwise the torch body on the same softmax;
* hc_mixes_fused matches czie's reference body and TensorRT-LLM's coefficients (reordered class);
* the boundary's three launch forms give identical bits, leave the counters at zero, and with
  ARITH_TRT the stream is bitwise ``mHC.fused_hc_lagged``'s ``residual_cur`` while ``layer_input``
  differs only by rare 1-ulp BF16 roundings (sum-of-squares order);
* with ARITH_CZIE the stream is bitwise czie's torch reference ``hc_post``;
* post_collapse is bitwise ``post_mapping`` + ``mHC.collapse``; final_collapse is bitwise at any M;
* rmsnorm_fp8_swz's y is rmsnorm's and its codes / swizzled scales are the MXFP8 round trip of y.
"""

import pytest
import torch

_needs_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the target's kernels are tuned for SM120",
)

_PKG = "tensorrt_llm._torch._experimental.modeling_v2.models.deepseek_v4.v41_flash_1017__sm_120__tp4_moetp2ep2"
_H = 5120
_EPS = 1e-6
_ITERS = 20


def _mods():
    import importlib

    hc = importlib.import_module(f"{_PKG}.ops.mhc.hyper_connection")
    mixes = importlib.import_module(f"{_PKG}.ops.mhc.czie_hc_mixes")
    stream = importlib.import_module(f"{_PKG}.ops.mhc.czie_stream")
    boundary = importlib.import_module(f"{_PKG}.ops.mhc.czie_boundary")
    counters = importlib.import_module(f"{_PKG}.ops.common.counters")
    return hc, mixes, stream, boundary, counters


def _mhc(g):
    hc = _mods()[0]
    m = hc.mHC(4, _H, _ITERS, dtype=torch.float32, eps=_EPS, norm_eps=_EPS, sinkhorn_eps=_EPS,
               post_mult_value=2.0).cuda()
    with torch.no_grad():
        m.fn.copy_(torch.randn(m.fn.shape, generator=g, device="cuda") / (4 * _H) ** 0.5)
        m.scale.copy_(torch.rand(3, generator=g, device="cuda") + 0.5)
        m.base.copy_(torch.randn(24, generator=g, device="cuda") * 0.1)
    return m


def _state(g, m):
    """A plausible boundary input: stream, layer output, previous post / comb (Sinkhorn) / pre."""
    mixes = _mods()[1]
    r = torch.randn((m, 4, _H), generator=g, device="cuda").to(torch.bfloat16)
    x = torch.randn((m, _H), generator=g, device="cuda").to(torch.bfloat16)
    post = 2 * torch.rand((m, 4), generator=g, device="cuda")
    logits = torch.randn((m, 4, 4), generator=g, device="cuda")
    comb = mixes.sinkhorn4(torch.softmax(logits, -1).contiguous(), _EPS, _ITERS)
    pre = torch.rand((m, 4), generator=g, device="cuda") + _EPS
    w = (1 + 0.1 * torch.randn(_H, generator=g, device="cuda")).to(torch.bfloat16)
    return x, r, post, comb, pre, w


def _bf16_near(a, b, max_frac):
    """Same values up to rare 1-ulp BF16 differences."""
    a, b = a.float(), b.float()
    diff = (a - b).abs()
    assert bool((diff <= b.abs() * 2.0**-7 + 1e-30).all()), float(diff.max())
    assert float((diff != 0).float().mean()) <= max_frac


def _ref_hc_post(x, residual, post, comb):
    """czie's reference ``hc_post`` (separate torch mul / add kernels, no FMA)."""
    y = post.unsqueeze(-1) * x.float().unsqueeze(-2)
    for j in range(residual.shape[1]):
        y = y + comb[:, j, :, None] * residual[:, j, None, :].float()
    return y.to(x.dtype)


def _ref_hc_pre_norm(h, mix, w, eps):
    xp = (mix.unsqueeze(-1) * h.float()).sum(dim=1).to(h.dtype)
    xf = xp.float()
    xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (w * xf).to(h.dtype)


@_needs_sm120
@pytest.mark.parametrize("t", [1, 7, 128])
def test_sinkhorn_lanes_bitwise_torch(t):
    mixes = _mods()[1]
    g = torch.Generator(device="cuda").manual_seed(t)
    s = torch.softmax(torch.randn((t, 4, 4), generator=g, device="cuda") * 3, -1).contiguous()
    c = s + _EPS
    c = c / (c.sum(-2, keepdim=True) + _EPS)
    for _ in range(_ITERS - 1):
        c = c / (c.sum(-1, keepdim=True) + _EPS)
        c = c / (c.sum(-2, keepdim=True) + _EPS)
    torch.testing.assert_close(mixes.sinkhorn4(s, _EPS, _ITERS), c, rtol=0, atol=0)


@_needs_sm120
@pytest.mark.parametrize("m", [1, 8, 32, 128, 200])
def test_hc_mixes_matches_reference_and_trt(m):
    _, mixes, _, _, _ = _mods()
    g = torch.Generator(device="cuda").manual_seed(100 + m)
    mhc = _mhc(g)
    h = torch.randn((m, 4, _H), generator=g, device="cuda").to(torch.bfloat16)
    mixes.prepare(mhc.fn)
    pre, post, comb = mixes.hc_mixes_for(mhc, h)
    rpre, rpost, rcomb = mixes.hc_mixes_reference(h, mhc.fn, mhc.scale, mhc.base, _EPS, _ITERS, _EPS)
    torch.testing.assert_close(pre.squeeze(-1), rpre, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(post.squeeze(-1), rpost, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(comb, rcomb, rtol=1e-4, atol=1e-5)
    # TensorRT-LLM's fused coefficients of the same stream (pre_mapping_lagged's own pre / post / comb)
    tpre, tpost, tcomb, _ = mhc.pre_mapping_lagged(h, torch.zeros((m, 4, 1), device="cuda"))
    torch.testing.assert_close(pre, tpre, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(post, tpost, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(comb, tcomb, rtol=1e-3, atol=1e-4)


@_needs_sm120
@pytest.mark.parametrize("m", [1, 16, 17, 64, 100, 128])
def test_boundary_forms_bitwise_and_trt_compatible(m):
    _, mixes, stream, boundary, counters = _mods()
    g = torch.Generator(device="cuda").manual_seed(200 + m)
    mhc = _mhc(g)
    x, r, post, comb, pre, w = _state(g, m)
    outs = {}
    for form in ("rows", "two", "split"):
        if form == "split" and boundary._split_cfg(m, _H) is None:
            continue
        outs[form] = boundary.boundary(x, r, post, comb, pre, w, _EPS, form=form)
    h0, y0 = outs["rows"]
    for h, y in outs.values():
        torch.testing.assert_close(h, h0, rtol=0, atol=0)
        torch.testing.assert_close(y, y0, rtol=0, atol=0)
    torch.cuda.synchronize()
    assert counters.counters_all_zero()
    # ARITH_TRT vs TensorRT-LLM's fused boundary: stream bitwise, layer_input reordered
    res_t, pre_t, post_t, comb_t, li_t = mhc.fused_hc_lagged(
        x, r, post.unsqueeze(-1), comb, pre.unsqueeze(-1), norm_weight=w, norm_eps=_EPS
    )
    torch.testing.assert_close(h0, res_t, rtol=0, atol=0)
    _bf16_near(y0, li_t, max_frac=2e-3)
    mixes.prepare(mhc.fn)
    (res_c, pre_c, post_c, comb_c, li_c), join = boundary.lagged_boundary(
        mhc, x, r, post.unsqueeze(-1), comb, pre.unsqueeze(-1), w, _EPS
    )
    assert join is None
    torch.testing.assert_close(res_c, h0, rtol=0, atol=0)
    torch.testing.assert_close(li_c, y0, rtol=0, atol=0)
    # Coefficients: the oracle is the FP32-accurate reference of the same stream. TensorRT-LLM's fused
    # boundary may take a TF32 tactic (~1e-3), so it is reported against the reference, not asserted.
    rpre, rpost, rcomb = mixes.hc_mixes_reference(h0, mhc.fn, mhc.scale, mhc.base, _EPS, _ITERS, _EPS)
    torch.testing.assert_close(pre_c.reshape(rpre.shape), rpre, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(post_c.reshape(rpost.shape), rpost, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(comb_c.reshape(rcomb.shape), rcomb, rtol=1e-4, atol=1e-5)

    def _rel(a, ref):
        return ((a.reshape(ref.shape).float() - ref).abs().max() / ref.abs().max()).item()

    print(f"[mhc boundary m={m}] max rel vs FP32 reference: port pre {_rel(pre_c, rpre):.2e} "
          f"post {_rel(post_c, rpost):.2e} comb {_rel(comb_c, rcomb):.2e}; TensorRT-LLM fused pre "
          f"{_rel(pre_t, rpre):.2e} post {_rel(post_t, rpost):.2e} comb {_rel(comb_t, rcomb):.2e}")


@_needs_sm120
@pytest.mark.parametrize("m, prologue", [(4, 0), (32, 1), (128, 2)])
def test_boundary_czie_arith_matches_torch_reference(m, prologue):
    _, _, stream, boundary, _ = _mods()
    g = torch.Generator(device="cuda").manual_seed(300 + m)
    x, r, post, comb, pre, w = _state(g, m)
    a = None
    xin = x
    if prologue == 1:
        xin = torch.randn((m, _H), generator=g, device="cuda")
        x = xin.to(torch.bfloat16)
    elif prologue == 2:
        xin = torch.randn((m, _H), generator=g, device="cuda")
        a = torch.randn((m, _H), generator=g, device="cuda").to(torch.bfloat16)
        x = (xin + a.float()).to(torch.bfloat16)
    for form in ("rows", "split"):
        h, y = boundary.boundary(xin, r, post, comb, pre, w, _EPS, prologue=prologue, a=a,
                                 arith=stream.ARITH_CZIE, form=form)
        href = _ref_hc_post(x, r, post, comb)
        torch.testing.assert_close(h, href, rtol=0, atol=0)
        _bf16_near(y, _ref_hc_pre_norm(href, pre, w, _EPS), max_frac=2e-3)


@_needs_sm120
@pytest.mark.parametrize("m", [3, 128])
def test_post_collapse_and_final_collapse_bitwise(m):
    hc, _, stream, _, _ = _mods()
    g = torch.Generator(device="cuda").manual_seed(400 + m)
    mhc = _mhc(g)
    x, r, post, comb, pre, _ = _state(g, m)
    h_ref = mhc.post_mapping(x, r, post.unsqueeze(-1), comb)
    out_ref = hc.mHC.collapse(h_ref, pre.unsqueeze(-1))
    h, out = stream.post_collapse(x, r, post, comb, pre, store_h=True)
    torch.testing.assert_close(h, h_ref, rtol=0, atol=0)
    torch.testing.assert_close(out, out_ref, rtol=0, atol=0)
    fc = stream.final_collapse(h_ref, pre.unsqueeze(-1))
    torch.testing.assert_close(fc, out_ref, rtol=0, atol=0)


@_needs_sm120
def test_lagged_boundary_side_stream_under_graph():
    _, mixes, _, boundary, counters = _mods()
    g = torch.Generator(device="cuda").manual_seed(500)
    mhc = _mhc(g)
    m = 8
    x, r, post, comb, pre, w = _state(g, m)
    mixes.prepare(mhc.fn)
    boundary.warm("cuda", _H, _EPS)
    boundary.warm_hc_mixes("cuda", _H, sizes=(m,))
    aux = torch.cuda.Stream()
    events = (torch.cuda.Event(), torch.cuda.Event())
    eager, _ = boundary.lagged_boundary(mhc, x, r, post.unsqueeze(-1), comb, pre.unsqueeze(-1), w, _EPS)
    graph = torch.cuda.CUDAGraph()
    cap = torch.cuda.Stream()
    cap.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap), torch.cuda.graph(graph, stream=cap):
        from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream

        with with_multi_stream(True):
            out, join = boundary.lagged_boundary(
                mhc, x, r, post.unsqueeze(-1), comb, pre.unsqueeze(-1), w, _EPS, aux_stream=aux, events=events
            )
            assert join is not None
            join.join()
    graph.replay()
    torch.cuda.synchronize()
    for a, b in zip(out, eager):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert counters.counters_all_zero()


@_needs_sm120
@pytest.mark.parametrize("m", [1, 130])
def test_rmsnorm_fp8_swz(m):
    _, _, stream, _, _ = _mods()
    g = torch.Generator(device="cuda").manual_seed(600 + m)
    x = torch.randn((m, 1536), generator=g, device="cuda").to(torch.bfloat16)
    w = (1 + 0.1 * torch.randn(1536, generator=g, device="cuda")).to(torch.bfloat16)
    y, q, e = stream.rmsnorm_fp8_swz(x, w, _EPS)
    torch.testing.assert_close(y, stream.rmsnorm(x, w, _EPS), rtol=0, atol=0)
    kb = 1536 // 32
    kbp = (kb + 3) // 4 * 4
    rows = torch.arange(m, device="cuda")[:, None]
    blocks = torch.arange(kb, device="cuda")[None, :]
    offs = (rows // 128) * (kbp * 128) + (blocks // 4) * 512 + (rows % 32) * 16 + ((rows % 128) // 32) * 4 + blocks % 4
    scale = torch.exp2(e[offs].float() - 127)  # [m, kb]
    deq = (q.float().view(m, kb, 32) * scale[..., None]).view(m, -1)
    gy = y.float().view(m, kb, 32)
    bits = (gy.abs().amax(-1).clamp_min(1e-4) * (1.0 / 448.0)).view(torch.int32)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).int()
    s = (exp << 23).view(torch.float32).unsqueeze(-1)
    ref = ((gy / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s).view(m, -1)
    torch.testing.assert_close(deq, ref, rtol=0, atol=0)
