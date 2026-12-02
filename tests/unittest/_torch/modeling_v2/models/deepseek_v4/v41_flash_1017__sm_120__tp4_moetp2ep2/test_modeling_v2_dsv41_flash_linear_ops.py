# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ops/linear (dense FP8 / BF16 linears at M 9..128, ported from cz-inference-engine) against PyTorch references.

Mirrors the engine's tests/deepseek_v41/check_ops.py checks for these kernels:
  * activation codes / UE8M0 scales bitwise DeepSeek's act_quant (plain and swizzled layouts);
  * split-K linears: rel_l2 <= 1e-3 vs the exact-product reference (class 'reordered'), repeat bitwise, the folded
    reduce bitwise the two-launch path, counters back at 0;
  * fused epilogues (reduce + rmsnorm / swiglu / widen, rmsnorm / swiglu + FP8 swizzled quant): bitwise the unfused
    chain;
  * grouped wo_a: rel_l2 vs wo_a(qdq(o)), repeat bitwise, o unchanged, the mid kernel's codes = act_quant(o);
  * FlashInfer arms (when available): rel_l2, repeat bitwise; CUDA-graph replays bitwise their eager twins.
Shapes are one TP4 rank's (RTX PRO 6000 target): wq_a 1280x5120, wkv 512x5120, wq_b 8192x1280, index_wq_b
4096x1280, o_b_proj 5120x2048, wo_a 2x1024x4096, shared gate/up 1152x5120 and down 5120x1152.
"""

import importlib

import pytest
import torch

_PKG = "tensorrt_llm._torch._experimental.modeling_v2.models.deepseek_v4.v41_flash_1017__sm_120__tp4_moetp2ep2.ops.linear"  # noqa: E501
REL_L2_MAX = 1e-3  # accumulation order only; an occasional BF16 output rounding flip


def _mod(name):
    return importlib.import_module(f"{_PKG}.{name}")


_needs_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="the ported kernels (tl.dot_scaled mxf8f6f4, griddepcontrol) target SM120",
)

# ---- references ---------------------------------------------------------------------------------------------------


def _ref_quant(x: torch.Tensor):
    """DeepSeek act_quant per 1x32 block: (E4M3 codes [M, K], biased UE8M0 exponents uint8 [M, K/32])."""
    m, k = x.shape
    xf = x.float().view(m, k // 32, 32)
    amax = xf.abs().amax(-1).clamp_min(1e-4)
    v = amax * torch.tensor(1.0 / 448.0, dtype=torch.float32)
    bits = v.view(torch.int32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    s = (e << 23).view(torch.float32)
    q = (xf / s[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(m, k), e.to(torch.uint8)


def _dequant_act(q, e):
    m, k = q.shape
    return (q.float().view(m, k // 32, 32) * torch.exp2(e.float() - 127)[..., None]).view(m, k)


def _dequant_w(w, s32):
    s = torch.exp2(s32.float() - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
    return w.float() * s


def _ref_linear(x, w, s32):
    q, e = _ref_quant(x)  # FP64 sum of the exact products (no TF32), one BF16 rounding
    return (_dequant_act(q, e).double() @ _dequant_w(w, s32).double().t()).to(torch.bfloat16)


def _rel_l2(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def _weight(n, k, dev, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = (torch.randn(n, k, generator=g) * 64).clamp(-448, 448).to(torch.float8_e4m3fn).to(dev)
    s32 = torch.randint(118, 124, (n // 32, k // 32), generator=g, dtype=torch.int32).to(torch.uint8).to(dev)
    return w, s32


def _act(m, k, dev, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(m, k, generator=g) * torch.rand(m, 1, generator=g) * 3
    return x.to(torch.bfloat16).to(dev)


# ---- weight-scale helpers (CPU) -----------------------------------------------------------------------------------


@pytest.mark.parametrize("n,k", [(1792, 5120), (1152, 5120), (5120, 1152), (96, 64)])
def test_swizzle_roundtrip(n, k):
    w = _mod("weights")
    raw = torch.randint(100, 140, (n // 32, k // 32), dtype=torch.int32).to(torch.uint8)
    swz = w.swizzled_from_raw32(raw, n)
    assert swz.numel() == w.swizzled_numel(n, k // 32)
    assert torch.equal(w.raw32_from_swizzled(swz, n, k), raw)
    # a row-concatenation at a 128-row boundary is the concatenation of the swizzled buffers (concat_mxfp8_linears)
    if n % 256 == 0:
        top = w.swizzled_from_raw32(raw[: n // 64], n // 2)
        bot = w.swizzled_from_raw32(raw[n // 64 :], n // 2)
        assert torch.equal(torch.cat([top, bot]), swz)
    bad = swz.clone()
    bad[w.swizzle_offsets(torch.tensor([1]), k // 32)[0, 0]] ^= 1  # row 1 differs from row 0 of its block
    with pytest.raises(ValueError):
        w.raw32_from_swizzled(bad, n, k)


def test_raw32_from_block128_describes_the_same_weight():
    w = _mod("weights")
    n, k = 1152, 5120
    table = torch.exp2(torch.randint(-12, 4, ((n + 127) // 128, (k + 127) // 128)).float())
    raw = w.raw32_from_block128(table, n, k)
    s128 = table.repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)[:, :k]
    s32 = torch.exp2(raw.float() - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
    assert torch.equal(s128, s32)
    with pytest.raises(ValueError):
        w.raw32_from_block128(table * 1.5, n, k)  # not powers of two


@_needs_sm120
@pytest.mark.parametrize("m", [9, 33, 128])
def test_swizzle_matches_trtllm_block_scale_interleave(m):
    w = _mod("weights")
    raw = torch.randint(100, 140, (m, 160), dtype=torch.int32).to(torch.uint8).cuda()
    ref = torch.ops.trtllm.block_scale_interleave(raw).reshape(-1)
    rows = torch.arange(m, device="cuda")
    mine = torch.zeros(w.swizzled_numel(m, 160), dtype=torch.uint8, device="cuda")
    mine[w.swizzle_offsets(rows, 160).reshape(-1)] = raw.reshape(-1)
    assert torch.equal(ref.view(torch.uint8)[: mine.numel()], mine)


# ---- activation quantization --------------------------------------------------------------------------------------


@_needs_sm120
@pytest.mark.parametrize("m", [9, 32, 128])
def test_quant_act_bitwise_reference(m):
    qm, w = _mod("quant"), _mod("weights")
    x = _act(m, 5120, "cuda", m)
    x[0, :32] = 0.0  # an all-zero block (amax clamp)
    x[1, 32:64] = 1e-6  # a block below the clamp
    q, e = qm.quant_act(x)
    rq, re = _ref_quant(x)
    assert torch.equal(q.view(torch.uint8), rq.view(torch.uint8)) and torch.equal(e, re)
    qs, es = qm.quant_act(x, swizzle=True)
    assert torch.equal(qs.view(torch.uint8), rq.view(torch.uint8))
    rows = torch.arange(m, device="cuda")
    want = torch.zeros(w.swizzled_numel(m, 160), dtype=torch.uint8, device="cuda")
    want[w.swizzle_offsets(rows, 160).reshape(-1)] = re.reshape(-1)
    assert torch.equal(es, want)


# ---- split-K FP8 linear -------------------------------------------------------------------------------------------

_SHAPES = [(1280, 5120), (512, 5120), (8192, 1280), (4096, 1280), (5120, 2048), (1152, 5120), (5120, 1152)]


@_needs_sm120
@pytest.mark.parametrize("n,k", _SHAPES)
@pytest.mark.parametrize("m", [9, 16, 17, 32])
def test_linear_fp8_smallm(n, k, m):
    lsm = _mod("linear_fp8_smallm")
    w, s32 = _weight(n, k, "cuda", n + k)
    x = _act(m, k, "cuda", m)
    qd = torch.empty(m, k, dtype=torch.float8_e4m3fn, device="cuda")
    ed = torch.empty(m, k // 32, dtype=torch.uint8, device="cuda")
    y = lsm.linear_fp8_smallm(x, w, s32, debug=(qd, ed))
    again = lsm.linear_fp8_smallm(x, w, s32)
    assert _rel_l2(y, _ref_linear(x, w, s32)) <= REL_L2_MAX
    assert torch.equal(y, again)
    rq, re = _ref_quant(x)
    assert torch.equal(qd.view(torch.uint8), rq.view(torch.uint8)) and torch.equal(ed, re)
    lsm.FOLD = False
    try:
        two = lsm.linear_fp8_smallm(x, w, s32)
    finally:
        lsm.FOLD = True
    assert torch.equal(y, two)
    assert lsm.counters_all_zero()


# ---- fused epilogues: bitwise the unfused chain -------------------------------------------------------------------


@_needs_sm120
@pytest.mark.parametrize("m", [9, 16, 17, 32])
def test_reduce_epilogues_bitwise_unfused_chain(m):
    lsm, epi, el = _mod("linear_fp8_smallm"), _mod("linear_epi"), _mod("elementwise")
    w, s32 = _weight(1280, 5120, "cuda", 1)
    x = _act(m, 5120, "cuda", m)
    norm_w = (torch.rand(1280, device="cuda") + 0.5).to(torch.bfloat16)
    lin = lsm.linear_fp8_smallm(x, w, s32)
    assert torch.equal(epi.linear_fp8_rmsnorm(x, w, s32, norm_w, 1e-20), el.rmsnorm(lin, norm_w, 1e-20))
    assert torch.equal(epi.linear_fp8_widen(x, w, s32), lin.float())
    w1, s1 = _weight(1152, 5120, "cuda", 2)
    w3, s3 = _weight(1152, 5120, "cuda", 3)
    for limit in (None, 10.0):
        h = epi.linear_fp8_swiglu(x, w1, s1, w3, s3, limit)
        ref = el.swiglu(lsm.linear_fp8_smallm(x, w1, s1), lsm.linear_fp8_smallm(x, w3, s3), limit)
        assert torch.equal(h, ref)
    assert lsm.counters_all_zero()


@_needs_sm120
@pytest.mark.parametrize("m", [33, 128])
def test_fp8_swizzled_epilogues_bitwise(m):
    qm, el = _mod("quant"), _mod("elementwise")
    a = _act(m, 1280, "cuda", m)
    norm_w = (torch.rand(1280, device="cuda") + 0.5).to(torch.bfloat16)
    y, q, e = el.rmsnorm_fp8_swz(a, norm_w, 1e-20)
    y_ref = el.rmsnorm(a, norm_w, 1e-20)
    q_ref, e_ref = qm.quant_act(y_ref, swizzle=True)
    assert torch.equal(y, y_ref) and torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8)) and torch.equal(e, e_ref)
    g, u = _act(m, 1152, "cuda", 5), _act(m, 1152, "cuda", 6)
    hq, hs = el.swiglu_fp8_swz(g, u, 10.0)
    rq, rs = qm.quant_act(el.swiglu(g, u, 10.0), swizzle=True)
    assert torch.equal(hq.view(torch.uint8), rq.view(torch.uint8)) and torch.equal(hs, rs)


# ---- grouped wo_a -------------------------------------------------------------------------------------------------


@_needs_sm120
@pytest.mark.parametrize("t", [9, 16, 32, 33, 128])
def test_qdq_wo_a(t):
    woa = _mod("wo_a_smallm")
    w, s32 = _weight(2048, 4096, "cuda", 7)
    o = (torch.randn(t, 2, 4096, device="cuda") * torch.rand(t, 2, 1, device="cuda") * 3).to(torch.bfloat16)
    o0 = o.clone()
    y = woa.qdq_wo_a_smallm(o, w, s32, 2)
    again = woa.qdq_wo_a_smallm(o, w, s32, 2)
    ref = torch.cat(
        [_ref_linear(o[:, g].contiguous(), w[g * 1024 : (g + 1) * 1024], s32[g * 32 : (g + 1) * 32]) for g in range(2)],
        dim=1,
    )
    assert y.shape == (t, 2048) and y.is_contiguous()
    assert _rel_l2(y, ref) <= REL_L2_MAX
    assert torch.equal(y, again) and torch.equal(o, o0)
    qd = torch.empty(t, 2 * 4096, dtype=torch.float8_e4m3fn, device="cuda")
    ed = torch.empty(t, 2 * 4096 // 32, dtype=torch.uint8, device="cuda")
    yd = woa.qdq_wo_a_smallm(o, w, s32, 2, debug=(qd, ed))
    rq, re = _ref_quant(o.view(t, -1))
    assert torch.equal(qd.view(torch.uint8), rq.view(torch.uint8)) and torch.equal(ed, re) and torch.equal(yd, y)
    assert _mod("linear_fp8_smallm").counters_all_zero()


# ---- BF16 indexer projections -------------------------------------------------------------------------------------


@_needs_sm120
@pytest.mark.parametrize("n,k", [(32, 5120), (128, 512)])
@pytest.mark.parametrize("m", [9, 16])
def test_linear_bf16_smallm(n, k, m):
    lbs = _mod("linear_bf16_smallm")
    # 8 calls compared as one tensor (one call is only M x 32 values at weights_proj)
    w = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
    xs = [_act(m, k, "cuda", i) for i in range(8)]
    fast = torch.stack([lbs.linear_bf16_smallm(x, w) for x in xs])
    ref = torch.stack([torch.nn.functional.linear(x, w) for x in xs])
    assert _rel_l2(fast, ref) <= REL_L2_MAX
    lbs.FOLD = False
    try:
        two = torch.stack([lbs.linear_bf16_smallm(x, w) for x in xs])
    finally:
        lbs.FOLD = True
    assert torch.equal(fast, two) and _mod("linear_fp8_smallm").counters_all_zero()


# ---- FlashInfer arms (32 < M <= 128) ------------------------------------------------------------------------------


@_needs_sm120
@pytest.mark.parametrize("n,k", [(1280, 5120), (8192, 1280), (4096, 1280), (5120, 2048), (1152, 5120)])
@pytest.mark.parametrize("m", [33, 128])
def test_mm_arms(n, k, m):
    pytest.importorskip("flashinfer")
    arms, qm, w_mod = _mod("mm_arms"), _mod("quant"), _mod("weights")
    w, s32 = _weight(n, k, "cuda", n * 3 + k)
    swz = w_mod.swizzled_from_raw32(s32, n)
    x = _act(m, k, "cuda", m)
    xq, xs = qm.quant_act(x, swizzle=True)
    y = arms.mm(xq, xs, w, swz)
    if y is None:
        pytest.skip(f"no FlashInfer arm runs here for {arms.arm_for(m, n, k)!r}")
    assert _rel_l2(y, _ref_linear(x, w, s32)) <= REL_L2_MAX
    assert torch.equal(y, arms.mm(xq, xs, w, swz))


@_needs_sm120
def test_b12x_fixed_gate_follows_flashinfer_version():
    pytest.importorskip("flashinfer")
    bfx = _mod("b12x_mxfp8_fixed")
    d = bfx.diagnose()
    if not d["known"]:
        assert bfx.fixed_runner() is None  # an unverified FlashInfer never gets the patched kernel


# ---- CUDA graphs --------------------------------------------------------------------------------------------------


@_needs_sm120
@pytest.mark.parametrize("m", [16, 32])
def test_graph_replay_bitwise_eager(m):
    lsm, epi, woa = _mod("linear_fp8_smallm"), _mod("linear_epi"), _mod("wo_a_smallm")
    w, s32 = _weight(1280, 5120, "cuda", 11)
    wb, sb = _weight(8192, 1280, "cuda", 12)
    wa, sa = _weight(2048, 4096, "cuda", 13)
    norm_w = (torch.rand(1280, device="cuda") + 0.5).to(torch.bfloat16)
    x = _act(m, 5120, "cuda", 0)
    o = (torch.randn(m, 2, 4096, device="cuda")).to(torch.bfloat16)

    def chain():
        qr = epi.linear_fp8_rmsnorm(x, w, s32, norm_w, 1e-20)
        return qr, lsm.linear_fp8_smallm(qr, wb, sb), woa.qdq_wo_a_smallm(o, wa, sa, 2)

    eager = chain()  # compiles and allocates the counter pool outside the capture
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        chain()
        torch.cuda.current_stream().synchronize()
        with torch.cuda.graph(graph, stream=stream):
            outs = chain()
    torch.cuda.current_stream().wait_stream(stream)
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        assert all(torch.equal(a, b) for a, b in zip(outs, eager))
    assert lsm.counters_all_zero()


# ---- czie landing 439: the BM = 32 split-K fold at FOLD_LIN32 (shared-expert w1 / w3 rank slice) ------------------


@_needs_sm120
@pytest.mark.parametrize("m", [17, 32])
def test_stageb_fold_bitwise_two_launch(m):
    lsm, epi, el = _mod("linear_fp8_smallm"), _mod("linear_epi"), _mod("elementwise")
    n, k = 576, 5120
    assert lsm.fold_bm_ok(32, n, k) and not lsm.fold_bm_ok(32, 1280, 5120) and lsm.fold_bm_ok(16, 1280, 5120)
    w1, s1 = _weight(n, k, "cuda", 21)
    w3, s3 = _weight(n, k, "cuda", 22)
    x = _act(m, k, "cuda", m)
    y = lsm.linear_fp8_smallm(x, w1, s1)  # folded (BM 32, split > 1)
    h = epi.linear_fp8_swiglu(x, w1, s1, w3, s3, 10.0)  # one dual launch
    lsm.STAGEB = False
    try:
        y2 = lsm.linear_fp8_smallm(x, w1, s1)  # GEMM + _splitk_reduce_kernel
        h2 = epi.linear_fp8_swiglu(x, w1, s1, w3, s3, 10.0)  # 2 GEMMs + reduce_swiglu
    finally:
        lsm.STAGEB = True
    assert torch.equal(y, y2) and torch.equal(h, h2)
    assert torch.equal(h, el.swiglu(y2, lsm.linear_fp8_smallm(x, w3, s3), 10.0))
    assert lsm.counters_all_zero()


# ---- czie landing 430: persistent MXFP8 GEMM (mxfp8_ws) at prefill M ---------------------------------------------


def test_mxfp8_ws_arm_table():
    ws = _mod("mxfp8_ws")
    for n, k in ((25600, 6144), (32768, 1280)):
        assert ws.arm(2048, n, k) is None and ws.arm(2113, n, k) is None
        assert ws.arm(2049, n, k) == ws.arm(2112, n, k) == ws.WS_CFG
    assert ws.arm(2048, 1280, 5120) == ws.WS_CFG  # wq_a / shared w1 rows start at 2048
    assert ws.arm(2079, 1792, 5120) is None  # TRT-LLM's fused wq_a||wkv: not measured, not served
    assert ws.arm(2079, 5120, 2048) is None  # wo_b loses


@_needs_sm120
@pytest.mark.parametrize("n,k,m", [(25600, 6144, 2079), (1280, 5120, 2049), (1280, 5120, 2112)])
def test_mxfp8_ws_bitwise_cutlass_arm(n, k, m):
    ws, qm, w_mod = _mod("mxfp8_ws"), _mod("quant"), _mod("weights")
    if not ws.available():
        pytest.skip("library built without csrc/czieMxfp8Ws*")
    w, s32 = _weight(n, k, "cuda", n + k + 7)
    x = _act(m, k, "cuda", m)
    xq, xs = qm.quant_act(x, swizzle=True)
    y = ws.mm(xq, xs, w, s32)
    assert torch.equal(y, ws.mm(xq, xs, w, s32))
    assert _rel_l2(y, _ref_linear(x, w, s32)) <= REL_L2_MAX
    out = torch.zeros(m, n + 128, dtype=torch.bfloat16, device="cuda")  # strided out view, czie's check
    ws.mm(xq, xs, w, s32, out=out[:, :n])
    assert torch.equal(out[:, :n], y) and not out[:, n:].any()
    import importlib.util

    arms = _mod("mm_arms")
    has_fi = importlib.util.find_spec("flashinfer") is not None
    ref = arms.mm(xq, xs, w, w_mod.swizzled_from_raw32(s32, n)) if has_fi and arms.large_arm(m, n, k) else None
    if ref is not None:  # czie job 5171: torch.equal the CUTLASS PREFILL_ARMS arm
        assert torch.equal(y, ref)
