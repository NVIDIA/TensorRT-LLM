# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The czie routed-MoE prefill port (ops/moe/prefill_mx.py, prefill_native.py, csrc/czieMoeMxPrefill*) against a
plain-torch reference, mirroring czie's tests/deepseek_v41/check_ops.py MoE checks:

* the kernels' scale addressing (helpers.sf_off / sf_blk + sf_kstep, czieMoeMxPrefill.cu sf128x4Word) inverts
  TRT-LLM's 128x4 swizzle exactly (CPU: ``block_scale_interleave`` when built, plus a transliteration of
  ``get_sf_out_offset_128x4``), and the layer's operands are views of TRT-LLM's storage (no scale copy);
* swizzled scales (served: TRT-LLM's blocks in place) give bitwise the output of raw [E, N, K/32] scales (czie's
  layout, built only here) in every bucket, Triton and native;
* ``quant_act`` codes x 2^(e - 127) are bitwise the reference qdq_fp8; the GEMMs' E2M1 -> E4M3 widening is exact;
* every bucket (small / mid / large / xlarge) is within REL_L2_MAX of the reference (summation order only);
* the native kernels are bitwise the Triton tiles (czie's "on == off" checks), runs are repeat-bitwise, the chunked
  w2 + reduce is bitwise the one-launch pair, and row-slice views of a fused w3_w1 stack (this target's weights)
  give bitwise the result of contiguous w1 / w3 stacks;
* ``route_device``'s 2-launch counting sort (czie landing 410) gives every output torch.equal the sort path's.
"""

from types import SimpleNamespace

import pytest
import torch

_T = "tensorrt_llm._torch._experimental.modeling_v2.models.deepseek_v4.v41_flash_1017__sm_120__tp4_moetp2ep2"

REL_L2_MAX = 1e-3  # czie's bound: accumulation order only; an occasional BF16 / FP8 rounding flip

# One moe_tp2 x moe_ep2 rank's expert shapes, with fewer experts: D = 5120 hidden, I = 1152 inter per rank.
# 8 local experts of 16 routed (this rank holds global ids 8..15), top-6, SwiGLU limit 10. Buckets follow
# T * 6 / 16 rows per routed expert: small < 20 <= mid < 48 <= large < 96 <= xlarge.
_D, _I, _E, _NR, _E0, _TOPK, _LIMIT = 5120, 1152, 8, 16, 8, 6, 10.0
_BUCKET_T = {"small": 40, "mid": 64, "large": 160, "xlarge": 300}

_needs_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the prefill MoE kernels use the SM120 block-scaled MMA",
)
_needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _wts():
    import importlib

    return importlib.import_module(f"{_T}.ops.moe.weights")


def _mx():
    import importlib

    return importlib.import_module(f"{_T}.ops.moe.prefill_mx")


def _native_available() -> bool:
    import importlib

    return importlib.import_module(f"{_T}.ops.moe.prefill_native").available()


# ---------------------------------------------------------------------------------------------------------------
# swizzled scales (CPU)
# ---------------------------------------------------------------------------------------------------------------


def _trtllm_swizzle(raw):
    """TRT-LLM's swizzle of raw uint8 [B, rows, cols] -> flat bytes: the op itself on CPU when it is built, else a
    variable-for-variable transliteration of cpp/tensorrt_llm/kernels/quantization.cuh get_sf_out_offset_128x4 (the
    index BlockScaleInterleave's CPU loop (thop/fp8Op.h computeSFIndex) and CUDA kernel write each byte to)."""
    if hasattr(torch.ops, "trtllm") and hasattr(torch.ops.trtllm, "block_scale_interleave"):
        from tensorrt_llm.quantization.utils.fp4_utils import float4_sf_dtype

        return torch.ops.trtllm.block_scale_interleave(raw.view(float4_sf_dtype)).view(torch.uint8).reshape(-1)
    num_b, rows, cols = raw.shape
    b_idx = torch.arange(num_b).view(-1, 1, 1)
    m_idx = torch.arange(rows).view(1, -1, 1)
    k_idx = torch.arange(cols).view(1, 1, -1)
    inner_k_idx = k_idx % 4
    inner_k_stride = 1
    inner_m_idx = (m_idx % (32 * 4)) // 32
    inner_m_stride = 4 * inner_k_stride
    outer_m_idx = m_idx % 32
    outer_m_stride = 4 * inner_m_stride
    k_tile_idx = k_idx // 4
    k_tile_stride = 32 * outer_m_stride
    num_k_tiles = (cols + 4 - 1) // 4
    m_tile_idx = m_idx // (32 * 4)
    m_tile_stride = num_k_tiles * k_tile_stride
    num_m_tiles = (rows + 128 - 1) // 128
    b_tile_stride = num_m_tiles * m_tile_stride
    sf_offset = (b_idx * b_tile_stride + m_tile_idx * m_tile_stride + k_tile_idx * k_tile_stride
                 + outer_m_idx * outer_m_stride + inner_m_idx * inner_m_stride + inner_k_idx * inner_k_stride)
    out = torch.zeros(num_b * b_tile_stride, dtype=torch.uint8)
    out[sf_offset.reshape(-1)] = raw.reshape(-1)
    return out


def _sf_kstep(k0):
    """helpers.sf_kstep(k0, SWZ=True) in torch."""
    return (k0 // 128) * 512 + (k0 // 32) % 4


def _sf128x4_word(n, ks):
    """czieMoeMxPrefill.cu sf128x4Word in Python."""
    return (n >> 7) * (ks << 7) + ((n & 31) << 4) + (((n >> 5) & 3) << 2)


@pytest.mark.parametrize("rows, cols", [(256, 40), (2304, 160), (5120, 36), (200, 38)])
def test_swizzle_addressing_inverts_trtllm_swizzle(rows, cols):
    """On random bytes: every address form the kernels use reads back each raw scale from TRT-LLM's bytes."""
    w = _wts()
    g = torch.Generator().manual_seed(rows + cols)
    raw = torch.randint(0, 256, (2, rows, cols), generator=g, dtype=torch.uint8)
    flat = _trtllm_swizzle(raw)
    rows_p, cols_p = w.round_up(rows, 128), w.round_up(cols, 4)
    blk = rows_p * cols_p
    assert torch.equal(w.swizzle_128x4(raw).reshape(-1), flat)  # the pure-torch swizzle the tests build
    assert torch.equal(w.unswizzle_128x4(flat, 2, rows, cols), raw)
    r = torch.arange(rows).view(-1, 1)
    c = torch.arange(cols).view(1, -1)
    off = w.swizzled_offset(r, c, cols)  # helpers.sf_off / sf_blk (SWZ) in torch
    for e in range(2):
        assert torch.equal(flat[e * blk + off], raw[e])
    # the Triton kernels' hoisted form: offsets of a tile at k = 0 + sf_kstep(k0), every BK they can take
    for bk in (64, 128, 256):
        kq = torch.arange(bk // 32).view(1, -1)
        for k0 in range(0, cols * 32 - bk + 1, bk):
            got = flat[blk + w.swizzled_offset(r, kq, cols) + _sf_kstep(k0)]
            assert torch.equal(got, raw[1][:, k0 // 32:k0 // 32 + bk // 32]), (bk, k0)
    # the native kernels' 4-byte words (K/32 % 4 == 0 there): word of row n, K step kt = blocks 4 kt .. 4 kt + 3
    if cols % 4 == 0 and rows % 128 == 0:
        n = torch.arange(rows)
        for kt in range(cols // 4):
            base = blk + _sf128x4_word(n, cols) + kt * 512
            for i in range(4):
                assert torch.equal(flat[base + i], raw[1][:, 4 * kt + i])
        # a row-tile-aligned row slice (w1 = rows [I, 2I) of the fused w3_w1 block) is the swizzle of those rows
        if rows % 256 == 0:
            half = rows // 2
            s = w.scale_rows(flat.view(2, blk), half, rows, cols)
            assert torch.equal(w.unswizzle_128x4(s.contiguous(), 2, half, cols), raw[:, half:])


def _fake_moe_module(e=2, inter=128, hidden=256, slot_start=2, device="cpu"):
    w = _wts()
    g = torch.Generator(device=device).manual_seed(7)
    w13 = torch.randint(0, 256, (e, 2 * inter, hidden // 2), generator=g, dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (e, hidden, inter // 2), generator=g, dtype=torch.uint8, device=device)
    s13 = torch.randint(110, 130, (e, 2 * inter, hidden // 32), generator=g, dtype=torch.uint8, device=device)
    s2 = torch.randint(110, 130, (e, hidden, inter // 32), generator=g, dtype=torch.uint8, device=device)
    mod = SimpleNamespace(
        expert_size_per_partition=e, intermediate_size_per_partition=inter, hidden_size=hidden,
        slot_start=slot_start,
        w3_w1_weight=w13.view(torch.int64), w2_weight=w2.view(torch.int64),
        w3_w1_weight_scale=w.swizzle_128x4(s13).view(torch.int32).reshape(e, 2 * inter, hidden // 128),
        w2_weight_scale=w.swizzle_128x4(s2).view(torch.int32).reshape(e, hidden, inter // 128))
    return mod, w13, w2, s13, s2


def test_expert_operands_are_views_of_trtllm_storage():
    """Prefill (MoeFp4Weights) and decode (RoutedExpertWeights) operands alias the module's weights and swizzled
    scales: no scale copy, and the views hold exactly the raw scales' bytes."""
    w = _wts()
    mod, w13, w2, s13, s2 = _fake_moe_module()
    inter, hidden, e = mod.intermediate_size_per_partition, mod.hidden_size, mod.expert_size_per_partition
    ks13, ks2 = hidden // 32, inter // 32
    pw = w.moe_fp4_weights(mod)
    # weights are views of the module's storage: w3 rows first, then w1 (gate)
    assert pw.w1.data_ptr() == mod.w3_w1_weight.data_ptr() + inter * w13.shape[2]
    assert pw.w3.data_ptr() == mod.w3_w1_weight.data_ptr() and pw.w2.data_ptr() == mod.w2_weight.data_ptr()
    assert torch.equal(pw.w1, w13[:, inter:]) and torch.equal(pw.w3, w13[:, :inter]) and torch.equal(pw.w2, w2)
    # scales: views of the swizzled parameters, w1 rows a row-tile slice of the fused block
    sp13, sp2 = mod.w3_w1_weight_scale.data_ptr(), mod.w2_weight_scale.data_ptr()
    assert pw.s3.data_ptr() == sp13 and pw.s1.data_ptr() == sp13 + inter * ks13 and pw.s2.data_ptr() == sp2
    assert pw.s1.stride(0) == 2 * inter * ks13 and pw.s1.shape == (e, inter * ks13)
    assert torch.equal(w.unswizzle_128x4(pw.s1.contiguous(), e, inter, ks13), s13[:, inter:])
    assert torch.equal(w.unswizzle_128x4(pw.s3.contiguous(), e, inter, ks13), s13[:, :inter])
    assert torch.equal(w.unswizzle_128x4(pw.s2, e, hidden, ks2), s2)
    assert pw.e0 == 2 and pw.n_local == 2
    assert w.moe_fp4_weights(mod) is pw  # cached
    w.invalidate(mod)
    assert w.moe_fp4_weights(mod, create=False) is None
    rw = w.RoutedExpertWeights.from_module(mod, swiglu_limit=10.0)
    assert rw.sf_swizzled and rw.s13.data_ptr() == sp13 and rw.s2.data_ptr() == sp2
    assert rw.w13.data_ptr() == mod.w3_w1_weight.data_ptr() and rw.w2.data_ptr() == mod.w2_weight.data_ptr()
    assert rw.s13.shape == (e, 2 * inter * ks13) and rw.s13.is_contiguous()  # L2 prefetch: [n_local, ...]


@_needs_cuda
def test_swizzle_matches_block_scale_interleave():
    if not hasattr(torch.ops.trtllm, "block_scale_interleave"):
        pytest.skip("torch.ops.trtllm.block_scale_interleave not built")
    from tensorrt_llm.quantization.utils.fp4_utils import float4_sf_dtype

    w = _wts()
    g = torch.Generator(device="cuda").manual_seed(3)
    raw = torch.randint(100, 140, (4, 2304, 160), generator=g, dtype=torch.uint8, device="cuda")
    # the loader's (CUDA) interleave == the CPU one the addressing test checks == the tests' pure-torch swizzle
    ref = torch.ops.trtllm.block_scale_interleave(raw.view(float4_sf_dtype)).view(torch.uint8).reshape(-1)
    assert torch.equal(ref.cpu(), _trtllm_swizzle(raw.cpu()))
    assert torch.equal(w.swizzle_128x4(raw).reshape(-1), ref)
    assert torch.equal(w.unswizzle_128x4(ref, 4, 2304, 160), raw)


# ---------------------------------------------------------------------------------------------------------------
# quant and widening (GPU)
# ---------------------------------------------------------------------------------------------------------------


@_needs_sm120
@pytest.mark.parametrize("t", [1, 37, 512])
def test_quant_act_is_bitwise_qdq_fp8(t):
    mx = _mx()
    g = torch.Generator(device="cuda").manual_seed(t)
    x = (torch.randn(t, _D, generator=g, device="cuda") * 0.5).to(torch.bfloat16)
    x[0, :64] = 0  # an all-zero block takes the 1e-4 clamp
    q, e = mx.quant_act(x)
    dq = (q.float().view(t, _D // 32, 32) * torch.exp2(e.float() - 127)[..., None]).view(t, _D)
    assert torch.equal(dq, mx.qdq_fp8_ref(x))


@_needs_sm120
def test_e2m1_widening_is_exact():
    mx = _mx()
    n, k = 256, 512
    codes = torch.arange(n * k // 2, device="cuda", dtype=torch.int64) % 256
    w = codes.to(torch.uint8).view(n, k // 2)  # every byte (both nibbles) many times
    # scale bytes 2..248: every product stays a normal FP32 (Triton's exp2 flushes the 2^-127 subnormal;
    # a checkpoint's UE8M0 scales never get near it)
    s = (2 + torch.arange(n * k // 32, device="cuda") % 247).to(torch.uint8).view(n, k // 32)
    assert torch.equal(mx.decode_mx_test(w, s), mx.dequant_fp4(w, s))


# ---------------------------------------------------------------------------------------------------------------
# the routed MoE (GPU)
# ---------------------------------------------------------------------------------------------------------------


def _layer(seed=0, swizzled=True):
    """One layer as the model passes it: TRT-LLM's fused stack, w3 (up) rows [0, I), w1 (gate) rows [I, 2I) ->
    row-slice views (expert stride 2I), scales in TRT-LLM's 128x4 swizzle (weights.MoeFp4Weights' views).
    swizzled=False: the same bytes with raw [E, N, K/32] scales (czie's layout; references and the bitwise check)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    w13 = torch.randint(0, 256, (_E, 2 * _I, _D // 2), generator=g, device="cuda", dtype=torch.uint8)
    s13 = torch.randint(118, 124, (_E, 2 * _I, _D // 32), generator=g, device="cuda", dtype=torch.uint8)
    w2 = torch.randint(0, 256, (_E, _D, _I // 2), generator=g, device="cuda", dtype=torch.uint8)
    s2 = torch.randint(118, 124, (_E, _D, _I // 32), generator=g, device="cuda", dtype=torch.uint8)
    if not swizzled:
        return dict(w1=w13[:, _I:], s1=s13[:, _I:], w3=w13[:, :_I], s3=s13[:, :_I], w2=w2, s2=s2)
    w = _wts()
    z13 = w.swizzle_128x4(s13)
    return dict(w1=w13[:, _I:], s1=w.scale_rows(z13, _I, 2 * _I, _D // 32), w3=w13[:, :_I],
                s3=w.scale_rows(z13, 0, _I, _D // 32), w2=w2, s2=w.swizzle_128x4(s2))


def _inputs(t, seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed + t)
    x = (torch.randn(t, _D, generator=g, device="cuda") * 0.5).to(torch.bfloat16)
    idx = torch.rand(t, _NR, generator=g, device="cuda").argsort(dim=1)[:, :_TOPK].to(torch.int32)
    wts = torch.rand(t, _TOPK, generator=g, device="cuda")
    return x, wts, idx


def _run(x, wts, idx, lw, native=True):
    mx = _mx()
    return mx.moe_prefill_mx(x, wts, idx, _E0, lw["w1"], lw["s1"], lw["w3"], lw["s3"], lw["w2"], lw["s2"], _LIMIT,
                             n_routed=_NR, partial_fp32=True, y_dtype=torch.bfloat16, native=native)


def _rel_l2(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


@_needs_sm120
@pytest.mark.parametrize("bucket", ["small", "mid", "large", "xlarge"])
def test_prefill_moe_matches_reference(bucket):
    mx = _mx()
    t = _BUCKET_T[bucket]
    assert mx.mx_bucket_name(t * _TOPK / _NR) == ("large" if bucket == "xlarge" else bucket)
    lw, lr = _layer(), _layer(swizzled=False)
    x, wts, idx = _inputs(t)
    ref = mx.moe_prefill_reference(x, wts, idx, _E0, lr["w1"], lr["s1"], lr["w3"], lr["s3"], lr["w2"], lr["s2"],
                                   _LIMIT, partial_fp32=True)
    y = _run(x, wts, idx, lw, native=_native_available())
    assert y.dtype == torch.bfloat16 and y.shape == (t, _D)
    # y is BF16: compare with the BF16-rounded FP32 reference (the output rounding alone is ~1e-3 rel-L2).
    assert _rel_l2(y, ref.to(torch.bfloat16)) <= REL_L2_MAX
    assert torch.equal(y, _run(x, wts, idx, lw, native=_native_available()))  # repeat-bitwise
    # tokens with no local expert are exactly 0
    none_local = ((idx >= _E0) & (idx < _E0 + _E)).sum(dim=1) == 0
    assert torch.all(y[none_local] == 0)


@_needs_sm120
@pytest.mark.parametrize("bucket", ["small", "mid", "large", "xlarge"])
def test_fused_w3_w1_views_are_bitwise_contiguous_stacks(bucket):
    t = _BUCKET_T[bucket]
    lw = _layer()
    cont = {k: v.contiguous() for k, v in lw.items()}
    x, wts, idx = _inputs(t)
    native = _native_available()
    assert torch.equal(_run(x, wts, idx, lw, native=native), _run(x, wts, idx, cont, native=native))


@_needs_sm120
@pytest.mark.parametrize("bucket", ["small", "mid", "large", "xlarge"])
def test_swizzled_scales_are_bitwise_raw(bucket):
    """The served swizzled-in-place scales (Triton, and native where it serves) == czie's raw [E, N, K/32] scales
    (a copy built only here, Triton) == swizzled on Triton only: every scale byte reaching an MMA is the same."""
    t = _BUCKET_T[bucket]
    x, wts, idx = _inputs(t)
    y_raw = _run(x, wts, idx, _layer(swizzled=False), native=False)
    lw = _layer()
    assert torch.equal(_run(x, wts, idx, lw, native=_native_available()), y_raw)
    assert torch.equal(_run(x, wts, idx, lw, native=False), y_raw)


@_needs_sm120
@pytest.mark.parametrize("bucket", ["large", "xlarge"])
def test_native_kernels_are_bitwise_triton(bucket):
    if not _native_available():
        pytest.skip("czie_moe_mx native ops not built")
    import importlib

    mx = _mx()
    nat = importlib.import_module(f"{_T}.ops.moe.prefill_native")
    t = _BUCKET_T[bucket]
    lw = _layer()
    x, wts, idx = _inputs(t)
    # the whole call: native w13 + native w2 chunks == Triton everywhere (czie DSV41_MX_NATIVE13*/NATIVE2 on == off)
    assert torch.equal(_run(x, wts, idx, lw, native=True), _run(x, wts, idx, lw, native=False))
    # w13 alone: hq / hs codes and exponents
    rpe = t * _TOPK / _NR
    bm13, c13, bm2, _ = mx.mx_bucket(rpe)
    _, rows, wsel, _, t13, mt13, _, _, _ = mx.route_device(idx, wts, _E0, _E, bm13, bm2)
    xq, xs = mx.quant_act(x)
    hq_n, hs_n = nat.w13_native_ws(xq, xs, rows, t13, mt13, lw["w1"], lw["s1"], lw["w3"], lw["s3"], wsel, _LIMIT)
    hq_t, hs_t = mx.mx_grouped_gemm(xq, xs, rows, t13, mt13, lw["w1"], lw["s1"], lw["w3"], lw["s3"], bm=bm13,
                                    cfg=c13, wsel=wsel, limit=_LIMIT)
    n_pairs = int(((idx >= _E0) & (idx < _E0 + _E)).sum())  # rows past n_pairs are never written
    assert torch.equal(hq_n[:n_pairs].view(torch.uint8), hq_t[:n_pairs].view(torch.uint8))
    assert torch.equal(hs_n[:n_pairs], hs_t[:n_pairs])


@_needs_sm120
@pytest.mark.parametrize("t, e0, pb", [(1, _E0, None), (343, _E0, None), (343, 0, 256), (8222, _E0, None)])
def test_route_device_count_is_bitwise_sort(t, e0, pb):
    """czie route_count_check: all nine outputs equal (pb 256: several placement blocks at a small T)."""
    mx = _mx()
    _, wts, idx = _inputs(t, seed=7)
    for ids in (idx, idx.long()):
        ref = mx.route_device(ids, wts, e0, _E, 16, 32, count=False)
        got = mx.route_device_count(ids, wts, e0, _E, 16, 32, pb=pb)
        for i, (a, b) in enumerate(zip(got, ref)):
            assert (a == b) if isinstance(a, int) else torch.equal(a, b), i


@_needs_sm120
def test_chunked_w2_is_bitwise_one_launch():
    """'mid' (Triton TMA chunks, NC 5): chunked w2 + chunk reduces == one w2 launch + one reduce, FP32 partials."""
    import triton

    mx = _mx()
    t = _BUCKET_T["mid"]
    lw = _layer()
    x, wts, idx = _inputs(t)
    rpe = t * _TOPK / _NR
    bm13, c13, bm2, c2 = mx.mx_bucket(rpe)
    _, rows, wsel, pos, t13, mt13, t2, mt2, _ = mx.route_device(idx, wts, _E0, _E, bm13, bm2)
    xq, xs = mx.quant_act(x)
    hq, hs = mx.mx_grouped_gemm(xq, xs, rows, t13, mt13, lw["w1"], lw["s1"], lw["w3"], lw["s3"], bm=bm13, cfg=c13,
                                wsel=wsel, limit=_LIMIT)
    nc, cfg2 = mx.w2_chunk_plan(rpe, c2, _D, _I, torch.float32)
    assert nc == 5
    y_chunk = torch.empty(t, _D, dtype=torch.float32, device="cuda")
    mx.mx_w2_chunked(hq, hs, t2, mt2, lw["w2"], lw["s2"], pos, _TOPK, y_chunk, bm2, cfg2, nc, n_routed=_NR)
    c = mx.mx_grouped_gemm(hq, hs, None, t2, mt2, lw["w2"], lw["s2"], bm=bm2, cfg=cfg2, out_dtype=torch.float32)
    y_one = torch.empty(t, _D, dtype=torch.float32, device="cuda")
    mx._pair_reduce_kernel[(t, triton.cdiv(_D, 1024))](pos, c, y_one, _D, KTOP=_TOPK, KP=8, BD=1024, num_warps=4)
    assert torch.equal(y_chunk, y_one)


def test_served_plan_at_target_shapes():
    """czie main's plan at this target's per-rank shapes (D 5120, I 1152, 384 routed experts, top-6)."""
    mx = _mx()
    plans = {}
    for t in (342, 1279, 1280, 3071, 3072, 6143, 6144, 8192):
        rpe = t * 6 / 384
        bm13, c13, bm2, c2 = mx.mx_bucket(rpe)
        nc, cfg2 = mx.w2_chunk_plan(rpe, c2, 5120, 1152, torch.float32)
        plans[t] = (mx.mx_bucket_name(rpe), bm13, bm2, nc, mx.tile_fallback(cfg2, 5120, 1152)["BN"])
    assert plans[342] == ("small", 16, 16, 1, 64) and plans[1279][0] == "small"
    assert plans[1280] == ("mid", 32, 32, 5, 128) and plans[3071][0] == "mid"
    assert plans[3072] == ("large", 64, 64, 5, 256) and plans[6143][3] == 5
    assert plans[6144] == ("large", 64, 64, 10, 128) and plans[8192][3] == 10
