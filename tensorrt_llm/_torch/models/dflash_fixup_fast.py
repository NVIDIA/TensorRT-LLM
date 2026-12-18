# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``block_upper_triangle_fixup`` without the dynamic-shape index arithmetic, bit for bit.

``TRTLLM_DFLASH_FIXUP_FAST=1`` (default off; modeling_dflash reads it at import). The DFlash drafter folds each
query's later block keys into the causal TRTLLM-Gen block result through ``block_upper_triangle_fixup``, compiled with
``torch.compile(dynamic=True)``: every dimension is a runtime symbol, so the generated pointwise kernels decompose each
element's flat index with 64-bit divisions by runtime sizes (five per element in the final lerp kernel). On GB300 at
29 requests the call takes ~41 µs per layer, 19 µs of it in the lerp kernel, for ~7 MB of traffic.

This module runs the same graph -- the inductor graph of the served build -- with cheap index arithmetic:

1. one launch stages ``q``, ``k`` (fp32) and ``v`` (bf16) in the layouts inductor hands its two ``bmm`` calls (exact
   copies; inductor uses three kernels);
2. the same two ``torch.bmm`` calls on buffers of the same shapes and strides (the same cuBLAS kernels);
3. the inductor reduction kernel itself (the softmax / logsumexp statistics and the bf16 probabilities), copied
   verbatim, with the size arguments left unspecialized as inductor leaves them (so loads and layouts match) and
   one of the five configurations its autotuner chooses from (all five give the same bits);
4. the lerp kernel's statements in the same order (the same contractions), one program per (request, query, KV head)
   instead of one flat index.

The result equals the compiled function's bit for bit (``tests/unittest/_torch/speculative/test_dflash_fixup_fast.py``
checks it against the compiled function on the served shapes, strided inputs, all three masks and graph replay). Only
the verified geometry takes this path: a block of 8 (the reduction's 8 keys; other block sizes run the compiled
function).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch._inductor.runtime import triton_helpers
from torch._inductor.runtime.triton_helpers import libdevice
from torch._inductor.runtime.triton_helpers import math as tl_math

# The reduction kernel's launch configuration: one of the five inductor's heuristic offers its autotuner for the
# served shapes (XBLOCK 2 / 16 / 64 / 8 / 64, R0_BLOCK 8 or 4); all five give the same bits (the unit test checks).
_RED_XBLOCK = 8
_RED_R0_BLOCK = 8
_RED_WARPS = 2


@triton.jit
def _stage_inputs_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    qf_ptr,
    kf_ptr,
    vt_ptr,
    sq_b,
    sq_i,
    sq_h,
    sq_g,
    sk_b,
    sk_j,
    sk_h,
    sv_b,
    sv_j,
    sv_h,
    BS,
    H,
    G: tl.constexpr,
    D: tl.constexpr,
):
    # One program per (request b, block position i, KV head h), h fastest.
    pid = tl.program_id(0)
    h = pid % H
    i = (pid // H) % BS
    b = (pid // H) // BS
    b64 = b.to(tl.int64)
    bh = b64 * H + h
    g = tl.arange(0, G)[:, None]
    d = tl.arange(0, D)[None, :]
    dd = tl.arange(0, D)
    # q[b, i, h, g, :] -> qf[b, h, i, g, :] (fp32: the first bmm's left operand).
    x = tl.load(q_ptr + b64 * sq_b + i * sq_i + h * sq_h + g * sq_g + d)
    tl.store(qf_ptr + ((bh * BS + i) * G + g) * D + d, x.to(tl.float32))
    # k[b, i, h, :] -> kf[b, h, :, i] (fp32: the first bmm's right operand).
    kv = tl.load(k_ptr + b64 * sk_b + i * sk_j + h * sk_h + dd)
    tl.store(kf_ptr + (bh * D + dd) * BS + i, kv.to(tl.float32))
    # v[b, i, h, :] -> vt[b, h, i, :] (bf16: the second bmm's right operand).
    vv = tl.load(v_ptr + b64 * sv_b + i * sv_j + h * sv_h + dd)
    tl.store(vt_ptr + (bh * BS + i) * D + dd, vv)


# The served build's reduction kernel (torch 2.14 inductor, `triton_red_fused__softmax__to_copy_bitwise_not_clone_
# logsumexp_masked_fill_nan_to_num_permute_prepare_softmax_online_unsqueeze_view_2`), body verbatim less its unused
# aliases (rnumel, RBLOCK, rbase, roffset, rindex). ks0 = block size, ks1 = GQA group size; in_ptr0 = later mask,
# in_ptr1 = scores [(b, h, i, g), j], in_ptr2 = scale; out_ptr0 / out_ptr1 = the logsumexp max / sum per (b, h, i, g),
# out_ptr5 = bf16 probabilities [(b, h, i, g), j].
@triton.jit(do_not_specialize=["ks0", "ks1", "xnumel", "r0_numel"])
def _softmax_lse_kernel(
    in_ptr0,
    in_ptr1,
    in_ptr2,
    out_ptr0,
    out_ptr1,
    out_ptr5,
    ks0,
    ks1,
    xnumel,
    r0_numel,
    XBLOCK: tl.constexpr,
    R0_BLOCK: tl.constexpr,
):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    x1 = (xindex // ks1) % ks0
    x4 = xindex
    tmp3 = in_ptr2
    _tmp9 = tl.full([XBLOCK, R0_BLOCK], float("-inf"), tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_3 = r0_index
        tmp0 = tl.load(
            in_ptr0 + (r0_3 + ks0 * x1), r0_mask & xmask, eviction_policy="evict_last", other=0.0
        ).to(tl.int1)
        tmp2 = tl.load(
            in_ptr1 + (r0_3 + ks0 * x4), r0_mask & xmask, eviction_policy="evict_last", other=0.0
        )
        tmp1 = tmp0 == 0
        tmp4 = tmp3.to(tl.float32)
        tmp5 = tmp2 * tmp4
        tmp6 = tl.full([1, 1], float("-inf"), tl.float32)
        tmp7 = tl.where(tmp1, tmp6, tmp5)
        tmp8 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
        tmp10 = tl.maximum(_tmp9, tmp8, tl.PropagateNan.ALL)
        _tmp9 = tl.where(r0_mask & xmask, tmp10, _tmp9)
    tmp9 = triton_helpers.max2(_tmp9, 1)[:, None]
    tl.store(out_ptr0 + (x4), tmp9, xmask)
    _tmp26 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp29 = tl.full([XBLOCK, R0_BLOCK], float("-inf"), tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_3 = r0_index
        tmp11 = tl.load(
            in_ptr0 + (r0_3 + ks0 * x1), r0_mask & xmask, eviction_policy="evict_last", other=0.0
        ).to(tl.int1)
        tmp13 = tl.load(
            in_ptr1 + (r0_3 + ks0 * x4), r0_mask & xmask, eviction_policy="evict_last", other=0.0
        )
        tmp12 = tmp11 == 0
        tmp14 = tmp3.to(tl.float32)
        tmp15 = tmp13 * tmp14
        tmp16 = tl.full([1, 1], float("-inf"), tl.float32)
        tmp17 = tl.where(tmp12, tmp16, tmp15)
        tmp18 = tl_math.abs(tmp9)
        tmp19 = tl.full([1, 1], float("inf"), tl.float32)
        tmp20 = tmp18 == tmp19
        tmp21 = tl.full([1, 1], 0.0, tl.float32)
        tmp22 = tl.where(tmp20, tmp21, tmp9)
        tmp23 = tmp17 - tmp22
        tmp24 = libdevice.exp(tmp23)
        tmp25 = tl.broadcast_to(tmp24, [XBLOCK, R0_BLOCK])
        tmp27 = _tmp26 + tmp25
        _tmp26 = tl.where(r0_mask & xmask, tmp27, _tmp26)
        tmp28 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
        tmp30 = tl.maximum(_tmp29, tmp28, tl.PropagateNan.ALL)
        _tmp29 = tl.where(r0_mask & xmask, tmp30, _tmp29)
    tmp26 = tl.sum(_tmp26, 1)[:, None]
    tmp29 = triton_helpers.max2(_tmp29, 1)[:, None]
    tl.store(out_ptr1 + (x4), tmp26, xmask)
    _tmp41 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_3 = r0_index
        tmp31 = tl.load(
            in_ptr0 + (r0_3 + ks0 * x1), r0_mask & xmask, eviction_policy="evict_last", other=0.0
        ).to(tl.int1)
        tmp33 = tl.load(
            in_ptr1 + (r0_3 + ks0 * x4), r0_mask & xmask, eviction_policy="evict_last", other=0.0
        )
        tmp32 = tmp31 == 0
        tmp34 = tmp3.to(tl.float32)
        tmp35 = tmp33 * tmp34
        tmp36 = tl.full([1, 1], float("-inf"), tl.float32)
        tmp37 = tl.where(tmp32, tmp36, tmp35)
        tmp38 = tmp37 - tmp29
        tmp39 = libdevice.exp(tmp38)
        tmp40 = tl.broadcast_to(tmp39, [XBLOCK, R0_BLOCK])
        tmp42 = _tmp41 + tmp40
        _tmp41 = tl.where(r0_mask & xmask, tmp42, _tmp41)
    tmp41 = tl.sum(_tmp41, 1)[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_3 = r0_index
        tmp43 = tl.load(
            in_ptr0 + (r0_3 + ks0 * x1), r0_mask & xmask, eviction_policy="evict_last", other=0.0
        ).to(tl.int1)
        tmp45 = tl.load(
            in_ptr1 + (r0_3 + ks0 * x4), r0_mask & xmask, eviction_policy="evict_first", other=0.0
        )
        tmp44 = tmp43 == 0
        tmp46 = tmp3.to(tl.float32)
        tmp47 = tmp45 * tmp46
        tmp48 = tl.full([1, 1], float("-inf"), tl.float32)
        tmp49 = tl.where(tmp44, tmp48, tmp47)
        tmp50 = tmp49 - tmp29
        tmp51 = libdevice.exp(tmp50)
        tmp52 = tmp51 / tmp41
        tmp53 = tl.full([1, 1], float("inf"), tl.float32)
        tmp54 = tmp52 == tmp53
        tmp55 = tmp52 == tmp48
        tmp56 = libdevice.isnan(tmp52).to(tl.int1)
        tmp57 = tl.full([1, 1], 0.0, tl.float32)
        tmp58 = tl.where(tmp56, tmp57, tmp52)
        tmp59 = tl.full([1, 1], -3.4028234663852886e38, tl.float32)
        tmp60 = tl.where(tmp55, tmp59, tmp58)
        tmp61 = tl.full([1, 1], 3.4028234663852886e38, tl.float32)
        tmp62 = tl.where(tmp54, tmp61, tmp60)
        tmp63 = tmp62.to(tl.float32)
        tl.store(
            out_ptr5 + (r0_3 + x4 * ((ks0 * ks0 * ks0) // (ks0 * ks0))), tmp63, r0_mask & xmask
        )


@triton.jit
def _lerp_kernel(
    in_ptr0,
    in_ptr1,
    lse_ptr,
    later_ptr,
    out_ptr,
    res_ptr,
    sl_b,
    sl_i,
    sl_h,
    so_b,
    so_i,
    so_h,
    so_g,
    BS,
    H,
    G: tl.constexpr,
    D: tl.constexpr,
):
    # One program per (request b, block position i, KV head h): the [G, D] block of the result. in_ptr0 / in_ptr1 =
    # the logsumexp sum / max per (b, h, i, g); later_ptr = the second bmm's output [(b, h, i, g), D] (bf16).
    pid = tl.program_id(0)
    h = pid % H
    i = (pid // H) % BS
    b = (pid // H) // BS
    b64 = b.to(tl.int64)
    g = tl.arange(0, G)[:, None]
    d = tl.arange(0, D)[None, :]
    stat = ((b64 * H + h) * BS + i) * G + g
    # The statements of the inductor lerp kernel, in its order.
    tmp0 = tl.load(in_ptr0 + stat)
    tmp2 = tl.load(in_ptr1 + stat)
    tmp9 = tl.load(lse_ptr + b64 * sl_b + i * sl_i + h * sl_h + g)
    tmp17 = tl.load(later_ptr + stat * D + d).to(tl.float32)
    tmp19 = tl.load(out_ptr + b64 * so_b + i * so_i + h * so_h + g * so_g + d).to(tl.float32)
    tmp1 = tl_math.log(tmp0)
    tmp3 = tl_math.abs(tmp2)
    tmp4 = tl.full([1, 1], float("inf"), tl.float32)
    tmp5 = tmp3 == tmp4
    tmp6 = tl.full([1, 1], 0.0, tl.float32)
    tmp7 = tl.where(tmp5, tmp6, tmp2)
    tmp8 = tmp1 + tmp7
    tmp10 = tl.full([1, 1], 0.6931471805599453, tl.float32)
    tmp11 = tmp9 * tmp10
    tmp12 = tmp8 - tmp11
    tmp13 = tl.sigmoid(tmp12)
    tmp14 = tl_math.abs(tmp13)
    tmp15 = tl.full([1, 1], 0.5, tl.float32)
    tmp16 = tmp14 >= tmp15
    tmp18 = tmp17.to(tl.float32)
    tmp20 = tmp19.to(tl.float32)
    tmp21 = tl.where(tmp16, tmp18, tmp20)
    tmp22 = tl.full([1, 1], 1.0, tl.float32)
    tmp23 = tmp22 - tmp13
    tmp24 = -tmp23
    tmp25 = tl.where(tmp16, tmp24, tmp13)
    tmp26 = tmp18 - tmp20
    tmp27 = tl.fma(tl.broadcast_to(tmp25, [G, D]), tmp26, tmp21)
    tmp28 = tmp27.to(tl.float32)
    tl.store(res_ptr + ((b64 * BS + i) * H + h) * (G * D) + g * D + d, tmp28)


def _pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def usable(
    out: torch.Tensor,
    lse_log2: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    later: torch.Tensor,
) -> bool:
    """Whether :func:`fixup` takes this call (host-side checks only: capture safe)."""
    if torch.is_grad_enabled() or out.dim() != 5 or not out.is_cuda:
        return False
    from ..utils import is_piecewise_running

    if (
        is_piecewise_running()
    ):  # block_upper_triangle_fixup runs eagerly then: not the compiled numerics
        return False
    b, bs, h, g, d = (int(x) for x in out.shape)
    return (
        b > 0
        and bs == _RED_R0_BLOCK
        and _pow2(g)
        and _pow2(d)
        and tuple(q.shape) == (b, bs, h, g, d)
        and tuple(k.shape) == (b, bs, h, d)
        and tuple(v.shape) == (b, bs, h, d)
        and tuple(lse_log2.shape) == (b, bs, h, g)
        and tuple(later.shape) == (bs, bs)
        and all(t.dtype == torch.bfloat16 and t.stride(-1) == 1 for t in (out, q, k, v))
        and lse_log2.dtype == torch.float32
        and lse_log2.stride(-1) == 1
        and later.dtype == torch.bool
        and later.is_contiguous()
        and all(t.device == out.device for t in (lse_log2, q, k, v, later))
    )


def fixup(
    out: torch.Tensor,
    lse_log2: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    later: torch.Tensor,
) -> torch.Tensor:
    """``block_upper_triangle_fixup(out, lse_log2, q, k, v, scale, later)`` of the compiled build, bit for bit."""
    b, bs, h, g, d = (int(x) for x in out.shape)
    dev = out.device
    programs = b * bs * h
    qf = torch.empty(b * h, bs * g, d, dtype=torch.float32, device=dev)
    kf = torch.empty(b * h, d, bs, dtype=torch.float32, device=dev)
    vt = torch.empty(b * h, bs, d, dtype=torch.bfloat16, device=dev)
    _stage_inputs_kernel[(programs,)](
        q,
        k,
        v,
        qf,
        kf,
        vt,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        bs,
        h,
        G=g,
        D=d,
    )
    scores = torch.bmm(qf, kf)
    stat_max = torch.empty(b * h * bs * g, dtype=torch.float32, device=dev)
    stat_sum = torch.empty(b * h * bs * g, dtype=torch.float32, device=dev)
    probs = torch.empty(b * h, bs * g, bs, dtype=torch.bfloat16, device=dev)
    xnumel = b * h * bs * g
    _softmax_lse_kernel[(triton.cdiv(xnumel, _RED_XBLOCK),)](
        later,
        scores,
        float(scale),
        stat_max,
        stat_sum,
        probs,
        bs,
        g,
        xnumel,
        bs,
        XBLOCK=_RED_XBLOCK,
        R0_BLOCK=_RED_R0_BLOCK,
        num_warps=_RED_WARPS,
        num_stages=1,
    )
    out_later = torch.bmm(probs, vt)
    res = torch.empty(b, bs, h, g, d, dtype=out.dtype, device=dev)
    _lerp_kernel[(programs,)](
        stat_sum,
        stat_max,
        lse_log2,
        out_later,
        out,
        res,
        lse_log2.stride(0),
        lse_log2.stride(1),
        lse_log2.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        bs,
        h,
        G=g,
        D=d,
    )
    return res
