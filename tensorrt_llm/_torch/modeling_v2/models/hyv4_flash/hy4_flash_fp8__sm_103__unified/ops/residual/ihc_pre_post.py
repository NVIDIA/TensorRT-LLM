# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hy4-Flash 4-stream identity Hyper-Connections (iHC) fused Triton operations.

Implements the three iHC operations from HuggingFace ``HYV4FlashHyperConnection``,
``HYV4FlashDecoderLayer`` residual updates, and ``HYV4FlashHyperHead``:

- ``ihc_pre`` (``IhcPre``): standalone 4-stream pre-mapping producing
  ``(post [T, 4] fp32, out [T, D] bf16)``.
- ``ihc_post`` (``IhcPost``): standalone post-mapping residual update producing
  ``updated_streams [T, 4, D] bf16``.
- ``ihc_head`` (``IhcHead``): final 4-stream ``hc_head`` collapse producing
  ``out [T, D] bf16``.
- ``ihc_pre_post`` (``IhcPrePost``): fused sublayer boundary combining the
  previous sublayer's post-mapping residual update with the next sublayer's
  pre-mapping in a single Triton launch (or pure pre-mapping when
  ``sublayer_out is None``), avoiding ``[T, 4 * D]`` FP32 materialization and
  eliminating the intermediate HBM round-trip across the 4-stream residual.

Origin: newly written Tier 5 Triton kernels matching the math of HuggingFace
``modeling_hy_v4_flash.py`` (``HYV4FlashHyperConnection``, ``HYV4FlashHyperHead``,
and ``HYV4FlashDecoderLayer``).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

_HC_MULT = 4
_MAX_HIDDEN = 4096
_POST_BLOCK_D = 1024


@triton.jit
def _dot4_row(x0, x1, x2, x3, fn_row_ptr, cols, mask, HIDDEN: tl.constexpr):
    """Exact IEEE FP32 dot product of 4 streams ``[x0, x1, x2, x3]`` against one ``hc_fn`` row."""
    w0 = tl.load(fn_row_ptr + 0 * HIDDEN + cols, mask=mask, other=0.0).to(tl.float32)
    acc = x0 * w0
    w1 = tl.load(fn_row_ptr + 1 * HIDDEN + cols, mask=mask, other=0.0).to(tl.float32)
    acc = tl.fma(x1, w1, acc)
    w2 = tl.load(fn_row_ptr + 2 * HIDDEN + cols, mask=mask, other=0.0).to(tl.float32)
    acc = tl.fma(x2, w2, acc)
    w3 = tl.load(fn_row_ptr + 3 * HIDDEN + cols, mask=mask, other=0.0).to(tl.float32)
    acc = tl.fma(x3, w3, acc)
    return tl.sum(acc, axis=0)


@triton.jit
def _sigmoid_f32(x):
    """IEEE FP32 sigmoid via libdevice.exp (matches PyTorch ``torch.sigmoid``)."""
    return 1.0 / (1.0 + libdevice.exp(-x))


@triton.jit
def _ihc_boundary_kernel(
    res_ptr,
    sub_ptr,
    post_prev_ptr,
    fn_ptr,
    scale_ptr,
    base_ptr,
    out_res_ptr,
    post_out_ptr,
    out_ptr,
    stride_res_t,
    stride_res_s,
    stride_sub_t,
    stride_pp_t,
    stride_fn_c,
    stride_ores_t,
    stride_ores_s,
    stride_po_t,
    stride_out_t,
    hc_magnitude,
    hc_eps,
    rms_norm_eps,
    HIDDEN: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_POST: tl.constexpr,
    IS_HEAD: tl.constexpr,
):
    """One token per CTA: optional fused post-update, unweighted RMSNorm + ``hc_fn`` projection,
    sigmoid gating in FP32, and 4-stream collapse without materializing ``[T, 4 * D]`` FP32."""
    t = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < HIDDEN

    res_row = res_ptr + t * stride_res_t
    if HAS_POST:
        sub = tl.load(sub_ptr + t * stride_sub_t + cols, mask=mask, other=0.0).to(tl.float32)
        pp_row = post_prev_ptr + t * stride_pp_t
        p0 = tl.load(pp_row + 0).to(tl.float32)
        p1 = tl.load(pp_row + 1).to(tl.float32)
        p2 = tl.load(pp_row + 2).to(tl.float32)
        p3 = tl.load(pp_row + 3).to(tl.float32)

        r0 = tl.load(res_row + 0 * stride_res_s + cols, mask=mask, other=0.0).to(tl.float32)
        r1 = tl.load(res_row + 1 * stride_res_s + cols, mask=mask, other=0.0).to(tl.float32)
        r2 = tl.load(res_row + 2 * stride_res_s + cols, mask=mask, other=0.0).to(tl.float32)
        r3 = tl.load(res_row + 3 * stride_res_s + cols, mask=mask, other=0.0).to(tl.float32)

        # Round the updated residual to the stream dtype once on store, then read the
        # rounded stream values into pre-mapping so the fused boundary matches the
        # two-step post -> pre sequence identically.
        u0 = tl.fma(p0, sub, r0).to(out_res_ptr.dtype.element_ty)
        u1 = tl.fma(p1, sub, r1).to(out_res_ptr.dtype.element_ty)
        u2 = tl.fma(p2, sub, r2).to(out_res_ptr.dtype.element_ty)
        u3 = tl.fma(p3, sub, r3).to(out_res_ptr.dtype.element_ty)

        ores_row = out_res_ptr + t * stride_ores_t
        tl.store(ores_row + 0 * stride_ores_s + cols, u0, mask=mask)
        tl.store(ores_row + 1 * stride_ores_s + cols, u1, mask=mask)
        tl.store(ores_row + 2 * stride_ores_s + cols, u2, mask=mask)
        tl.store(ores_row + 3 * stride_ores_s + cols, u3, mask=mask)

        x0 = u0.to(tl.float32)
        x1 = u1.to(tl.float32)
        x2 = u2.to(tl.float32)
        x3 = u3.to(tl.float32)
    else:
        x0 = tl.load(res_row + 0 * stride_res_s + cols, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(res_row + 1 * stride_res_s + cols, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(res_row + 2 * stride_res_s + cols, mask=mask, other=0.0).to(tl.float32)
        x3 = tl.load(res_row + 3 * stride_res_s + cols, mask=mask, other=0.0).to(tl.float32)

    sum_sq = tl.sum(tl.fma(x3, x3, tl.fma(x2, x2, tl.fma(x1, x1, x0 * x0))), axis=0)
    rstd = 1.0 / tl.sqrt(sum_sq / (4.0 * HIDDEN) + rms_norm_eps)

    pre_scale = tl.load(scale_ptr + 0).to(tl.float32)

    d0 = _dot4_row(x0, x1, x2, x3, fn_ptr + 0 * stride_fn_c, cols, mask, HIDDEN)
    pre0 = _sigmoid_f32((d0 * rstd) * pre_scale + tl.load(base_ptr + 0).to(tl.float32)) + hc_eps
    y = pre0 * x0

    d1 = _dot4_row(x0, x1, x2, x3, fn_ptr + 1 * stride_fn_c, cols, mask, HIDDEN)
    pre1 = _sigmoid_f32((d1 * rstd) * pre_scale + tl.load(base_ptr + 1).to(tl.float32)) + hc_eps
    y = tl.fma(pre1, x1, y)

    d2 = _dot4_row(x0, x1, x2, x3, fn_ptr + 2 * stride_fn_c, cols, mask, HIDDEN)
    pre2 = _sigmoid_f32((d2 * rstd) * pre_scale + tl.load(base_ptr + 2).to(tl.float32)) + hc_eps
    y = tl.fma(pre2, x2, y)

    d3 = _dot4_row(x0, x1, x2, x3, fn_ptr + 3 * stride_fn_c, cols, mask, HIDDEN)
    pre3 = _sigmoid_f32((d3 * rstd) * pre_scale + tl.load(base_ptr + 3).to(tl.float32)) + hc_eps
    y = tl.fma(pre3, x3, y)

    tl.store(out_ptr + t * stride_out_t + cols, y.to(out_ptr.dtype.element_ty), mask=mask)

    if not IS_HEAD:
        post_scale = tl.load(scale_ptr + 1).to(tl.float32)
        po_row = post_out_ptr + t * stride_po_t

        d4 = _dot4_row(x0, x1, x2, x3, fn_ptr + 4 * stride_fn_c, cols, mask, HIDDEN)
        post0 = (
            hc_magnitude
            * _sigmoid_f32((d4 * rstd) * post_scale + tl.load(base_ptr + 4).to(tl.float32))
            + hc_eps
        )
        tl.store(po_row + 0, post0)

        d5 = _dot4_row(x0, x1, x2, x3, fn_ptr + 5 * stride_fn_c, cols, mask, HIDDEN)
        post1 = (
            hc_magnitude
            * _sigmoid_f32((d5 * rstd) * post_scale + tl.load(base_ptr + 5).to(tl.float32))
            + hc_eps
        )
        tl.store(po_row + 1, post1)

        d6 = _dot4_row(x0, x1, x2, x3, fn_ptr + 6 * stride_fn_c, cols, mask, HIDDEN)
        post2 = (
            hc_magnitude
            * _sigmoid_f32((d6 * rstd) * post_scale + tl.load(base_ptr + 6).to(tl.float32))
            + hc_eps
        )
        tl.store(po_row + 2, post2)

        d7 = _dot4_row(x0, x1, x2, x3, fn_ptr + 7 * stride_fn_c, cols, mask, HIDDEN)
        post3 = (
            hc_magnitude
            * _sigmoid_f32((d7 * rstd) * post_scale + tl.load(base_ptr + 7).to(tl.float32))
            + hc_eps
        )
        tl.store(po_row + 3, post3)


@triton.jit
def _ihc_post_kernel(
    res_ptr,
    sub_ptr,
    post_ptr,
    out_ptr,
    stride_res_t,
    stride_res_s,
    stride_sub_t,
    stride_post_t,
    stride_out_t,
    stride_out_s,
    HIDDEN: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused 4-stream post-mapping residual update: ``bf16(post[t, s] * sub[t, d] + res[t, s, d])``."""
    t = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1)
    cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = cols < HIDDEN

    sub = tl.load(sub_ptr + t * stride_sub_t + cols, mask=mask, other=0.0).to(tl.float32)
    p_row = post_ptr + t * stride_post_t
    res_row = res_ptr + t * stride_res_t
    out_row = out_ptr + t * stride_out_t

    for s in tl.static_range(4):
        p = tl.load(p_row + s).to(tl.float32)
        r = tl.load(res_row + s * stride_res_s + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(
            out_row + s * stride_out_s + cols,
            tl.fma(p, sub, r).to(out_ptr.dtype.element_ty),
            mask=mask,
        )


def _check_streams(hidden_streams: torch.Tensor, name: str = "hidden_streams") -> tuple[int, int]:
    assert hidden_streams.ndim == 3, (
        f"{name} must be 3D [T, 4, D], got {tuple(hidden_streams.shape)}"
    )
    t, hc_mult, hidden = hidden_streams.shape
    assert hc_mult == _HC_MULT, f"{name} requires hc_mult={_HC_MULT}, got {hc_mult}"
    assert 0 < hidden <= _MAX_HIDDEN, (
        f"{name} hidden_size must be in (0, {_MAX_HIDDEN}], got {hidden}"
    )
    assert hidden_streams.stride(-1) == 1, (
        f"{name} must have unit last-dim stride, got {hidden_streams.stride()}"
    )
    return t, hidden


class IhcPre(OpWrapper):
    """Hy4-Flash 4-stream iHC pre-mapping (``HYV4FlashHyperConnection``).

    ``hidden_streams [T, 4, D]`` bf16 + FP32 ``(hc_fn [8, 4*D], hc_scale [2], hc_base [8])`` ->
    ``(post [T, 4] fp32, out [T, D] bf16)``.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="decode T=1 at Hy4-Flash hidden=3072", spec=dict(rows=1, hidden=3072)),
        Cell(why="dflash verify T=6 (1 req x 6) at hidden=3072", spec=dict(rows=6, hidden=3072)),
        Cell(why="max captured decode batch T=64 at hidden=3072", spec=dict(rows=64, hidden=3072)),
        Cell(
            why="max captured dflash verify T=384 (64 x 6) at hidden=3072",
            spec=dict(rows=384, hidden=3072),
        ),
        Cell(why="chunked prefill T=512 at hidden=3072", spec=dict(rows=512, hidden=3072)),
        Cell(why="max prefill envelope T=8192 at hidden=3072", spec=dict(rows=8192, hidden=3072)),
    )
    note = (
        "Tier 5 JIT-compiled Triton kernel (_ihc_boundary_kernel, HAS_POST=False, IS_HEAD=False, "
        "num_warps=4) certified on sm_103 across rows 1..8192 at hc_mult=4, hidden_size=3072, "
        "hc_magnitude=2.0, hc_eps=1e-6, rms_norm_eps=1e-5, BF16 streams, FP32 weights. Uses int64 "
        "row pointer math (safe past 2^31 / 12288 = 174,762 rows) and IEEE FP32 reductions + "
        "libdevice.exp sigmoid (measured on sm_103: max post fp32 err <= 6e-8, >= 99.98% exact "
        "bf16 match vs fp64 ref and within 1 bf16 ULP, cosine >= 0.999999; ~19-21 us at T=1..64, "
        "~32-33 us at T=384..512, ~300 us at T=8192 vs ~165-1058 us plain torch). "
        "Uncertified: hc_mult != 4, hidden_size > 4096, non-BF16 stream dtypes, and non-SM_103 arches."
    )

    def __call__(
        self,
        hidden_streams: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        hc_magnitude: float = 2.0,
        hc_eps: float = 1e-6,
        rms_norm_eps: float = 1e-5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t, _hc_mult, hidden = hidden_streams.shape
        post = torch.empty((t, _HC_MULT), dtype=torch.float32, device=hidden_streams.device)
        out = torch.empty((t, hidden), dtype=hidden_streams.dtype, device=hidden_streams.device)
        if t == 0:
            return post, out
        block_d = triton.next_power_of_2(hidden)
        with torch.cuda.device(hidden_streams.device):
            _ihc_boundary_kernel[(t,)](
                hidden_streams,
                out,  # unused when HAS_POST=False
                post,  # unused when HAS_POST=False
                hc_fn,
                hc_scale,
                hc_base,
                hidden_streams,  # unused when HAS_POST=False
                post,
                out,
                hidden_streams.stride(0),
                hidden_streams.stride(1),
                0,
                0,
                hc_fn.stride(0),
                0,
                0,
                post.stride(0),
                out.stride(0),
                float(hc_magnitude),
                float(hc_eps),
                float(rms_norm_eps),
                HIDDEN=hidden,
                BLOCK_D=block_d,
                HAS_POST=False,
                IS_HEAD=False,
                num_warps=4,
            )
        return post, out

    def reference(
        self,
        hidden_streams: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        hc_magnitude: float = 2.0,
        hc_eps: float = 1e-6,
        rms_norm_eps: float = 1e-5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Float64 accumulation mirroring HF ``HYV4FlashHyperConnection.forward``."""
        x64 = hidden_streams.double()
        flat = x64.flatten(1)
        rstd = torch.rsqrt(flat.square().mean(-1, keepdim=True) + float(rms_norm_eps))
        mixes = torch.nn.functional.linear(flat, hc_fn.double()) * rstd
        pre_b, post_b = hc_base.double().split(_HC_MULT, dim=-1)
        pre_scale, post_scale = hc_scale.double().unbind(0)
        pre_logits, post_logits = mixes.split(_HC_MULT, dim=-1)
        pre = torch.sigmoid(pre_logits * pre_scale + pre_b) + float(hc_eps)
        post = float(hc_magnitude) * torch.sigmoid(post_logits * post_scale + post_b) + float(
            hc_eps
        )
        out = torch.sum(pre.unsqueeze(-1) * x64, dim=1)
        return post.to(torch.float32), out.to(hidden_streams.dtype)

    def is_valid(
        self,
        hidden_streams: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        hc_magnitude: float = 2.0,
        hc_eps: float = 1e-6,
        rms_norm_eps: float = 1e-5,
    ) -> None:
        _t, hidden = _check_streams(hidden_streams)
        assert hc_fn.ndim == 2 and hc_fn.shape == (2 * _HC_MULT, _HC_MULT * hidden), (
            f"hc_fn must have shape {(2 * _HC_MULT, _HC_MULT * hidden)}, got {tuple(hc_fn.shape)}"
        )
        assert hc_fn.stride(-1) == 1, f"hc_fn must have unit last-dim stride, got {hc_fn.stride()}"
        assert hc_fn.dtype == torch.float32, f"hc_fn must be float32, got {hc_fn.dtype}"
        assert (
            hc_scale.shape == (2,) and hc_scale.is_contiguous() and hc_scale.dtype == torch.float32
        ), f"hc_scale must be contiguous float32 (2,), got {tuple(hc_scale.shape)} {hc_scale.dtype}"
        assert (
            hc_base.shape == (2 * _HC_MULT,)
            and hc_base.is_contiguous()
            and hc_base.dtype == torch.float32
        ), (
            f"hc_base must be contiguous float32 ({2 * _HC_MULT},), got {tuple(hc_base.shape)} {hc_base.dtype}"
        )


class IhcPost(OpWrapper):
    """Hy4-Flash 4-stream iHC post-mapping residual update.

    ``residual [T, 4, D]`` bf16 + ``sublayer_out [T, D]`` bf16 + ``post [T, 4]`` fp32 ->
    ``updated_streams [T, 4, D]`` bf16: ``(post[:, :, None] * sublayer_out[:, None, :] + residual)``
    computed in FP32 and rounded once to ``residual.dtype``.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="decode T=1 at Hy4-Flash hidden=3072", spec=dict(rows=1, hidden=3072)),
        Cell(why="dflash verify T=6 at hidden=3072", spec=dict(rows=6, hidden=3072)),
        Cell(why="max captured decode batch T=64 at hidden=3072", spec=dict(rows=64, hidden=3072)),
        Cell(
            why="max captured dflash verify T=384 at hidden=3072", spec=dict(rows=384, hidden=3072)
        ),
        Cell(why="chunked prefill T=512 at hidden=3072", spec=dict(rows=512, hidden=3072)),
        Cell(why="max prefill envelope T=8192 at hidden=3072", spec=dict(rows=8192, hidden=3072)),
    )
    note = (
        "Tier 5 JIT-compiled Triton kernel (_ihc_post_kernel, num_warps=4) certified on sm_103 "
        "across rows 1..8192 at hc_mult=4, hidden_size=3072, BF16 streams, FP32 post gates "
        "(100.00% bit-exact vs HF DecoderLayer fp32 update; ~7.8-11.5 us at T=1..512, ~74 us at T=8192). "
        "Uses int64 row pointer math (safe past 2^31 / 12288 = 174,762 rows). "
        "Uncertified: hc_mult != 4, non-BF16 stream dtypes, and non-SM_103 arches."
    )

    def __call__(
        self,
        residual: torch.Tensor,
        sublayer_out: torch.Tensor,
        post: torch.Tensor,
    ) -> torch.Tensor:
        t, _hc_mult, hidden = residual.shape
        out = torch.empty_like(residual)
        if t == 0:
            return out
        block_d = min(_POST_BLOCK_D, triton.next_power_of_2(hidden))
        grid = (t, triton.cdiv(hidden, block_d))
        with torch.cuda.device(residual.device):
            _ihc_post_kernel[grid](
                residual,
                sublayer_out,
                post,
                out,
                residual.stride(0),
                residual.stride(1),
                sublayer_out.stride(0),
                post.stride(0),
                out.stride(0),
                out.stride(1),
                HIDDEN=hidden,
                BLOCK_D=block_d,
                num_warps=4,
            )
        return out

    def reference(
        self,
        residual: torch.Tensor,
        sublayer_out: torch.Tensor,
        post: torch.Tensor,
    ) -> torch.Tensor:
        """Float64 residual update mirroring HF ``HYV4FlashDecoderLayer``."""
        y = post.double().unsqueeze(-1) * sublayer_out.double().unsqueeze(-2) + residual.double()
        return y.to(residual.dtype)

    def is_valid(
        self,
        residual: torch.Tensor,
        sublayer_out: torch.Tensor,
        post: torch.Tensor,
    ) -> None:
        t, hidden = _check_streams(residual, "residual")
        assert sublayer_out.shape == (t, hidden), (
            f"sublayer_out must have shape {(t, hidden)}, got {tuple(sublayer_out.shape)}"
        )
        assert sublayer_out.stride(-1) == 1, (
            f"sublayer_out must have unit last-dim stride, got {sublayer_out.stride()}"
        )
        assert post.shape == (t, _HC_MULT), (
            f"post must have shape {(t, _HC_MULT)}, got {tuple(post.shape)}"
        )
        assert post.stride(-1) == 1, f"post must have unit last-dim stride, got {post.stride()}"
        assert post.dtype == torch.float32, f"post must be float32, got {post.dtype}"


class IhcHead(OpWrapper):
    """Hy4-Flash final 4-stream ``hc_head`` collapse (``HYV4FlashHyperHead``).

    ``hidden_streams [T, 4, D]`` bf16 + FP32 ``(hc_head_fn [4, 4*D], hc_head_scale [1], hc_head_base [4])``
    -> ``out [T, D]`` bf16.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="decode T=1 at Hy4-Flash hidden=3072", spec=dict(rows=1, hidden=3072)),
        Cell(why="dflash verify T=6 at hidden=3072", spec=dict(rows=6, hidden=3072)),
        Cell(why="max captured decode batch T=64 at hidden=3072", spec=dict(rows=64, hidden=3072)),
        Cell(
            why="max captured dflash verify T=384 at hidden=3072", spec=dict(rows=384, hidden=3072)
        ),
        Cell(why="chunked prefill T=512 at hidden=3072", spec=dict(rows=512, hidden=3072)),
        Cell(why="max prefill envelope T=8192 at hidden=3072", spec=dict(rows=8192, hidden=3072)),
    )
    note = (
        "Tier 5 JIT-compiled Triton kernel (_ihc_boundary_kernel, HAS_POST=False, IS_HEAD=True, "
        "num_warps=4) certified on sm_103 across rows 1..8192 at hc_mult=4, hidden_size=3072, "
        "hc_eps=1e-6, rms_norm_eps=1e-5, BF16 streams, FP32 weights. Uses int64 row pointer math "
        "(safe past 2^31 / 12288 = 174,762 rows). "
        "Uncertified: hc_mult != 4, hidden_size > 4096, non-BF16 stream dtypes, and non-SM_103 arches."
    )

    def __call__(
        self,
        hidden_streams: torch.Tensor,
        hc_head_fn: torch.Tensor,
        hc_head_scale: torch.Tensor,
        hc_head_base: torch.Tensor,
        hc_eps: float = 1e-6,
        rms_norm_eps: float = 1e-5,
    ) -> torch.Tensor:
        t, _hc_mult, hidden = hidden_streams.shape
        out = torch.empty((t, hidden), dtype=hidden_streams.dtype, device=hidden_streams.device)
        if t == 0:
            return out
        block_d = triton.next_power_of_2(hidden)
        with torch.cuda.device(hidden_streams.device):
            _ihc_boundary_kernel[(t,)](
                hidden_streams,
                out,  # unused when HAS_POST=False
                hc_head_scale,  # unused when HAS_POST=False
                hc_head_fn,
                hc_head_scale,
                hc_head_base,
                hidden_streams,  # unused when HAS_POST=False
                hc_head_scale,  # unused when IS_HEAD=True
                out,
                hidden_streams.stride(0),
                hidden_streams.stride(1),
                0,
                0,
                hc_head_fn.stride(0),
                0,
                0,
                0,
                out.stride(0),
                0.0,
                float(hc_eps),
                float(rms_norm_eps),
                HIDDEN=hidden,
                BLOCK_D=block_d,
                HAS_POST=False,
                IS_HEAD=True,
                num_warps=4,
            )
        return out

    def reference(
        self,
        hidden_streams: torch.Tensor,
        hc_head_fn: torch.Tensor,
        hc_head_scale: torch.Tensor,
        hc_head_base: torch.Tensor,
        hc_eps: float = 1e-6,
        rms_norm_eps: float = 1e-5,
    ) -> torch.Tensor:
        """Float64 accumulation mirroring HF ``HYV4FlashHyperHead.forward``."""
        x64 = hidden_streams.double()
        flat = x64.flatten(1)
        rstd = torch.rsqrt(flat.square().mean(-1, keepdim=True) + float(rms_norm_eps))
        mixes = torch.nn.functional.linear(flat, hc_head_fn.double()) * rstd
        pre = torch.sigmoid(mixes * hc_head_scale.double() + hc_head_base.double()) + float(hc_eps)
        out = torch.sum(pre.unsqueeze(-1) * x64, dim=1)
        return out.to(hidden_streams.dtype)

    def is_valid(
        self,
        hidden_streams: torch.Tensor,
        hc_head_fn: torch.Tensor,
        hc_head_scale: torch.Tensor,
        hc_head_base: torch.Tensor,
        hc_eps: float = 1e-6,
        rms_norm_eps: float = 1e-5,
    ) -> None:
        _t, hidden = _check_streams(hidden_streams)
        assert hc_head_fn.ndim == 2 and hc_head_fn.shape == (_HC_MULT, _HC_MULT * hidden), (
            f"hc_head_fn must have shape {(_HC_MULT, _HC_MULT * hidden)}, got {tuple(hc_head_fn.shape)}"
        )
        assert hc_head_fn.stride(-1) == 1, (
            f"hc_head_fn must have unit last-dim stride, got {hc_head_fn.stride()}"
        )
        assert hc_head_fn.dtype == torch.float32, (
            f"hc_head_fn must be float32, got {hc_head_fn.dtype}"
        )
        assert (
            hc_head_scale.shape == (1,)
            and hc_head_scale.is_contiguous()
            and hc_head_scale.dtype == torch.float32
        ), (
            f"hc_head_scale must be contiguous float32 (1,), got {tuple(hc_head_scale.shape)} {hc_head_scale.dtype}"
        )
        assert (
            hc_head_base.shape == (_HC_MULT,)
            and hc_head_base.is_contiguous()
            and hc_head_base.dtype == torch.float32
        ), (
            f"hc_head_base must be contiguous float32 ({_HC_MULT},), "
            f"got {tuple(hc_head_base.shape)} {hc_head_base.dtype}"
        )


class IhcPrePost(OpWrapper):
    """Fused Hy4-Flash sublayer boundary: optional post-mapping residual update + next pre-mapping.

    When ``sublayer_out`` and ``post_prev`` are provided, writes
    ``updated_residual = bf16(post_prev[:, :, None] * sublayer_out[:, None, :] + residual)``
    and immediately computes the next sublayer's ``(post_next, out)`` from the exact BF16-rounded
    ``updated_residual`` still in registers, in a single Triton launch. When ``sublayer_out`` and
    ``post_prev`` are ``None``, runs pure pre-mapping on ``residual`` and returns
    ``(residual, post_next, out)``.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="decode T=1 fused post+pre at hidden=3072",
            spec=dict(rows=1, hidden=3072, has_post=True),
        ),
        Cell(
            why="decode T=1 pre-only at hidden=3072", spec=dict(rows=1, hidden=3072, has_post=False)
        ),
        Cell(
            why="dflash verify T=6 fused post+pre at hidden=3072",
            spec=dict(rows=6, hidden=3072, has_post=True),
        ),
        Cell(
            why="max captured decode T=64 fused post+pre at hidden=3072",
            spec=dict(rows=64, hidden=3072, has_post=True),
        ),
        Cell(
            why="max captured dflash verify T=384 fused post+pre at hidden=3072",
            spec=dict(rows=384, hidden=3072, has_post=True),
        ),
        Cell(
            why="chunked prefill T=512 fused post+pre at hidden=3072",
            spec=dict(rows=512, hidden=3072, has_post=True),
        ),
        Cell(
            why="max prefill envelope T=8192 fused post+pre at hidden=3072",
            spec=dict(rows=8192, hidden=3072, has_post=True),
        ),
        Cell(
            why="max prefill envelope T=8192 pre-only at hidden=3072",
            spec=dict(rows=8192, hidden=3072, has_post=False),
        ),
    )
    note = (
        "Tier 5 JIT-compiled Triton kernel (_ihc_boundary_kernel, HAS_POST in {False, True}, "
        "IS_HEAD=False, num_warps=4) certified on sm_103 across rows 1..8192 at hc_mult=4, "
        "hidden_size=3072, hc_magnitude=2.0, hc_eps=1e-6, rms_norm_eps=1e-5, BF16 streams, FP32 "
        "weights. Bit-exact with the two-step ihc_post -> ihc_pre sequence while eliminating the "
        "intermediate residual HBM round-trip. Uses int64 row pointer math (safe past 2^31 / 12288 = "
        "174,762 rows). "
        "Uncertified: hc_mult != 4, hidden_size > 4096, non-BF16 stream dtypes, and non-SM_103 arches."
    )

    def __call__(
        self,
        residual: torch.Tensor,
        sublayer_out: torch.Tensor | None,
        post_prev: torch.Tensor | None,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        hc_magnitude: float = 2.0,
        hc_eps: float = 1e-6,
        rms_norm_eps: float = 1e-5,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t, _hc_mult, hidden = residual.shape
        has_post = sublayer_out is not None
        updated_residual = torch.empty_like(residual) if has_post else residual
        post_next = torch.empty((t, _HC_MULT), dtype=torch.float32, device=residual.device)
        out = torch.empty((t, hidden), dtype=residual.dtype, device=residual.device)
        if t == 0:
            return updated_residual, post_next, out
        block_d = triton.next_power_of_2(hidden)
        with torch.cuda.device(residual.device):
            _ihc_boundary_kernel[(t,)](
                residual,
                sublayer_out if has_post else out,
                post_prev if has_post else post_next,
                hc_fn,
                hc_scale,
                hc_base,
                updated_residual,
                post_next,
                out,
                residual.stride(0),
                residual.stride(1),
                sublayer_out.stride(0) if has_post else 0,
                post_prev.stride(0) if has_post else 0,
                hc_fn.stride(0),
                updated_residual.stride(0),
                updated_residual.stride(1),
                post_next.stride(0),
                out.stride(0),
                float(hc_magnitude),
                float(hc_eps),
                float(rms_norm_eps),
                HIDDEN=hidden,
                BLOCK_D=block_d,
                HAS_POST=has_post,
                IS_HEAD=False,
                num_warps=4,
            )
        return updated_residual, post_next, out

    def reference(
        self,
        residual: torch.Tensor,
        sublayer_out: torch.Tensor | None,
        post_prev: torch.Tensor | None,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        hc_magnitude: float = 2.0,
        hc_eps: float = 1e-6,
        rms_norm_eps: float = 1e-5,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Float64 post update (rounded once to ``residual.dtype``) followed by float64 pre-mapping."""
        if sublayer_out is not None:
            updated = (
                post_prev.double().unsqueeze(-1) * sublayer_out.double().unsqueeze(-2)
                + residual.double()
            ).to(residual.dtype)
        else:
            updated = residual
        x64 = updated.double()
        flat = x64.flatten(1)
        rstd = torch.rsqrt(flat.square().mean(-1, keepdim=True) + float(rms_norm_eps))
        mixes = torch.nn.functional.linear(flat, hc_fn.double()) * rstd
        pre_b, post_b = hc_base.double().split(_HC_MULT, dim=-1)
        pre_scale, post_scale = hc_scale.double().unbind(0)
        pre_logits, post_logits = mixes.split(_HC_MULT, dim=-1)
        pre = torch.sigmoid(pre_logits * pre_scale + pre_b) + float(hc_eps)
        post_next = float(hc_magnitude) * torch.sigmoid(post_logits * post_scale + post_b) + float(
            hc_eps
        )
        out = torch.sum(pre.unsqueeze(-1) * x64, dim=1)
        return updated, post_next.to(torch.float32), out.to(residual.dtype)

    def is_valid(
        self,
        residual: torch.Tensor,
        sublayer_out: torch.Tensor | None,
        post_prev: torch.Tensor | None,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        hc_magnitude: float = 2.0,
        hc_eps: float = 1e-6,
        rms_norm_eps: float = 1e-5,
    ) -> None:
        t, hidden = _check_streams(residual, "residual")
        assert (sublayer_out is None) == (post_prev is None), (
            "sublayer_out and post_prev must either both be provided or both be None"
        )
        if sublayer_out is not None:
            assert sublayer_out.shape == (t, hidden), (
                f"sublayer_out must have shape {(t, hidden)}, got {tuple(sublayer_out.shape)}"
            )
            assert sublayer_out.stride(-1) == 1, (
                f"sublayer_out must have unit last-dim stride, got {sublayer_out.stride()}"
            )
            assert post_prev.shape == (t, _HC_MULT), (
                f"post_prev must have shape {(t, _HC_MULT)}, got {tuple(post_prev.shape)}"
            )
            assert post_prev.stride(-1) == 1, (
                f"post_prev must have unit last-dim stride, got {post_prev.stride()}"
            )
            assert post_prev.dtype == torch.float32, (
                f"post_prev must be float32, got {post_prev.dtype}"
            )
        assert hc_fn.ndim == 2 and hc_fn.shape == (2 * _HC_MULT, _HC_MULT * hidden), (
            f"hc_fn must have shape {(2 * _HC_MULT, _HC_MULT * hidden)}, got {tuple(hc_fn.shape)}"
        )
        assert hc_fn.stride(-1) == 1, f"hc_fn must have unit last-dim stride, got {hc_fn.stride()}"
        assert hc_fn.dtype == torch.float32, f"hc_fn must be float32, got {hc_fn.dtype}"
        assert (
            hc_scale.shape == (2,) and hc_scale.is_contiguous() and hc_scale.dtype == torch.float32
        ), f"hc_scale must be contiguous float32 (2,), got {tuple(hc_scale.shape)} {hc_scale.dtype}"
        assert (
            hc_base.shape == (2 * _HC_MULT,)
            and hc_base.is_contiguous()
            and hc_base.dtype == torch.float32
        ), (
            f"hc_base must be contiguous float32 ({2 * _HC_MULT},), got {tuple(hc_base.shape)} {hc_base.dtype}"
        )


ihc_pre = IhcPre()
ihc_post = IhcPost()
ihc_head = IhcHead()
ihc_pre_post = IhcPrePost()
