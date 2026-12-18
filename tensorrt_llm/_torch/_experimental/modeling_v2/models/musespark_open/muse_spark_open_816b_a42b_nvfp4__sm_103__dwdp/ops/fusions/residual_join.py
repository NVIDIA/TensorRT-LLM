# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A decoder layer's two residual joins above 128 rows, four tokens per program.

Each join is ``updated = alpha * residual + beta * rmsnorm(gain * branch)`` in FP32, fused with
the next Gemma prenorm (``MuseSparkOpenGatedResidual._add_after_rmsnorm_and_norm``). Above 128
rows the built-in model runs it as one program per token; under ``MUSESPARK_OPEN_CTX_FUSIONS``
it runs four tokens per program, prefetching the next token's rows, and the attention-side
join also writes the router's FP32 input (the modeling_v2 TEP target's
``join_with_router_input``). These ops own both, so the DWDP target needs no switch:

* ``join_router_input_rows``: the attention-side join, its next-norm output (the MoE input,
  BF16) and that output widened to FP32 (the router GEMM's input, ``ffn_input.float()`` bit for
  bit), from one launch;
* ``residual_join_rows``: the FFN-side join and the next layer's prenorm, optionally also
  storing DFlash's BF16 capture of the updated residual.

Numerics: bitwise. Every kernel body is the built-in one (``_gated_residual_rows_kernel`` of
``modeling_musespark_open`` and ``_join_with_router_input_rows_kernel`` of the TEP target), the
same block, warps, loads, roundings and reductions per token.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Rows above which these ops run (at or below, the built-in join: its cluster boundary up to
#: 32 rows, one program per token above).
MIN_ROWS = 129
#: Tokens per program.
ROWS = 4
#: Threads per program: the built-in join's measured choice (``_RESIDUAL_NUM_WARPS``).
NUM_WARPS = 16


@triton.jit
def _gated_residual_rows_kernel(
    out_ptr,
    residual_ptr,
    branch_ptr,
    gain_ptr,
    alpha_ptr,
    beta_ptr,
    eps,
    next_out_ptr,
    next_weight_ptr,
    next_eps,
    num_tokens,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_GAIN: tl.constexpr,
    NORM_FP32_RESIDUAL: tl.constexpr,
    cap_ptr=None,
    cap_stride=0,
    CAPTURE: tl.constexpr = False,
    ROWS: tl.constexpr = 2,
):
    """The built-in ``_gated_residual_rows_kernel`` (FFN-side join + next prenorm, ROWS tokens per program)."""
    offs = tl.arange(0, BLOCK_H)
    mask = offs < HIDDEN
    if HAS_GAIN:
        gain = tl.load(gain_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(
            tl.float32
        )
    alpha = tl.load(alpha_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last")
    beta = tl.load(beta_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last")
    next_weight = tl.load(
        next_weight_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last"
    ).to(tl.float32)
    t0 = tl.program_id(0) * ROWS
    m0 = mask & (t0 < num_tokens)
    base0 = t0.to(tl.int64) * HIDDEN + offs
    branch = tl.load(branch_ptr + base0, mask=m0, other=0.0)
    residual_raw = tl.load(residual_ptr + base0, mask=m0, other=0.0)
    for r in tl.static_range(ROWS):
        token = t0 + r
        mrow = mask & (token < num_tokens)
        base = token.to(tl.int64) * HIDDEN + offs
        if r + 1 < ROWS:
            # Prefetch the next token's rows while this one is reduced.
            mnext = mask & (token + 1 < num_tokens)
            nbranch = tl.load(branch_ptr + base + HIDDEN, mask=mnext, other=0.0)
            nresidual = tl.load(residual_ptr + base + HIDDEN, mask=mnext, other=0.0)
        scaled = branch.to(tl.float32)
        if HAS_GAIN:
            scaled = (scaled * gain).to(branch.dtype).to(tl.float32)
        variance = tl.sum(scaled * scaled, axis=0) / HIDDEN
        normed = (scaled * tl.rsqrt(variance + eps)).to(branch.dtype).to(tl.float32)
        residual = residual_raw.to(tl.float32)
        updated = alpha * residual + beta * normed
        tl.store(out_ptr + base, updated, mask=mrow)
        if CAPTURE:
            tl.store(
                cap_ptr + token.to(tl.int64) * cap_stride + offs, updated.to(tl.bfloat16), mask=mrow
            )
        if NORM_FP32_RESIDUAL:
            next_input = updated
        else:
            next_input = updated.to(branch.dtype).to(tl.float32)
        next_variance = tl.sum(next_input * next_input, axis=0) / HIDDEN
        next_output = next_input * tl.rsqrt(next_variance + next_eps)
        next_output = next_output * (next_weight + 1.0)
        tl.store(next_out_ptr + base, next_output, mask=mrow)
        if r + 1 < ROWS:
            branch = nbranch
            residual_raw = nresidual


@triton.jit
def _join_with_router_input_rows_kernel(
    out_ptr,
    residual_ptr,
    branch_ptr,
    gain_ptr,
    alpha_ptr,
    beta_ptr,
    eps,
    next_out_ptr,
    next_weight_ptr,
    next_eps,
    router_ptr,
    num_tokens,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_GAIN: tl.constexpr,
    NORM_FP32_RESIDUAL: tl.constexpr,
    ROWS: tl.constexpr = 2,
):
    """The TEP target's ``_join_with_router_input_rows_kernel`` (attention-side join + MoE input + its FP32
    widening)."""
    offs = tl.arange(0, BLOCK_H)
    mask = offs < HIDDEN
    if HAS_GAIN:
        gain = tl.load(gain_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(
            tl.float32
        )
    alpha = tl.load(alpha_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last")
    beta = tl.load(beta_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last")
    next_weight = tl.load(
        next_weight_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last"
    ).to(tl.float32)
    t0 = tl.program_id(0) * ROWS
    m0 = mask & (t0 < num_tokens)
    base0 = t0.to(tl.int64) * HIDDEN + offs
    branch = tl.load(branch_ptr + base0, mask=m0, other=0.0)
    residual_raw = tl.load(residual_ptr + base0, mask=m0, other=0.0)
    for r in tl.static_range(ROWS):
        token = t0 + r
        mrow = mask & (token < num_tokens)
        base = token.to(tl.int64) * HIDDEN + offs
        if r + 1 < ROWS:
            # Prefetch the next token's rows while this one is reduced.
            mnext = mask & (token + 1 < num_tokens)
            nbranch = tl.load(branch_ptr + base + HIDDEN, mask=mnext, other=0.0)
            nresidual = tl.load(residual_ptr + base + HIDDEN, mask=mnext, other=0.0)
        scaled = branch.to(tl.float32)
        if HAS_GAIN:
            scaled = (scaled * gain).to(branch.dtype).to(tl.float32)
        variance = tl.sum(scaled * scaled, axis=0) / HIDDEN
        normed = (scaled * tl.rsqrt(variance + eps)).to(branch.dtype).to(tl.float32)
        residual = residual_raw.to(tl.float32)
        updated = alpha * residual + beta * normed
        tl.store(out_ptr + base, updated, mask=mrow)
        if NORM_FP32_RESIDUAL:
            next_input = updated
        else:
            next_input = updated.to(branch.dtype).to(tl.float32)
        next_variance = tl.sum(next_input * next_input, axis=0) / HIDDEN
        next_output = next_input * tl.rsqrt(next_variance + next_eps)
        next_output = next_output * (next_weight + 1.0)
        rounded = next_output.to(next_out_ptr.dtype.element_ty)
        tl.store(next_out_ptr + base, rounded, mask=mrow)
        tl.store(router_ptr + base, rounded.to(tl.float32), mask=mrow)
        if r + 1 < ROWS:
            branch = nbranch
            residual_raw = nresidual


def fused_operands(
    join, residual: torch.Tensor, branch: torch.Tensor, next_norm, gain: Optional[torch.Tensor]
) -> bool:
    """Whether the built-in join would launch its Triton kernel above 128 rows with these operands (else it
    runs its unfused arm, and so does the caller)."""
    return bool(
        join._fused_enabled
        and residual.is_cuda
        and residual.dtype == torch.float32
        and branch.dtype == torch.bfloat16
        and residual.ndim == 2
        and residual.shape == branch.shape
        and residual.shape[0] >= MIN_ROWS
        and residual.is_contiguous()
        and branch.is_contiguous()
        and next_norm.use_gemma
        and next_norm.weight.dtype == branch.dtype
        and next_norm.weight.is_contiguous()
        and (gain is None or (gain.dtype == branch.dtype and gain.is_contiguous()))
        and not torch.compiler.is_compiling()
    )


def _reference_join(
    residual, branch, alpha, beta, gain, eps, next_weight, next_eps, norm_fp32_residual
):
    """fp32, rounded where the kernels round."""
    scaled = branch.float()
    if gain is not None:
        scaled = (scaled * gain.float()).to(branch.dtype).float()
    normed = (
        (scaled * torch.rsqrt(scaled.square().mean(-1, keepdim=True) + eps))
        .to(branch.dtype)
        .float()
    )
    updated = alpha * residual.float() + beta * normed
    next_input = updated if norm_fp32_residual else updated.to(branch.dtype).float()
    next_output = next_input * torch.rsqrt(next_input.square().mean(-1, keepdim=True) + next_eps)
    next_output = next_output * (next_weight.float() + 1.0)
    return updated, next_output.to(branch.dtype)


_CELLS = (
    Cell(why="the first row count of the band (129)", spec=dict(rows=129)),
    Cell(why="a row count that is not a multiple of four (1,601)", spec=dict(rows=1601)),
    Cell(why="the 16K DWDP context pass", spec=dict(rows=16384)),
    Cell(why="the 22K DWDP context pass", spec=dict(rows=22528)),
)


class ResidualJoinRows(OpWrapper):
    """The FFN-side join above 128 rows: ``(updated, next_input)`` or, with ``capture_out``,
    ``(updated, next_input, True)`` with ``updated.to(bf16)`` also stored into ``capture_out``.

    ``join`` is the layer's ``MuseSparkOpenGatedResidual`` (its frozen-gate coefficients and its
    prenorm-ordering switch); operands as ``fused_operands`` accepts them.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = _CELLS
    note = """
    Bitwise the built-in join (its four-token arm, and per token its one-token kernel). Called by
    the DWDP target's ``dwdp_joins`` fast path on every FFN-side join above 128 rows.
    """

    def __call__(self, join, residual, branch, eps, next_norm, gain=None, capture_out=None):
        alpha, beta = join.coefficients()
        updated = torch.empty_like(residual)
        next_input = torch.empty_like(branch)
        hidden = residual.shape[-1]
        capture = (
            capture_out is not None
            and capture_out.dtype == torch.bfloat16
            and capture_out.shape == residual.shape
            and capture_out.stride(-1) == 1
            and capture_out.device == residual.device
        )
        cap_kwargs = (
            dict(cap_ptr=capture_out, cap_stride=capture_out.stride(0), CAPTURE=True)
            if capture
            else {}
        )
        _gated_residual_rows_kernel[(triton.cdiv(residual.shape[0], ROWS),)](
            updated,
            residual,
            branch,
            gain if gain is not None else alpha,
            alpha,
            beta,
            eps,
            next_input,
            next_norm.weight,
            next_norm.variance_epsilon,
            residual.shape[0],
            HIDDEN=hidden,
            BLOCK_H=triton.next_power_of_2(hidden),
            HAS_GAIN=gain is not None,
            NORM_FP32_RESIDUAL=join._preqkv_norm_fp32,
            ROWS=ROWS,
            num_warps=NUM_WARPS,
            **cap_kwargs,
        )
        if capture_out is None:
            return updated, next_input
        return updated, next_input, capture

    def reference(self, join, residual, branch, eps, next_norm, gain=None, capture_out=None):
        alpha, beta = join.coefficients()
        updated, next_input = _reference_join(
            residual,
            branch,
            alpha,
            beta,
            gain,
            eps,
            next_norm.weight,
            next_norm.variance_epsilon,
            join._preqkv_norm_fp32,
        )
        return updated, next_input

    def is_valid(self, join, residual, branch, eps, next_norm, gain=None, capture_out=None) -> None:
        if not fused_operands(join, residual, branch, next_norm, gain):
            raise ValueError(
                "residual_join_rows: operands outside the built-in fused join's band above 128 rows"
            )


class JoinRouterInputRows(OpWrapper):
    """The attention-side join above 128 rows: ``(updated, next_input, next_input.float())`` from one launch.

    ``join`` is the layer's ``add_attn``; ``next_norm`` its ``pre_ffn_norm``.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = _CELLS
    note = """
    Bitwise the built-in join plus an exact widening of the BF16 MoE input. Called by the DWDP
    target's ``dwdp_joins`` fast path on every attention-side join above 128 rows; the layer hands
    the FP32 copy to its MoE as ``router_input_f32``.
    """

    def __call__(self, join, residual, branch, eps, next_norm, gain=None):
        alpha, beta = join.coefficients()
        updated = torch.empty_like(residual)
        next_input = torch.empty_like(branch)
        router_input = torch.empty_like(residual)
        hidden = residual.shape[-1]
        _join_with_router_input_rows_kernel[(triton.cdiv(residual.shape[0], ROWS),)](
            updated,
            residual,
            branch,
            gain if gain is not None else alpha,
            alpha,
            beta,
            eps,
            next_input,
            next_norm.weight,
            next_norm.variance_epsilon,
            router_input,
            residual.shape[0],
            HIDDEN=hidden,
            BLOCK_H=triton.next_power_of_2(hidden),
            HAS_GAIN=gain is not None,
            NORM_FP32_RESIDUAL=join._preqkv_norm_fp32,
            ROWS=ROWS,
            num_warps=NUM_WARPS,
        )
        return updated, next_input, router_input

    def reference(self, join, residual, branch, eps, next_norm, gain=None):
        alpha, beta = join.coefficients()
        updated, next_input = _reference_join(
            residual,
            branch,
            alpha,
            beta,
            gain,
            eps,
            next_norm.weight,
            next_norm.variance_epsilon,
            join._preqkv_norm_fp32,
        )
        return updated, next_input, next_input.float()

    def is_valid(self, join, residual, branch, eps, next_norm, gain=None) -> None:
        if not fused_operands(join, residual, branch, next_norm, gain):
            raise ValueError(
                "join_router_input_rows: operands outside the built-in fused join's band above 128 rows"
            )


residual_join_rows = ResidualJoinRows()
join_router_input_rows = JoinRouterInputRows()
