# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pipelined gated residual for long prefill steps."""

import triton
import triton.language as tl

from ...kernels.mxfp8_scale import MXFP8_SCALE_PTX

_SCALE_PTX = tl.constexpr(MXFP8_SCALE_PTX)


@triton.jit
def _store_expert_input(values, data, scales, row, HIDDEN: tl.constexpr):
    """Quantize the rounded BF16 row in blocks of 32 with linear UE8M0 scales."""
    blocks: tl.constexpr = HIDDEN // 32
    v = tl.reshape(values.to(tl.float32), (blocks, 32))
    amax = tl.max(tl.abs(v), axis=1)
    inv_max = tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;",
        "=f,f",
        [tl.full((blocks,), 448.0, tl.float32)],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    code, inv = tl.inline_asm_elementwise(
        _SCALE_PTX,
        "=r,=f,f,f",
        [amax, inv_max],
        dtype=(tl.int32, tl.float32),
        is_pure=True,
        pack=1,
    )
    # Saturating E4M3 conversion preserves NaNs in individual lanes.
    q = v * inv[:, None]
    bi = tl.arange(0, blocks)
    tl.store(scales + row * blocks + bi, code.to(tl.uint8))
    tl.store(
        data + row * HIDDEN + bi[:, None] * 32 + tl.arange(0, 32)[None, :], q.to(tl.float8e4nv)
    )


@triton.jit
def persistent_gated_residual(
    out_ptr,
    next_ptr,
    branch_ptr,
    shared_ptr,
    residual_ptr,
    shared_weight_ptr,
    norm_weight_ptr,
    branch_coeff_ptr,
    residual_coeff_ptr,
    next_weight_ptr,
    eps,
    num_rows,
    expert_data,
    expert_scales,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    WRITE_MXFP8: tl.constexpr,
):
    """Reuse the channel weights across rows while overlapping row loads."""
    offs = tl.arange(0, BLOCK_H)
    mask = offs < HIDDEN
    if HAS_SHARED:
        shared_weight = tl.load(shared_weight_ptr + offs, mask=mask, other=0.0)
    norm_weight = tl.load(norm_weight_ptr + offs, mask=mask, other=0.0)
    branch_coeff = tl.load(branch_coeff_ptr + offs, mask=mask, other=0.0)
    residual_coeff = tl.load(residual_coeff_ptr + offs, mask=mask, other=0.0)
    next_weight = tl.load(next_weight_ptr + offs, mask=mask, other=0.0)

    for row in tl.range(tl.program_id(0), num_rows, tl.num_programs(0), num_stages=3):
        # At width 8192, row 262144 starts at element 2**31.
        row64 = row.to(tl.int64)
        base = row64 * HIDDEN + offs
        raw = tl.load(branch_ptr + base, mask=mask, other=0.0)
        branch = raw.to(tl.float32)
        if HAS_SHARED:
            shared = tl.load(shared_ptr + base, mask=mask, other=0.0).to(tl.float32)
            shared_ms = tl.sum(shared * shared, axis=0) / HIDDEN
            shared = shared * tl.rsqrt(shared_ms + eps) * shared_weight
            branch = (branch + shared).to(raw.dtype).to(tl.float32)

        branch_ms = tl.sum(branch * branch, axis=0) / HIDDEN
        normed = branch * tl.rsqrt(branch_ms + eps) * norm_weight
        # Read the residual after the norm to preserve the multiply-add contraction.
        residual = tl.load(residual_ptr + base, mask=mask, other=0.0)
        updated = branch_coeff * normed + residual_coeff * residual
        tl.store(out_ptr + base, updated, mask=mask)

        updated_ms = tl.sum(updated * updated, axis=0) / HIDDEN
        nxt = updated * tl.rsqrt(updated_ms + eps) * next_weight
        nxt = nxt.to(next_ptr.dtype.element_ty)
        tl.store(next_ptr + base, nxt, mask=mask)
        if WRITE_MXFP8:
            _store_expert_input(nxt, expert_data, expert_scales, row64, HIDDEN)
