# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MoE finalize of a DWDP context instance: weight-first RMSNorm of each selected expert's output, weight, sum.

The built-in ``MuseSparkOpenMoE.forward`` returns BF16 from the finalize's store only under
``MUSESPARK_OPEN_FINALIZE_BF16_OUT``, runs the sparse-slot kernel from 160 tokens only under
``MUSESPARK_OPEN_LARGE_FINALIZE_SPARSE``, and reloads the norm gain per slot only under
``MUSESPARK_OPEN_CTX_FUSIONS``. This op owns that composition, so the DWDP target needs no switch:

* below 160 tokens: the tile kernel (``_post_expert_norm_combine_kernel``, eight warps);
* from 160 tokens: the sparse-slot kernel with the per-slot gain reload (four warps);
* the output in the caller's activation dtype, rounded once at the store.

Numerics: bitwise. The kernels are the built-in ones (``modeling_musespark_open``), verbatim; operands the
kernels do not take (off the GPU, no tokens, a non-row-major GEMM output) run the built-in composition.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: The smallest batch finalized with the sparse-slot kernel (the built-in ``_SPARSE_FINALIZE_MIN_TOKENS``).
SPARSE_MIN_TOKENS = 160
#: Warps of the tile kernel and of the sparse-slot kernel (the built-in measured choices).
TILE_NUM_WARPS = 8
SPARSE_NUM_WARPS = 4


@triton.jit
def _post_expert_norm_combine_kernel(
    out_ptr,  # [num_tokens, HIDDEN] fp32, or bf16/fp16 (rounded once at the store)
    gemm2_ptr,  # [num_permuted, >= HIDDEN], any float dtype
    index_ptr,  # [num_tokens * TOP_K] integer, -1 for a non-local slot
    weights_ptr,  # [num_tokens * TOP_K] any float dtype
    norm_weight_ptr,  # [HIDDEN] any float dtype
    gemm2_row_stride,
    gemm2_num_rows,  # rows the MoE backend actually allocated and wrote
    eps,
    TOP_K: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """One program per token: gather, weight-first RMSNorm, weight, sum.

    The whole ``[TOP_K, HIDDEN]`` working set for one token stays inside the SM,
    so the FP32 intermediates the unfused chain materializes in HBM (``[T, 8,
    H]``, a dozen times over) never leave it. Only the expert rows are read and
    only the FP32 combined token is written.

    Both reductions are taken once over the whole tile rather than once per
    slot. The slot-at-a-time formulation was written first and measured against
    this one on device time at the checkpoint's width: it is 1.5x slower at
    T=256 and 1.4x at T=32, because it pays a cross-warp reduction barrier per
    slot instead of one for all eight.
    """
    token = tl.program_id(0)
    hoff = tl.arange(0, BLOCK_H)
    koff = tl.arange(0, BLOCK_K)
    in_row = hoff < HIDDEN
    in_slot = koff < TOP_K

    # Weight-first: the stored gamma is an offset from 1.0.
    gain = tl.load(norm_weight_ptr + hoff, mask=in_row, other=0.0).to(tl.float32) + 1.0
    index = tl.load(index_ptr + token * TOP_K + koff, mask=in_slot, other=-1)
    # A non-local (or padding) slot is *selected out*, not multiplied by zero:
    # the MoE kernel never wrote that row and it may hold NaN, and ``0 * NaN``
    # is NaN. Folding validity into the load mask means those bytes are never
    # read at all, so no NaN can enter the accumulator.
    # Bounded on BOTH sides. `index >= 0` rejects the non-local/padding slots
    # the backend marks with -1. `index < gemm2_num_rows` is the other half, and
    # it is not hypothetical bookkeeping: this index is
    # `expanded_idx_to_permuted_idx`, whose value depends on how the WHOLE batch
    # routed, so an index that addressed past the permuted buffer would be a
    # batch-composition-dependent read of memory this kernel does not own --
    # which is exactly the class of failure batch-invariance checks exist to
    # detect, and it
    # would look like a numerics divergence rather than a fault. Triton masks
    # only what it is told to mask, so without this the upper end is unchecked.
    # Costs one comparison per slot and cannot change a correct result: every
    # valid permuted index is inside the buffer by construction.
    local = in_slot & (index >= 0) & (index < gemm2_num_rows)
    safe = tl.where(local, index, 0).to(tl.int64)

    rows = tl.load(
        gemm2_ptr + safe[:, None] * gemm2_row_stride + hoff[None, :],
        mask=local[:, None] & in_row[None, :],
        other=0.0,
    ).to(tl.float32)
    scaled = rows * gain[None, :]
    variance = tl.sum(scaled * scaled, axis=1) / HIDDEN
    normed = scaled * tl.rsqrt(variance + eps)[:, None]
    weights = tl.load(weights_ptr + token * TOP_K + koff, mask=in_slot, other=0.0).to(tl.float32)
    # Second guard on the same fact, and free: an invalid slot contributes exact
    # zeros even if ``eps`` were ever zero, where ``rsqrt(0)`` would otherwise
    # turn the zeroed row into a NaN.
    acc = tl.sum(tl.where(local[:, None], normed * weights[:, None], 0.0), axis=0)
    # FP32 accumulation either way. A narrower output is rounded here, once, to
    # nearest-even -- the same single rounding the caller's ``.to()`` applies to
    # an FP32 output -- and a same-dtype ``.to`` emits nothing.
    tl.store(out_ptr + token * HIDDEN + hoff, acc.to(out_ptr.dtype.element_ty), mask=in_row)


@triton.jit
def _post_expert_norm_combine_sparse_kernel(
    out_ptr,  # [num_tokens, HIDDEN] fp32, or bf16/fp16 (rounded once at the store)
    gemm2_ptr,  # [num_permuted, >= HIDDEN], any float dtype
    index_ptr,  # [num_tokens * TOP_K] integer, -1 for a non-local slot
    weights_ptr,  # [num_tokens * TOP_K] any float dtype
    norm_weight_ptr,  # [HIDDEN] any float dtype
    gemm2_row_stride,
    gemm2_num_rows,
    eps,
    TOP_K: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    RELOAD_GAIN: tl.constexpr = False,
):
    """One program per token that visits only the slots local to this rank.

    The same function as ``_post_expert_norm_combine_kernel``: gather,
    weight-first RMSNorm, weight and sum, and a slot that is invalid or past the
    end of ``gemm2`` is never read. The difference is the working set. That
    kernel holds the whole ``[TOP_K, HIDDEN]`` tile for every slot, local or
    not; this one branches on each slot's scalar index and keeps one
    ``[HIDDEN]`` row plus the accumulator, so a token with two local experts out
    of eight (the expectation at EP4) loads and normalizes two rows. Large
    batches are bandwidth-bound on exactly those rows.

    ROUNDING-DIFFERENT from the tile kernel: the slots are summed in slot order
    rather than in the tile reduction's order, and each variance is reduced over
    a 1-D row rather than one row of a 2-D tile.
    """
    token = tl.program_id(0)
    hoff = tl.arange(0, BLOCK_H)
    in_row = hoff < HIDDEN
    if not RELOAD_GAIN:
        gain = tl.load(norm_weight_ptr + hoff, mask=in_row, other=0.0).to(tl.float32) + 1.0
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for slot in tl.static_range(TOP_K):
        index = tl.load(index_ptr + token * TOP_K + slot)
        if (index >= 0) & (index < gemm2_num_rows):
            row = tl.load(
                gemm2_ptr + index.to(tl.int64) * gemm2_row_stride + hoff,
                mask=in_row,
                other=0.0,
            ).to(tl.float32)
            if RELOAD_GAIN:
                # The same gain, read from L1 per slot instead of held in registers across the slots: one more
                # CTA per SM.
                gain = (
                    tl.load(norm_weight_ptr + hoff, mask=in_row, other=0.0, volatile=True).to(
                        tl.float32
                    )
                    + 1.0
                )
            scaled = row * gain
            variance = tl.sum(scaled * scaled, axis=0) / HIDDEN
            normed = scaled * tl.rsqrt(variance + eps)
            weight = tl.load(weights_ptr + token * TOP_K + slot).to(tl.float32)
            acc += normed * weight
    # As in the tile kernel: one round-to-nearest-even at the store when the
    # output is narrower than FP32, nothing when it is FP32.
    tl.store(out_ptr + token * HIDDEN + hoff, acc.to(out_ptr.dtype.element_ty), mask=in_row)


#: Tokens from which MUSESPARK_OPEN_DWDP_FINALIZE_C14 runs the C14 kernel (+16..+21% at 160 tokens, -21..-40% from
#: 2,048; the dep8 lever's band starts above 512 dispatched rows).
C14_MIN_TOKENS = 512


def _c14_requested() -> bool:
    import os

    return os.environ.get("MUSESPARK_OPEN_DWDP_FINALIZE_C14", "0") == "1"


def _c14_takes(gemm2_output, index, weights, norm_weight, out, top_k) -> bool:
    """MUSESPARK_OPEN_DWDP_FINALIZE_C14 (default off) and a call the C14 kernel takes: BF16 out of 4,096 columns, BF16
    16-B aligned gemm2 rows, int32 16-B aligned slot index, BF16 or FP32 weights, BF16 gain, top-8."""
    return (
        _c14_requested()
        and top_k == 8
        and out.dtype == torch.bfloat16
        and out.dim() == 2
        and out.shape[1] == 4096
        and out.stride(0) == 4096
        and out.data_ptr() % 16 == 0
        and gemm2_output.dtype == torch.bfloat16
        and gemm2_output.stride(-1) == 1
        and gemm2_output.shape[-1] >= 4096
        and (gemm2_output.stride(0) * 2) % 16 == 0
        and gemm2_output.data_ptr() % 16 == 0
        and index.dtype == torch.int32
        and index.is_contiguous()
        and index.data_ptr() % 16 == 0
        and weights.dtype in (torch.bfloat16, torch.float32)
        and weights.is_contiguous()
        and norm_weight.dtype == torch.bfloat16
        and norm_weight.is_contiguous()
    )


class DwdpFinalize(OpWrapper):
    """``[num_tokens, hidden]`` in ``out_dtype``: sum over the top-k slots of ``weight * rmsnorm_wf(gemm2 row)``."""

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(why="one token (tile kernel)", spec=dict(tokens=1)),
        Cell(why="the last tile-kernel batch (159)", spec=dict(tokens=159)),
        Cell(why="the first sparse-slot batch (160)", spec=dict(tokens=160)),
        Cell(why="the 16K DWDP context pass", spec=dict(tokens=16384)),
    )
    note = """
    Bitwise the built-in finalize under the three switches. Called by the DWDP target's ``dwdp_moe`` fast path
    (``dwdp_moe.DwdpMoE.forward``) on every MoE layer of a DWDP instance.
    """

    def __call__(
        self,
        gemm2_output,
        expanded_idx_to_permuted_idx,
        routing_weights,
        norm_weight,
        eps,
        *,
        num_tokens,
        top_k,
        hidden_size,
        out_dtype=torch.float32,
    ):
        if not (gemm2_output.is_cuda and num_tokens > 0 and gemm2_output.stride(-1) == 1):
            from tensorrt_llm._torch.models.modeling_musespark_open import post_expert_norm_combine

            return post_expert_norm_combine(
                gemm2_output,
                expanded_idx_to_permuted_idx,
                routing_weights,
                norm_weight,
                eps,
                num_tokens=num_tokens,
                top_k=top_k,
                hidden_size=hidden_size,
                out_dtype=out_dtype,
            )
        out = torch.empty((num_tokens, hidden_size), dtype=out_dtype, device=gemm2_output.device)
        if num_tokens >= C14_MIN_TOKENS and _c14_takes(
            gemm2_output, expanded_idx_to_permuted_idx, routing_weights, norm_weight, out, top_k
        ):
            # MUSESPARK_OPEN_DWDP_FINALIZE_C14: the ctx lever finalize_c14's CUDA kernel (bitwise this sparse kernel).
            from ..moe._finalize_c14.library import library as _c14_library

            lib = _c14_library()
            fn = (
                lib.lib.dep8_fin_c14_f32w
                if routing_weights.dtype == torch.float32
                else lib.lib.dep8_fin_c14
            )
            index = expanded_idx_to_permuted_idx.reshape(-1)
            rc = fn(
                gemm2_output.data_ptr(),
                gemm2_output.stride(0),
                gemm2_output.shape[0],
                index.data_ptr(),
                routing_weights.data_ptr(),
                norm_weight.data_ptr(),
                out.data_ptr(),
                num_tokens,
                float(eps),
                torch.cuda.current_stream().cuda_stream,
            )
            if rc:
                raise RuntimeError(f"dwdp_finalize C14: launch failed ({rc}): {lib.error()}")
            return out
        if num_tokens >= SPARSE_MIN_TOKENS:
            _post_expert_norm_combine_sparse_kernel[(num_tokens,)](
                out,
                gemm2_output,
                expanded_idx_to_permuted_idx.reshape(-1),
                routing_weights.reshape(-1),
                norm_weight,
                gemm2_output.stride(0),
                gemm2_output.shape[0],
                eps,
                TOP_K=top_k,
                HIDDEN=hidden_size,
                BLOCK_H=triton.next_power_of_2(hidden_size),
                RELOAD_GAIN=True,
                num_warps=SPARSE_NUM_WARPS,
            )
            return out
        _post_expert_norm_combine_kernel[(num_tokens,)](
            out,
            gemm2_output,
            expanded_idx_to_permuted_idx.reshape(-1),
            routing_weights.reshape(-1),
            norm_weight,
            gemm2_output.stride(0),
            gemm2_output.shape[0],
            eps,
            TOP_K=top_k,
            HIDDEN=hidden_size,
            BLOCK_K=triton.next_power_of_2(top_k),
            BLOCK_H=triton.next_power_of_2(hidden_size),
            num_warps=TILE_NUM_WARPS,
        )
        return out

    def reference(
        self,
        gemm2_output,
        expanded_idx_to_permuted_idx,
        routing_weights,
        norm_weight,
        eps,
        *,
        num_tokens,
        top_k,
        hidden_size,
        out_dtype=torch.float32,
    ):
        index = expanded_idx_to_permuted_idx.reshape(num_tokens, top_k).long()
        valid = (index >= 0) & (index < gemm2_output.shape[0])
        rows = gemm2_output[index.clamp(min=0)][..., :hidden_size].float()
        scaled = rows * (norm_weight.float() + 1.0)
        normed = scaled * torch.rsqrt(scaled.square().mean(-1, keepdim=True) + eps)
        normed = torch.where(valid[..., None], normed, 0.0)
        return (normed * routing_weights.reshape(num_tokens, top_k, 1).float()).sum(1).to(out_dtype)


dwdp_finalize = DwdpFinalize()
