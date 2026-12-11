# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``dep_finalize_skip_pad``: the decode MoE's sparse-slot finalize leaves padding rows unwritten.

The finalize of a taken decode MoE call (``moe.finalize_into``) runs the built-in
``_post_expert_norm_combine_sparse_kernel`` over the dispatched rows: ``ep_size`` times the
largest per-rank count, one program per row. Row ``s * t_max + i`` is the ``i``-th token source
rank ``s`` sent here; rows past that rank's count are padding, and the dispatch's sanitize
kernel (``moeA2ASanitizeExpertIdsKernel``) marks every expert id of a padding row invalid, so
the expert op maps none of its top-k slots to a local row and the built-in kernel stores a zero
row. A token reaches this rank only with at least one expert in this rank's slot window, so a
row with no local slot is exactly a padding row.

The readers of the rows: the one-sided combine of every source rank reads, for each of its
tokens and each rank the token was sent to, that token's row in the target's payload region
(``moeA2ACombineKernel``'s ``vectorized_combine``), and the counted-write push combine pushes
the received tokens' rows; neither reads a padding row. So the padding rows' contents are never
read, and ``finalize_skip_pad_kernel`` skips their gain load and their store.

Every row with a local slot runs the built-in kernel's statements in the same order (the gain
load, the slot loop in slot order with the same row load, scale, variance, normalization and
weighted sum, one rounding at the store), so it stores the same bits; only the padding rows
differ (unwritten instead of zero). Bitwise for every row a reader reads: numerics class V.
"""

from __future__ import annotations

import torch

try:  # host tooling without Triton loads the module for its host-side logic
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - every served image has Triton
    triton = tl = None


if triton is not None:

    @triton.jit
    def finalize_skip_pad_kernel(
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
    ):
        """``_post_expert_norm_combine_sparse_kernel`` for every row with a local slot; a row
        without one (a padding row) returns before any load of its own and stores nothing."""
        token = tl.program_id(0)
        k_off = tl.arange(0, TOP_K)
        slots = tl.load(index_ptr + token * TOP_K + k_off)
        local = (slots >= 0) & (slots < gemm2_num_rows)
        if tl.sum(local.to(tl.int32), axis=0) > 0:
            hoff = tl.arange(0, BLOCK_H)
            in_row = hoff < HIDDEN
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
                    scaled = row * gain
                    variance = tl.sum(scaled * scaled, axis=0) / HIDDEN
                    normed = scaled * tl.rsqrt(variance + eps)
                    weight = tl.load(weights_ptr + token * TOP_K + slot).to(tl.float32)
                    acc += normed * weight
            tl.store(out_ptr + token * HIDDEN + hoff, acc.to(out_ptr.dtype.element_ty), mask=in_row)
else:  # pragma: no cover
    finalize_skip_pad_kernel = None


def launch(
    builtin,
    out: torch.Tensor,
    gemm2_output: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    routing_weights: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    *,
    num_tokens: int,
    top_k: int,
    hidden_size: int,
) -> torch.Tensor:
    """The built-in sparse-slot launch's arguments and warps (``builtin`` is
    ``modeling_musespark_open``), on ``finalize_skip_pad_kernel``; returns ``out``.

    Raises:
        ValueError: for a ``top_k`` that is not a power of two (the slot vector's length).
    """
    if top_k <= 0 or top_k & (top_k - 1):
        raise ValueError(f"dep_finalize_skip_pad: top_k {top_k} is not a power of two")
    finalize_skip_pad_kernel[(num_tokens,)](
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
        num_warps=builtin._SPARSE_FINALIZE_NUM_WARPS,
    )
    return out
