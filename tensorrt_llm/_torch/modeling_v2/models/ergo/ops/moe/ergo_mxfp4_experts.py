# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo's MXFP4 routed experts with MXFP8 activations and squared ReLU.

A load-time plan runs both GEMMs in one cooperative CuTe kernel for up to 144 rows.
Other batches use FlashInfer's trtllm-gen fused MoE.

One rank's experts `[offset, offset + E)` over every token of the step. Per token and chosen
expert `e` with weight `w`:

    x^   = mxfp8(x)                              per token, one UE8M0 scale per 32 values
    y_e  = (relu(x^ @ up_e^T))^2 @ down_e^T      the kernel requantizes the square to MXFP8
    out += w * scale_e * y_e / rms(y_e)          (eps), fp32

An expert's output is normalized on its own, with its own per-channel `scale`, before the
routes are summed. Both paths return each route's `y_e` (`routed_rows`). FlashInfer uses
`do_finalize=False` for this. A second kernel normalizes and sums a token's routes: one
program a token reads its local routes' rows, so the per-route fp32 rows are never
materialized. The result is this rank's partial sum; a collective over the EP group completes
it. The sums are rounded to the dtype the collective carries, and the kernel can write another
`[T, H]` block behind them, which makes its output the whole message when the shared expert's
partial output travels in the same all-reduce.

Weights are the checkpoint's MXFP4 tensors: E2M1 values packed two per byte (value `2j` in the
low nibble of byte `j`) and one UE8M0 scale per 32 values along K. In the layout the kernel
reads (`kernel_weights`, `kernel_scales`):

* `fc1_w` `[E, I, H / 2]`, `fc2_w` `[E, H, I / 2]`: the checkpoint's `up_proj` and `down_proj`
  with FlashInfer's row shuffle (`shuffle_matrix_a`, epilogue tile 128). The experts are not
  gated, so FC1 has `I` rows and no up/gate interleave.
* `fc1_s` `[E, I, H / 32]`, `fc2_s` `[E, H, I / 32]`: the scales through
  `shuffle_matrix_sf_a`, read by the kernel as one byte per scale.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import mxfp8_quantize

from .context_experts import ContextExperts, DecodeExperts

if TYPE_CHECKING:
    from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided

    from ...kernels.routed_experts import DecodeExpertPlan

# Warps per program. One program holds one output row of the model's width.
_COMBINE_WARPS = 16

# Each verification block contributes nine tokens from each of the 16 DP ranks.
_DEP16_BLOCK_ROWS = 16 * 9
DEP16_MAX_VERIFY_BATCH = 16
# The two smaller expert tiles cover up to this many verification blocks per rank.
DEP16_NARROW_TILE_BLOCKS = 6

#: FlashInfer's epilogue tile for the trtllm-gen MoE weight layout.
EPILOGUE_TILE_M = 128

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def kernel_weights(packed: torch.Tensor) -> torch.Tensor:
    """`[E, rows, K / 2]` uint8 checkpoint weights -> the kernel's row order, same shape.

    FlashInfer's `shuffle_matrix_a` permutes the rows of one expert and the permutation depends
    only on the row count, so it is read off an index column once and applied to the whole stack.
    """
    from flashinfer import shuffle_matrix_a

    rows = packed.shape[1]
    index = torch.arange(rows, dtype=torch.int32, device=packed.device).view(rows, 1)
    order = shuffle_matrix_a(index, EPILOGUE_TILE_M).view(-1).long()
    return packed[:, order].contiguous()


def kernel_scales(scales: torch.Tensor) -> torch.Tensor:
    """`[E, rows, K / 32]` uint8 checkpoint scales -> the kernel's layout, uint8, same shape."""
    from flashinfer import shuffle_matrix_sf_a

    out = torch.stack(
        [
            shuffle_matrix_sf_a(scales[i].contiguous(), EPILOGUE_TILE_M).view(torch.uint8)
            for i in range(scales.shape[0])
        ]
    )
    return out.reshape(scales.shape[0], scales.shape[1], -1).contiguous()


def dequantize_mxfp4(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Checkpoint-layout MXFP4 `[.., K / 2]` uint8 and `[.., K / 32]` uint8 -> fp32 `[.., K]`."""
    table = torch.tensor(_E2M1, dtype=torch.float32, device=packed.device)
    p = packed.long()
    values = torch.stack((table[p & 0xF], table[p >> 4]), dim=-1).reshape(
        *packed.shape[:-1], -1, 32
    )
    return (values * torch.exp2(scales.float() - 127.0).unsqueeze(-1)).reshape(
        *packed.shape[:-1], -1
    )


def _prefill_tile(rows: int, top_k: int, num_experts: int) -> int:
    """Cover the mean route count per global expert plus three standard deviations."""
    mean = rows * top_k / num_experts
    target = mean + 3.0 * mean**0.5
    for tile in (8, 16, 32, 64):
        if tile >= target:
            return tile
    return 128


def _dep16_tile(rows: int) -> int:
    """Select the FlashInfer token tile from the gathered row count."""
    if rows <= 3 * _DEP16_BLOCK_ROWS:
        return 32
    if rows <= DEP16_NARROW_TILE_BLOCKS * _DEP16_BLOCK_ROWS:
        return 64
    return 128


def routed_rows(
    x_q: torch.Tensor,
    x_sf: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    fc1_w: torch.Tensor,
    fc1_s: torch.Tensor,
    fc2_w: torch.Tensor,
    fc2_s: torch.Tensor,
    scale_ones: torch.Tensor,
    *,
    num_experts: int,
    top_k: int,
    intermediate_size: int,
    local_expert_offset: int,
    local_num_experts: int,
    enable_pdl: bool,
    token_tile: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The MoE kernel without its finalize: `(rows, expanded_to_permuted)`.

    `rows` `[num_rows, >= H]` holds one output row per local route, and
    `expanded_to_permuted[t * top_k + j]` is the row of token t's j-th route, or -1 when that
    expert is not this rank's.
    """
    from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe
    from flashinfer.tllm_enums import ActivationType, SfLayout

    if token_tile is not None:
        from flashinfer.fused_moe.core import get_trtllm_moe_sm100_module
        from flashinfer.fused_moe.shared.inputs import (
            alloc_trtllm_moe_output,
            unpack_trtllm_moe_output,
        )
        from flashinfer.quantization.nvfp4_quantization_utils import NVFP4_4OVER6_CODE_FROM_ENV
        from flashinfer.tllm_enums import RoutingInputMode

        # The native launch accepts a per-call token tile. Keep its default GEMM configuration.
        tokens, hidden = x_q.shape
        output = alloc_trtllm_moe_output(tokens, hidden, False, x_q.device)
        result = get_trtllm_moe_sm100_module().moe_op.trtllm_fp4_block_scale_moe(
            RoutingInputMode.UnpackedPrecomputed,
            None,  # routing logits
            topk_ids,
            topk_weights,
            None,  # routing bias
            x_q,
            x_sf,
            fc1_w,
            fc1_s.view(torch.float8_e4m3fn),
            None,  # FC1 bias
            None,  # LoRA delta
            None,  # activation alpha
            None,  # activation beta
            None,  # activation clamp
            fc2_w,
            fc2_s.view(torch.float8_e4m3fn),
            None,  # FC2 bias
            scale_ones,
            scale_ones,
            scale_ones,
            None,  # per-token scale
            num_experts,
            top_k,
            0,  # fused shared experts
            None,  # groups
            None,  # top-k groups
            intermediate_size,
            local_expert_offset,
            local_num_experts,
            None,  # routed scaling factor
            0,  # routing method for precomputed routes
            False,  # leave the route rows separate
            enable_pdl,
            int(ActivationType.Relu2),
            output,
            [token_tile, -1],
            True,  # normalize top-k probabilities (unused for precomputed routes)
            None,  # routing replay
            [],
            [],
            False,  # prepare routing metadata
            None,  # valid hidden size
            None,  # valid intermediate size
            None,  # workspace
            False,  # query workspace size
            NVFP4_4OVER6_CODE_FROM_ENV,
        )
        rows, _, permutation = unpack_trtllm_moe_output(result, output, False, None, topk_weights)
        return rows, permutation

    rows, _, expanded_to_permuted = trtllm_fp4_block_scale_routed_moe(
        topk_ids=(topk_ids, topk_weights),
        routing_bias=None,
        hidden_states=x_q,
        hidden_states_scale=x_sf,
        gemm1_weights=fc1_w,
        gemm1_weights_scale=fc1_s.view(torch.float8_e4m3fn),
        gemm1_bias=None,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
        gemm2_weights=fc2_w,
        gemm2_weights_scale=fc2_s.view(torch.float8_e4m3fn),
        gemm2_bias=None,
        output1_scale_scalar=scale_ones,
        output1_scale_gate_scalar=scale_ones,
        output2_scale_scalar=scale_ones,
        num_experts=num_experts,
        top_k=top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=intermediate_size,
        local_expert_offset=local_expert_offset,
        local_num_experts=local_num_experts,
        routed_scaling_factor=None,
        do_finalize=False,
        activation_type=int(ActivationType.Relu2),
        hidden_states_scale_layout=SfLayout.layout_linear,
        enable_pdl=enable_pdl,
    )
    return rows, expanded_to_permuted


@triton.jit
def _expert_norm_combine_kernel(
    out_ptr,  # [2 * num_tokens or num_tokens, HIDDEN]: the routed partial sums, then the copied rows
    rows_ptr,  # [num_rows, >= HIDDEN]: the MoE kernel's per-route outputs
    index_ptr,  # [num_tokens * TOP_K] int32: a route's row in `rows`, or -1 when its expert is not local
    ids_ptr,  # [num_tokens * TOP_K] int32: a route's global expert id
    weights_ptr,  # [num_tokens * TOP_K] fp32
    norm_ptr,  # [LOCAL_EXPERTS, HIDDEN] fp32: each local expert's output norm weight
    copy_ptr,  # [num_tokens, HIDDEN]: rows copied behind the sums; read only with APPEND
    rows_stride,
    num_rows,
    num_tokens,
    eps,
    LOCAL_OFFSET: tl.constexpr,
    LOCAL_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    APPEND: tl.constexpr,
):
    """One program per output row. A row below `num_tokens` is that token's partial routed
    sum: each local route's output normalized on its own, times its expert's norm weight and
    its routing weight, summed in fp32 and rounded to the output dtype. With `APPEND`, row
    `num_tokens + t` is a copy of row `t` of `copy_ptr`, which makes the output the message of
    one collective.

    A route whose index is negative or past the end of `rows` is never read: the MoE kernel
    leaves those rows unwritten, and a NaN there must not reach the sum.
    """
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < HIDDEN
    if pid >= num_tokens:
        if APPEND:
            copied = tl.load(copy_ptr + (pid - num_tokens) * HIDDEN + offs, mask=mask, other=0.0)
            tl.store(out_ptr + pid * HIDDEN + offs, copied, mask=mask)
    else:
        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            slot = pid * TOP_K + k
            index = tl.load(index_ptr + slot)
            # Most of a token's routes belong to other ranks: skip them outright.
            if (index >= 0) & (index < num_rows):
                expert = tl.load(ids_ptr + slot) - LOCAL_OFFSET
                expert = tl.minimum(tl.maximum(expert, 0), LOCAL_EXPERTS - 1).to(tl.int64)
                weight = tl.load(weights_ptr + slot).to(tl.float32)
                row = tl.load(
                    rows_ptr + index.to(tl.int64) * rows_stride + offs, mask=mask, other=0.0
                )
                row = row.to(tl.float32)
                mean_square = tl.sum(row * row, axis=0) / HIDDEN
                norm = tl.load(norm_ptr + expert * HIDDEN + offs, mask=mask, other=0.0)
                acc += row * tl.rsqrt(mean_square + eps) * norm * weight
        tl.store(out_ptr + pid * HIDDEN + offs, acc, mask=mask)


def combine_routes(
    rows: torch.Tensor,
    expanded_to_permuted: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_norm_scale: torch.Tensor,
    eps: float,
    *,
    num_tokens: int,
    hidden: int,
    local_expert_offset: int,
    out_dtype: torch.dtype,
    append: torch.Tensor | None,
    out: torch.Tensor | None = None,
    wide_dep16: bool = False,
) -> torch.Tensor:
    """The per-route output norm and the weighted sum of a rank's routes, as one kernel, on what
    `routed_rows` returns. `[num_tokens, hidden]` in `out_dtype`, or with `append`
    `[num_tokens, hidden]` (same dtype) `[2 * num_tokens, hidden]`: the sums, then `append`'s rows.
    """
    top_k = topk_ids.shape[-1]
    out_rows = num_tokens if append is None else 2 * num_tokens
    if out is None:
        out = torch.empty((out_rows, hidden), dtype=out_dtype, device=rows.device)
    else:
        assert out.shape == (out_rows, hidden) and out.dtype == out_dtype
        assert out.is_contiguous() and out.device == rows.device
    # Wide DEP16 steps have many rows but few local routes per row. Fewer warps
    # let more rows share an SM without changing which routes the program reads.
    _expert_norm_combine_kernel[(out_rows,)](
        out,
        rows,
        expanded_to_permuted.reshape(-1),
        topk_ids.reshape(-1),
        topk_weights.reshape(-1),
        expert_norm_scale,
        out if append is None else append,  # unread without APPEND; a pointer needs a tensor
        rows.stride(0),
        rows.shape[0],
        num_tokens,
        eps,
        LOCAL_OFFSET=local_expert_offset,
        LOCAL_EXPERTS=expert_norm_scale.shape[0],
        TOP_K=top_k,
        HIDDEN=hidden,
        BLOCK_H=triton.next_power_of_2(hidden),
        APPEND=append is not None,
        num_warps=4 if wide_dep16 else _COMBINE_WARPS,
    )
    return out


class ErgoMxfp4Experts(OpWrapper):
    """`x` `[T, H]` BF16 or (MXFP8 data, linear UE8M0 scales), `topk_ids` `[T, top_k]` int32
    (global expert ids), `topk_weights` `[T, top_k]` fp32, and this rank's kernel-layout weights
    produce the partial routed sum `[T, H]` in `out_dtype`. With `append`, the result has
    `[2 T, H]` rows: the sums followed by `append`. If `append_stream` produces those rows,
    the op waits for it after computing the routed experts. With an exchange, each rank
    supplies its own tokens and receives the complete sum for those tokens."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        # `rank` picks the expert window. With `append`, the shared expert's rows ride behind
        # the sums, as an attention-TP step within the bound sends them; without it the call
        # returns the sums alone, as under attention DP. The output is bf16 in every cell.
        Cell(
            why="an attention-TP prefill chunk on one EP4 rank's 64 experts of 256",
            spec=dict(
                tokens=257,
                local=64,
                rank=1,
                append=True,
                hidden=8192,
                intermediate=4096,
                experts=256,
                top_k=8,
            ),
        ),
        Cell(
            why="one decode token under attention TP, on the last EP8 rank's 32 experts",
            spec=dict(
                tokens=1,
                local=32,
                rank=7,
                append=True,
                hidden=8192,
                intermediate=4096,
                experts=256,
                top_k=8,
            ),
        ),
        Cell(
            why="an attention-DP prefill chunk on one EP16 rank's 16 experts of 256",
            spec=dict(
                tokens=257,
                local=16,
                rank=0,
                append=False,
                hidden=8192,
                intermediate=4096,
                experts=256,
                top_k=8,
            ),
        ),
        Cell(
            why="TP16 prefill with linear MXFP8 activations and a partial tile",
            spec=dict(
                tokens=257,
                local=16,
                rank=15,
                append=True,
                hidden=8192,
                intermediate=4096,
                experts=256,
                top_k=8,
                prefill=True,
            ),
        ),
        Cell(
            why="an attention-DP decode step on the last EP16 rank: one row from each of the "
            "16 ranks",
            spec=dict(
                tokens=16,
                local=16,
                rank=15,
                append=False,
                hidden=8192,
                intermediate=4096,
                experts=256,
                top_k=8,
            ),
        ),
        Cell(
            why="one speculative decode block on TEP8 uses 8 route rows per MMA tile",
            spec=dict(
                tokens=9,
                hidden=8192,
                intermediate=4096,
                experts=256,
                local=32,
                top_k=8,
                rank=0,
                append=False,
                fused=True,
            ),
        ),
        Cell(
            why="TEP8 appends shared rows for the first batch above the collective limit",
            spec=dict(
                tokens=45,
                hidden=8192,
                intermediate=4096,
                experts=256,
                local=32,
                top_k=8,
                rank=2,
                append=True,
                fused=True,
            ),
        ),
        Cell(
            why="first balanced TEP8 batch uses 16-row tiles",
            spec=dict(
                tokens=45,
                hidden=8192,
                intermediate=4096,
                experts=256,
                local=64,
                top_k=8,
                rank=0,
                append=False,
                fused=True,
                balanced_rows=90,
            ),
        ),
        Cell(
            why="balanced TEP8 reaches the 90-row capacity",
            spec=dict(
                tokens=90,
                hidden=8192,
                intermediate=4096,
                experts=256,
                local=64,
                top_k=8,
                rank=0,
                append=False,
                fused=True,
                balanced_rows=90,
            ),
        ),
        Cell(
            why="balanced TEP8 at sixteen requests appends the shared rows",
            spec=dict(
                tokens=144,
                hidden=8192,
                intermediate=4096,
                experts=256,
                local=64,
                top_k=8,
                rank=0,
                append=True,
                fused=True,
                balanced_rows=144,
            ),
        ),
        Cell(
            why="a TP16 owner appends shared rows after nine speculative rows",
            spec=dict(
                tokens=9,
                hidden=8192,
                intermediate=4096,
                experts=256,
                local=16,
                top_k=8,
                rank=15,
                append=True,
                fused=True,
            ),
        ),
        Cell(
            why="a partial 16-row tile just above the small decode bucket on TEP8",
            spec=dict(
                tokens=65,
                hidden=8192,
                intermediate=4096,
                experts=256,
                local=32,
                top_k=8,
                rank=0,
                append=False,
                fused=True,
            ),
        ),
        # A TEP8 generation rank claims expert units dynamically for up to three verification
        # blocks (`short_rows`), over its own experts or its replica slots.
        Cell(
            why="one verification block claims units on a TEP8 generation rank's 32 experts",
            spec=dict(
                tokens=9,
                hidden=8192,
                intermediate=4096,
                experts=256,
                local=32,
                top_k=8,
                rank=5,
                append=False,
                fused=True,
                short_rows=27,
            ),
        ),
        Cell(
            why="two verification blocks claim units on a TEP8 generation rank's 32 experts",
            spec=dict(
                tokens=18,
                hidden=8192,
                intermediate=4096,
                experts=256,
                local=32,
                top_k=8,
                rank=3,
                append=False,
                fused=True,
                short_rows=27,
            ),
        ),
        Cell(
            why="three verification blocks fill the short launcher on a rank's 32 experts",
            spec=dict(
                tokens=27,
                hidden=8192,
                intermediate=4096,
                experts=256,
                local=32,
                top_k=8,
                rank=7,
                append=False,
                fused=True,
                short_rows=27,
            ),
        ),
        Cell(
            why="one verification block claims units over 48 online replica slots",
            spec=dict(
                tokens=9,
                hidden=8192,
                intermediate=4096,
                experts=256,
                local=48,
                top_k=8,
                rank=0,
                append=False,
                fused=True,
                short_rows=27,
            ),
        ),
        Cell(
            why="two verification blocks claim units over 48 online replica slots",
            spec=dict(
                tokens=18,
                hidden=8192,
                intermediate=4096,
                experts=256,
                local=48,
                top_k=8,
                rank=0,
                append=False,
                fused=True,
                short_rows=27,
            ),
        ),
        Cell(
            why="three verification blocks claim units over 48 online replica slots",
            spec=dict(
                tokens=27,
                hidden=8192,
                intermediate=4096,
                experts=256,
                local=48,
                top_k=8,
                rank=0,
                append=False,
                fused=True,
                short_rows=27,
            ),
        ),
        Cell(
            why="three verification blocks claim units over 64 static replica slots",
            spec=dict(
                tokens=27,
                hidden=8192,
                intermediate=4096,
                experts=256,
                local=64,
                top_k=8,
                rank=0,
                append=False,
                fused=True,
                short_rows=27,
            ),
        ),
        # A TEP16 decode rank claims expert units for one verification block, over its own
        # experts or its static replica slots.
        Cell(
            why="one TEP16 verification block claims units on a rank's 16 experts",
            spec=dict(
                tokens=9,
                hidden=8192,
                intermediate=4096,
                experts=256,
                local=16,
                top_k=8,
                rank=6,
                append=False,
                fused=True,
                short_rows=9,
            ),
        ),
        Cell(
            why="one TEP16 verification block claims units over 32 static replica slots",
            spec=dict(
                tokens=9,
                hidden=8192,
                intermediate=4096,
                experts=256,
                local=32,
                top_k=8,
                rank=0,
                append=False,
                fused=True,
                short_rows=9,
            ),
        ),
        Cell(
            why="a single-row TEP16 step keeps the fixed unit assignment on the short launcher",
            spec=dict(
                tokens=1,
                hidden=8192,
                intermediate=4096,
                experts=256,
                local=16,
                top_k=8,
                rank=13,
                append=False,
                fused=True,
                short_rows=9,
            ),
        ),
        Cell(
            why="three local experts keep a short launch on the fixed unit assignment",
            spec=dict(
                tokens=9,
                hidden=8192,
                intermediate=4096,
                experts=256,
                local=48,
                top_k=8,
                rank=0,
                append=False,
                fused=True,
                short_rows=27,
                local_routes=(1, 0, 0),
            ),
        ),
        # The native DEP8 context exchange: rank r of eight sends `exchange_rows[r]` rows.
        # Skewed routes give every route to the experts of ranks 2 and 3 and none to the others.
        Cell(
            why="every DEP8 context rank sends a full step, all of it to two ranks' experts",
            spec=dict(
                exchange_rows=(8192,) * 8,
                routes="skewed",
                hidden=8192,
                intermediate=4096,
                experts=256,
                local=32,
                top_k=8,
                append=False,
            ),
        ),
        Cell(
            why="every DEP8 context rank sends a full step over all experts",
            spec=dict(
                exchange_rows=(8192,) * 8,
                routes="uniform",
                hidden=8192,
                intermediate=4096,
                experts=256,
                local=32,
                top_k=8,
                append=False,
            ),
        ),
        Cell(
            why="uneven DEP8 context ranks: partial M blocks and an idle rank's one dummy row",
            spec=dict(
                exchange_rows=(8192, 8192, 6000, 8192, 1, 8192, 4097, 8192),
                routes="skewed",
                hidden=8192,
                intermediate=4096,
                experts=256,
                local=32,
                top_k=8,
                append=False,
            ),
        ),
        Cell(
            why="uneven DEP8 context ranks over all experts: a partial last M block per expert",
            spec=dict(
                exchange_rows=(8192, 8192, 6000, 8192, 1, 8192, 4097, 8192),
                routes="uniform",
                hidden=8192,
                intermediate=4096,
                experts=256,
                local=32,
                top_k=8,
                append=False,
            ),
        ),
    )

    note = """
    The kernel requantizes FC1's activation to MXFP8 before FC2, which `reference` does not
    model: measured on the checkpoint's layer 1, a route's output is 1.4% (relative L2) from
    the fp32 product of the dequantized weights, cosine 0.9997 or better.

    Rows of the kernel's output that no local route maps to are not initialized. The combine
    reads a row only through a route that maps to it, since a NaN there would survive a zero
    weight.

    A row count decides which GEMM tile the kernel picks and how much of it is padding: 64
    rows an expert fill half of a 128-row tile. A ModelCore therefore calls this with as many
    tokens at once as its memory allows, not in small slices.

    `scale_ones` is `[local_num_experts]` fp32 ones: the kernel's three output-scale operands,
    which MXFP4 weights with MXFP8 activations leave at 1.

    `enable_pdl` is whether the quantize and the MoE kernel launch with programmatic dependent
    launch: the `TRTLLM_ENABLE_PDL` switch, which a ModelCore reads once at load.

    The cells with `exchange_rows` run on eight ranks over two GB300 trays. No CI stage launches
    one process per rank across trays, so `ops/moe/_ergo_packed_norm_context_experts_rank_job.py`
    runs them by hand under srun. The single-GPU test runs the other cells.
    """

    def __call__(
        self,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        fc1_w: torch.Tensor,
        fc1_s: torch.Tensor,
        fc2_w: torch.Tensor,
        fc2_s: torch.Tensor,
        scale_ones: torch.Tensor,
        expert_norm_scale: torch.Tensor,
        num_experts: int,
        top_k: int,
        intermediate_size: int,
        local_expert_offset: int,
        local_num_experts: int,
        eps: float,
        out_dtype: torch.dtype,
        append: torch.Tensor | None,
        enable_pdl: bool,
        *,
        decode_plan: DecodeExpertPlan | None = None,
        dep16_verify: bool = False,
        exchange: NVLinkOneSided | ContextExperts | None = None,
        exchange_rows: list[int] | None = None,
        append_stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        import flashinfer

        data, scales = (
            x
            if isinstance(x, tuple)
            else flashinfer.mxfp8_quantize(x, False, enable_pdl=enable_pdl)
        )
        if isinstance(exchange, ContextExperts):
            # The residual join places both local tensors directly in the exchange.
            tokens = data.shape[0]
            if isinstance(exchange, DecodeExperts):
                if (
                    not dep16_verify
                    or exchange_rows is not None
                    or decode_plan is not None
                    or not exchange.owns_inputs(data, scales, topk_ids, topk_weights)
                ):
                    raise ValueError(
                        "DEP16 verification requires the native activation and route slots"
                    )
            else:
                exchange.ids[:tokens].copy_(topk_ids)
                exchange.weights[:tokens].copy_(topk_weights)
            return exchange.launch(
                exchange.peer_buffers,
                exchange.ep_rank,
                fc1_w,
                fc1_s,
                fc2_w,
                fc2_s,
                expert_norm_scale,
                tokens,
                eps,
                exchange.timeout.timeout_ns // 1_000_000_000,
            )
        if exchange is not None:
            # Source-major slots keep the gathered shape. The receiver skips unaddressed rows
            # because the transport fills their expert IDs with -1.
            tokens = data.shape[0]
            data, received_scales, topk_ids, received_weights = exchange.dispatch(
                data,
                scales.view(tokens, data.shape[1] // 32),
                topk_ids,
                topk_weights,
                exchange_rows if exchange_rows is not None else [tokens] * exchange.ep_size,
            )
            assert received_scales is not None and received_weights is not None
            scales, topk_weights = received_scales.view(-1), received_weights
        num_tokens, hidden = data.shape
        if decode_plan is not None and 0 < num_tokens <= 144:
            rows, expanded_to_permuted = decode_plan.routed_rows(
                data,
                scales,
                topk_ids,
                fc1_w,
                fc1_s,
                fc2_w,
                fc2_s,
                local_expert_offset,
            )
        else:
            token_tile = None
            if dep16_verify:
                token_tile = _dep16_tile(num_tokens)
            elif decode_plan is not None and decode_plan.prefill and num_tokens >= 256:
                token_tile = _prefill_tile(num_tokens, top_k, num_experts)
            rows, expanded_to_permuted = routed_rows(
                data,
                scales,
                topk_ids,
                topk_weights,
                fc1_w,
                fc1_s,
                fc2_w,
                fc2_s,
                scale_ones,
                num_experts=num_experts,
                top_k=top_k,
                intermediate_size=intermediate_size,
                local_expert_offset=local_expert_offset,
                local_num_experts=local_num_experts,
                enable_pdl=enable_pdl,
                token_tile=token_tile,
            )
        # The shared rows are first read when the combine appends them.
        if append_stream is not None:
            torch.cuda.current_stream(data.device).wait_stream(append_stream)
        # `expanded_to_permuted[t * top_k + j]` is the row of `rows` that holds token t's j-th
        # route, or -1 when that expert is not this rank's.
        # The fence protocol exposes its local BF16 input after dispatch. Combine consumes
        # this view on the same stream before the next round reuses the workspace.
        output = None
        if exchange_rows is not None and exchange is not None and exchange.payload_in_workspace:
            output = exchange.get_combine_payload_tensor_in_workspace(
                max(exchange_rows), hidden, out_dtype
            )
        partials = combine_routes(
            rows,
            expanded_to_permuted,
            topk_ids,
            topk_weights,
            expert_norm_scale,
            eps,
            num_tokens=num_tokens,
            hidden=hidden,
            local_expert_offset=local_expert_offset,
            out_dtype=out_dtype,
            append=append,
            out=output,
            wide_dep16=dep16_verify and exchange is not None and _dep16_tile(num_tokens) == 128,
        )
        # Combine widens BF16 owner sums to FP32 and rounds their pairwise sum to BF16.
        return exchange.combine(partials) if exchange is not None else partials

    def reference(
        self,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        fc1_w: torch.Tensor,
        fc1_s: torch.Tensor,
        fc2_w: torch.Tensor,
        fc2_s: torch.Tensor,
        scale_ones: torch.Tensor,
        expert_norm_scale: torch.Tensor,
        num_experts: int,
        top_k: int,
        intermediate_size: int,
        local_expert_offset: int,
        local_num_experts: int,
        eps: float,
        out_dtype: torch.dtype,
        append: torch.Tensor | None,
        enable_pdl: bool,
        *,
        decode_plan: DecodeExpertPlan | None = None,
        dep16_verify: bool = False,
        exchange: NVLinkOneSided | ContextExperts | None = None,
        exchange_rows: list[int] | None = None,
        append_stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        """fp32 products of the dequantized weights on the MXFP8-rounded input, rounded to
        `out_dtype`, with `append`'s rows behind them.

        Takes `fc1_w`, `fc1_s`, `fc2_w`, `fc2_s` in the **checkpoint** layout (before
        `kernel_weights` / `kernel_scales`), which is what the dequantization reads; the test
        passes the kernel-layout copies to `__call__`. `scale_ones`, `num_experts`,
        `intermediate_size` and `enable_pdl` are not read.

        With an exchange, the default PyTorch process group must follow EP rank order.
        The reference gathers inputs and reduces partial sums with PyTorch collectives.
        """
        x_q, x_sf = x if isinstance(x, tuple) else mxfp8_quantize.reference(x, False, 32)
        local_tokens = x_q.shape[0]
        width = max(exchange_rows) if exchange_rows is not None else local_tokens
        if exchange is not None:
            ranks = exchange.ep_size
            assert dist.get_world_size() == ranks and dist.get_rank() == exchange.ep_rank

            def gather(t: torch.Tensor) -> torch.Tensor:
                if local_tokens < width:
                    padded = t.new_zeros((width, *t.shape[1:]))
                    padded[:local_tokens].copy_(t)
                    t = padded
                out = t.new_empty((ranks * width, *t.shape[1:]))
                dist.all_gather_into_tensor(out.view(torch.uint8), t.view(torch.uint8))
                return out

            x_q, x_sf = gather(x_q), gather(x_sf.view(local_tokens, x_q.shape[1] // 32))
            topk_ids, topk_weights = gather(topk_ids), gather(topk_weights)
        num_tokens, hidden = x_q.shape
        sf = x_sf.reshape(num_tokens, -1)[:, : hidden // 32].view(torch.uint8).float()
        x_dq = (
            x_q.float().reshape(num_tokens, hidden // 32, 32) * torch.exp2(sf - 127.0).unsqueeze(-1)
        ).reshape(num_tokens, hidden)
        out = torch.zeros(num_tokens, hidden, dtype=torch.float32, device=x_q.device)
        ids = topk_ids.long()
        with true_fp32_matmul():
            for e in torch.unique(ids).tolist():
                local = e - local_expert_offset
                if not 0 <= local < local_num_experts:
                    continue
                t, j = (ids == e).nonzero(as_tuple=True)
                w1 = dequantize_mxfp4(fc1_w[local], fc1_s[local])
                w2 = dequantize_mxfp4(fc2_w[local], fc2_s[local])
                y = torch.relu(x_dq[t] @ w1.t()).square() @ w2.t()
                y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
                y = y * expert_norm_scale[local].float() * topk_weights[t, j, None].float()
                out.index_add_(0, t, y)
        out = out.to(out_dtype)
        if exchange is not None:
            reduced = torch.empty((width, hidden), device=out.device, dtype=torch.float32)
            dist.reduce_scatter_tensor(reduced, out.float())
            return reduced[:local_tokens].to(out_dtype)
        if append_stream is not None:
            torch.cuda.current_stream(out.device).wait_stream(append_stream)
        return out if append is None else torch.cat([out, append], 0)

    def is_valid(
        self,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        fc1_w: torch.Tensor,
        fc1_s: torch.Tensor,
        fc2_w: torch.Tensor,
        fc2_s: torch.Tensor,
        scale_ones: torch.Tensor,
        expert_norm_scale: torch.Tensor,
        num_experts: int,
        top_k: int,
        intermediate_size: int,
        local_expert_offset: int,
        local_num_experts: int,
        eps: float,
        out_dtype: torch.dtype,
        append: torch.Tensor | None,
        enable_pdl: bool,
        *,
        decode_plan: DecodeExpertPlan | None = None,
        dep16_verify: bool = False,
        exchange: NVLinkOneSided | ContextExperts | None = None,
        exchange_rows: list[int] | None = None,
        append_stream: torch.cuda.Stream | None = None,
    ) -> None:
        if exchange_rows is not None:
            assert exchange is not None and isinstance(x, tuple)
        if isinstance(exchange, ContextExperts):
            assert isinstance(x, tuple)
            if isinstance(exchange, DecodeExperts):
                assert dep16_verify and exchange_rows is None
                assert exchange.owns_inputs(*x, topk_ids, topk_weights)
            else:
                assert x[0].data_ptr() == exchange.data.data_ptr()
                assert x[1].data_ptr() == exchange.scales.data_ptr()
        if isinstance(x, tuple):
            x, scales = x
            assert x.dtype == torch.float8_e4m3fn and x.ndim == 2 and x.shape[1] % 32 == 0
            assert x.is_contiguous() and scales.is_contiguous() and scales.dtype == torch.uint8
            assert scales.shape == (x.numel() // 32,) and scales.device == x.device
            if exchange is not None:
                assert x.data_ptr() % 16 == 0 and scales.data_ptr() % 16 == 0
            if decode_plan is not None:
                assert x.data_ptr() % 16 == 0 and scales.data_ptr() % 4 == 0, (
                    "the decode plan copies 16 activation bytes and four scale bytes at a time"
                )
        else:
            assert x.dtype == torch.bfloat16, "unquantized expert input must be bf16"
        assert x.ndim == 2
        tokens, hidden = x.shape
        if isinstance(exchange, ContextExperts):
            if not isinstance(exchange, DecodeExperts):
                assert not dep16_verify
                assert exchange_rows is not None and len(exchange_rows) == exchange.ep_size
                assert (
                    0 < min(exchange_rows) <= max(exchange_rows) <= exchange.max_num_tokens_per_rank
                )
                assert tokens == exchange_rows[exchange.ep_rank]
            assert exchange.ep_rank * local_num_experts == local_expert_offset
            assert (hidden, intermediate_size, top_k, local_num_experts, num_experts) == (
                8192,
                4096,
                8,
                256 // exchange.ep_size + exchange.replicas,
                256,
            )
            assert enable_pdl and out_dtype == torch.bfloat16 and append is None and eps > 0
            assert decode_plan is None
            assert topk_ids.device == topk_weights.device == x.device
            assert all(
                t.device == x.device and t.is_contiguous() and t.data_ptr() % 128 == 0
                for t in (fc1_w, fc1_s, fc2_w, fc2_s, expert_norm_scale)
            )
        elif exchange is not None:
            assert enable_pdl and out_dtype == torch.bfloat16 and append is None
            workspace = exchange.workspace
            assert (
                isinstance(workspace, torch.Tensor) and workspace.device == x.device and x.is_cuda
            )
            assert topk_ids.device == topk_weights.device == x.device
            if exchange_rows is None:
                assert (
                    dep16_verify
                    and exchange.ep_size in (16, 32)
                    and exchange.ep_size * local_num_experts == num_experts
                    and exchange.max_num_tokens_per_rank >= tokens
                    and exchange.sentinel_max_tokens >= tokens
                )
            else:
                assert not dep16_verify and decode_plan is None
                assert exchange.ep_size == len(exchange_rows) == 8
                assert exchange_rows[exchange.ep_rank] == tokens and min(exchange_rows) >= 0
                assert 0 < max(exchange_rows) <= exchange.max_num_tokens_per_rank
                assert (hidden, intermediate_size, top_k, local_num_experts) == (8192, 4096, 8, 32)
            assert (exchange.num_experts, exchange.top_k) == (num_experts, top_k)
            assert not exchange.use_low_precision_combine
            assert exchange_rows is not None or not exchange.payload_in_workspace
            assert all(t.data_ptr() % 16 == 0 for t in (topk_ids, topk_weights))
            assert exchange.ep_rank * local_num_experts == local_expert_offset
        if dep16_verify and not isinstance(exchange, DecodeExperts):
            assert decode_plan is not None and not decode_plan.prefill
            assert local_num_experts in (16, 8) and num_experts == 256 and append is None
            # A verification block holds nine rows of every DP rank: DEP16's or DEP32's.
            block = 9 * (num_experts // local_num_experts)
            rows = tokens if exchange is None else tokens * exchange.ep_size
            assert rows in range(block, DEP16_MAX_VERIFY_BATCH * block + 1, block)
        if append_stream is not None:
            assert append is not None and append.device == append_stream.device == x.device
        if decode_plan is not None:
            assert top_k == 8 and hidden == 8192 and intermediate_size == 4096
            assert decode_plan.local_experts == local_num_experts
            packed = (fc1_w, fc1_s, fc2_w, fc2_s)
            assert x.is_cuda and x.is_contiguous()
            assert all(t.is_contiguous() and t.data_ptr() % 32 == 0 for t in packed), (
                "the decode plan requires contiguous, 32-byte aligned weights and scales"
            )
            operands = (*packed, topk_ids, topk_weights, scale_ones, expert_norm_scale)
            assert all(t.device == x.device for t in operands), "all operands must share one device"
        assert topk_ids.dtype == (
            torch.int64 if isinstance(exchange, DecodeExperts) else torch.int32
        )
        assert topk_weights.dtype == torch.float32
        assert topk_ids.shape == topk_weights.shape == (tokens, top_k), (
            "the kernel reads top_k IDs and weights per token"
        )
        assert fc1_w.dtype == fc2_w.dtype == torch.uint8, "MXFP4 weights are packed uint8"
        assert fc1_w.shape == (local_num_experts, intermediate_size, hidden // 2), (
            "fc1_w is [E, I, H / 2]: ungated experts have I rows, not 2 I"
        )
        assert fc2_w.shape == (local_num_experts, hidden, intermediate_size // 2)
        assert fc1_s.shape == (local_num_experts, intermediate_size, hidden // 32)
        assert fc2_s.shape == (local_num_experts, hidden, intermediate_size // 32)
        assert fc1_s.dtype == torch.uint8 and fc2_s.dtype == torch.uint8, (
            "scales are kernel-layout uint8 (kernel_scales)"
        )
        assert expert_norm_scale.shape == (local_num_experts, hidden), (
            "expert_norm_scale is this rank's window of the per-expert scales"
        )
        assert scale_ones.shape == (local_num_experts,) and scale_ones.dtype == torch.float32
        assert expert_norm_scale.dtype == torch.float32 and expert_norm_scale.is_contiguous(), (
            "the combine reads the per-expert scales as contiguous fp32 rows"
        )
        assert topk_ids.is_contiguous() and topk_weights.is_contiguous(), (
            "the combine reads a token's routes as top_k consecutive values"
        )
        if append is not None:
            assert append.device == x.device
            assert append.shape == x.shape and append.dtype == out_dtype, (
                "append is [T, H] in the output dtype: it is copied behind the sums as is"
            )
            assert append.is_contiguous(), "append is a contiguous [T, H]"


ergo_mxfp4_experts = ErgoMxfp4Experts()
