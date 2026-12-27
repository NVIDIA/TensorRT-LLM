# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pre-routed NVFP4 Relu2 experts over the public TRT-LLM Blackwell CuTe DSL ops.

Macro: ``moe_sort`` -> gathered FC1/Relu2/requantization -> FC2/weighted finalize.
The shared catalog's fused NVFP4 runner uses TRTLLM-Gen. The existing Qwen CuTe
DSL macro adds renormalizing routing and SwiGLU, while Ultra supplies sigmoid
top-k routing and a non-gated FC1. The public FC1 and FC2 calls provide the fused
GEMMs needed here; no fused public pre-routed CuTe DSL layer replaces this macro.
"""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
import tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops  # noqa: F401
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
    dequantize_nvfp4,
    quantize_nvfp4,
)
from tensorrt_llm._torch.utils import ActivationType


def _unswizzle(buf: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    return (
        buf.view(torch.uint8)
        .reshape(rows // 128, cols // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(rows, cols)
        .view(torch.float8_e4m3fn)
    )


def _decode(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    data = packed.view(torch.uint8)
    codes = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)
    return dequantize_nvfp4(codes, scales)


class CuteDslNvfp4MoeRelu2(OpWrapper):
    """One rank's pre-routed expert contribution, returned as ``[T, H]`` BF16.

    ``hidden_states`` is packed NVFP4 ``[T, H/2]``, with LINEAR e4m3 block scales
    ``hidden_states_scale [T, H/16]`` or its flat view. Both uint8 storage and torch's packed FP4
    dtype are accepted. ``topk_ids [T, top_k]`` contains int32 global expert IDs.
    A padding row contains only -1 and contributes zero on every rank.
    ``topk_weights`` has the same shape and is consumed in FP32 for the
    weighted combine, as on the native CuTe DSL path.

    ``fc1_w [E, I, H/2]`` and ``fc2_w [E, H, I/2]`` are checkpoint row order:
    no 32-row shuffle and no gate/up interleave. Their uint8 block scales have
    the matching shape with K/16 columns, 128x4-swizzled separately per expert.
    ``fc1_alpha [E]`` is ``up_input_scale * up_weight_scale_2[e]`` and
    ``fc2_alpha [E]`` is ``down_input_scale * down_weight_scale_2[e]``, FP32.
    ``fc2_global_scale`` is the one-element FP32 ``1/down_input_scale`` shared
    by the layer's experts. The input scales are layer-wide checkpoint values.

    Only ``[local_expert_offset, offset + local_num_experts)`` contributes.
    The caller owns ADP token all-gather and the resulting EP reduce-scatter.
    If supplied, ``out`` is the caller's zeroed BF16 ``[T, H]`` slice, aligned to
    16 bytes. FC2 accumulates directly into that slice and returns it.
    All tensors are dense, contiguous and resident on the current CUDA device.
    """

    ARCHS: frozenset[Arch] = frozenset({Arch.SM_100})
    CELLS = (
        Cell(why="Ultra decode, first EP4 window", spec=dict(tokens=1, offset=0)),
        Cell(
            why="MTP5 graph rows, last EP4 window, flat activation scales",
            spec=dict(tokens=240, offset=384, flat_scales=True),
        ),
        Cell(
            why="Ultra prefill chunk, first EP4 window",
            spec=dict(tokens=8192, offset=0, large=True),
        ),
    )
    note = """
    Macro constituents are public torch.ops.trtllm operators, with CuTe DSL
    grouped GEMMs from _torch/custom_ops/cute_dsl_custom_ops.py. The FC1 runner
    accepts SM100/103 and ActivationType.Relu2 (8), distinct from TRTLLM-Gen's
    local Relu2 encoding (1). Tile size is 128; each expert has 5120 FC1 rows,
    a 2048-wide input/output, and 16-element NVFP4 scaling blocks. The sort has
    512 global experts, top-22, and one contiguous 128-expert EP4 window.

    Without an output slice, the op allocates a zeroed output. With a slice,
    the caller clears it before each invocation, including on graph replay.
    The FC2 atomic reduction order is not fixed.
    The macro holds no state, performs no host synchronization and uses only
    shape-derived Python choices. On SM100 the certified cells have relative
    L2 error 0.00430–0.00497 and cosine similarity at least 0.9999877 against
    the FP32 reference. Wrong FC1 alpha and row order have relative L2 errors
    0.749 and 1.251, respectively, outside the 0.0078125 comparison budget.

    Largest caller chunk is 8192 rows: T*top_k=180224 fits int32; tile padding
    is at most (128 + (T*22-128)//128)*128=196480 rows, also below 2^31. FC1 and
    FC2 workspaces remain below the 2^31 element and byte offset boundaries at
    this geometry. A wrong row shuffle or FC1 alpha changes the mathematical
    input and is tested against the correctly prepared reference.
    """

    def __call__(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        fc1_w: torch.Tensor,
        fc1_s: torch.Tensor,
        fc1_alpha: torch.Tensor,
        fc2_w: torch.Tensor,
        fc2_s: torch.Tensor,
        fc2_alpha: torch.Tensor,
        fc2_global_scale: torch.Tensor,
        *,
        num_experts: int = 512,
        top_k: int = 22,
        local_expert_offset: int = 0,
        local_num_experts: int = 128,
        tile_size: int = 128,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weights = topk_weights.float()
        tile_expert, tile_limit, _, permuted, _, live = torch.ops.trtllm.moe_sort(
            token_selected_experts=topk_ids.to(torch.int32),
            token_final_scales=weights,
            num_experts=num_experts,
            top_k=top_k,
            local_expert_offset=local_expert_offset,
            local_num_experts=local_num_experts,
            tile_tokens_dim=tile_size,
        )
        intermediate, intermediate_scale = (
            torch.ops.trtllm.cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_blackwell(
                hidden_states.view(torch.float4_e2m1fn_x2),
                fc1_w.view(torch.float4_e2m1fn_x2),
                hidden_states_scale.view(torch.uint8).reshape(hidden_states.shape[0], -1),
                fc1_s.view(torch.uint8),
                fc1_alpha,
                tile_expert,
                tile_limit,
                permuted,
                live,
                fc2_global_scale,
                num_experts,
                top_k,
                local_num_experts,
                local_expert_offset,
                tile_size,
                activation_type=int(ActivationType.Relu2),
            )
        )
        if out is None:
            out = hidden_states.new_zeros((weights.shape[0], fc2_w.shape[1]), dtype=torch.bfloat16)
        torch.ops.trtllm.cute_dsl_nvfp4_grouped_gemm_finalize_inplace_blackwell(
            intermediate,
            fc2_w.view(torch.float4_e2m1fn_x2),
            intermediate_scale,
            fc2_s.view(torch.uint8),
            fc2_alpha,
            out,
            tile_expert,
            tile_limit,
            permuted,
            live,
            weights,
            num_experts,
            top_k,
            local_num_experts,
            local_expert_offset,
            tile_size,
            torch.bfloat16,
        )
        return out

    def reference(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        fc1_w: torch.Tensor,
        fc1_s: torch.Tensor,
        fc1_alpha: torch.Tensor,
        fc2_w: torch.Tensor,
        fc2_s: torch.Tensor,
        fc2_alpha: torch.Tensor,
        fc2_global_scale: torch.Tensor,
        *,
        num_experts: int = 512,
        top_k: int = 22,
        local_expert_offset: int = 0,
        local_num_experts: int = 128,
        tile_size: int = 128,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Plain FP32 matmuls, Relu2, NVFP4 requantization and local top-k sum.

        ``num_experts``, ``top_k`` and ``tile_size`` describe the kernel's
        execution; the tensor shapes already encode the reference's arithmetic.
        """
        tokens, packed_hidden = hidden_states.shape
        hidden = packed_hidden * 2
        intermediate = fc1_w.shape[1]
        x = _decode(
            hidden_states,
            hidden_states_scale.view(torch.float8_e4m3fn).reshape(tokens, hidden // 16),
        )
        weights = topk_weights.float()
        result = torch.zeros(tokens, hidden, dtype=torch.float32, device=x.device)
        for expert in range(local_num_experts):
            token, slot = (topk_ids == local_expert_offset + expert).nonzero(as_tuple=True)
            if token.numel() == 0:
                continue
            up = _decode(fc1_w[expert], _unswizzle(fc1_s[expert], intermediate, hidden // 16))
            down = _decode(fc2_w[expert], _unswizzle(fc2_s[expert], hidden, intermediate // 16))
            fc1 = (x[token] @ up.t()) * fc1_alpha[expert]
            activation = quantize_nvfp4(fc1.relu().square(), fc2_global_scale.reshape(()))
            fc2 = (activation @ down.t()) * fc2_alpha[expert]
            result.index_add_(0, token, fc2 * weights[token, slot, None])
        return result.bfloat16() if out is None else out.copy_(result)

    def is_valid(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        fc1_w: torch.Tensor,
        fc1_s: torch.Tensor,
        fc1_alpha: torch.Tensor,
        fc2_w: torch.Tensor,
        fc2_s: torch.Tensor,
        fc2_alpha: torch.Tensor,
        fc2_global_scale: torch.Tensor,
        *,
        num_experts: int = 512,
        top_k: int = 22,
        local_expert_offset: int = 0,
        local_num_experts: int = 128,
        tile_size: int = 128,
        out: torch.Tensor | None = None,
    ) -> None:
        """Exclude dropped live routes and stale contributions from other chunks."""
        live = ((topk_ids >= 0) & (topk_ids < num_experts)).all(dim=1)
        padding = (topk_ids == -1).all(dim=1)
        if not (live | padding).all():
            raise ValueError("Each row must contain valid expert IDs or only -1")
        if out is not None:
            if (
                out.shape != (hidden_states.shape[0], fc2_w.shape[1])
                or out.device != hidden_states.device
                or out.dtype != torch.bfloat16
                or not out.is_contiguous()
                or out.data_ptr() % 16
            ):
                raise ValueError("Expected an aligned, contiguous BF16 output slice [T, H]")
            if torch.count_nonzero(out):
                raise ValueError("FC2 requires a zeroed output slice")


cute_dsl_nvfp4_moe_relu2 = CuteDslNvfp4MoeRelu2()
