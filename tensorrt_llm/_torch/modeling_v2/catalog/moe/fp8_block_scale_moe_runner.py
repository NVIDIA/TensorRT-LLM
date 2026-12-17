# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 block-scale mixture-of-experts layer via trtllm-gen: optional in-kernel
routing, permutation, grouped FC1 GEMM, FP8 requantization, clamped SwiGLU,
FP8 requantization, grouped FC2 GEMM, and routing-weighted combine."""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper

#: Block size along the scale axes: 1x128 for activations, 128x128 for weights.
BLOCK = 128

#: Largest finite float8_e4m3fn magnitude.
E4M3_MAX = 448.0

#: Block amax floor in the kernel (`kDsActAmaxEpsilon` in trtllm-gen).
ACT_AMAX_FLOOR = 1.0e-10

#: `routing_method_type` constants matching `RoutingMethodType` in trtllm-gen.
ROUTING_DEFAULT = 0
ROUTING_RENORMALIZE = 1
ROUTING_DEEPSEEK_V3 = 2
ROUTING_RENORMALIZE_NAIVE = 4
ROUTING_MINIMAX2 = 5

_BIAS_READING_ROUTING = frozenset({ROUTING_DEEPSEEK_V3, ROUTING_MINIMAX2})


def dequantize_block_weight(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize one expert's `[R, C]` e4m3 codes with `[R/128, C/128]` fp32 block scales."""
    rows, cols = codes.shape
    blocks = codes.float().reshape(rows // BLOCK, BLOCK, cols // BLOCK, BLOCK)
    return (blocks * scales.float().reshape(rows // BLOCK, 1, cols // BLOCK, 1)).reshape(rows, cols)


def requantize_1x128(x: torch.Tensor) -> torch.Tensor:
    """1x128 plain-scale e4m3 round trip applied to activations and FC1 intermediates."""
    shape = x.shape
    blocks = x.reshape(*shape[:-1], shape[-1] // BLOCK, BLOCK)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=ACT_AMAX_FLOOR)
    scale = amax / torch.full_like(amax, E4M3_MAX)
    codes = (blocks / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return (codes.float() * scale).reshape(shape)


def route_deepseek_v3(
    routing_logits: torch.Tensor,
    routing_bias: torch.Tensor,
    top_k: int,
    routed_scaling_factor: Optional[float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ungrouped DeepSeek-V3 routing: `(ids [T, top_k] int64, weights [T, top_k] bf16)`."""
    score = 0.5 * torch.tanh(0.5 * routing_logits.float()) + 0.5
    bias = routing_bias.float()
    choice = score + bias
    ids = torch.sort(choice, dim=-1, descending=True, stable=True).indices[:, :top_k]
    picked = choice.gather(1, ids) - bias[ids]
    scale = 1.0 if routed_scaling_factor is None else routed_scaling_factor
    weights = picked * scale / picked.sum(dim=-1, keepdim=True)
    return ids, weights.to(torch.bfloat16)


class Fp8BlockScaleMoeRunner(OpWrapper):
    """FP8 block-scale MoE over 1x128-quantized e4m3 activations and 128x128-block weights.

    Supports both pre-routed (`topk_ids`, `topk_weights`, `routing_logits=None`) and
    in-kernel DeepSeek-V3 / Renormalize routing. Per token `t` and selected slot `j`,
    for local expert `e = ids[t, j] - local_expert_offset` inside `[0, local_num_experts)`:

        up, gate = requant(A[t] @ W1[e].T).split(I)      # FC1 rows are [up ; gate]
        gate, up = min(gate, L), clamp(up, -L, L)        # when gemm1_clamp_limit is set
        y        = bf16(requant(silu(gate) * up) @ W2[e].T)
        out[t]  += weights[t, j] * y

    Returns a fresh `[T, H]` bfloat16 tensor, or an empty `[0]` bfloat16 tensor when
    `output` is provided (result written in place to `output`).

    Fusion boundary: optional routing, token permutation, FC1 GEMM, intermediate
    requantization, optional SwiGLU clamp, FC2 GEMM, and weighted combine. Input
    quantization (`fp8_quantize_1x128`), shared experts, and cross-rank reductions are
    the caller's responsibility.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode single token, pre-routed over all local experts",
            spec=dict(
                tokens=1,
                hidden=512,
                inter=256,
                num_experts=32,
                top_k=4,
                local_expert_offset=0,
                local_num_experts=32,
                routed=False,
                clamp=None,
            ),
        ),
        Cell(
            why="square activation scale boundary (T == H/128): transposed scales have identical shape",
            spec=dict(
                tokens=4,
                hidden=512,
                inter=256,
                num_experts=32,
                top_k=4,
                local_expert_offset=0,
                local_num_experts=32,
                routed=False,
                clamp=None,
            ),
        ),
        Cell(
            why="EP expert window at non-zero offset with clamped SwiGLU",
            spec=dict(
                tokens=64,
                hidden=512,
                inter=256,
                num_experts=64,
                top_k=6,
                local_expert_offset=16,
                local_num_experts=16,
                routed=False,
                clamp=7.0,
            ),
        ),
        Cell(
            why="prefill batch across multi-token tiles",
            spec=dict(
                tokens=2048,
                hidden=512,
                inter=256,
                num_experts=32,
                top_k=4,
                local_expert_offset=0,
                local_num_experts=32,
                routed=False,
                clamp=None,
            ),
        ),
        Cell(
            why="in-kernel DeepSeek-V3 routing from logits and bias with scaling factor",
            spec=dict(
                tokens=37,
                hidden=512,
                inter=256,
                num_experts=64,
                top_k=6,
                local_expert_offset=0,
                local_num_experts=64,
                routed=True,
                clamp=10.0,
            ),
        ),
    )

    note = """
    Preconditions enforced by the op: `hidden_states` `[T, H]` float8_e4m3fn,
    `hidden_states_scale` `[H/128, T]` float32 (K-block-major, as returned by
    `fp8_quantize_1x128` on SM100/SM103); `gemm1_weights` `[E, 2I, H]` float8_e4m3fn
    with `[up ; gate]` row order (`[w3 ; w1]`); `gemm2_weights` `[E, H, I]`
    float8_e4m3fn; `gemm1_weights_scale` `[E, 2I/128, H/128]` float32;
    `gemm2_weights_scale` `[E, H/128, I/128]` float32; H and I multiples of 128;
    `0 < top_k < num_experts` and `top_k <= 32`.

    Silent hazards guarded in `is_valid`:
    - any non-contiguous tensor (kernels read raw data pointers as dense)
    - `act_type != 0` (the Python runner forces SwiGLU)
    - `routing_logits` or `routing_bias` passed alongside `topk_ids` (ignored)
    - `routing_bias` with a routing method other than DeepSeek-V3 or MiniMax-2
    - DeepSeek-V3 routing without `routing_bias` (unconditional read in kernel)
    - `local_expert_offset` outside `[0, num_experts)`

    Note: the registered fake returns `[T, 2H]` (upstream shape assumes packed fp4);
    eager execution is unaffected.
    """

    def __call__(
        self,
        routing_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        num_experts: int,
        top_k: int,
        num_fused_shared_experts: Optional[int],
        n_group: Optional[int],
        topk_group: Optional[int],
        intermediate_size: int,
        local_expert_offset: int,
        local_num_experts: int,
        routed_scaling_factor: Optional[float],
        routing_method_type: int,
        topk_weights: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        act_type: int = 0,
        gemm1_clamp_limit: Optional[float] = None,
        output: Optional[torch.Tensor] = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
    ) -> torch.Tensor:
        return torch.ops.trtllm.fp8_block_scale_moe_runner(
            routing_logits,
            routing_bias,
            hidden_states,
            hidden_states_scale,
            gemm1_weights,
            gemm1_weights_scale,
            gemm2_weights,
            gemm2_weights_scale,
            num_experts,
            top_k,
            num_fused_shared_experts,
            n_group,
            topk_group,
            intermediate_size,
            local_expert_offset,
            local_num_experts,
            routed_scaling_factor,
            routing_method_type,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            act_type=act_type,
            gemm1_clamp_limit=gemm1_clamp_limit,
            output=output,
            tune_max_num_tokens=tune_max_num_tokens,
            use_dp=use_dp,
        )

    def reference(
        self,
        routing_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        num_experts: int,
        top_k: int,
        num_fused_shared_experts: Optional[int],
        n_group: Optional[int],
        topk_group: Optional[int],
        intermediate_size: int,
        local_expert_offset: int,
        local_num_experts: int,
        routed_scaling_factor: Optional[float],
        routing_method_type: int,
        topk_weights: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        act_type: int = 0,
        gemm1_clamp_limit: Optional[float] = None,
        output: Optional[torch.Tensor] = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
    ) -> torch.Tensor:
        """Plain-torch reference over identical operands with 1x128 intermediate requantization.

        Supports pre-routed (`topk_ids`/`topk_weights`) and ungrouped DeepSeek-V3 logits
        routing. Callers should wrap calls in `true_fp32_matmul()`.
        """
        assert not num_fused_shared_experts, "reference does not model fused shared experts"
        if topk_ids is None:
            assert routing_logits is not None and routing_bias is not None
            assert routing_method_type == ROUTING_DEEPSEEK_V3 and (n_group or 1) <= 1, (
                "reference routes ungrouped DeepSeek-V3 only when routing from logits"
            )
            ids, weights = route_deepseek_v3(
                routing_logits, routing_bias, top_k, routed_scaling_factor
            )
        else:
            assert topk_weights is not None
            ids, weights = topk_ids.long(), topk_weights.to(torch.bfloat16)
        weights = weights.float()

        num_tokens, hidden = hidden_states.shape
        nb = hidden // BLOCK
        act_in = (
            hidden_states.float().reshape(num_tokens, nb, BLOCK)
            * hidden_states_scale.float().t().reshape(num_tokens, nb, 1)
        ).reshape(num_tokens, hidden)
        out = torch.zeros(num_tokens, hidden, dtype=torch.float32, device=hidden_states.device)
        local = ids - local_expert_offset
        live = local[(local >= 0) & (local < local_num_experts)]
        inter = intermediate_size
        for e in torch.unique(live).tolist():
            tok, slot = (local == e).nonzero(as_tuple=True)
            w1 = dequantize_block_weight(gemm1_weights[e], gemm1_weights_scale[e])
            h1 = requantize_1x128(act_in[tok] @ w1.t())
            up, gate = h1[:, :inter], h1[:, inter:]
            if gemm1_clamp_limit is not None:
                gate = gate.clamp(max=gemm1_clamp_limit)
                up = up.clamp(-gemm1_clamp_limit, gemm1_clamp_limit)
            act = requantize_1x128(gate / (1.0 + torch.exp(-gate)) * up)
            w2 = dequantize_block_weight(gemm2_weights[e], gemm2_weights_scale[e])
            y = (act @ w2.t()).to(torch.bfloat16).float()
            out.index_add_(0, tok, y * weights[tok, slot].unsqueeze(1))
        return out.to(torch.bfloat16)

    def is_valid(
        self,
        routing_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        num_experts: int,
        top_k: int,
        num_fused_shared_experts: Optional[int],
        n_group: Optional[int],
        topk_group: Optional[int],
        intermediate_size: int,
        local_expert_offset: int,
        local_num_experts: int,
        routed_scaling_factor: Optional[float],
        routing_method_type: int,
        topk_weights: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        act_type: int = 0,
        gemm1_clamp_limit: Optional[float] = None,
        output: Optional[torch.Tensor] = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
    ) -> None:
        for name, tensor in (
            ("routing_logits", routing_logits),
            ("routing_bias", routing_bias),
            ("hidden_states", hidden_states),
            ("hidden_states_scale", hidden_states_scale),
            ("gemm1_weights", gemm1_weights),
            ("gemm1_weights_scale", gemm1_weights_scale),
            ("gemm2_weights", gemm2_weights),
            ("gemm2_weights_scale", gemm2_weights_scale),
            ("topk_weights", topk_weights),
            ("topk_ids", topk_ids),
            ("output", output),
        ):
            if tensor is not None:
                assert tensor.is_contiguous(), (
                    f"{name} must be contiguous; a strided view is read as dense "
                    "and silently produces wrong results"
                )
        assert act_type == 0, (
            f"act_type={act_type} is silently ignored -- this op always computes SwiGLU"
        )
        if topk_ids is not None:
            assert routing_logits is None and routing_bias is None, (
                "routing_logits and routing_bias are ignored when topk_ids/topk_weights are given"
            )
        else:
            if routing_method_type == ROUTING_DEEPSEEK_V3:
                assert routing_bias is not None, (
                    "DeepSeek-V3 routing from logits reads routing_bias without a null check"
                )
            if routing_bias is not None:
                assert routing_method_type in _BIAS_READING_ROUTING, (
                    f"routing_method_type={routing_method_type} ignores routing_bias"
                )
        assert 0 <= local_expert_offset < num_experts, (
            f"local_expert_offset={local_expert_offset} is outside [0, num_experts={num_experts})"
        )


fp8_block_scale_moe_runner = Fp8BlockScaleMoeRunner()
