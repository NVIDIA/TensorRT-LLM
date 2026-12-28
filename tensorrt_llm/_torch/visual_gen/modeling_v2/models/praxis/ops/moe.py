# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Sigmoid-routed mixture of experts with a shared expert: the boundary for per-SM MoE kernels.

:func:`pack_routed_experts` runs once after the weights load and lays the routed expert banks out
for the implementation that serves their device; :func:`moe_feed_forward` runs the layer with it.

Routing computes logits and sigmoid scores in float32. The float32 ``expert_bias`` affects top-k
selection only; it does not enter the mixture coefficients. The coefficients come from the selected
experts' un-biased sigmoid scores. They are normalized to sum to one and cast to the activation
dtype. The implementation then converts them to float32 and multiplies them by
``routed_scaling_factor``. Every implementation uses the expert IDs and coefficients returned by
:func:`route_sigmoid_topk`.

Implementations of the routed experts (:data:`MoEImpl`):

- ``"torch"``: the reference. It reads the checkpoint layout (gate|up ``[E, C, 2H]``, down
  ``[E, H, C]``) as is and loops over the experts, with a host sync per layer. It runs off CUDA, on
  banks that are not bf16, and on GPUs that no kernel below serves.
- ``"cutlass"``: TRT-LLM's CUTLASS fused MoE op on the SM120 family (:mod:`.moe_cutlass`).
- ``"trtllm_gen"``: TRT-LLM's trtllm-gen BF16 MoE runner on SM100 and SM103
  (:mod:`.moe_trtllm_gen`).

The kernel paths have no host sync, so a layer can be captured in a CUDA graph. The shared expert
is a bf16 SwiGLU in torch on every path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

MoEImpl = Literal["torch", "cutlass", "trtllm_gen"]

# The GPUs that select each kernel.
CUTLASS_SMS = (120, 121)
TRTLLM_GEN_SMS = (100, 103)


@dataclass(frozen=True)
class RoutedExpertBanks:
    """Routed expert weights in the layout one MoE implementation reads.

    Attributes:
        impl: The implementation that reads the banks.
        gate_up: The gate and up projections. ``"torch"`` reads the checkpoint layout
            ``[E, C, 2H]``, gate then up along the last dim; a kernel reads the layout its module
            documents.
        down: The down projections, ``[E, H, C]`` for ``"torch"``.
    """

    impl: MoEImpl
    gate_up: Tensor
    down: Tensor


def select_moe_impl(
    gate_up_weight: Tensor, down_weight: Tensor, top_k: int | None = None
) -> MoEImpl:
    """The implementation for these checkpoint banks: a kernel for bf16 banks on a GPU it serves.

    Args:
        gate_up_weight: ``[E, C, 2H]``, gate then up along the last dim.
        down_weight: ``[E, H, C]``.
        top_k: Routed experts per token, which a kernel must route; None checks the banks only.
    """
    if gate_up_weight.device.type != "cuda" or gate_up_weight.dtype != torch.bfloat16:
        return "torch"
    # The banks' own GPU, not device 0: on a node with mixed GPUs they can differ.
    major, minor = torch.cuda.get_device_capability(gate_up_weight.device)
    sm = major * 10 + minor
    if sm in TRTLLM_GEN_SMS:
        from . import moe_trtllm_gen

        if moe_trtllm_gen.supports(gate_up_weight, down_weight, top_k):
            return "trtllm_gen"
    if sm in CUTLASS_SMS:
        from . import moe_cutlass

        if moe_cutlass.supports(gate_up_weight, down_weight):
            return "cutlass"
    return "torch"


def pack_routed_experts(
    gate_up_weight: Tensor,
    down_weight: Tensor,
    *,
    top_k: int | None = None,
    impl: MoEImpl | None = None,
) -> RoutedExpertBanks:
    """Lay the checkpoint banks out for an MoE implementation, once, after the weights load.

    The torch reference reads the checkpoint layout, so its banks are the given tensors. A kernel
    layout is a new copy; the given tensors are left unchanged, and the caller can release them.

    Args:
        gate_up_weight: ``[E, C, 2H]``, gate then up along the last dim.
        down_weight: ``[E, H, C]``.
        top_k: Routed experts per token, which a kernel must route; None checks the banks only.
        impl: The implementation; :func:`select_moe_impl` picks it by default. A kernel must
            support the banks' device, dtype and widths, and ``top_k``.
    """
    num_experts, dim, two_hidden = gate_up_weight.shape
    if two_hidden % 2 or tuple(down_weight.shape) != (num_experts, two_hidden // 2, dim):
        raise ValueError(
            f"expert banks gate_up {tuple(gate_up_weight.shape)} and down "
            f"{tuple(down_weight.shape)} are not [E, C, 2H] and [E, H, C]"
        )
    impl = impl or select_moe_impl(gate_up_weight, down_weight, top_k)
    if impl == "torch":
        return RoutedExpertBanks(impl, gate_up_weight, down_weight)
    if impl == "cutlass":
        from . import moe_cutlass as kernel

        # The CUTLASS op routes any number of experts per token.
        supported = kernel.supports(gate_up_weight, down_weight)
    elif impl == "trtllm_gen":
        from . import moe_trtllm_gen as kernel

        supported = kernel.supports(gate_up_weight, down_weight, top_k)
    else:
        raise ValueError(f"unknown MoE implementation {impl!r}")
    if not supported:
        raise ValueError(
            f"the {impl} MoE does not run {gate_up_weight.dtype} banks gate_up "
            f"{tuple(gate_up_weight.shape)} with top_k {top_k} on {gate_up_weight.device}"
        )
    return RoutedExpertBanks(impl, *kernel.pack(gate_up_weight, down_weight))


def moe_feed_forward(
    hidden_states: Tensor,
    *,
    router_weight: Tensor,
    expert_bias: Tensor,
    experts: RoutedExpertBanks,
    shared_gate_up: Tensor,
    shared_down: Tensor,
    top_k: int,
    routed_scaling_factor: float,
) -> Tensor:
    """The routed experts plus the shared expert, for every token.

    Args:
        hidden_states: ``[T, C]`` tokens in the activation dtype (bf16 on the kernel paths).
        router_weight: ``[E, C]`` router projection.
        expert_bias: ``[E]`` float32 selection bias.
        experts: Routed banks from :func:`pack_routed_experts`, on the device of the tokens.
        shared_gate_up: ``[C, 2H]`` shared expert, gate then up along the last dim.
        shared_down: ``[H, C]`` shared expert down projection.
        top_k: Routed experts per token.
        routed_scaling_factor: Scale of the routed weights.

    Returns:
        ``[T, C]`` in the dtype of ``hidden_states``.
    """
    topk_ids, topk_weights = route_sigmoid_topk(
        hidden_states, router_weight=router_weight, expert_bias=expert_bias, top_k=top_k
    )
    scaled_weights = topk_weights.float() * routed_scaling_factor
    if experts.impl == "cutlass":
        from . import moe_cutlass

        routed = moe_cutlass.routed_experts(
            hidden_states,
            topk_ids=topk_ids,
            topk_weights=scaled_weights,
            fc1=experts.gate_up,
            fc2=experts.down,
        )
    elif experts.impl == "trtllm_gen":
        from . import moe_trtllm_gen

        routed = moe_trtllm_gen.routed_experts(
            hidden_states,
            topk_ids=topk_ids,
            topk_weights=scaled_weights,
            gemm1=experts.gate_up,
            gemm2=experts.down,
        )
    else:
        routed = routed_experts(
            hidden_states,
            topk_ids=topk_ids,
            topk_weights=scaled_weights,
            gate_up=experts.gate_up,
            down=experts.down,
        )
    return routed + shared_expert(hidden_states, gate_up=shared_gate_up, down=shared_down)


def route_sigmoid_topk(
    tokens: Tensor, *, router_weight: Tensor, expert_bias: Tensor, top_k: int
) -> tuple[Tensor, Tensor]:
    """Pick ``top_k`` experts per token by ``sigmoid(logits) + bias``; weigh them by the scores.

    Args:
        tokens: ``[T, C]``.
        router_weight: ``[E, C]``.
        expert_bias: ``[E]`` float32.
        top_k: Experts per token.

    Returns:
        int64 expert ids ``[T, top_k]`` (descending biased score) and their normalized scores
        ``[T, top_k]`` rounded to the dtype of ``tokens``.
    """
    logits = F.linear(tokens.float(), router_weight.float())
    scores = torch.sigmoid(logits)
    _, top_idx = torch.topk(scores + expert_bias, top_k, dim=-1)
    picked = scores.gather(dim=-1, index=top_idx)
    return top_idx, (picked / picked.sum(dim=-1, keepdim=True)).to(tokens.dtype)


def routed_experts(
    tokens: Tensor, *, topk_ids: Tensor, topk_weights: Tensor, gate_up: Tensor, down: Tensor
) -> Tensor:
    """Weighted sum of the picked experts' SwiGLU outputs, one expert at a time.

    It rounds where a fused expert kernel does: the gate|up product and the activation to the dtype
    of ``tokens``; each down product, accumulated in float32 and multiplied by its weight, once;
    the sum over the ``K`` picks in float32.

    Args:
        tokens: ``[T, C]``.
        topk_ids: ``[T, K]`` int64 expert ids.
        topk_weights: ``[T, K]`` float32 weights.
        gate_up: ``[E, C, 2H]``, gate then up along the last dim.
        down: ``[E, H, C]``.

    Returns:
        ``[T, C]`` in the dtype of ``tokens``.
    """
    num_tokens, top_k = topk_ids.shape
    flat_ids = topk_ids.reshape(-1)
    flat_weights = topk_weights.reshape(-1, 1).float()
    order = torch.argsort(flat_ids, stable=True)
    counts = torch.bincount(flat_ids, minlength=gate_up.shape[0]).tolist()
    picks = tokens.new_empty(num_tokens * top_k, tokens.shape[-1])
    start = 0
    for expert, count in enumerate(counts):
        if count == 0:
            continue
        slots = order[start : start + count]
        start += count
        gate, up = (tokens[slots // top_k] @ gate_up[expert]).chunk(2, dim=-1)
        act = (F.silu(gate.float()) * up.float()).to(tokens.dtype)
        out = act.float() @ down[expert].float()
        picks[slots] = (out * flat_weights[slots]).to(tokens.dtype)
    return picks.view(num_tokens, top_k, -1).float().sum(dim=1).to(tokens.dtype)


def shared_expert(tokens: Tensor, *, gate_up: Tensor, down: Tensor) -> Tensor:
    """The always-on SwiGLU expert ``[T, C]``, rounding after every op as eager torch does.

    Args:
        tokens: ``[T, C]``.
        gate_up: ``[C, 2H]``, gate then up along the last dim.
        down: ``[H, C]``.
    """
    gate, up = (tokens @ gate_up).chunk(2, dim=-1)
    return (F.silu(gate) * up) @ down
