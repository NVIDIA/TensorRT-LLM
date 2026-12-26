# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused 5-layer Qwen3 GQA DSpark draft operations shared by NVFP4 and MXFP4 Kimi K3.1 targets.

Exposes the fused context KV scatter, per-layer QK-norm + NeoX RoPE + paged KV append, zero-copy
or single-launch folded attention unfold, and the row-parallel ``o_proj`` / ``down_proj``
linear + TP AllReduce + fused residual-add RMSNorm dispatcher.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional, Sequence, Union

import torch
import torch.nn.functional as F

from ...kernels.spec.k31_dspark_gqa_ops import (
    HALF_DIM,
    HEAD_DIM,
    build_layer_pool_ptrs,
    k31_gqa_ctx_kv_norm_rope_scatter,
    k31_gqa_qk_norm_rope_append,
    k31_gqa_unfold_attn_out,
    reference_ctx_kv_norm_rope_scatter,
    reference_qk_norm_rope_append,
    reference_unfold_attn_out,
)
from ...kernels.spec.k31_dspark_post_verify import (
    K31DSparkPostVerifyPrepared,
    K31GqaBlockPlacement,
    k31_dspark_post_verify_prepare,
    reference_dspark_post_verify_prepare,
)
from ...kernels.spec.k31_dspark_swa_attn import (
    DSPARK_SWA_MAX_BLOCK_SIZE,
    DSPARK_SWA_MAX_M,
    DSPARK_SWA_MAX_WINDOW,
    K31DSparkSwaScratch,
    dspark_swa_attn_enabled,
    k31_dspark_swa_attn,
    reference_dspark_swa_attn,
    resolve_swa_tactic,
)
from ..gemm.grouped_bf16_linear import k31_grouped_bf16_linear

if TYPE_CHECKING:
    from tensorrt_llm._torch.distributed import AllReduce

#: Largest token count routed to ``oproj_allreduce_push`` + fused add-RMSNorm; above this (e.g.
#: C44 TEP8 ``M=308``) the dispatcher uses ``F.linear`` + ``AllReduce(RESIDUAL_RMS_NORM)``.
DSPARK_PUSH_MAX_M = 192


def _allreduce_tp_size(all_reduce: Optional["AllReduce"]) -> int:
    if all_reduce is None:
        return 1
    mapping = getattr(all_reduce, "mapping", None)
    if mapping is None:
        return 1
    return int(getattr(mapping, "tp_size", 1))


def _fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-place ``residual += x; normed = rmsnorm(residual, eps) * norm_weight``.

    Uses ``flashinfer_fused_add_rmsnorm`` on CUDA BF16/FP16 when available and buffers are
    distinct; falls back to exact FP32 PyTorch arithmetic on CPU or unsupported dtypes.
    """
    if (
        x.is_cuda
        and residual.is_cuda
        and norm_weight.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.dtype == residual.dtype
        and x.stride(-1) == 1
        and residual.stride(-1) == 1
        and x.data_ptr() != residual.data_ptr()
    ):
        trtllm_ops = getattr(torch.ops, "trtllm", None)
        if trtllm_ops is not None and hasattr(trtllm_ops, "flashinfer_fused_add_rmsnorm"):
            from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (
                flashinfer_fused_add_rmsnorm,
            )

            return flashinfer_fused_add_rmsnorm(x, residual, norm_weight, eps)

    h = x.float() + residual.float()
    updated = h.to(residual.dtype)
    normed = (h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps) * norm_weight.float()).to(
        x.dtype
    )
    residual.copy_(updated)
    return normed, residual


def _build_residual_rmsnorm_ar_params(
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    bias: Optional[torch.Tensor],
):
    from tensorrt_llm._torch.distributed import AllReduceFusionOp, AllReduceParams

    return AllReduceParams(
        fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM,
        residual=residual,
        norm_weight=norm_weight,
        eps=eps,
        bias=bias,
    )


def reference_dspark_linear_ar_add_rmsnorm(
    x: Union[torch.Tensor, Sequence[torch.Tensor]],
    weight: Union[torch.Tensor, Sequence[torch.Tensor]],
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    *,
    bias: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 reference for :func:`k31_dspark_linear_ar_add_rmsnorm` (non-mutating on ``residual``).

    Args:
        x: ``[M, K]`` tensor (single-rank) or sequence of per-rank ``[M, K]`` tensors.
        weight: ``[N, K]`` tensor (single-rank) or sequence of per-rank ``[N, K]`` tensors.
        residual: ``[M, N]`` running residual tensor.
        norm_weight: ``[N]`` RMSNorm weight tensor.
        eps: RMSNorm epsilon.
        bias: Optional ``[N]`` projection bias added once after the TP sum.
    Returns:
        ``(normed, updated_residual)`` both shaped ``[M, N]``.
    """
    xs = (x,) if isinstance(x, torch.Tensor) else tuple(x)
    ws = (weight,) if isinstance(weight, torch.Tensor) else tuple(weight)
    if len(xs) != len(ws) or not xs:
        raise ValueError(f"mismatched rank inputs/weights: {len(xs)} vs {len(ws)}")

    dtype = xs[0].dtype
    acc = torch.zeros((xs[0].shape[0], ws[0].shape[0]), dtype=torch.float32, device=xs[0].device)
    for x_r, w_r in zip(xs, ws):
        acc = acc + (x_r.float() @ w_r.float().t())
    if bias is not None:
        acc = acc + bias.float()

    h = acc + residual.float()
    updated = h.to(residual.dtype)
    normed = (h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps) * norm_weight.float()).to(
        dtype
    )
    return normed, updated


def k31_dspark_linear_ar_add_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    all_reduce: Optional["AllReduce"] = None,
    *,
    bias: Optional[torch.Tensor] = None,
    group_output: bool = False,
    push_allreduce: Optional[
        Callable[[torch.Tensor, torch.Tensor, "AllReduce"], torch.Tensor]
    ] = None,
    push_serves: Optional[
        Callable[[torch.Tensor, torch.Tensor, Optional["AllReduce"]], bool]
    ] = None,
    push_add_rmsnorm: Optional[
        Callable[
            [torch.Tensor, torch.Tensor, "AllReduce", torch.Tensor, torch.Tensor, float],
            tuple[torch.Tensor, torch.Tensor],
        ]
    ] = None,
    push_add_rmsnorm_serves: Optional[
        Callable[
            [torch.Tensor, torch.Tensor, Optional["AllReduce"], torch.Tensor, torch.Tensor],
            bool,
        ]
    ] = None,
    push_max_m: int = DSPARK_PUSH_MAX_M,
    res_out: Optional[torch.Tensor] = None,
    write_residual: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-parallel ``o_proj`` / ``down_proj`` + TP AllReduce + residual add + RMSNorm dispatcher.

    Serves all 10 Qwen3 GQA DSpark row-parallel sublayers (5 ``o_proj`` + 5 ``down_proj``):

    - ``tp_size <= 1`` (or ``all_reduce is None``): local projection and fused ``add_rmsnorm``.
      At 100, 105 and 110 draft tokens on SM103, the BF16 down projection groups output columns.
    - ``M <= push_max_m`` (default ``192``), ``bias is None``, and ``push_add_rmsnorm`` serves:
      2-kernel push GEMM + fused Lamport finish / residual add / RMSNorm.
    - ``M <= push_max_m`` (default ``192``), ``bias is None``, and ``push_serves(x, weight,
      all_reduce)`` is true: ``push_allreduce(x, weight, all_reduce)`` (e.g.
      ``oproj_allreduce_push``) + fused ``add_rmsnorm``.
    - ``M > push_max_m`` (e.g. C44 TEP8 ``M=308``) or push not served: ``F.linear`` + fused
      ``AllReduce(fusion_op=RESIDUAL_RMS_NORM)``.

    Args:
        x: ``[M, K]`` BF16/FP16/FP32 local row-parallel activation shard.
        weight: ``[N, K]`` BF16/FP16/FP32 local row-parallel weight shard.
        residual: ``[M, N]`` running residual tensor (may be updated in place on the push/TP1 path).
        norm_weight: ``[N]`` next sublayer (or final) RMSNorm weight.
        eps: RMSNorm epsilon.
        all_reduce: Optional engine ``AllReduce`` module for the drafter's TP group.
        bias: Optional ``[N]`` projection bias (applied once across ranks).
        group_output: Allow 128-column groups for the DEP28 k5 output projections.
        push_allreduce: Optional target-provided push GEMM + Lamport finish callable
            (``oproj_allreduce_push``).
        push_serves: Optional target-provided predicate matching ``push_allreduce``.
        push_add_rmsnorm: Optional target-provided 2-kernel push GEMM + fused Lamport finish /
            residual add / RMSNorm callable.
        push_add_rmsnorm_serves: Optional predicate matching ``push_add_rmsnorm``.
        push_max_m: Maximum token count routed to the push path (default ``192``).
    Returns:
        ``(normed, updated_residual)`` both of shape ``[M, N]``.
    """
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
        raise ValueError(
            f"expected x [M, K] and weight [N, K]; got {tuple(x.shape)} / {tuple(weight.shape)}"
        )
    num_tokens = x.shape[0]
    hidden_size = weight.shape[0]
    if tuple(residual.shape) != (num_tokens, hidden_size):
        raise ValueError(
            f"residual must have shape ({num_tokens}, {hidden_size}); got {tuple(residual.shape)}"
        )
    if tuple(norm_weight.shape) != (hidden_size,):
        raise ValueError(
            f"norm_weight must have shape ({hidden_size},); got {tuple(norm_weight.shape)}"
        )
    if num_tokens == 0:
        return x.new_empty((0, hidden_size)), residual

    if _allreduce_tp_size(all_reduce) <= 1:
        if (
            (
                (num_tokens in (100, 105, 110) and weight.shape == (7168, 14336))
                or (
                    group_output
                    and num_tokens == 160
                    and weight.shape in ((7168, 6144), (7168, 14336))
                )
            )
            and bias is None
            and x.is_cuda
            and x.dtype == weight.dtype == torch.bfloat16
            and weight.device == x.device
            and x.is_contiguous()
            and weight.is_contiguous()
            and not torch.is_grad_enabled()
            and torch.cuda.get_device_capability(x.device) == (10, 3)
        ):
            proj = k31_grouped_bf16_linear(x, weight, groups=56 if num_tokens == 160 else 2)
        else:
            proj = F.linear(x, weight, bias)
        return _fused_add_rmsnorm(proj, residual, norm_weight, eps)

    if num_tokens <= push_max_m and bias is None:
        if push_add_rmsnorm is not None:
            fused_ok = (
                push_add_rmsnorm_serves(x, weight, all_reduce, residual, norm_weight)
                if push_add_rmsnorm_serves is not None
                else (push_serves is not None and push_serves(x, weight, all_reduce))
            )
            if fused_ok:
                if res_out is not None or not write_residual:
                    return push_add_rmsnorm(
                        x,
                        weight,
                        all_reduce,
                        residual,
                        norm_weight,
                        eps,
                        res_out=res_out,
                        write_residual=write_residual,
                    )
                return push_add_rmsnorm(x, weight, all_reduce, residual, norm_weight, eps)
        if (
            push_allreduce is not None
            and push_serves is not None
            and push_serves(x, weight, all_reduce)
        ):
            reduced = push_allreduce(x, weight, all_reduce)
            return _fused_add_rmsnorm(reduced, residual, norm_weight, eps)

    partial = F.linear(x, weight)
    params = _build_residual_rmsnorm_ar_params(residual, norm_weight, eps, bias)
    normed, updated_residual = all_reduce(partial, all_reduce_params=params)
    return normed, updated_residual


__all__ = [
    "DSPARK_PUSH_MAX_M",
    "DSPARK_SWA_MAX_BLOCK_SIZE",
    "DSPARK_SWA_MAX_M",
    "DSPARK_SWA_MAX_WINDOW",
    "HALF_DIM",
    "HEAD_DIM",
    "K31DSparkPostVerifyPrepared",
    "K31DSparkSwaScratch",
    "K31GqaBlockPlacement",
    "build_layer_pool_ptrs",
    "dspark_swa_attn_enabled",
    "k31_dspark_linear_ar_add_rmsnorm",
    "k31_dspark_post_verify_prepare",
    "k31_dspark_swa_attn",
    "k31_gqa_ctx_kv_norm_rope_scatter",
    "k31_gqa_qk_norm_rope_append",
    "k31_gqa_unfold_attn_out",
    "reference_ctx_kv_norm_rope_scatter",
    "reference_dspark_linear_ar_add_rmsnorm",
    "reference_dspark_post_verify_prepare",
    "reference_dspark_swa_attn",
    "reference_qk_norm_rope_append",
    "reference_unfold_attn_out",
    "resolve_swa_tactic",
]
