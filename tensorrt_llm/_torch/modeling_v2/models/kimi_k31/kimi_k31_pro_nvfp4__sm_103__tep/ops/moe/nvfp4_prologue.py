# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 NVFP4 routed-MoE prologue: top-16 routing + BF16->NVFP4 group-16 quant in one launch."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ....ops.moe.moe_prologue import _runner_routing, separated_routing
from ...kernels.moe import nvfp4_prologue as _nvfp4_prologue

NUM_EXPERTS = 896
TOP_K = 16
HIDDEN = 3584
MAX_ROWS = _nvfp4_prologue.MAX_ROWS


class K31Nvfp4MoePrologue(OpWrapper):
    """Fused top-16 routing and BF16->NVFP4 group-16 quantization in one PDL CuTe DSL launch.

    Returns ``(topk_ids int32 [M, 16], topk_weights bf16 [M, 16], x_fp4 uint8 [M, 1792],
    x_sf uint8 [M, 224])``.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = tuple(
        Cell(
            why=f"{rows} rows, runner_weights={runner_weights}",
            spec=dict(rows=rows, scale=1.0, runner_weights=runner_weights),
        )
        for runner_weights in (True, False)
        for rows in (1, 8, 48, 64, 128, 192, 513)
    )

    note = """
    With ``runner_weights=True`` (unit ``routed_scaling_factor``), reproduces the TRTLLM-Gen
    runner's in-kernel one-group DeepSeek-V3 routing weights bit for bit and ``fp4_quantize``
    (group size 16, linear E4M3FN scales) bit for bit. With ``runner_weights=False``, matches
    the separated routing weights rounded to BF16 and ``fp4_quantize``.
    """

    def __call__(
        self,
        router_logits: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        routed_scaling_factor: float,
        x: torch.Tensor,
        global_scale: torch.Tensor,
        runner_weights: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _nvfp4_prologue.k31_nvfp4_moe_prologue(
            router_logits,
            e_score_correction_bias,
            routed_scaling_factor,
            x,
            global_scale,
            runner_weights=runner_weights,
            use_pdl=get_env_enable_pdl(),
        )

    def reference(
        self,
        router_logits: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        routed_scaling_factor: float,
        x: torch.Tensor,
        global_scale: torch.Tensor,
        runner_weights: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if runner_weights:
            ids, weights = _runner_routing(router_logits, e_score_correction_bias)
        else:
            ids, weights = separated_routing(
                router_logits, e_score_correction_bias, routed_scaling_factor, False
            )
            weights = weights.to(torch.bfloat16)
        x_fp4, x_sf = torch.ops.trtllm.fp4_quantize(x.contiguous(), global_scale, 16, False, False)
        return ids, weights, x_fp4, x_sf.view(torch.uint8).reshape(x.shape[0], -1)

    def is_valid(
        self,
        router_logits: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        routed_scaling_factor: float,
        x: torch.Tensor,
        global_scale: torch.Tensor,
        runner_weights: bool = False,
    ) -> None:
        assert can_run_nvfp4_route_quant(
            router_logits,
            e_score_correction_bias,
            routed_scaling_factor,
            x,
            global_scale,
            runner_weights,
        )


k31_nvfp4_moe_prologue = K31Nvfp4MoePrologue()


def can_run_nvfp4_route_quant(
    router_logits: torch.Tensor,
    bias: torch.Tensor,
    routed_scaling_factor: float,
    x: torch.Tensor,
    global_scale: Optional[torch.Tensor],
    runner_weights: bool,
) -> bool:
    """Whether ``k31_nvfp4_moe_prologue`` serves these operands."""
    if not isinstance(x, torch.Tensor) or not isinstance(global_scale, torch.Tensor):
        return False
    m = router_logits.shape[0] if router_logits.dim() == 2 else -1
    return (
        1 <= m <= MAX_ROWS
        and router_logits.is_cuda
        and bias.is_cuda
        and x.is_cuda
        and global_scale.is_cuda
        and router_logits.shape == (m, NUM_EXPERTS)
        and router_logits.dtype == torch.float32
        and router_logits.is_contiguous()
        and router_logits.data_ptr() % 16 == 0
        and bias.dim() == 1
        and bias.numel() == NUM_EXPERTS
        and bias.dtype == torch.float32
        and bias.is_contiguous()
        and bias.data_ptr() % 16 == 0
        and x.shape == (m, HIDDEN)
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and global_scale.dtype == torch.float32
        and global_scale.numel() == 1
        and global_scale.is_contiguous()
        and not (runner_weights and float(routed_scaling_factor) != 1.0)
    )


def is_nvfp4_prologue_compiled(
    m: int,
    cols: int = HIDDEN,
    runner_weights: bool = False,
    use_pdl: Optional[bool] = None,
) -> bool:
    """Whether the fused NVFP4 prologue variant is compiled for ``m`` rows."""
    if not IS_CUTLASS_DSL_AVAILABLE:
        return False
    pdl = get_env_enable_pdl() if use_pdl is None else bool(use_pdl)
    return _nvfp4_prologue.is_compiled(m, cols, runner_weights=runner_weights, use_pdl=pdl)


def nvfp4_route_quant(
    router_logits: torch.Tensor,
    bias: torch.Tensor,
    routed_scaling_factor: float,
    x: torch.Tensor,
    global_scale: Optional[torch.Tensor],
    runner_weights: bool,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Run fused routing + NVFP4 quantization if eligible and safe to launch, else return None."""
    if not IS_CUTLASS_DSL_AVAILABLE or torch.compiler.is_compiling():
        return None
    if not can_run_nvfp4_route_quant(
        router_logits, bias, routed_scaling_factor, x, global_scale, runner_weights
    ):
        return None
    m = router_logits.shape[0]
    if torch.cuda.is_current_stream_capturing() and not is_nvfp4_prologue_compiled(
        m, x.shape[1], runner_weights=runner_weights
    ):
        return None
    return k31_nvfp4_moe_prologue(
        router_logits,
        bias,
        routed_scaling_factor,
        x,
        global_scale,
        runner_weights=runner_weights,
    )


__all__ = [
    "HIDDEN",
    "MAX_ROWS",
    "NUM_EXPERTS",
    "TOP_K",
    "K31Nvfp4MoePrologue",
    "can_run_nvfp4_route_quant",
    "is_nvfp4_prologue_compiled",
    "k31_nvfp4_moe_prologue",
    "nvfp4_route_quant",
]
