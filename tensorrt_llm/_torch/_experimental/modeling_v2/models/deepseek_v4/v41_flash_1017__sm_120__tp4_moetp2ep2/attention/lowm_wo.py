# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM120 decode output projection (wo_a + wo_b) on the target's low-M MXFP8 kernels.

Main's SM120 chain for the grouped 128x128-block FP8 ``o_a_proj`` is ``mla_rope_inplace`` (BF16 inverse
RoPE) -> 1x128 UE8M0 per-token quant -> SM120 block-scaled BMM -> ``copy_`` into ``o_lora`` -> ``o_b_proj``
(``mxfp8_quantize`` + MXFP8 GEMM, then the row-parallel all-reduce). For the decode rows M=1..8
``LowMWOProjection`` runs:

1. ``csa2_lowm_wo_a`` (``csrc/csa2LowMWo.cu``): the same BF16 inverse RoPE and 1x128 UE8M0 quantization
   fused with the grouped wo_a GEMM, writing ``o_lora`` [M, groups * rank]. It stages its weights before
   ``griddepcontrol.wait`` and triggers its dependents at start, so the wo_b kernel's weight staging
   overlaps it.
2. ``csa2_mxfp8_low_m_gemm`` on wo_b (in-kernel MXFP8 quantization byte-equal to ``mxfp8_quantize``), then
   ``o_b_proj.all_reduce`` exactly as ``Linear.forward`` calls it. When the Linear has anything this cannot
   mirror (bias, LoRA, fused GEMM+all-reduce, locality-domain shards) it runs ``o_b_proj(o_lora)``.

The GEMM products are summed in another order than main's (reordered output class). When the low-M kernels
are unavailable the module keeps main's chain (``build_lowm_wo_projection`` returns None).
"""

import torch

from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

from ..native import native_ops  # target-owned C++ ops

MAX_DECODE_ROWS = 8
# (warps, cluster_k, row_tiles) per decode row count. RTX PRO 6000 (SM120, 188 SMs), 40-layer cold-L2 PDL graph
# chain sweep at the TP4 rank shapes (experiments/ascent/lowm_wo/bench.py, job 1104).
_LOWM_WO_A_CONFIGS = {m: ((4, 2, 2) if m <= 2 else (8, 4, 2)) for m in range(1, MAX_DECODE_ROWS + 1)}
_LOWM_WO_B_CONFIGS = {m: ((4, 1, 1) if m <= 2 else (8, 1, 2)) for m in range(1, MAX_DECODE_ROWS + 1)}
# Attention all-reduce early trigger (decode M <= 4, idea 313): the AR launches its dependents at its start, so the
# next main-stream kernel (with the K1 fold, the MoE's fused router, which reads nothing upstream before its
# griddepcontrol.wait) stages its weights while the AR polls.
_ATTN_AR_EARLY_TRIGGER_MAX_M = 4


def _attn_all_reduce_params(m: int):
    """None (the default all-reduce params) or AllReduceParams with trigger_completion_at_end=False."""
    if not 1 <= m <= _ATTN_AR_EARLY_TRIGGER_MAX_M:
        return None
    from tensorrt_llm._torch.distributed import AllReduceParams

    return AllReduceParams(trigger_completion_at_end=False)


def _direct_wo_b_supported(linear) -> bool:
    """Whether ``o_b_proj``'s forward is exactly MXFP8 GEMM (+ plain all-reduce)."""
    from tensorrt_llm._torch.modules.linear import MXFP8LinearMethod, TensorParallelMode

    method = getattr(linear, "quant_method", None)
    if not isinstance(method, MXFP8LinearMethod) or not method.use_cutlass:
        return False
    if linear.tp_mode != TensorParallelMode.ROW or linear.bias is not None:
        return False
    if getattr(linear, "lora", None) is not None:
        return False
    if getattr(linear, "partition_plan", None) is not None and linear.partition_plan.enabled:
        return False
    if getattr(linear, "use_fused_gemm_allreduce", False):
        return False
    if linear.reduce_output and linear.all_reduce is None:
        return False
    weight, scale = linear.weight, linear.weight_scale
    n, k = weight.shape
    return (
        weight.dtype == torch.float8_e4m3fn
        and n % 128 == 0
        and k % 128 == 0
        and scale.numel() == n * k // 32
    )


class LowMWOProjection:
    """SM120 decode WO projection on the low-M MXFP8 kernels: csa2_lowm_wo_a + csa2_mxfp8_low_m_gemm (wo_b).

    Covers every decode row count 1..MAX_DECODE_ROWS (both config tables are complete); weights are the live
    parameters (o_a_proj E4M3, o_b_proj E4M3 + its 1D swizzled UE8M0 scales). Only the wo_a block scales are
    re-encoded once as UE8M0 bytes ([G, rank/128, group_width/128]).
    """

    def __init__(self, module) -> None:
        ops = native_ops
        if not (hasattr(ops, "csa2_lowm_wo_a") and hasattr(ops, "csa2_mxfp8_low_m_gemm")):
            raise RuntimeError("csa2_lowm_wo_a / csa2_mxfp8_low_m_gemm are not built")
        weight = module.o_a_proj
        if weight.dim() != 3 or not weight.is_contiguous() or weight.dtype != torch.float8_e4m3fn:
            raise ValueError("low-M WO projection needs a contiguous E4M3 [G, rank, group_width] o_a_proj")
        groups, rank, group_width = weight.shape
        block = module._o_a_proj_block_scale  # fp32 powers of two [G, rank/128, gw/128]
        exps = torch.log2(block.float())
        if not bool((exps == exps.round()).all()) or tuple(block.shape) != (groups, rank // 128, group_width // 128):
            raise ValueError("low-M WO projection needs UE8M0 (power-of-two) 128x128 wo_a block scales")
        self.wa = weight
        self.wsc = (exps.round() + 127).to(torch.uint8).contiguous()
        self.groups = groups
        self.rank = rank
        self.group_width = group_width
        self.heads = module.num_heads_tp
        self.head_dim = module.qk_head_dim
        self.nope_dim = module.qk_nope_head_dim
        if self.heads * self.head_dim != groups * group_width:
            raise ValueError("low-M WO projection: heads * head_dim != groups * group_width")
        cos_sin = module.inverse_rotary_emb.rotary_cos_sin
        if cos_sin.dtype != torch.float32 or cos_sin.stride(-1) != 1:
            raise ValueError("low-M WO projection needs an fp32 inverse-RoPE cos/sin table")
        self.cos_sin = cos_sin
        self.o_b_proj = module.o_b_proj
        self.wo_b = None
        lin = self.o_b_proj
        if _direct_wo_b_supported(lin) and lin.weight_scale.dim() == 1 and lin.weight.is_contiguous():
            n, k = lin.weight.shape
            if k == groups * rank:
                self.wo_b = (lin.weight, lin.weight_scale)
        self._warm_rows = set()

    def accepts(self, output: torch.Tensor) -> bool:
        m = output.shape[0]
        if not (1 <= m <= MAX_DECODE_ROWS) or output.dtype != torch.bfloat16:
            return False
        if not output.is_contiguous():
            return False
        if torch.cuda.is_current_stream_capturing() and m not in self._warm_rows:
            return False
        return True

    def o_lora(self, output: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """wo_a only: o_lora [M, groups * rank] BF16 (inverse RoPE + 1x128 quant fused in)."""
        m = output.shape[0]
        warps, cluster_k, row_tiles = _LOWM_WO_A_CONFIGS[m]
        return native_ops.csa2_lowm_wo_a(
            output.view(m, -1),
            positions.reshape(-1),
            self.cos_sin,
            self.wa,
            self.wsc,
            self.groups,
            self.head_dim,
            self.nope_dim,
            warps,
            cluster_k,
            row_tiles,
            True,
        )

    def _use_direct_wo_b(self) -> bool:
        if self.wo_b is None:
            return False
        lin = self.o_b_proj
        return not (
            lin.reduce_output
            and lin.quant_method.supports_nccl_symmetric_memory_window_output
            and lin.all_reduce.uses_nccl_symmetric_memory_window()
        )

    def _wo_b_mm(self, o_lora: torch.Tensor) -> torch.Tensor:
        warps, cluster_k, row_tiles = _LOWM_WO_B_CONFIGS[o_lora.shape[0]]
        return native_ops.csa2_mxfp8_low_m_gemm(
            o_lora, self.wo_b[0], self.wo_b[1], warps, cluster_k, row_tiles, 0, True
        )[0]

    def __call__(self, output: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Return o_b_proj(o_a_proj(inverse_rope(output))) as [M, hidden]."""
        o_lora = self.o_lora(output, positions)
        if self._use_direct_wo_b():
            result = self._wo_b_mm(o_lora)
            if self.o_b_proj.reduce_output:
                result = self.o_b_proj.all_reduce(
                    result, all_reduce_params=_attn_all_reduce_params(output.shape[0])
                )
        else:
            result = self.o_b_proj(o_lora)
        if not torch.cuda.is_current_stream_capturing():
            self._warm_rows.add(output.shape[0])
        return result

    def prewarm(self, device: torch.device) -> None:
        """Launch every configuration once eagerly (sets each kernel's smem attributes) before graph capture."""
        for m in range(1, MAX_DECODE_ROWS + 1):
            dummy = torch.zeros((m, self.heads * self.head_dim), dtype=torch.bfloat16, device=device)
            positions = torch.zeros((m,), dtype=torch.int32, device=device)
            o_lora = self.o_lora(dummy, positions)
            if self.wo_b is not None:
                self._wo_b_mm(o_lora)
            self._warm_rows.add(m)
        torch.cuda.current_stream(device).synchronize()


def build_lowm_wo_projection(module, prewarm: bool = True):
    """Build the SM120 decode WO projection for a grouped-128 FP8 CSA2 module, or None (main's chain)."""
    if get_sm_version() != 120:
        return None
    if not getattr(module, "_o_a_fp8_block128", False):
        return None
    if getattr(module, "_o_a_proj_block_scale", None) is None:
        return None
    if module.inverse_rotary_emb.is_neox or module.o_a_proj.dtype != torch.float8_e4m3fn:
        return None
    try:
        projection = LowMWOProjection(module)
        if prewarm:
            projection.prewarm(module.o_a_proj.device)
        return projection
    except Exception as error:  # pragma: no cover - optional kernels
        logger.warning_once(
            f"low-M WO projection unavailable ({error!r}); using the SM120 BMM chain.",
            key="csa2_lowm_wo_unavailable",
        )
        return None
