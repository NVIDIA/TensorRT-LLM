# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unified SM103 MoE dispatchers and OpWrappers (``disp_m0`` TRTLLM-Gen + SHARP + low-M GEMV).

Combines verified zero-weight-duplication SM103 MoE paths:
- ``ML4PersistentDecodeWorkspace`` (`M <= 24` TP4 / `M_tot <= 24` DEP4);
- ``Dep4SharpWorkspace`` ragged NVLink-5 SHARP dispatch + balanced shared offload + combine;
- ``FusedRouterTopkNvfp4Quant`` + ``FusedFp8SharedExpertLowM`` + ``SiluAndMulFp8Quant`` +
  ``SharpDualAllreduceAddRmsnorm``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.activation.flashinfer_silu_and_mul import (
    flashinfer_silu_and_mul,
)
from tensorrt_llm._torch.modeling_v2.catalog.comm.allreduce import allreduce, allreduce_group_args
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
    fp4_block_scale_moe_runner,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.common import (
    _MOE_ACT_SWIGLU,
    _MOE_ROUTING_METHOD,
    _NVFP4_SF_LINEAR,
    _NVFP4_SF_VEC,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._ml4_ep_a2a_nvlink import (
    Dep4SharpWorkspace,
    build_dep4_sharp_workspace,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._ml4_fused_ops import (
    fused_add_shared_residual_rmsnorm,
    fused_fp8_shared_expert_low_m,
    fused_router_topk_nvfp4_quant,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._ml4_persistent_decode import (
    ML4PersistentDecodeWorkspace,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.cute_dsl_allreduce_add_rmsnorm import (  # noqa: E501
    allreduce_add2_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.sharp_dual_allreduce_add_rmsnorm import (  # noqa: E501
    SharpARWorkspace,
    build_sharp_ar_workspace,
    sharp_dual_allreduce_add_rmsnorm_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.fp8_prequantized_swap_ab_gemm import (  # noqa: E501
    fp8_prequantized_swap_ab_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.moe.renorm_moe_routing_op import (
    renorm_moe_routing_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    fp8_quantize_1x128_packed_ue8m0,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fused_epilogue_fp8_quant import (  # noqa: E501
    silu_and_mul_fp8_quant,
)
from tensorrt_llm.functional import AllReduceFusionOp, AllReduceStrategy

_HIDDEN = 6144
_NUM_EXPERTS = 128
_TOP_K = 4
_WORLD = 4
_PERSISTENT_TP4_MIN_M = 2
_PERSISTENT_TP4_MAX_M = 24
_PERSISTENT_DEP4_MAX_MTOT = 24
_SHARED_LOW_M_MAX_TP4 = 64
_SHARED_LOW_M_MAX_DEP4 = 128
_SHARP_AR_MIN_M = 512
_SHARP_AR_MAX_M = 4096
_BAL_SHARED_MIN_MAX_RANK = 2048
_BAL_SHARED_MAX_MTOT = 24576


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


# Load-time toggle for single-pass router GEMV + softmax top-4 + NVFP4 activation quant.
# Why it exists: eliminates separate router cublas_mm + renorm + fp4_quantize launches.
# Default on ("1"): enabled across SM103 4-GPU TP4 and DEP4 dispatch paths.
# When to change: set TRTLLM_ML4_FUSED_ROUTER_QUANT=0 to revert to separate router + fp4_quantize.
_FUSED_ROUTER_QUANT = _env_flag("TRTLLM_ML4_FUSED_ROUTER_QUANT", True)

# Load-time toggle for low-M shared expert tcgen05 Split-K DSMEM cluster FP8 GEMM.
# Why it exists: eliminates activation FP8 quantization overhead on shared expert projections
# (measured faster than both DeepGEMM+SiluFP8 and GEMV across M <= 64 TP4 and M <= 128 DEP4).
# Default on ("1"): uses FusedFp8SharedExpertLowM within winning bounds, else DeepGEMM+SiluFP8.
# When to change: set TRTLLM_ML4_SHARED_OPT=0 to revert to standard fp8_quantize + DeepGEMM.
_SHARED_OPT = _env_flag("TRTLLM_ML4_SHARED_OPT", True)

# Load-time toggle for SM103 NVLink-5 SHARP dual-addend post-MoE closing AllReduce.
# Why it exists: fuses routed+shared add, SHARP multimem reduction, residual, and RMSNorm.
# Default on ("1"): enabled on 4-GPU NVSwitch SM103 TP4 deployments for M in [512, 4096].
# When to change: set TRTLLM_ML4_SHARP_AR=0 to revert to Lamport allreduce_add2_rmsnorm.
_SHARP_AR = _env_flag("TRTLLM_ML4_SHARP_AR", True)

# Load-time toggle for persistent tcgen05 decode MoE engine (Route T5 / D5).
# Why it exists: eliminates moe_sort/routing host-device overhead on small decode batches.
# Default on ("1"): enabled for M in [2, 24] on TP4 and M_tot <= 24 on DEP4.
# When to change: set TRTLLM_ML4_PERSISTENT_DECODE=0 to use fp4_block_scale_moe_runner for all M.
_PERSISTENT_DECODE = _env_flag("TRTLLM_ML4_PERSISTENT_DECODE", True)

# Load-time toggle for DEP4 ragged NVLink-5 SHARP MoE dispatch and combine.
# Why it exists: avoids 4x padding under asymmetric rank counts with 3.4 KB/tok SoA transfers.
# Default on ("1"): enabled on 4-GPU SM103 DEP4 when NVSwitch multicast rendezvous succeeds.
# When to change: set TRTLLM_ML4_DEP4_SHARP=0 to revert to MNNVL/NCCL A2A MoE dispatch.
_DEP4_SHARP = _env_flag("TRTLLM_ML4_DEP4_SHARP", True)

# Load-time toggle for cross-rank balanced BF16 shared-expert offload on skewed DEP4 steps.
# Why it exists: splits heavy prefill rank shared-expert work evenly across 4 GPUs.
# Default on ("1"): triggers when max(counts) >= 2048 and exceeds 1.5x rank mean.
# When to change: set TRTLLM_ML4_DEP4_BALANCED_SHARED=0 to compute shared MLP locally per rank.
_DEP4_BALANCED_SHARED = _env_flag("TRTLLM_ML4_DEP4_BALANCED_SHARED", True)


@dataclass(frozen=True)
class ML4MoeFlags:
    fused_router_quant: bool = _FUSED_ROUTER_QUANT
    shared_opt: bool = _SHARED_OPT
    sharp_ar: bool = _SHARP_AR
    persistent_decode: bool = _PERSISTENT_DECODE
    dep4_sharp: bool = _DEP4_SHARP
    dep4_balanced_shared: bool = _DEP4_BALANCED_SHARED


class FusedRouterTopkNvfp4QuantOp(OpWrapper):
    """Fused ``router_gemv + softmax_topk_renorm(4) + fp4_quantize`` for SM103 hidden=6144."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TP4 decode batch 4 (16 rows)", spec=dict(rows=16, hidden=6144, experts=128, topk=4)
        ),
        Cell(
            why="DEP4 mixed step (512 rows)", spec=dict(rows=512, hidden=6144, experts=128, topk=4)
        ),
    )

    def __call__(
        self,
        o: torch.Tensor,
        router_rm: torch.Tensor,
        gscale: torch.Tensor,
        *,
        weights_dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return fused_router_topk_nvfp4_quant(
            o, router_rm, gscale, swizzled_sf=False, weights_dtype=weights_dtype
        )

    def reference(
        self,
        o: torch.Tensor,
        router_rm: torch.Tensor,
        gscale: torch.Tensor,
        *,
        weights_dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = cublas_mm.reference(o, router_rm.t(), None, torch.float32)
        ids, rw = renorm_moe_routing_op.reference(logits, _TOP_K, weights_dtype)
        xq, xs = fp4_quantize.reference(o, gscale, _NVFP4_SF_VEC, False, _NVFP4_SF_LINEAR)
        return ids, rw, xq, xs

    def is_valid(
        self,
        o: torch.Tensor,
        router_rm: torch.Tensor,
        gscale: torch.Tensor,
        *,
        weights_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        del weights_dtype
        if o.dtype != torch.bfloat16 or o.dim() != 2 or o.shape[1] != _HIDDEN:
            raise ValueError(f"o must be [M, {_HIDDEN}] bfloat16")
        if router_rm.shape != (_NUM_EXPERTS, _HIDDEN) or router_rm.dtype != torch.bfloat16:
            raise ValueError(f"router_rm must be [{_NUM_EXPERTS}, {_HIDDEN}] bfloat16")
        if gscale.numel() != 1 or gscale.dtype != torch.float32:
            raise ValueError("gscale must be a 1-element fp32 tensor")


class FusedAddSharedResidualRmsnormOp(OpWrapper):
    """Fused ``residual += routed + shared; return rmsnorm(residual, weight, eps)``."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="post-MoE residual add + norm M=16", spec=dict(rows=16, hidden=6144, eps=1e-5)),
        Cell(why="post-MoE residual add + norm M=256", spec=dict(rows=256, hidden=6144, eps=1e-5)),
    )

    def __call__(
        self,
        routed: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        return fused_add_shared_residual_rmsnorm(routed, shared, residual, weight, eps=eps)

    def reference(
        self,
        routed: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mlp = (routed.float() + shared.float()).to(torch.bfloat16)
        new_res = (residual.float() + mlp.float()).to(torch.bfloat16)
        x = new_res.double()
        inv_rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        return (x * inv_rms * weight.double()).to(torch.bfloat16), new_res

    def is_valid(
        self,
        routed: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> None:
        del eps
        if (
            routed.shape != shared.shape
            or routed.shape != residual.shape
            or routed.shape[1] != _HIDDEN
        ):
            raise ValueError(f"routed/shared/residual must match [M, {_HIDDEN}]")
        if weight.shape != (_HIDDEN,):
            raise ValueError(f"weight must be [{_HIDDEN}]")


class FusedFp8SharedExpertLowMOp(OpWrapper):
    """SM103 Split-K DSMEM cluster FP8 shared expert ``M <= 128``."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="TP4 shared MLP M=96", spec=dict(m=96, inter=1024, hidden=6144)),
        Cell(why="DEP4 shared MLP M=128", spec=dict(m=128, inter=4096, hidden=6144)),
    )

    def __call__(
        self,
        x: torch.Tensor,
        w_gu: torch.Tensor,
        ws_gu: torch.Tensor,
        w_dn: torch.Tensor,
        ws_dn: torch.Tensor,
    ) -> torch.Tensor:
        return fused_fp8_shared_expert_low_m(x, w_gu, ws_gu, w_dn, ws_dn)

    def reference(
        self,
        x: torch.Tensor,
        w_gu: torch.Tensor,
        ws_gu: torch.Tensor,
        w_dn: torch.Tensor,
        ws_dn: torch.Tensor,
    ) -> torch.Tensor:
        xq, xs = fp8_quantize_1x128_packed_ue8m0.reference(x)
        gu = fp8_prequantized_swap_ab_gemm.reference(xq, xs, w_gu, ws_gu, torch.bfloat16, True)
        k = gu.shape[1] // 2
        act = (torch.nn.functional.silu(gu[:, :k].float()) * gu[:, k:].float()).to(torch.bfloat16)
        aq, as_ = fp8_quantize_1x128_packed_ue8m0.reference(act)
        return fp8_prequantized_swap_ab_gemm.reference(aq, as_, w_dn, ws_dn, torch.bfloat16, True)

    def is_valid(
        self,
        x: torch.Tensor,
        w_gu: torch.Tensor,
        ws_gu: torch.Tensor,
        w_dn: torch.Tensor,
        ws_dn: torch.Tensor,
    ) -> None:
        if x.dtype != torch.bfloat16 or x.dim() != 2 or w_gu.shape[1] != x.shape[1]:
            raise ValueError("x and w_gu K dimensions must match")
        if w_dn.shape[0] != x.shape[1] or w_gu.shape[0] != 2 * w_dn.shape[1]:
            raise ValueError("w_gu and w_dn dimensions must match SwiGLU shared MLP")
        if ws_gu.dtype != torch.int32 or ws_dn.dtype != torch.int32:
            raise ValueError("weight scales must be int32 DeepGEMM packed scales")


fused_router_topk_nvfp4_quant_op = FusedRouterTopkNvfp4QuantOp()
fused_add_shared_residual_rmsnorm_op = FusedAddSharedResidualRmsnormOp()
fused_fp8_shared_expert_low_m_op = FusedFp8SharedExpertLowMOp()


def _is_sm103_4gpu_geometry(world: int, hidden: int, num_experts: int, topk: int, dev: int) -> bool:
    return (
        world == _WORLD
        and hidden == _HIDDEN
        and num_experts == _NUM_EXPERTS
        and topk == _TOP_K
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(dev) == (10, 3)
    )


def _run_shared_expert(
    o: torch.Tensor,
    mlp_gu: torch.Tensor,
    mlp_gu_s: torch.Tensor,
    mlp_dn: torch.Tensor,
    mlp_dn_s: torch.Tensor,
    *,
    use_opt: bool,
) -> torch.Tensor:
    m = o.shape[0]
    if m == 0:
        return torch.empty_like(o)
    low_m_max = _SHARED_LOW_M_MAX_DEP4 if mlp_dn.shape[1] >= 4096 else _SHARED_LOW_M_MAX_TP4
    if use_opt and m <= low_m_max and o.is_contiguous():
        return fused_fp8_shared_expert_low_m_op(o, mlp_gu, mlp_gu_s, mlp_dn, mlp_dn_s)
    oq, os_ = fp8_quantize_1x128_packed_ue8m0(o)
    gu = fp8_prequantized_swap_ab_gemm(oq, os_, mlp_gu, mlp_gu_s, torch.bfloat16, True)
    if use_opt:
        aq, as_ = silu_and_mul_fp8_quant(gu)
    else:
        act = flashinfer_silu_and_mul(gu)
        aq, as_ = fp8_quantize_1x128_packed_ue8m0(act)
    return fp8_prequantized_swap_ab_gemm(aq, as_, mlp_dn, mlp_dn_s, torch.bfloat16, True)


def _run_router_and_quant(
    o: torch.Tensor,
    router_t: torch.Tensor,
    router_rm: torch.Tensor,
    gscale: torch.Tensor,
    topk: int,
    *,
    use_fused: bool,
    weights_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m = o.shape[0]
    if use_fused and (m <= 12 or m >= 48):
        return fused_router_topk_nvfp4_quant_op(o, router_rm, gscale, weights_dtype=weights_dtype)
    logits = cublas_mm(o, router_t, None, torch.float32)
    ids, rw = renorm_moe_routing_op(logits, topk, weights_dtype)
    xq, xs = fp4_quantize(o, gscale, _NVFP4_SF_VEC, False, _NVFP4_SF_LINEAR)
    return ids, rw, xq, xs


def _pick_sharp_ar_mode(m: int) -> str:
    return "twoshot_tiled_1k" if 768 <= m <= 1536 else "twoshot_sharp"


class Tp4MoeDispatcher:
    """Unified per-shape MoE + closing collective dispatcher for SM103 TP4."""

    def __init__(
        self,
        core: Any,
        flags: ML4MoeFlags,
        side_stream: torch.cuda.Stream,
        sharp_ws: SharpARWorkspace | None,
        dec_ws: ML4PersistentDecodeWorkspace | None,
        nccl_ar_args: dict[str, Any] | None,
    ) -> None:
        self.core = core
        self.flags = flags
        self.side_stream = side_stream
        self.sharp_ws = sharp_ws
        self.dec_ws = dec_ws
        self.nccl_ar_args = nccl_ar_args

    def _run_closing_ar(
        self,
        routed: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        norm_w: torch.Tensor,
    ) -> torch.Tensor:
        m = routed.shape[0]
        if (
            self.flags.sharp_ar
            and self.sharp_ws is not None
            and _SHARP_AR_MIN_M <= m <= min(_SHARP_AR_MAX_M, self.sharp_ws.max_rows)
        ):
            return sharp_dual_allreduce_add_rmsnorm_op(
                routed, shared, residual, norm_w, self.sharp_ws, mode=_pick_sharp_ar_mode(m)
            )
        if self.flags.sharp_ar and self.nccl_ar_args is not None and m > _SHARP_AR_MAX_M:
            total = torch.add(routed, shared)
            reduced = allreduce(
                input=total,
                residual=None,
                norm_weight=None,
                scale=None,
                bias=None,
                op=int(AllReduceFusionOp.NONE),
                eps=self.core.eps,
                trigger_completion_at_end=False,
                **self.nccl_ar_args,
            )
            assert isinstance(reduced, torch.Tensor)
            residual.add_(reduced)
            return flashinfer_rmsnorm(residual, norm_w, self.core.eps)
        return allreduce_add2_rmsnorm(
            routed, shared, residual, norm_w, torch.empty_like(shared), self.core._lamport
        )

    def run_moe_and_ar(
        self,
        o: torch.Tensor,
        residual: torch.Tensor,
        L: Any,
        *,
        xq: torch.Tensor | None = None,
        xs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        core = self.core
        m_obj = L.moe
        m = o.shape[0]
        if m == 0:
            return torch.empty_like(o)
        main_s = torch.cuda.current_stream()

        if self.dec_ws is not None and _PERSISTENT_TP4_MIN_M <= m <= _PERSISTENT_TP4_MAX_M:
            self.side_stream.wait_stream(main_s)
            with torch.cuda.stream(self.side_stream):
                shared = _run_shared_expert(
                    o, L.mlp_gu, L.mlp_gu_s, L.mlp_dn, L.mlp_dn_s, use_opt=self.flags.shared_opt
                )
            out = torch.empty_like(o)
            return self.dec_ws.run_tp4(
                o,
                m_obj.router_rm,
                m_obj.router,
                m_obj.gscale,
                m_obj.fc1_w,
                m_obj.fc1_s,
                m_obj.fc2_w,
                m_obj.fc2_s,
                m_obj.out1,
                m_obj.out1_gate,
                m_obj.out2,
                shared,
                residual,
                L.next_norm,
                out,
                spare_sms=8,
                shared_stream=self.side_stream,
            )

        self.side_stream.wait_stream(main_s)
        with torch.cuda.stream(self.side_stream):
            shared = _run_shared_expert(
                o, L.mlp_gu, L.mlp_gu_s, L.mlp_dn, L.mlp_dn_s, use_opt=self.flags.shared_opt
            )
        if xq is not None and xs is not None:
            logits = cublas_mm(o, m_obj.router, None, torch.float32)
            ids, rw = renorm_moe_routing_op(logits, core.topk, torch.bfloat16)
        else:
            ids, rw, xq, xs = _run_router_and_quant(
                o,
                m_obj.router,
                m_obj.router_rm,
                m_obj.gscale,
                core.topk,
                use_fused=self.flags.fused_router_quant,
                weights_dtype=torch.bfloat16,
            )
        routed = fp4_block_scale_moe_runner(
            None,
            None,
            xq,
            xs.reshape(-1).view(torch.float8_e4m3fn),
            m_obj.fc1_w,
            m_obj.fc1_s,
            None,
            None,
            None,
            None,
            m_obj.fc2_w,
            m_obj.fc2_s,
            None,
            m_obj.out1,
            m_obj.out1_gate,
            m_obj.out2,
            core.num_experts,
            core.topk,
            None,
            None,
            core.moe_inter,
            core.expert_offset,
            core.local_experts,
            None,
            _MOE_ROUTING_METHOD,
            True,
            _MOE_ACT_SWIGLU,
            topk_weights=rw,
            topk_ids=ids,
            tune_max_num_tokens=core.max_num_tokens,
        )[0]
        main_s.wait_stream(self.side_stream)
        return self._run_closing_ar(routed, shared, residual, L.next_norm)


class Dep4MoeDispatcher:
    """Unified per-shape MoE + ragged NVLink-5 SHARP dispatcher for SM103 DEP4."""

    def __init__(
        self,
        core: Any,
        flags: ML4MoeFlags,
        dep_ws: Dep4SharpWorkspace,
        dec_ws: ML4PersistentDecodeWorkspace | None,
    ) -> None:
        self.core = core
        self.flags = flags
        self.dep_ws = dep_ws
        self.dec_ws = dec_ws

    @property
    def max_total_rows(self) -> int:
        return self.dep_ws.max_total_rows

    def _run_local_dispatch(
        self,
        o: torch.Tensor,
        m_obj: Any,
        row_offset: int,
        m_local: int,
        m_tot: int,
        slot: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = o.device
        if m_local > 0:
            ids_l, rw_l, xq_l, xs_l = _run_router_and_quant(
                o,
                m_obj.router,
                m_obj.router_rm,
                m_obj.gscale,
                self.core.topk,
                use_fused=self.flags.fused_router_quant,
                weights_dtype=torch.float32,
            )
            xs_2d = xs_l.reshape(m_local, _HIDDEN // _NVFP4_SF_VEC)
        else:
            xq_l = torch.empty((0, _HIDDEN // 2), dtype=torch.uint8, device=dev)
            xs_2d = torch.empty((0, _HIDDEN // _NVFP4_SF_VEC), dtype=torch.uint8, device=dev)
            ids_l = torch.empty((0, _TOP_K), dtype=torch.int32, device=dev)
            rw_l = torch.empty((0, _TOP_K), dtype=torch.float32, device=dev)
        return self.dep_ws.dispatch(xq_l, xs_2d, ids_l, rw_l, row_offset, m_local, m_tot, slot=slot)

    def run_moe_res_norm(
        self,
        o: torch.Tensor,
        residual: torch.Tensor,
        L: Any,
        *,
        counts: Sequence[int],
        layer_idx: int,
    ) -> torch.Tensor:
        core = self.core
        m_obj = L.moe
        rank = core.dp_rank
        m_local = int(counts[rank])
        m_tot = int(sum(counts))
        if m_tot == 0:
            return torch.empty_like(o)
        row_offset = int(sum(counts[:rank]))
        slot = layer_idx & 1
        main_s = torch.cuda.current_stream()
        side = core._side_stream

        if self.dec_ws is not None and m_tot <= min(_PERSISTENT_DEP4_MAX_MTOT, self.dec_ws.max_m):
            side.wait_stream(main_s)
            with torch.cuda.stream(side):
                shared = _run_shared_expert(
                    o, L.mlp_gu, L.mlp_gu_s, L.mlp_dn, L.mlp_dn_s, use_opt=self.flags.shared_opt
                )
            xq_all, xs_all, ids_all, w_all = self._run_local_dispatch(
                o, m_obj, row_offset, m_local, m_tot, slot
            )
            out = torch.empty_like(o)
            return self.dec_ws.run_dep4_moe_and_combine(
                xq_all,
                xs_all,
                ids_all,
                w_all,
                m_obj.fc1_w,
                m_obj.fc1_s,
                m_obj.fc2_w,
                m_obj.fc2_s,
                m_obj.out1,
                m_obj.out1_gate,
                m_obj.out2,
                shared,
                residual,
                L.next_norm,
                out,
                self.dep_ws,
                row_offset,
                m_local,
                slot,
                local_start=core.expert_offset,
                spare_sms=8,
                shared_stream=side,
            )

        max_rc = max(counts)
        use_bal_shared = (
            self.flags.dep4_balanced_shared
            and max_rc >= _BAL_SHARED_MIN_MAX_RANK
            and max_rc > 1.5 * (m_tot / float(_WORLD))
            and m_tot <= _BAL_SHARED_MAX_MTOT
        )

        if use_bal_shared:
            dev = o.device
            if m_local > 0:
                oq_l, os_l = fp8_quantize_1x128_packed_ue8m0(o)
            else:
                oq_l = torch.empty((0, _HIDDEN), dtype=torch.float8_e4m3fn, device=dev)
                os_l = torch.empty((0, _HIDDEN // 512), dtype=torch.int32, device=dev)
            xq_all, xs_all, ids_all, w_all = self._run_local_dispatch(
                o, m_obj, row_offset, m_local, m_tot, slot
            )
            sl_fp8, sl_sf, sl_start, sl_m = self.dep_ws.balanced_shared_dispatch_fp8(
                oq_l, os_l, row_offset, m_local, m_tot
            )
            side.wait_stream(main_s)
            with torch.cuda.stream(side):
                if sl_m > 0:
                    gu = fp8_prequantized_swap_ab_gemm(
                        sl_fp8, sl_sf, L.mlp_gu, L.mlp_gu_s, torch.bfloat16, True
                    )
                    if self.flags.shared_opt:
                        aq, as_ = silu_and_mul_fp8_quant(gu)
                    else:
                        act = flashinfer_silu_and_mul(gu)
                        aq, as_ = fp8_quantize_1x128_packed_ue8m0(act)
                    sh_sl = fp8_prequantized_swap_ab_gemm(
                        aq, as_, L.mlp_dn, L.mlp_dn_s, torch.bfloat16, True
                    )
                else:
                    sh_sl = torch.empty((0, _HIDDEN), dtype=torch.bfloat16, device=dev)
                shared = self.dep_ws.balanced_shared_push_bf16(
                    sh_sl, sl_start, sl_m, row_offset, m_local
                )
        else:
            side.wait_stream(main_s)
            with torch.cuda.stream(side):
                shared = _run_shared_expert(
                    o, L.mlp_gu, L.mlp_gu_s, L.mlp_dn, L.mlp_dn_s, use_opt=self.flags.shared_opt
                )
            xq_all, xs_all, ids_all, w_all = self._run_local_dispatch(
                o, m_obj, row_offset, m_local, m_tot, slot
            )

        comb = self.dep_ws.combine_buffer(m_tot, slot=slot)
        tune_max = core.expert_tune_tokens or 65536
        fp4_block_scale_moe_runner(
            None,
            None,
            xq_all,
            xs_all.reshape(-1).view(torch.float8_e4m3fn),
            m_obj.fc1_w,
            m_obj.fc1_s,
            None,
            None,
            None,
            None,
            m_obj.fc2_w,
            m_obj.fc2_s,
            None,
            m_obj.out1,
            m_obj.out1_gate,
            m_obj.out2,
            core.num_experts,
            core.topk,
            None,
            None,
            core.moe_inter,
            core.expert_offset,
            core.local_experts,
            None,
            _MOE_ROUTING_METHOD,
            True,
            _MOE_ACT_SWIGLU,
            topk_weights=w_all.to(torch.bfloat16),
            topk_ids=ids_all,
            output=comb,
            tune_max_num_tokens=tune_max,
        )
        main_s.wait_stream(side)
        return self.dep_ws.combine_add_shared_residual_rmsnorm(
            shared, residual, L.next_norm, row_offset, m_local, slot=slot
        )


def build_tp4_moe_dispatcher(core: Any) -> Tp4MoeDispatcher | None:
    """Build the SM103 TP4 unified MoE dispatcher in ``post_load_weights``, or ``None``."""
    flags = ML4MoeFlags()
    if not (
        flags.fused_router_quant or flags.shared_opt or flags.sharp_ar or flags.persistent_decode
    ):
        return None
    dev = torch.cuda.current_device()
    if not _is_sm103_4gpu_geometry(core.tp_size, core.hidden, core.num_experts, core.topk, dev):
        return None
    side_stream = torch.cuda.Stream(device=dev)
    sharp_ws = (
        build_sharp_ar_workspace(
            core.tp_rank,
            core.tp_size,
            max_rows=min(core.max_num_tokens, _SHARP_AR_MAX_M),
            eps=core.eps,
        )
        if flags.sharp_ar and core.max_num_tokens >= _SHARP_AR_MIN_M
        else None
    )
    dec_ws = (
        ML4PersistentDecodeWorkspace.create(
            rank=core.tp_rank,
            world=core.tp_size,
            num_local=core.local_experts,
            inter=core.moe_inter,
            max_m=_PERSISTENT_TP4_MAX_M,
            eps=core.eps,
            tp4=True,
            device=torch.device("cuda", dev),
        )
        if flags.persistent_decode
        else None
    )
    nccl_ar_args = (
        allreduce_group_args(core.model_config.mapping, strategy=int(AllReduceStrategy.NCCL))
        if flags.sharp_ar and core.max_num_tokens > _SHARP_AR_MAX_M
        else None
    )
    return Tp4MoeDispatcher(core, flags, side_stream, sharp_ws, dec_ws, nccl_ar_args)


def build_dep4_moe_dispatcher(core: Any) -> Dep4MoeDispatcher | None:
    """Build the SM103 DEP4 unified MoE dispatcher in ``post_load_weights``, or ``None``."""
    flags = ML4MoeFlags()
    if not flags.dep4_sharp:
        return None
    dev = torch.cuda.current_device()
    world = len(core.dp_group)
    if not _is_sm103_4gpu_geometry(world, core.hidden, core.num_experts, core.topk, dev):
        return None
    max_toks = int(getattr(core.model_config, "max_num_tokens", 16384) or 16384)
    dep_ws = build_dep4_sharp_workspace(
        core.dp_rank,
        world,
        max_total_rows=min(world * max_toks, 65536),
        eps=core.eps,
    )
    if dep_ws is None:
        return None
    dec_ws = (
        ML4PersistentDecodeWorkspace.create(
            rank=core.dp_rank,
            world=world,
            num_local=core.local_experts,
            inter=core.moe_inter,
            max_m=_PERSISTENT_DEP4_MAX_MTOT,
            eps=core.eps,
            tp4=False,
            device=torch.device("cuda", dev),
        )
        if flags.persistent_decode
        else None
    )
    return Dep4MoeDispatcher(core, flags, dep_ws, dec_ws)
