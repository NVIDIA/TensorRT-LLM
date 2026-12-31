# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unified SM103 MoE dispatchers and OpWrappers (``disp_m0`` TRTLLM-Gen + SHARP + low-M GEMV).

Combines verified zero-weight-duplication SM103 MoE paths:
- ``PersistentTp4MoeOp`` / ``PersistentDep4MoeCombineOp`` (`M <= 24` TP4 / `M_tot <= 24` DEP4);
- ``Dep4SharpDispatchOp`` / ``Dep4SharpCombineNormOp`` / ``Dep4BalancedSharedOp`` (NVLink-5 SHARP);
- ``FusedRouterTopkNvfp4QuantOp`` + ``FusedFp8SharedExpertLowMOp`` + ``SiluAndMulFp8Quant`` +
  ``SharpDualAllreduceAddRmsnorm``.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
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


def _rmsnorm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.double()
    inv_rms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * inv_rms * weight.double()).to(torch.bfloat16)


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
        return _rmsnorm_ref(new_res, weight, eps), new_res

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


class Dep4SharpDispatchOp(OpWrapper):
    """Ragged NVLink-5 SHARP SoA AllGather dispatch of NVFP4 activations + routing metadata."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="DEP4 balanced decode M=4/rank", spec=dict(counts=(4, 4, 4, 4), slot=0)),
        Cell(why="DEP4 ragged skew (0..16/rank)", spec=dict(counts=(0, 1, 4, 16), slot=1)),
    )

    def __call__(
        self,
        xq_local: torch.Tensor,
        xs_local: torch.Tensor,
        ids_local: torch.Tensor,
        w_local: torch.Tensor,
        workspace: Dep4SharpWorkspace,
        row_offset: int,
        num_local: int,
        total_rows: int,
        *,
        slot: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return workspace.dispatch(
            xq_local, xs_local, ids_local, w_local, row_offset, num_local, total_rows, slot=slot
        )

    def reference(
        self,
        xq_shards: Sequence[torch.Tensor],
        xs_shards: Sequence[torch.Tensor],
        ids_shards: Sequence[torch.Tensor],
        w_shards: Sequence[torch.Tensor],
        workspace: Dep4SharpWorkspace,
        row_offset: int,
        num_local: int,
        total_rows: int,
        *,
        slot: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del workspace, row_offset, num_local, total_rows, slot
        return (
            torch.cat(list(xq_shards), dim=0),
            torch.cat(list(xs_shards), dim=0),
            torch.cat(list(ids_shards), dim=0),
            torch.cat(list(w_shards), dim=0),
        )

    def is_valid(
        self,
        xq_local: torch.Tensor,
        xs_local: torch.Tensor,
        ids_local: torch.Tensor,
        w_local: torch.Tensor,
        workspace: Dep4SharpWorkspace,
        row_offset: int,
        num_local: int,
        total_rows: int,
        *,
        slot: int = 0,
    ) -> None:
        del slot
        assert row_offset >= 0 and num_local >= 0 and row_offset + num_local <= total_rows
        assert total_rows <= workspace.max_total_rows
        assert xq_local.shape == (num_local, _HIDDEN // 2) and xq_local.dtype == torch.uint8
        assert xs_local.shape == (num_local, _HIDDEN // _NVFP4_SF_VEC)
        assert xs_local.dtype == torch.uint8
        assert ids_local.shape == (num_local, _TOP_K) and ids_local.dtype == torch.int32
        assert w_local.shape == (num_local, _TOP_K) and w_local.dtype == torch.float32


class Dep4SharpCombineNormOp(OpWrapper):
    """NVSwitch SHARP ``multimem.ld_reduce`` DEP4 combine + shared + residual + RMSNorm."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="DEP4 balanced combine M=4/rank", spec=dict(counts=(4, 4, 4, 4), slot=0)),
        Cell(why="DEP4 ragged combine (0..16/rank)", spec=dict(counts=(0, 1, 4, 16), slot=1)),
    )

    def __call__(
        self,
        shared: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        workspace: Dep4SharpWorkspace,
        row_offset: int,
        num_local: int,
        slot: int,
    ) -> torch.Tensor:
        return workspace.combine_add_shared_residual_rmsnorm(
            shared, residual, weight, row_offset, num_local, slot=slot
        )

    def reference(
        self,
        comb_shards: Sequence[torch.Tensor],
        shared: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        workspace: Dep4SharpWorkspace,
        row_offset: int,
        num_local: int,
        slot: int,
    ) -> torch.Tensor:
        del slot
        routed = torch.stack([c[row_offset : row_offset + num_local].float() for c in comb_shards])
        routed_sum = routed.sum(dim=0).to(torch.bfloat16)
        new_res = (residual.float() + (routed_sum.float() + shared.float())).to(torch.bfloat16)
        return _rmsnorm_ref(new_res, weight, workspace.eps)

    def is_valid(
        self,
        shared: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        workspace: Dep4SharpWorkspace,
        row_offset: int,
        num_local: int,
        slot: int,
    ) -> None:
        del workspace, slot
        assert row_offset >= 0 and num_local >= 0
        assert shared.shape == (num_local, _HIDDEN) and residual.shape == (num_local, _HIDDEN)
        assert shared.dtype == torch.bfloat16 and residual.dtype == torch.bfloat16
        assert weight.shape == (_HIDDEN,) and weight.dtype == torch.bfloat16


class Dep4BalancedSharedOp(OpWrapper):
    """Cross-rank balanced FP8 shared-expert offload across 4 NVSwitch DEP4 ranks."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="DEP4 skewed prefill (0,0,0,128 -> 32/rank)",
            spec=dict(counts=(0, 0, 0, 128), inter=6144),
        ),
        Cell(
            why="DEP4 mixed prefill (8,16,32,200 -> ~64/rank)",
            spec=dict(counts=(8, 16, 32, 200), inter=6144),
        ),
    )

    def __call__(
        self,
        oq_local: torch.Tensor,
        os_local: torch.Tensor,
        mlp_gu: torch.Tensor,
        mlp_gu_s: torch.Tensor,
        mlp_dn: torch.Tensor,
        mlp_dn_s: torch.Tensor,
        workspace: Dep4SharpWorkspace,
        row_offset: int,
        num_local: int,
        total_rows: int,
        *,
        side_stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        sl_fp8, sl_sf, sl_start, sl_m = workspace.balanced_shared_dispatch_fp8(
            oq_local, os_local, row_offset, num_local, total_rows
        )
        dev = oq_local.device
        main_s = torch.cuda.current_stream()
        if side_stream is not None:
            # `sl_sf` wraps a temporary `main_s` tensor allocated inside `balanced_shared_dispatch_fp8`;
            # record its cross-stream read so `main_s` cannot recycle its storage before `side_stream` finishes.
            sl_sf.record_stream(side_stream)
            side_stream.wait_stream(main_s)
            ctx = torch.cuda.stream(side_stream)
        else:
            from contextlib import nullcontext

            ctx = nullcontext()
        with ctx:
            if sl_m > 0:
                gu = fp8_prequantized_swap_ab_gemm(
                    sl_fp8, sl_sf, mlp_gu, mlp_gu_s, torch.bfloat16, True
                )
                aq, as_ = silu_and_mul_fp8_quant(gu)
                sh_sl = fp8_prequantized_swap_ab_gemm(
                    aq, as_, mlp_dn, mlp_dn_s, torch.bfloat16, True
                )
            else:
                sh_sl = torch.empty((0, _HIDDEN), dtype=torch.bfloat16, device=dev)
            return workspace.balanced_shared_push_bf16(sh_sl, sl_start, sl_m, row_offset, num_local)

    def reference(
        self,
        oq_local: torch.Tensor,
        os_local: torch.Tensor,
        mlp_gu: torch.Tensor,
        mlp_gu_s: torch.Tensor,
        mlp_dn: torch.Tensor,
        mlp_dn_s: torch.Tensor,
        workspace: Dep4SharpWorkspace,
        row_offset: int,
        num_local: int,
        total_rows: int,
        *,
        side_stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        del workspace, row_offset, total_rows, side_stream
        if num_local == 0:
            return torch.empty((0, _HIDDEN), dtype=torch.bfloat16, device=oq_local.device)
        gu = fp8_prequantized_swap_ab_gemm.reference(
            oq_local, os_local, mlp_gu, mlp_gu_s, torch.bfloat16, True
        )
        k = gu.shape[1] // 2
        act = (torch.nn.functional.silu(gu[:, :k].float()) * gu[:, k:].float()).to(torch.bfloat16)
        aq, as_ = fp8_quantize_1x128_packed_ue8m0.reference(act)
        return fp8_prequantized_swap_ab_gemm.reference(
            aq, as_, mlp_dn, mlp_dn_s, torch.bfloat16, True
        )

    def is_valid(
        self,
        oq_local: torch.Tensor,
        os_local: torch.Tensor,
        mlp_gu: torch.Tensor,
        mlp_gu_s: torch.Tensor,
        mlp_dn: torch.Tensor,
        mlp_dn_s: torch.Tensor,
        workspace: Dep4SharpWorkspace,
        row_offset: int,
        num_local: int,
        total_rows: int,
        *,
        side_stream: torch.cuda.Stream | None = None,
    ) -> None:
        del workspace, side_stream
        assert row_offset >= 0 and num_local >= 0 and row_offset + num_local <= total_rows
        assert oq_local.shape == (num_local, _HIDDEN) and oq_local.dtype == torch.float8_e4m3fn
        assert os_local.shape[0] == num_local and os_local.dtype == torch.int32
        assert mlp_dn.shape[0] == _HIDDEN and mlp_gu.shape == (2 * mlp_dn.shape[1], _HIDDEN)
        assert mlp_gu_s.dtype == torch.int32 and mlp_dn_s.dtype == torch.int32


class PersistentTp4MoeOp(OpWrapper):
    """Persistent tcgen05 NVFP4 MoE + Lamport AllReduce + residual RMSNorm for SM103 TP4."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TP4 persistent decode B=1 (4 rows)",
            spec=dict(m=4, experts=128, inter=1536, topk=4),
        ),
        Cell(
            why="TP4 persistent decode B=4 (16 rows)",
            spec=dict(m=16, experts=128, inter=1536, topk=4),
        ),
    )

    def __call__(
        self,
        o: torch.Tensor,
        router_rm: torch.Tensor,
        router_col: torch.Tensor,
        gscale: torch.Tensor,
        w31: torch.Tensor,
        w31_sf: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
        scale_c: torch.Tensor,
        alpha1: torch.Tensor,
        alpha2: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        out: torch.Tensor,
        workspace: ML4PersistentDecodeWorkspace,
        *,
        spare_sms: int = 8,
        shared_stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        return workspace.run_tp4(
            o,
            router_rm,
            router_col,
            gscale,
            w31,
            w31_sf,
            w2,
            w2_sf,
            scale_c,
            alpha1,
            alpha2,
            shared,
            residual,
            norm_w,
            out,
            spare_sms=spare_sms,
            shared_stream=shared_stream,
        )

    def reference(
        self,
        o: torch.Tensor,
        router_rm: torch.Tensor,
        router_col: torch.Tensor,
        gscale: torch.Tensor,
        w31_shards: Sequence[torch.Tensor],
        w31_sf_shards: Sequence[torch.Tensor],
        w2_shards: Sequence[torch.Tensor],
        w2_sf_shards: Sequence[torch.Tensor],
        scale_c_shards: Sequence[torch.Tensor],
        alpha1_shards: Sequence[torch.Tensor],
        alpha2_shards: Sequence[torch.Tensor],
        shared_shards: Sequence[torch.Tensor],
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        out: torch.Tensor,
        workspace: ML4PersistentDecodeWorkspace,
        *,
        spare_sms: int = 8,
        shared_stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        del router_rm, out, spare_sms, shared_stream
        logits = cublas_mm.reference(o, router_col, None, torch.float32)
        ids, rw = renorm_moe_routing_op.reference(logits, _TOP_K, torch.bfloat16)
        xq, xs = fp4_quantize.reference(o, gscale, _NVFP4_SF_VEC, False, _NVFP4_SF_LINEAR)
        routed_sum = torch.zeros_like(residual, dtype=torch.float32)
        shared_sum = torch.stack([s.float() for s in shared_shards]).sum(dim=0)
        for r in range(workspace.world):
            routed_r = fp4_block_scale_moe_runner(
                None,
                None,
                xq,
                xs.reshape(-1).view(torch.float8_e4m3fn),
                w31_shards[r],
                w31_sf_shards[r],
                None,
                None,
                None,
                None,
                w2_shards[r],
                w2_sf_shards[r],
                None,
                scale_c_shards[r],
                alpha1_shards[r],
                alpha2_shards[r],
                _NUM_EXPERTS,
                _TOP_K,
                None,
                None,
                workspace.inter,
                0,
                workspace.num_local,
                None,
                _MOE_ROUTING_METHOD,
                True,
                _MOE_ACT_SWIGLU,
                topk_weights=rw,
                topk_ids=ids,
                tune_max_num_tokens=workspace.max_m,
            )[0]
            routed_sum.add_(routed_r.float())
        new_res = (residual.float() + routed_sum + shared_sum).to(torch.bfloat16)
        return _rmsnorm_ref(new_res, norm_w, workspace.eps)

    def is_valid(
        self,
        o: torch.Tensor,
        router_rm: torch.Tensor,
        router_col: torch.Tensor,
        gscale: torch.Tensor,
        w31: torch.Tensor,
        w31_sf: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
        scale_c: torch.Tensor,
        alpha1: torch.Tensor,
        alpha2: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        out: torch.Tensor,
        workspace: ML4PersistentDecodeWorkspace,
        *,
        spare_sms: int = 8,
        shared_stream: torch.cuda.Stream | None = None,
    ) -> None:
        del router_col, gscale, w31, w31_sf, w2, w2_sf, scale_c, alpha1, alpha2
        del spare_sms, shared_stream
        m = o.shape[0]
        assert 1 <= m <= workspace.max_m
        assert o.shape == (m, _HIDDEN) and shared.shape == (m, _HIDDEN)
        assert residual.shape == (m, _HIDDEN) and out.shape == (m, _HIDDEN)
        assert router_rm.shape == (_NUM_EXPERTS, _HIDDEN)
        assert norm_w.shape == (_HIDDEN,)


class PersistentDep4MoeCombineOp(OpWrapper):
    """Persistent tcgen05 NVFP4 DEP4 MoE + NVSwitch SHARP combine + residual RMSNorm."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="DEP4 persistent decode 1/rank (4 total rows)",
            spec=dict(counts=(1, 1, 1, 1), inter=6144, slot=0),
        ),
        Cell(
            why="DEP4 persistent ragged (0,1,4,8 -> 13 total rows)",
            spec=dict(counts=(0, 1, 4, 8), inter=6144, slot=1),
        ),
    )

    def __call__(
        self,
        xq_all: torch.Tensor,
        xs_all: torch.Tensor,
        ids_all: torch.Tensor,
        w_all: torch.Tensor,
        w31: torch.Tensor,
        w31_sf: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
        scale_c: torch.Tensor,
        alpha1: torch.Tensor,
        alpha2: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        out: torch.Tensor,
        workspace: ML4PersistentDecodeWorkspace,
        dep_ws: Dep4SharpWorkspace,
        row_offset: int,
        num_local_rows: int,
        slot: int,
        *,
        local_start: int,
        spare_sms: int = 8,
        shared_stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        return workspace.run_dep4_moe_and_combine(
            xq_all,
            xs_all,
            ids_all,
            w_all,
            w31,
            w31_sf,
            w2,
            w2_sf,
            scale_c,
            alpha1,
            alpha2,
            shared,
            residual,
            norm_w,
            out,
            dep_ws,
            row_offset,
            num_local_rows,
            slot,
            local_start=local_start,
            spare_sms=spare_sms,
            shared_stream=shared_stream,
        )

    def reference(
        self,
        xq_all: torch.Tensor,
        xs_all: torch.Tensor,
        ids_all: torch.Tensor,
        w_all: torch.Tensor,
        w31_shards: Sequence[torch.Tensor],
        w31_sf_shards: Sequence[torch.Tensor],
        w2_shards: Sequence[torch.Tensor],
        w2_sf_shards: Sequence[torch.Tensor],
        scale_c_shards: Sequence[torch.Tensor],
        alpha1_shards: Sequence[torch.Tensor],
        alpha2_shards: Sequence[torch.Tensor],
        shared: torch.Tensor,
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        out: torch.Tensor,
        workspace: ML4PersistentDecodeWorkspace,
        dep_ws: Dep4SharpWorkspace,
        row_offset: int,
        num_local_rows: int,
        slot: int,
        *,
        local_start: int,
        spare_sms: int = 8,
        shared_stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        del out, dep_ws, slot, local_start, spare_sms, shared_stream
        routed_sum = torch.zeros_like(residual, dtype=torch.float32)
        w_bf16 = w_all.to(torch.bfloat16)
        for r in range(workspace.world):
            routed_r = fp4_block_scale_moe_runner(
                None,
                None,
                xq_all,
                xs_all.reshape(-1).view(torch.float8_e4m3fn),
                w31_shards[r],
                w31_sf_shards[r],
                None,
                None,
                None,
                None,
                w2_shards[r],
                w2_sf_shards[r],
                None,
                scale_c_shards[r],
                alpha1_shards[r],
                alpha2_shards[r],
                _NUM_EXPERTS,
                _TOP_K,
                None,
                None,
                workspace.inter,
                r * workspace.num_local,
                workspace.num_local,
                None,
                _MOE_ROUTING_METHOD,
                True,
                _MOE_ACT_SWIGLU,
                topk_weights=w_bf16,
                topk_ids=ids_all,
                tune_max_num_tokens=workspace.max_m,
            )[0]
            routed_sum.add_(routed_r[row_offset : row_offset + num_local_rows].float())
        new_res = (residual.float() + routed_sum + shared.float()).to(torch.bfloat16)
        return _rmsnorm_ref(new_res, norm_w, workspace.eps)

    def is_valid(
        self,
        xq_all: torch.Tensor,
        xs_all: torch.Tensor,
        ids_all: torch.Tensor,
        w_all: torch.Tensor,
        w31: torch.Tensor,
        w31_sf: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
        scale_c: torch.Tensor,
        alpha1: torch.Tensor,
        alpha2: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        out: torch.Tensor,
        workspace: ML4PersistentDecodeWorkspace,
        dep_ws: Dep4SharpWorkspace,
        row_offset: int,
        num_local_rows: int,
        slot: int,
        *,
        local_start: int,
        spare_sms: int = 8,
        shared_stream: torch.cuda.Stream | None = None,
    ) -> None:
        del w31, w31_sf, w2, w2_sf, scale_c, alpha1, alpha2
        del dep_ws, slot, local_start, spare_sms, shared_stream
        m_tot = xq_all.shape[0]
        assert 1 <= m_tot <= workspace.max_m
        assert row_offset >= 0 and num_local_rows >= 0 and row_offset + num_local_rows <= m_tot
        assert xs_all.shape == (m_tot, _HIDDEN // _NVFP4_SF_VEC)
        assert ids_all.shape == (m_tot, _TOP_K) and w_all.shape == (m_tot, _TOP_K)
        assert shared.shape == (num_local_rows, _HIDDEN)
        assert residual.shape == (num_local_rows, _HIDDEN) and out.shape == (
            num_local_rows,
            _HIDDEN,
        )
        assert norm_w.shape == (_HIDDEN,)


fused_router_topk_nvfp4_quant_op = FusedRouterTopkNvfp4QuantOp()
fused_add_shared_residual_rmsnorm_op = FusedAddSharedResidualRmsnormOp()
fused_fp8_shared_expert_low_m_op = FusedFp8SharedExpertLowMOp()
dep4_sharp_dispatch_op = Dep4SharpDispatchOp()
dep4_sharp_combine_norm_op = Dep4SharpCombineNormOp()
dep4_balanced_shared_op = Dep4BalancedSharedOp()
persistent_tp4_moe_op = PersistentTp4MoeOp()
persistent_dep4_moe_combine_op = PersistentDep4MoeCombineOp()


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
) -> torch.Tensor:
    m = o.shape[0]
    if m == 0:
        return torch.empty_like(o)
    low_m_max = _SHARED_LOW_M_MAX_DEP4 if mlp_dn.shape[1] >= 4096 else _SHARED_LOW_M_MAX_TP4
    if m <= low_m_max and o.is_contiguous():
        return fused_fp8_shared_expert_low_m_op(o, mlp_gu, mlp_gu_s, mlp_dn, mlp_dn_s)
    oq, os_ = fp8_quantize_1x128_packed_ue8m0(o)
    gu = fp8_prequantized_swap_ab_gemm(oq, os_, mlp_gu, mlp_gu_s, torch.bfloat16, True)
    aq, as_ = silu_and_mul_fp8_quant(gu)
    return fp8_prequantized_swap_ab_gemm(aq, as_, mlp_dn, mlp_dn_s, torch.bfloat16, True)


def _run_router_and_quant(
    o: torch.Tensor,
    router_t: torch.Tensor,
    router_rm: torch.Tensor,
    gscale: torch.Tensor,
    topk: int,
    *,
    weights_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m = o.shape[0]
    if m <= 12 or m >= 48:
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
        side_stream: torch.cuda.Stream,
        sharp_ws: SharpARWorkspace | None,
        dec_ws: ML4PersistentDecodeWorkspace | None,
        nccl_ar_args: dict[str, Any] | None,
    ) -> None:
        self.core = core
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
        if self.sharp_ws is not None and _SHARP_AR_MIN_M <= m <= min(
            _SHARP_AR_MAX_M, self.sharp_ws.max_rows
        ):
            return sharp_dual_allreduce_add_rmsnorm_op(
                routed, shared, residual, norm_w, self.sharp_ws, mode=_pick_sharp_ar_mode(m)
            )
        if self.nccl_ar_args is not None and m > _SHARP_AR_MAX_M:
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
                shared = _run_shared_expert(o, L.mlp_gu, L.mlp_gu_s, L.mlp_dn, L.mlp_dn_s)
            out = torch.empty_like(o)
            return persistent_tp4_moe_op(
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
                self.dec_ws,
                spare_sms=8,
                shared_stream=self.side_stream,
            )

        self.side_stream.wait_stream(main_s)
        with torch.cuda.stream(self.side_stream):
            shared = _run_shared_expert(o, L.mlp_gu, L.mlp_gu_s, L.mlp_dn, L.mlp_dn_s)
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
        dep_ws: Dep4SharpWorkspace,
        dec_ws: ML4PersistentDecodeWorkspace | None,
    ) -> None:
        self.core = core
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
                weights_dtype=torch.float32,
            )
            xs_2d = xs_l.reshape(m_local, _HIDDEN // _NVFP4_SF_VEC)
        else:
            xq_l = torch.empty((0, _HIDDEN // 2), dtype=torch.uint8, device=dev)
            xs_2d = torch.empty((0, _HIDDEN // _NVFP4_SF_VEC), dtype=torch.uint8, device=dev)
            ids_l = torch.empty((0, _TOP_K), dtype=torch.int32, device=dev)
            rw_l = torch.empty((0, _TOP_K), dtype=torch.float32, device=dev)
        return dep4_sharp_dispatch_op(
            xq_l, xs_2d, ids_l, rw_l, self.dep_ws, row_offset, m_local, m_tot, slot=slot
        )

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
                shared = _run_shared_expert(o, L.mlp_gu, L.mlp_gu_s, L.mlp_dn, L.mlp_dn_s)
            xq_all, xs_all, ids_all, w_all = self._run_local_dispatch(
                o, m_obj, row_offset, m_local, m_tot, slot
            )
            out = torch.empty_like(o)
            return persistent_dep4_moe_combine_op(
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
                self.dec_ws,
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
            max_rc >= _BAL_SHARED_MIN_MAX_RANK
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
            shared = dep4_balanced_shared_op(
                oq_l,
                os_l,
                L.mlp_gu,
                L.mlp_gu_s,
                L.mlp_dn,
                L.mlp_dn_s,
                self.dep_ws,
                row_offset,
                m_local,
                m_tot,
                side_stream=side,
            )
        else:
            side.wait_stream(main_s)
            with torch.cuda.stream(side):
                shared = _run_shared_expert(o, L.mlp_gu, L.mlp_gu_s, L.mlp_dn, L.mlp_dn_s)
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
        return dep4_sharp_combine_norm_op(
            shared, residual, L.next_norm, self.dep_ws, row_offset, m_local, slot
        )


def build_tp4_moe_dispatcher(core: Any) -> Tp4MoeDispatcher | None:
    """Build the SM103 TP4 unified MoE dispatcher in ``post_load_weights``, or ``None``."""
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
        if core.max_num_tokens >= _SHARP_AR_MIN_M
        else None
    )
    dec_ws = ML4PersistentDecodeWorkspace.create(
        rank=core.tp_rank,
        world=core.tp_size,
        num_local=core.local_experts,
        inter=core.moe_inter,
        max_m=_PERSISTENT_TP4_MAX_M,
        eps=core.eps,
        tp4=True,
        device=torch.device("cuda", dev),
    )
    nccl_ar_args = (
        allreduce_group_args(core.model_config.mapping, strategy=int(AllReduceStrategy.NCCL))
        if core.max_num_tokens > _SHARP_AR_MAX_M
        else None
    )
    return Tp4MoeDispatcher(core, side_stream, sharp_ws, dec_ws, nccl_ar_args)


def build_dep4_moe_dispatcher(core: Any) -> Dep4MoeDispatcher | None:
    """Build the SM103 DEP4 unified MoE dispatcher in ``post_load_weights``, or ``None``."""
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
    dec_ws = ML4PersistentDecodeWorkspace.create(
        rank=core.dp_rank,
        world=world,
        num_local=core.local_experts,
        inter=core.moe_inter,
        max_m=_PERSISTENT_DEP4_MAX_MTOT,
        eps=core.eps,
        tp4=False,
        device=torch.device("cuda", dev),
    )
    return Dep4MoeDispatcher(core, dep_ws, dec_ws)
