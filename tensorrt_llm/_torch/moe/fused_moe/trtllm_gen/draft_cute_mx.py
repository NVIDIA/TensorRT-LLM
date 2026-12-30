# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention-TP DSpark draft MoE's routed part on SM107: one fused router launch and the CuTe MXFP8 x MXFP4 FC1 /
FC2 pair, a fixed form with the TRTLLM-Gen tile-8 cubin pair's bits on every server and rank."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import List, Optional

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

# TRTLLM_ENABLE_PDL, read once at import: no per-call environment read on the forward path (P0.2).
_ENABLE_PDL = get_env_enable_pdl()

#: Most tokens of a call on the CuTe MXFP8 x MXFP4 pair: the draft route launch's tables hold 8.
MX_MAX_TOKENS = 8
#: The tile K of the FC2 cubin the CuTe FC2 stands in for (its K split).
MX_FC2_CUBIN_TILE_K = 512
#: SMs the CuTe FC1 leaves to the shared expert beside it (at most 12 tokens, on a device of at least 192 SMs).
MX_FC1_RESERVE_SMS = 28
#: SMs the CuTe FC2 leaves to the boundary that polls its rows in a Lamport FC2 buffer.
MX_FC2_LAMPORT_RESERVE_SMS = 32
# The TEP16 layout's draft schedule of the pair: launch parameters only, the same bits.
_TEP16_FC1 = dict(reserve_sms=16, release_kt=16, last_wave_pdl=False)
_TEP16_FC2 = dict(num_stages=10, wide_prefetch=-1, early_exit=True)
#: (PDL) of the pair launches compiled outside a CUDA-graph capture in this process.
_MX_WARM: set = set()


def cute_mx_fits(args: SimpleNamespace, num_tokens: int, top_k: int, num_local: int) -> bool:
    """Whether :func:`run_cute_fc1_fc2_mx` takes this MXFP4 x MXFP8 call (host checks only): SM107, bias-free SwiGLU,
    MXFP8 activations with linear UE8M0 scales, 1 to :data:`MX_MAX_TOKENS` tokens and the runner's weight layout."""
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
    from tensorrt_llm._utils import get_sm_version

    if (
        get_sm_version() != 107
        or not IS_CUTLASS_DSL_AVAILABLE
        or not 0 < num_tokens <= MX_MAX_TOKENS
    ):
        return False
    if any(
        t is not None for t in (args.gemm1_bias, args.gemm1_alpha, args.gemm1_beta, args.gemm2_bias)
    ):
        return False
    x, x_sf = args.hidden_states, args.hidden_states_scale
    w13, w13_sf, w2, w2_sf = (
        args.gemm1_weights,
        args.gemm1_weights_scale,
        args.gemm2_weights,
        args.gemm2_weights_scale,
    )
    inter = int(args.intermediate_size)
    valid = int(args.valid_intermediate_size or inter)
    if x.dim() != 2 or x.element_size() != 1 or x.shape[0] != num_tokens or not x.is_contiguous():
        return False
    hidden = x.shape[1]
    if x_sf is None or x_sf.numel() != num_tokens * hidden // 32 or not x_sf.is_contiguous():
        return False
    if (
        w13.dim() != 3
        or w13.element_size() != 1
        or tuple(w13.shape) != (num_local, 2 * inter, hidden // 2)
    ):
        return False
    if (
        w2.dim() != 3
        or w2.element_size() != 1
        or tuple(w2.shape) != (num_local, hidden, inter // 2)
    ):
        return False
    if w13_sf.element_size() != 1 or w2_sf.element_size() != 1:
        return False
    if (
        w13_sf.numel() != num_local * 2 * inter * hidden // 32
        or w2_sf.numel() != num_local * hidden * inter // 32
    ):
        return False
    if not all(t.is_contiguous() for t in (w13, w13_sf, w2, w2_sf)):
        return False
    clamp = args.gemm1_clamp_limit
    if clamp is not None and (
        clamp.dtype != torch.float32 or not clamp.is_contiguous() or clamp.numel() != num_local
    ):
        return False
    from tensorrt_llm._torch.kernels.blackwell.moe_lowm_fc1 import MX_TILE_K
    from tensorrt_llm._torch.kernels.blackwell.moe_lowm_fc1 import supports as fc1_supports
    from tensorrt_llm._torch.kernels.blackwell.moe_lowm_fc2_k128 import supports as fc2_supports

    return fc1_supports(w13.shape, MX_TILE_K, mx=True) and fc2_supports(
        w2.shape, MX_FC2_CUBIN_TILE_K, mx=True, k_valid=valid
    )


def draft_lamport_buffer(leaf, device) -> torch.Tensor:
    """All-0xFFFFFFFF bf16 ``[rows, H]`` Lamport FC2 buffer for the most FC2 rows of a call on ``leaf``.
    The ``lamport_out`` of the draft stages' calls: made at load, shared, as the calls run one at a time."""
    from . import decode_moe
    from .decode_front import max_num_tiles

    tile = decode_moe.TILE_N
    rows = (
        max_num_tiles(
            MX_MAX_TOKENS, leaf.routing_method.top_k, leaf.expert_size_per_partition, tile
        )
        * tile
    )
    return torch.full((rows, leaf.hidden_size), -1, dtype=torch.int16, device=device).view(
        torch.bfloat16
    )


def cute_mx_warm(use_pdl: bool) -> bool:
    """Whether :func:`run_cute_fc1_fc2_mx`'s launches of this PDL setting are compiled (they must be before a CUDA-graph
    capture: an eager call in this process ran them)."""
    return bool(use_pdl) in _MX_WARM


def run_cute_fc1_fc2_mx(
    args: SimpleNamespace,
    tables: torch.Tensor,
    top_k: int,
    num_local: int,
    lamport_out: Optional[torch.Tensor] = None,
    tep16: bool = False,
) -> List[torch.Tensor]:
    """The call on ``moe_lowm_fc1`` + ``moe_lowm_fc2_k128`` (``mx``) over tile-8 ``tables``; returns the runner's
    un-finalized triple, the FC2 rows (never 0xFFFFFFFF) at the head of ``lamport_out`` when given."""
    from tensorrt_llm._torch.kernels.blackwell.moe_lowm_fc1 import moe_lowm_fc1
    from tensorrt_llm._torch.kernels.blackwell.moe_lowm_fc2 import num_sms
    from tensorrt_llm._torch.kernels.blackwell.moe_lowm_fc2_k128 import (
        moe_lowm_fc2 as moe_lowm_fc2_mx,
    )

    from . import decode_moe
    from .decode_front import max_num_tiles

    decode_moe._LAST_FC2.ptr, decode_moe._LAST_FC2.node = 0, None
    x = args.hidden_states
    m, hidden = x.shape
    inter = int(args.intermediate_size)
    valid = int(args.valid_intermediate_size or inter)
    e2p, p2t, batch, limit, nct = (
        tables[0, : m * top_k],
        tables[1],
        tables[2],
        tables[3],
        tables[4, 0:1],
    )
    cap = max_num_tiles(m, top_k, num_local, decode_moe.TILE_N) * decode_moe.TILE_N
    dev = x.device
    h = torch.empty((cap, inter), dtype=torch.uint8, device=dev)
    hsf = torch.empty((cap * inter // 32,), dtype=torch.uint8, device=dev)
    if lamport_out is None:
        out = torch.empty((cap, hidden), dtype=torch.bfloat16, device=dev)
    else:
        if lamport_out.shape[0] < cap or lamport_out.shape[1] != hidden:
            raise ValueError(
                f"Lamport FC2 buffer {tuple(lamport_out.shape)} cannot hold {cap} x {hidden}"
            )
        out = lamport_out[:cap]
    side = m <= 12 and num_sms(dev) >= 192
    fc1 = dict(reserve_sms=MX_FC1_RESERVE_SMS if side else 0)
    fc2 = {}
    if tep16:
        fc1 = dict(_TEP16_FC1, reserve_sms=_TEP16_FC1["reserve_sms"] if side else 0)
        fc2 = _TEP16_FC2
    moe_lowm_fc1(
        x.view(torch.uint8),
        args.hidden_states_scale.view(torch.uint8).reshape(m, -1),
        p2t,
        args.gemm1_weights.view(torch.uint8),
        args.gemm1_weights_scale.view(torch.uint8),
        None,
        None,
        args.gemm1_clamp_limit,
        batch,
        limit,
        nct,
        h,
        hsf,
        mx=True,
        **fc1,
    )
    moe_lowm_fc2_mx(
        h,
        hsf,
        args.gemm2_weights.view(torch.uint8),
        args.gemm2_weights_scale.view(torch.uint8),
        None,
        batch,
        limit,
        nct,
        out,
        cubin_k_tile=MX_FC2_CUBIN_TILE_K,
        mma_k=64,
        mx=True,
        k_valid=valid,
        reserve_sms=0 if lamport_out is None else MX_FC2_LAMPORT_RESERVE_SMS,
        **fc2,
    )
    if not torch.cuda.is_current_stream_capturing():
        _MX_WARM.add(_ENABLE_PDL)
    return [out, args.topk_weights, e2p.view(m, top_k)]


@dataclass
class DraftCutePlan:
    """What :func:`draft_cute_run` launches for one draft MoE call (the host-side decisions of
    :func:`draft_cute_plan`)."""

    leaf: object  # the TrtllmTrtllmGenW4a8Mxfp4Mxfp8Impl expert bank
    gate: (
        torch.nn.Module
    )  # DeepseekV4Gate: ``weight`` [128, H] bf16, ``__call__`` the router GEMM (FP32 logits)
    bias: torch.Tensor  # FP32 [128] score-correction bias
    weights_dtype: (
        torch.dtype
    )  # the routing weights' dtype (``input_requirement.routing_scales_dtype``)
    tep16: bool = False  # the bank serves the TEP16 layout's draft (``head16.replica_layout``)


def _probe(leaf, rows: int, hidden: int) -> SimpleNamespace:
    """The call's operands as :func:`cute_mx_fits` checks them, the activations as meta tensors."""
    return SimpleNamespace(
        hidden_states=torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device="meta"),
        hidden_states_scale=torch.empty((rows, hidden // 32), dtype=torch.uint8, device="meta"),
        gemm1_weights=leaf.w3_w1_weight,
        gemm1_weights_scale=leaf.w3_w1_weight_scale,
        gemm1_bias=leaf.w3_w1_bias if leaf.bias else None,
        gemm1_alpha=leaf.act_alpha,
        gemm1_beta=leaf.act_beta,
        gemm1_clamp_limit=leaf.act_clamp,
        gemm2_weights=leaf.w2_weight,
        gemm2_weights_scale=leaf.w2_weight_scale,
        gemm2_bias=leaf.w2_bias if leaf.bias else None,
        intermediate_size=leaf._intermediate_size_padded(),
        # As the runner passes it; the MXFP4 quant method sets the field only for weights created lean.
        valid_intermediate_size=leaf.quant_method.intermediate_size_per_partition_lean,
    )


def _routing_apply_is_stock(routing) -> bool:
    """Whether ``routing.apply`` is its class's method, not a callable replaced on the instance (the layer-wise
    benchmarks' balanced routing): the plan skips the routing method, so it declines a replaced one."""
    return routing.apply == type(routing).apply.__get__(routing)


def draft_cute_plan(leaf, x: torch.Tensor, gate: torch.nn.Module) -> Optional[DraftCutePlan]:
    """The plan of the un-finalized draft MoE call of ``x`` on ``leaf`` with router ``gate``, or None where the pair
    does not apply; host-side only."""
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
    from tensorrt_llm._torch.moe.expert_statistic import ExpertStatistic
    from tensorrt_llm._torch.route_capture import get_active_route_capture
    from tensorrt_llm._torch.utils import ActType_TrtllmGen
    from tensorrt_llm._utils import get_sm_version
    from tensorrt_llm.tools.layer_wise_benchmarks import get_calibrator
    from tensorrt_llm.tools.layer_wise_benchmarks.calibrator import Mode as CalibratorMode

    from ..routing import DeepSeekV4MoeRoutingMethod
    from .kernel_inputs import to_trtllm_gen_act_type
    from .trtllm_w4a8_mxfp4_mxfp8 import TrtllmTrtllmGenW4a8Mxfp4Mxfp8Impl

    if (
        get_sm_version() != 107
        or not IS_CUTLASS_DSL_AVAILABLE
        or not isinstance(leaf, TrtllmTrtllmGenW4a8Mxfp4Mxfp8Impl)
    ):
        return None
    routing = leaf.routing_method
    if (
        not isinstance(routing, DeepSeekV4MoeRoutingMethod)
        or routing.is_hashed
        or not _routing_apply_is_stock(routing)
        or routing.top_k != 3
    ):
        return None
    # A fast path that bypasses the routing method declines its side features (MOE_DEVELOPER_GUIDE).
    if (
        ExpertStatistic.get() is not None
        or get_calibrator().mode in (CalibratorMode.COLLECT, CalibratorMode.REPLAY)
        or get_active_route_capture() is not None
    ):
        return None
    rows = x.shape[0] if x.dim() == 2 else 0
    if not (leaf._builds_routing_tables and leaf.expert_size_per_partition > routing.top_k):
        return None
    if (
        not 0 < rows <= MX_MAX_TOKENS
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.shape[1] != leaf.hidden_size
        or x.shape[1] % leaf.quant_method.input_hidden_alignment
    ):
        return None
    if to_trtllm_gen_act_type(leaf.activation_type) != int(ActType_TrtllmGen.SwiGlu):
        return None
    bias = routing.callable_e_score_correction_bias()
    if bias is None or bias.dtype != torch.float32 or not bias.is_contiguous():
        return None
    if gate.weight.dim() != 2 or gate.weight.shape[1] != x.shape[1]:
        return None
    if not cute_mx_fits(
        _probe(leaf, rows, x.shape[1]), rows, routing.top_k, leaf.expert_size_per_partition
    ):
        return None
    if torch.cuda.is_current_stream_capturing() and not cute_mx_warm(_ENABLE_PDL):
        return None
    from tensorrt_llm._torch.speculative.head16 import replica_layout

    return DraftCutePlan(
        leaf=leaf,
        gate=gate,
        bias=bias,
        weights_dtype=leaf.input_requirement.routing_scales_dtype or torch.float32,
        tep16=replica_layout(getattr(leaf, "mapping", None)) is not None,
    )


def draft_cute_run(
    plan: DraftCutePlan, x: torch.Tensor, lamport_out: Optional[torch.Tensor] = None
) -> List[torch.Tensor]:
    """The planned draft MoE call's routed part: ``run_moe(do_finalize=False)``'s triple on routing tables (FC2 rows,
    routing weights, expanded -> permuted); with ``lamport_out`` the FC2 rows are its head."""
    from tensorrt_llm.logger import logger

    from ....attention.kernels.blackwell.dspark.draft_routing import dspark_draft_route_mxfp8
    from ....attention.kernels.blackwell.dspark.fused_draft_router_sm107 import (
        fused_draft_router_route_mxfp8_tables,
    )
    from . import decode_moe

    leaf, routing = plan.leaf, plan.leaf.routing_method
    rows = x.shape[0]
    num_local = leaf.expert_size_per_partition
    fused = fused_draft_router_route_mxfp8_tables(
        x,
        plan.gate.weight,
        plan.bias,
        routing.top_k,
        routing.routed_scaling_factor,
        plan.weights_dtype,
        leaf.slot_start,
        num_local,
        decode_moe.TILE_N,
    )
    if fused is not None:
        _, weights, x_fp8, x_sf, tables = fused
    else:
        # The gate's router GEMM and the tables launch (the bank's own fused route-quant), tile 8 only.
        logits = plan.gate(x)
        _, weights, x_fp8, x_sf, tile_tables = dspark_draft_route_mxfp8(
            logits,
            plan.bias,
            x,
            routing.top_k,
            routing.routed_scaling_factor,
            plan.weights_dtype,
            local_experts=(leaf.slot_start, num_local),
            routing_tiles=(decode_moe.TILE_N,),
        )
        tables = tile_tables[0]
    args = _probe(leaf, rows, x.shape[1])
    args.hidden_states, args.hidden_states_scale, args.topk_weights = x_fp8, x_sf, weights
    out = run_cute_fc1_fc2_mx(args, tables, routing.top_k, num_local, lamport_out, plan.tep16)
    logger.info_once(
        f"DSpark draft MoE ({rows} rows, {num_local} local experts from {leaf.slot_start}): "
        + (
            "the fused router + route/quant/tables launch"
            if fused is not None
            else "the router GEMM + tables launch"
        )
        + f" -> CuTe MXFP8 x MXFP4 FC1 / FC2 (FC2 cubin tile K {MX_FC2_CUBIN_TILE_K}"
        + (", the TEP16 schedule" if plan.tep16 else "")
        + "); the next all-reduce boundary finalizes it",
        key=("dspark_draft_moe_cute", rows, leaf.slot_start),
    )
    return out
