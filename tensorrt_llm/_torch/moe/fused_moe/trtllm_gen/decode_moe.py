# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode kernels of the trtllm-gen NVFP4 MoE op (``FP4BlockScaleMoERunner``), where the model declares them
(``MoEDecodeOptions.tuning``). :func:`select` picks an un-finalized call's kernels (:class:`DecodeKernel`); each
produces the runner's gemm2 rows bit for bit and returns its ``do_finalize=False`` outputs:

* ``ENGINE``: a pre-routed SwiGLU call, FC1 -> SwiGLU -> NVFP4 -> FC2 in one persistent launch (``moe_nvfp4_engine``);
  given the router GEMM's per-tile candidates it also routes the call (:func:`engine_routes`).
  :func:`run_minimax2_engine` runs it with the SwiGLU-OAI activation on MiniMax2 routing, outside :func:`select`, for
  the calls :func:`minimax2_engine_serves` accepts.
* ``CUTE_FC2``: up to :data:`MAX_TOKENS` tokens whose FC2 cubin ``moe_lowm_fc2`` reproduces: the runner's FC1, then
  FC2 on ``moe_lowm_fc2`` (two smaller CTAs per SM); on SM103, eligible calls run the native SM103 low-M tcgen05 FC1
  and packed-sSFB FC2 kernels bit for bit.
* ``CUBIN``: the runner's own FC1 and FC2 (also where it runs its fine-grained-sync pair, which has no FC1-only
  entry: ``TLLM_USE_FINE_GRAINED_SYNC`` with such a cubin for the shape).

A model that declares only ``MoEDecodeOptions.cute_fc2_rows`` takes ``CUTE_FC2`` alone (:func:`cute_fc2_opt_in`), on the
NVFP4 runner's entries with routing tables too; ``mxe4m3_mxe2m1_block_scale_moe_runner_ext`` takes the same rows from
its caller for the MXFP4 x MXFP8 runner (``moe_lowm_fc2`` with ``mx``).

Lamport FC2 (:class:`LamportFc2Buffer`): ``ENGINE`` / ``CUTE_FC2`` store nothing before their PDL wait, release their
dependents only after it and write each word of a real row once (``cvt.rn.satfinite.bf16x2.f32``, never 0xFFFFFFFF),
so the MoE-output all-reduce can poll their rows instead of waiting for FC2.
"""

import enum
import functools
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, cast

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE, sm_reserve
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.utils import ActType_TrtllmGen
from tensorrt_llm._utils import get_sm_version

from .decode_front import max_num_tiles
from .kernel_inputs import get_data_or_none, to_trtllm_gen_act_type

if TYPE_CHECKING:
    from typing import Protocol

    from ....custom_ops.trtllm_gen_custom_ops import (
        FP4BlockScaleMoEInputs,
        MxE4m3MxE2m1BlockScaleMoEInputs,
        _MoETacticRunner,
    )
    from .fp4_block_scale import TRTLLMGenFp4BlockScaleBase

    class _Gemm2Runner(Protocol):
        """Both native FP4 runners expose the FC2 options for each tactic."""

        def get_gemm2_kernel_options(self, tile: int, config: int, /) -> Mapping[str, str]: ...

    class _NvFp4Gemm2Runner(_Gemm2Runner, Protocol):
        def get_gemm2_kernel_name(self, tile: int, config: int, /) -> str: ...

        def uses_fine_grained_sync(
            self,
            tile: int,
            top_k: int,
            hidden_size: int,
            intermediate_size: int,
            num_local_experts: int,
            num_tokens: int,
            /,
        ) -> bool: ...

    class _MxFp4Gemm2Runner(_Gemm2Runner, Protocol):
        def uses_fine_grained_sync(
            self,
            tile: int,
            top_k: int,
            hidden_size: int,
            intermediate_size: int,
            num_local_experts: int,
            num_tokens: int,
            valid_hidden_size: int,
            valid_intermediate_size: int,
            /,
        ) -> bool: ...


#: Most tokens of a CuTe FC2 call (the kernel walks the runner's tile tables and has no token bound of its own).
MAX_TOKENS = 128
#: The runner's token tile whose FC2 cubins the CuTe FC2 reproduces.
TILE_N = 8
#: Most SMs ``ENGINE``'s persistent grid leaves free for work another stream runs beside it
#: (``TRTLLMGenFp4BlockScaleBase.sm_reserve_ceiling``): a shared expert's down-projection CTAs cannot share an SM with
#: an engine CTA. Measured on GB300 with Qwen3.5-397B-A17B NVFP4 (hidden 4096, top-10) MTP decode steps at the GEN
#: reference layouts; other GPUs and expert shapes are not measured.
ENGINE_SPARE_SMS = 8
#: Fewest rows of a call whose segments take MMA N 64 (fewer rows take N 32): the crossover measured on GB300 with the
#: same Qwen3.5-397B-A17B NVFP4 decode steps.
N64_MIN_ROWS = 225

#: The FC2 cubin options ``moe_lowm_fc2`` reproduces bit for bit (``get_gemm2_kernel_options`` of the C++ runner):
#: E2m1 x E2m1 -> FP32 -> BF16 in tiles of 128 x TILE_N with M128 N8 K64 MMAs over the whole K in order (one CTA per
#: tile, no split-K). The stage count, unrolling and tile scheduler only change when those MMAs issue; the tile K sets
#: the zero-filled K tail the kernel re-applies (``moe_lowm_fc2.supports``).
_CUTE_FC2_OPTIONS = {
    "dtypeA": "E2m1",
    "dtypeB": "E2m1",
    "dtypeAcc": "Fp32",
    "dtypeC": "Bfloat16",
    "tileM": "128",
    "tileN": str(TILE_N),
    "mmaM": "128",
    "mmaN": str(TILE_N),
    "mmaK": "64",
    "clusterDimX": "1",
    "clusterDimY": "1",
    "clusterDimZ": "1",
    "numSlicesForSplitK": "1",
}


#: The same for the MXFP4 x MXFP8 runner's FC2 cubins (``moe_lowm_fc2`` with ``mx``): M128 N8 K32 MMAs.
_CUTE_FC2_MX_OPTIONS = {**_CUTE_FC2_OPTIONS, "dtypeA": "MxE2m1", "dtypeB": "MxE4m3", "mmaK": "32"}

# SM107: the CuTe FC2 stands in for the bitwise-qualified K128 cubin below, with the same K-128 MMA.
SM107_MMA_K = 128
_SM107_FC2_CUBIN = (
    "bmm_Bfloat16_E2m1E2m1_Fp32_Ab16_Bb16_t128x8x256_s9_et128x8_m128x8x128"
    "_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a"
)
_SM107_FC2_WEIGHT_SHAPE = (192, 5120, 288)
_SM107_FC2_MAX_TOKENS = 16


def cute_fc2_reproduces(gemm2_kernel_options: Mapping[str, str], mx: bool = False) -> bool:
    """Whether ``moe_lowm_fc2`` reproduces the FC2 cubin of these options (the runner's
    ``get_gemm2_kernel_options(tile, config)``) bit for bit; ``mx``: the MXFP4 x MXFP8 runner's."""
    expected = _CUTE_FC2_MX_OPTIONS if mx else _CUTE_FC2_OPTIONS
    return all(gemm2_kernel_options.get(key) == value for key, value in expected.items())


class DecodeKernel(enum.Enum):
    CUBIN = 0
    CUTE_FC2 = 1
    ENGINE = 2


#: (SM, mx, act type, tile, config) -> tile K if ``moe_lowm_fc2`` reproduces the tactic's FC2 cubin.
#: The C++ runners are shared per format and act type (``get_runner``), so the key names the cubin.
_FC2_REPRODUCED: Dict[Tuple[int, bool, int, int, int], Optional[int]] = {}


def fc2_cubin_tile_k(
    kernel_runner: torch.ScriptObject, act_type: int, tactic: List[int], mx: bool = False
) -> Optional[int]:
    """The tile K of the tactic's FC2 cubin where ``moe_lowm_fc2`` reproduces it, else None."""
    sm = get_sm_version()
    tile, config = tactic
    key = (sm, mx, int(act_type), tile, config)
    if key not in _FC2_REPRODUCED:
        options = cast("_Gemm2Runner", kernel_runner).get_gemm2_kernel_options(tile, config)
        if sm == 107:
            reproduced = (
                not mx
                and cast("_NvFp4Gemm2Runner", kernel_runner).get_gemm2_kernel_name(tile, config)
                == _SM107_FC2_CUBIN
            )
        else:
            reproduced = cute_fc2_reproduces(options, mx)
        _FC2_REPRODUCED[key] = int(options["tileK"]) if reproduced else None
    return _FC2_REPRODUCED[key]


def cute_fc2_tile_k(
    kernel_runner: torch.ScriptObject,
    act_type: int,
    tactic: List[int],
    args: "FP4BlockScaleMoEInputs | MxE4m3MxE2m1BlockScaleMoEInputs",
    top_k: int,
    intermediate_size: int,
    max_tokens: int = MAX_TOKENS,
    mx: bool = False,
    valid_hidden_size: Optional[int] = None,
    valid_intermediate_size: Optional[int] = None,
) -> Optional[int]:
    """The tile K of the tactic's FC2 cubin where ``moe_lowm_fc2`` stands in for it on a call of up to ``max_tokens``
    tokens, else None. ``mx``: the MXFP4 x MXFP8 runner, whose FC2 reads ``valid_intermediate_size`` columns."""
    if len(tactic) != 2 or tactic[0] != TILE_N or tactic[1] < 0 or not IS_CUTLASS_DSL_AVAILABLE:
        return None
    x, w2, w2_sf = args.hidden_states, args.gemm2_weights, args.gemm2_weights_scale
    if x.shape[0] > max_tokens or w2.dim() != 3 or w2_sf.dim() != 3:
        return None
    if w2.shape[2] * 2 != intermediate_size:
        return None
    if get_sm_version() == 107 and (
        mx
        or not 0 < x.shape[0] <= _SM107_FC2_MAX_TOKENS
        or w2.shape != _SM107_FC2_WEIGHT_SHAPE
        or getattr(args, "output2_scale_scalar", None) is None
    ):
        return None
    tile_k = fc2_cubin_tile_k(kernel_runner, act_type, tactic, mx)
    if tile_k is None:
        return None
    from tensorrt_llm._torch.kernels.blackwell.moe_lowm_fc2 import supports

    if not supports(w2.shape, tile_k, mx, valid_intermediate_size):
        return None
    # The CuTe FC2 stands in for the tuned tactic's FC2; the runner runs its fine-grained-sync pair instead (which
    # has no FC1-only entry) only where TLLM_USE_FINE_GRAINED_SYNC is set and such a cubin exists for this shape.
    if mx:
        hidden = x.shape[1]
        fine_grained = cast("_MxFp4Gemm2Runner", kernel_runner).uses_fine_grained_sync(
            tactic[0],
            top_k,
            hidden,
            intermediate_size,
            w2.shape[0],
            x.shape[0],
            valid_hidden_size or hidden,
            valid_intermediate_size or intermediate_size,
        )
    else:
        fine_grained = cast("_NvFp4Gemm2Runner", kernel_runner).uses_fine_grained_sync(
            tactic[0], top_k, 2 * x.shape[1], intermediate_size, w2.shape[0], x.shape[0]
        )
    return None if fine_grained else tile_k


def _engine_fits(args: "FP4BlockScaleMoEInputs", act_type: int, top_k: int) -> bool:
    """The engine's operands and shapes, with the K tile :func:`tile_k_for` picks for this call dividing both GEMMs'
    K and the call's (expert, row chunk) segments within the engine's segment table."""
    if act_type != ActType_TrtllmGen.SwiGlu or args.hidden_states_scale is None:
        return False
    if any(
        t is not None
        for t in (args.gemm1_bias, args.gemm1_alpha, args.gemm1_beta, args.gemm1_clamp_limit)
    ):
        return False
    if any(
        t is None
        for t in (
            args.output1_scale_scalar,
            args.output1_scale_gate_scalar,
            args.output2_scale_scalar,
        )
    ):
        return False
    from tensorrt_llm._torch.kernels.blackwell.moe_nvfp4_engine import MAX_LOCAL_EXPERTS, SEG_CAP

    w13, w2, x = args.gemm1_weights, args.gemm2_weights, args.hidden_states
    if w13.dim() != 3 or w2.dim() != 3 or w13.shape[0] > MAX_LOCAL_EXPERTS or x.dim() != 2:
        return False
    hidden, inter = w2.shape[1], w13.shape[1] // 2
    if w2.shape[2] * 2 != inter or w13.shape[2] * 2 != hidden or x.shape[1] * 2 != hidden:
        return False
    n_max = n_max_for(x.shape[0])
    if w13.shape[0] + -(-x.shape[0] * top_k // n_max) > SEG_CAP:
        return False
    tile_k = tile_k_for(n_max, hidden, inter)
    return hidden % tile_k == 0 and inter % tile_k == 0


def takes_engine(
    args: "FP4BlockScaleMoEInputs",
    act_type: int,
    *,
    top_k: int,
    do_finalize: bool,
    output: Optional[torch.Tensor],
    prerouted: bool,
    engine_state: Optional[torch.Tensor],
) -> bool:
    """Whether :func:`select` picks ``ENGINE`` for this call (arguments as there)."""
    return (
        not do_finalize
        and output is None
        and args.gemm2_bias is None
        and prerouted
        and engine_state is not None
        and _engine_fits(args, act_type, top_k)
    )


def backend_takes_engine(
    backend: "TRTLLMGenFp4BlockScaleBase",
    num_rows: int,
    top_k: int,
    *,
    do_finalize: bool = False,
    output: Optional[torch.Tensor] = None,
) -> bool:
    """Whether ``backend``'s pre-routed call of ``num_rows`` NVFP4 tokens takes ``ENGINE``."""
    if not backend.decode_tuning or backend.decode_engine_state is None:
        return False
    act_type = to_trtllm_gen_act_type(backend.activation_type)
    packed_hidden = backend.w3_w1_weight.shape[-1]
    args = SimpleNamespace(
        hidden_states=torch.empty((num_rows, packed_hidden), device="meta"),
        hidden_states_scale=torch.empty((num_rows * packed_hidden // 8,), device="meta"),
        gemm1_weights=backend.w3_w1_weight,
        gemm1_bias=backend.w3_w1_bias if backend.bias else None,
        gemm1_alpha=backend.act_alpha,
        gemm1_beta=backend.act_beta,
        gemm1_clamp_limit=backend.act_clamp,
        gemm2_weights=backend.w2_weight,
        gemm2_bias=backend.w2_bias if backend.bias else None,
        output1_scale_scalar=get_data_or_none(backend, "fc31_scale_c"),
        output1_scale_gate_scalar=get_data_or_none(backend, "fc31_alpha"),
        output2_scale_scalar=get_data_or_none(backend, "fc2_alpha"),
    )
    return takes_engine(
        args,
        act_type,
        top_k=top_k,
        do_finalize=do_finalize,
        output=output,
        prerouted=True,
        engine_state=backend.decode_engine_state,
    )


def engine_routes(
    backend: "TRTLLMGenFp4BlockScaleBase", num_rows: int, top_k: int, num_experts: int
) -> bool:
    """Whether ``backend``'s (``TRTLLMGenFp4BlockScaleBase``) un-finalized pre-routed call of ``num_rows`` NVFP4
    tokens over ``num_experts`` experts runs ``ENGINE`` with the routing in the engine (``moe_nvfp4_engine``'s
    ``route_top_k`` / ``route_lists``): :func:`takes_engine` on the operands its ``run_moe`` passes, within the
    routing's bounds: ``moe_nvfp4_engine.route_error`` on ``top_k`` keys of ``num_experts / 128`` lists, and the
    router GEMM's ``route_top_k`` epilogue that writes them."""
    from tensorrt_llm._torch.kernels.blackwell.moe_nvfp4_engine import ROUTE_MAX_ROWS, route_error
    from tensorrt_llm._torch.kernels.blackwell.moe_router_gemm import (
        QUANT_ROWS_PER_TILE,
        MoeRouterGemmKernel,
    )

    if not backend.decode_tuning or not 0 < num_rows <= ROUTE_MAX_ROWS:
        return False
    if num_experts % 128 or route_error(top_k, num_experts // 128) is not None:
        return False
    act_type = to_trtllm_gen_act_type(backend.activation_type)
    if act_type != ActType_TrtllmGen.SwiGlu:
        return False
    packed_hidden = backend.w3_w1_weight.shape[-1]
    if not MoeRouterGemmKernel.supports(
        num_rows=num_rows,
        k_extent=2 * packed_hidden,
        num_experts=num_experts,
        a_stride=2 * packed_hidden,
        token_tile=QUANT_ROWS_PER_TILE * (num_experts // 128),
        route_top_k=top_k,
    ):
        return False
    return backend_takes_engine(backend, num_rows, top_k, do_finalize=False, output=None)


def select(
    kernel_runner: torch.ScriptObject,
    act_type: int,
    tactic: List[int],
    args: "FP4BlockScaleMoEInputs",
    *,
    top_k: int,
    do_finalize: bool,
    output: Optional[torch.Tensor],
    intermediate_size: int,
    prerouted: bool,
    engine_state: Optional[torch.Tensor],
) -> DecodeKernel:
    """The kernels of one op call where the model declares its decode kernels (``FP4BlockScaleMoERunner``;
    host-side checks only). ``engine_state``: the calling backend's engine state
    (``moe_persistent_engine.new_state``), or None."""
    if takes_engine(
        args,
        act_type,
        top_k=top_k,
        do_finalize=do_finalize,
        output=output,
        prerouted=prerouted,
        engine_state=engine_state,
    ):
        return DecodeKernel.ENGINE
    if do_finalize or output is not None or args.gemm2_bias is not None:
        return DecodeKernel.CUBIN
    if cute_fc2_tile_k(kernel_runner, act_type, tactic, args, top_k, intermediate_size) is not None:
        return DecodeKernel.CUTE_FC2
    return DecodeKernel.CUBIN


def cute_fc2_opt_in(
    kernel_runner: torch.ScriptObject,
    act_type: int,
    tactic: List[int],
    args: "FP4BlockScaleMoEInputs | MxE4m3MxE2m1BlockScaleMoEInputs",
    *,
    top_k: int,
    intermediate_size: int,
    rows: int,
    use_dp: bool,
    do_finalize: bool,
    output: Optional[torch.Tensor],
    mx: bool = False,
    valid_hidden_size: Optional[int] = None,
    valid_intermediate_size: Optional[int] = None,
) -> Optional[int]:
    """:func:`cute_fc2_tile_k` for un-finalized attention-TP calls on SM100/SM103 or the qualified SM107 geometry.

    The model opts in through ``MoEDecodeOptions.cute_fc2_rows`` (``rows``). The call must have
    no FC2 bias or output tensor.
    """
    _LAST_FC2.ptr, _LAST_FC2.node = 0, None
    if rows <= 0 or use_dp or do_finalize or output is not None or args.gemm2_bias is not None:
        return None
    if get_sm_version() not in (100, 103, 107):
        return None
    return cute_fc2_tile_k(
        kernel_runner,
        act_type,
        tactic,
        args,
        top_k,
        intermediate_size,
        max_tokens=rows,
        mx=mx,
        valid_hidden_size=valid_hidden_size,
        valid_intermediate_size=valid_intermediate_size,
    )


def n_max_for(num_rows: int) -> int:
    """MMA N = rows per segment. Each ring stage reserves N x 128 B of activation room, so a smaller N leaves more
    stages for the weight stream; an expert with more rows than N splits into segments whose weights are read again,
    mostly from L2."""
    # Admission and launch share the tuned policy, independent of the set of
    # widths that the engine can compile for other callers.
    if num_rows <= 16:
        return 16
    return 32 if num_rows < N64_MIN_ROWS else 64


def tile_k_for(n_max: int, hidden: int, inter: int) -> int:
    """K per ring stage: 512 halves the barrier round trips per byte while N <= 32 still leaves 4 stages and 512
    divides both GEMMs' K; else 256 (at N 64, 512 would leave 3 stages)."""
    return 512 if n_max <= 32 and hidden % 512 == 0 and inter % 512 == 0 else 256


def run_engine(
    args: "FP4BlockScaleMoEInputs",
    tables: List[torch.Tensor],
    tile: int,
    top_k: int,
    num_local: int,
    state: torch.Tensor,
    lamport_out: Optional[torch.Tensor],
    release_after_wait: bool,
    spare_sms: int = 0,
    candidates: Optional[torch.Tensor] = None,
    topk_ids: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
    local_start: int = 0,
) -> List[torch.Tensor]:
    """``ENGINE`` on the pre-routed ``tables`` (``prerouted_table_views`` for ``tile``); returns [gemm2 rows], as the
    runner's pre-routed un-finalized call. ``release_after_wait``: the engine's PDL release point (its dependency
    wait, else once its FC2 tickets are spent), the caller's choice for the kernel that follows.
    ``spare_sms``: SMs the persistent grid leaves free for work another stream runs beside it (the backend's
    ``reserve_sms_for_concurrent_kernels``; at most :data:`ENGINE_SPARE_SMS`).
    ``candidates`` (``PreroutedRouting.candidates``): the engine routes the call for the local experts from
    ``local_start`` and writes ``tables``, ``topk_ids`` and ``topk_weights`` itself (:func:`engine_routes`)."""
    from tensorrt_llm._torch.kernels.blackwell.moe_nvfp4_engine import moe_nvfp4_engine

    x = args.hidden_states
    m = x.shape[0]
    e2p, p2t, batch, limit, nct, npad = tables
    cap = max_num_tiles(m, top_k, num_local, tile) * tile
    w13, w2 = args.gemm1_weights, args.gemm2_weights
    hidden, inter = w2.shape[1], w13.shape[1] // 2
    dev = x.device
    h = torch.empty((cap, inter // 2), dtype=torch.uint8, device=dev)
    hsf = torch.empty((cap * inter // 16,), dtype=torch.uint8, device=dev)
    if lamport_out is not None:
        out = _lamport_out_view(lamport_out, cap, hidden)
    else:
        out = torch.empty((cap, hidden), dtype=torch.bfloat16, device=dev)
    n_max = n_max_for(m)
    moe_nvfp4_engine(
        x.view(torch.uint8),
        args.hidden_states_scale.view(torch.uint8).reshape(m, -1),
        p2t,
        batch,
        limit,
        nct,
        w13.view(torch.uint8),
        args.gemm1_weights_scale.view(torch.uint8),
        w2.view(torch.uint8),
        args.gemm2_weights_scale.view(torch.uint8),
        args.output1_scale_scalar,
        args.output1_scale_gate_scalar,
        args.output2_scale_scalar,
        h,
        hsf,
        out,
        state,
        tile=tile,
        n_max=n_max,
        tile_k=tile_k_for(n_max, hidden, inter),
        release_after_wait=release_after_wait,
        spare_sms=spare_sms,
        candidates=candidates,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        e2p=e2p,
        num_padded=npad,
        local_start=local_start,
    )
    return [out]


#: Rows of the un-finalized MiniMax2-routed SwiGLU-OAI calls :func:`run_minimax2_engine` serves (inclusive).
MINIMAX2_ENGINE_MIN_ROWS, MINIMAX2_ENGINE_MAX_ROWS = 9, 48


def _is_expert_scalar(t: Optional[torch.Tensor], num_experts: int) -> bool:
    return (
        t is not None
        and t.dtype == torch.float32
        and t.is_contiguous()
        and t.dim() == 1
        and t.numel() == num_experts
    )


def minimax2_engine_serves(
    routing_logits: torch.Tensor,
    routing_bias: Optional[torch.Tensor],
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    gemm1_weights: torch.Tensor,
    gemm1_weights_scale: torch.Tensor,
    gemm1_alpha: Optional[torch.Tensor],
    gemm1_beta: Optional[torch.Tensor],
    gemm1_clamp_limit: Optional[torch.Tensor],
    gemm2_weights: torch.Tensor,
    gemm2_weights_scale: torch.Tensor,
    output1_scale_scalar: Optional[torch.Tensor],
    output1_scale_gate_scalar: Optional[torch.Tensor],
    output2_scale_scalar: Optional[torch.Tensor],
    *,
    num_experts: int,
    top_k: int,
    intermediate_size: int,
) -> bool:
    """Whether :func:`run_minimax2_engine` serves this call, from shapes and dtypes only (no device work).

    It requires SM100 / SM103 with the CuTe DSL, :data:`MINIMAX2_ENGINE_MIN_ROWS` .. :data:`MINIMAX2_ENGINE_MAX_ROWS`
    NVFP4 rows, fp32 router logits [M, E] and an fp32 or bf16 bias [E], every operand contiguous, every expert local
    (at most the engine's `MAX_LOCAL_EXPERTS`), the six per-expert scalars [E] fp32, the call's (expert, row chunk)
    segments within the engine's segment table and the engine's K tile dividing both GEMMs' K. Arguments as
    :func:`run_minimax2_engine` takes them.
    """
    if not IS_CUTLASS_DSL_AVAILABLE or get_sm_version() not in (100, 103):
        return False
    x, x_sf, w13, w13_sf = hidden_states, hidden_states_scale, gemm1_weights, gemm1_weights_scale
    w2, w2_sf = gemm2_weights, gemm2_weights_scale
    if x.dim() != 2 or w13.dim() != 3 or w2.dim() != 3:
        return False
    m = x.shape[0]
    if not MINIMAX2_ENGINE_MIN_ROWS <= m <= MINIMAX2_ENGINE_MAX_ROWS or top_k < 1:
        return False
    packed = (x, x_sf, w13, w13_sf, w2, w2_sf)
    if any(t.element_size() != 1 for t in packed):
        return False
    # The routing kernel and the engine address every operand from its base pointer with packed row strides.
    if not all(t.is_contiguous() for t in (routing_logits, *packed)):
        return False
    if routing_logits.dtype != torch.float32 or tuple(routing_logits.shape) != (m, num_experts):
        return False
    if routing_bias is None or routing_bias.dtype not in (torch.float32, torch.bfloat16):
        return False
    if (
        routing_bias.dim() != 1
        or routing_bias.numel() != num_experts
        or not routing_bias.is_contiguous()
    ):
        return False
    from tensorrt_llm._torch.kernels.blackwell.moe_nvfp4_engine import MAX_LOCAL_EXPERTS, SEG_CAP

    e = w13.shape[0]
    hidden, inter = 2 * w13.shape[2], w13.shape[1] // 2
    if e != num_experts or e > MAX_LOCAL_EXPERTS or inter != intermediate_size:
        return False
    if (
        w13.shape[1] != 2 * inter
        or tuple(w2.shape) != (e, hidden, inter // 2)
        or x.shape[1] * 2 != hidden
        or x_sf.numel() != m * hidden // 16
        or w13_sf.numel() != e * 2 * inter * hidden // 16
        or w2_sf.numel() != e * hidden * inter // 16
    ):
        return False
    scalars = (
        output1_scale_scalar,
        output1_scale_gate_scalar,
        output2_scale_scalar,
        gemm1_alpha,
        gemm1_beta,
        gemm1_clamp_limit,
    )
    if not all(_is_expert_scalar(t, e) for t in scalars):
        return False
    n_max = n_max_for(m)
    if e + -(-m * top_k // n_max) > SEG_CAP:
        return False
    tile_k = tile_k_for(n_max, hidden, inter)
    return hidden % tile_k == 0 and inter % tile_k == 0


def run_minimax2_engine(
    routing_logits: torch.Tensor,
    routing_bias: torch.Tensor,
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    gemm1_weights: torch.Tensor,
    gemm1_weights_scale: torch.Tensor,
    gemm1_alpha: torch.Tensor,
    gemm1_beta: torch.Tensor,
    gemm1_clamp_limit: torch.Tensor,
    gemm2_weights: torch.Tensor,
    gemm2_weights_scale: torch.Tensor,
    output1_scale_scalar: torch.Tensor,
    output1_scale_gate_scalar: torch.Tensor,
    output2_scale_scalar: torch.Tensor,
    *,
    num_experts: int,
    top_k: int,
    routed_scaling_factor: float,
    intermediate_size: int,
    fc2_cubin_tile_k: int,
    state: torch.Tensor,
    spare_sms: int,
    release_after_wait: bool,
    lamport_out: Optional[torch.Tensor] = None,
) -> List[torch.Tensor]:
    """An un-finalized MiniMax2-routed NVFP4 MoE call with the SwiGLU-OAI activation, every expert local, where
    :func:`minimax2_engine_serves` holds: `moe_topk_sort`'s MiniMax2 routing at token tile :data:`TILE_N`, then
    `ENGINE` with `act_oai` (`moe_nvfp4_engine`) on its tables. It stands in for the FP4 runner's tactic of token
    tile 8, whose FC1 cubin is the tile-8 clamped SwiGLU E2m1 cubin and whose FC2 cubin has tile K
    `fc2_cubin_tile_k` (:func:`fc2_cubin_tile_k`): FC2 re-applies that cubin's zero-filled K tail where the tile K
    does not divide the intermediate size.

    Arguments as `fp4_block_scale_moe_runner` takes them (`hidden_states` E2m1 [M, H/2], its linear scales,
    `gemm1_alpha` / `gemm1_beta` / `gemm1_clamp_limit` and the three output scales [E] fp32); `state`: the engine's
    call state (`moe_persistent_engine.new_state`), stream-ordered with every other engine call on it; `spare_sms`:
    SMs the persistent grid leaves free for work on another stream; `release_after_wait`: the engine's PDL release
    point (:func:`run_engine`); `lamport_out`: write the gemm2 rows into the Lamport FC2 buffer
    (:class:`LamportFc2Buffer`). The first call of a shape compiles the engine and must precede CUDA graph capture.

    Returns the runner's `do_finalize=False` outputs: [gemm2 rows [max tiles x 8, H] bf16, expert weights
    [M, top_k] bf16, expanded -> permuted index [M, top_k] int32].
    """
    from tensorrt_llm._torch.kernels.blackwell.moe_nvfp4_engine import moe_nvfp4_engine

    x = hidden_states
    m = x.shape[0]
    e2p, p2e, cta_batch, cta_limit, nct, weights = minimax2_route(
        routing_logits,
        routing_bias,
        num_experts=num_experts,
        top_k=top_k,
        routed_scaling_factor=routed_scaling_factor,
    )
    p2t = p2e // top_k
    w13, w2 = gemm1_weights, gemm2_weights
    hidden, inter = w2.shape[1], w13.shape[1] // 2
    cap = cta_batch.numel() * TILE_N
    dev = x.device
    h = torch.empty((cap, inter // 2), dtype=torch.uint8, device=dev)
    hsf = torch.empty((cap * inter // 16,), dtype=torch.uint8, device=dev)
    if lamport_out is not None:
        out = _lamport_out_view(lamport_out, cap, hidden)
    else:
        out = torch.empty((cap, hidden), dtype=torch.bfloat16, device=dev)
    n_max = n_max_for(m)
    moe_nvfp4_engine(
        x.view(torch.uint8),
        hidden_states_scale.view(torch.uint8).reshape(m, -1),
        p2t,
        cta_batch,
        cta_limit,
        nct.view(-1),
        w13.view(torch.uint8),
        gemm1_weights_scale.view(torch.uint8),
        w2.view(torch.uint8),
        gemm2_weights_scale.view(torch.uint8),
        output1_scale_scalar,
        output1_scale_gate_scalar,
        output2_scale_scalar,
        h,
        hsf,
        out,
        state,
        tile=TILE_N,
        n_max=n_max,
        tile_k=tile_k_for(n_max, hidden, inter),
        release_after_wait=release_after_wait,
        spare_sms=spare_sms,
        act=(gemm1_alpha, gemm1_beta, gemm1_clamp_limit),
        fc2_zero_tail=inter % fc2_cubin_tile_k != 0,
    )
    return [out, weights, e2p]


def minimax2_route(
    routing_logits: torch.Tensor,
    routing_bias: torch.Tensor,
    *,
    num_experts: int,
    top_k: int,
    routed_scaling_factor: float,
) -> Tuple[torch.Tensor, ...]:
    """`moe_topk_sort`'s MiniMax2 routing of every expert at token tile :data:`TILE_N` as the engine's tables:
    (expanded -> permuted index [M, top_k], permuted index -> expanded index, CTA -> local expert, CTA -> row limit,
    CTA count [1], expert weights [M, top_k] bf16). The engine reads the permuted -> expanded index only below each
    CTA's row limit, the rows the routing writes."""
    from ..routing import RoutingMethodType

    outs = torch.ops.trtllm.moe_topk_sort(
        routing_logits,
        routing_bias,
        num_experts,
        top_k,
        None,
        None,
        0,
        num_experts,
        routed_scaling_factor,
        TILE_N,
        int(RoutingMethodType.MiniMax2),
    )
    cta_batch, cta_limit, e2p, p2e, _, nct, weights = outs
    return e2p, p2e, cta_batch, cta_limit, nct, weights


#: Positions of ``gemm2_bias``, ``do_finalize`` and ``output`` in the runner's ``run_moe`` / ``run_moe_prerouted``
#: arguments (``FP4BlockScaleMoeRunner::run`` / ``runPrerouted`` in fp4BlockScaleMoe.cpp), which its FC1-only entries
#: (``runFc1`` / ``runPreroutedFc1``) do not take.
GEMM2_BIAS_ARG, DO_FINALIZE_ARG, OUTPUT_ARG = 12, 25, 29


def fc1_only_args(run_args: Sequence[object]) -> Tuple[object, ...]:
    """The runner's ``run_moe`` / ``run_moe_prerouted`` arguments as its FC1-only entries take them: without
    ``gemm2_bias``, ``do_finalize`` and ``output``, which must be None, False and None."""
    run_args = tuple(run_args)
    if (
        run_args[GEMM2_BIAS_ARG] is not None
        or run_args[DO_FINALIZE_ARG]
        or run_args[OUTPUT_ARG] is not None
    ):
        raise ValueError("an FC1-only call is un-finalized, without FC2 bias or output tensor")
    return (
        run_args[:GEMM2_BIAS_ARG]
        + run_args[GEMM2_BIAS_ARG + 1 : DO_FINALIZE_ARG]
        + run_args[DO_FINALIZE_ARG + 1 : OUTPUT_ARG]
        + run_args[OUTPUT_ARG + 1 :]
    )


#: Maximum tokens served by the SM103 Low-M tcgen05 NVFP4 FC1+SwiGLU+Quant kernel.
SM103_LOWM_FC1_MAX_TOKENS = 48
#: Maximum tokens served by the SM103 compact M<=2 FC1 variant (157 KB SMEM, 4-stage).
SM103_LOWM_FC1_COMPACT_M2_MAX_TOKENS = 2
#: SM103 FC2 3-CTA/SM variant: 3 stages, 60 KB SMEM, 64-col TMEM.
SM103_FC2_COMPACT_3CTA = 0
#: SM103 FC2 2-CTA/SM variant: 5 stages, 99 KB SMEM, 64-col TMEM.
SM103_FC2_PIPELINED_2CTA = 1


@functools.lru_cache(maxsize=None)
def _sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def _available_sms(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return max(1, _sm_count(idx) - sm_reserve())


def _device_sm_version(device_index: int) -> int:
    major, minor = torch.cuda.get_device_capability(device_index)
    return major * 10 + minor


@functools.lru_cache(maxsize=None)
def _sm103_lowm_moe_supported_for_device(device_index: int) -> bool:
    if not torch.cuda.is_available() or _device_sm_version(device_index) != 103:
        return False
    op = getattr(torch.ops.trtllm, "sm103_lowm_moe_supported", None)
    if op is None:
        return False
    with torch.cuda.device(device_index):
        return bool(op())


def sm103_lowm_moe_supported(device: Optional[torch.device] = None) -> bool:
    """Return whether the target CUDA device and binary support native SM103 low-M MoE ops.

    Args:
        device: Optional target device. When ``None`` or an index-less CUDA device, queries the
            current CUDA device; non-CUDA devices always return ``False``.
    """
    if device is not None:
        if device.type != "cuda":
            return False
        if device.index is not None:
            return _sm103_lowm_moe_supported_for_device(device.index)
    if not torch.cuda.is_available():
        return False
    return _sm103_lowm_moe_supported_for_device(torch.cuda.current_device())


def _sm103_fc2_default_variant(max_ctas: int) -> int:
    return SM103_FC2_COMPACT_3CTA if max_ctas <= 16 else SM103_FC2_PIPELINED_2CTA


# The six-row FC2 of 5120 x 576 experts over 18 tiles (the dynamic MoE TP4 x EP2 split) runs on at most this many SMs:
# the others stay free for the shared expert on its own stream, and the persistent CTAs still cover every tile.
_SM103_FC2_18_TILE_MAX_SMS = 136


def _sm103_fc2_grid_ctas(
    variant: int, max_ctas: int, hidden: int, inter: int, device: torch.device
) -> int:
    avail_sms = _available_sms(device)
    if variant == SM103_FC2_PIPELINED_2CTA and (max_ctas, hidden, inter) == (18, 5120, 576):
        avail_sms = min(avail_sms, _SM103_FC2_18_TILE_MAX_SMS)
    m_tiles = hidden // 128
    max_work = max(1, max_ctas * m_tiles)
    ctas_per_sm = 3 if variant == SM103_FC2_COMPACT_3CTA else 2
    return min(max_work, avail_sms * ctas_per_sm)


def sm103_lowm_fc2_serves(args: "FP4BlockScaleMoEInputs") -> bool:
    """Return whether the native SM103 packed-sSFB FC2 kernel serves these weights and scales.

    Args:
        args: TRTLLM-Gen FP4 block-scale MoE input bundle containing FC2 weights and scales.
    """
    w2, w2_sf = args.gemm2_weights, args.gemm2_weights_scale
    if (
        not sm103_lowm_moe_supported(w2.device)
        or getattr(args, "gemm2_bias", None) is not None
        or args.output2_scale_scalar is None
        or w2.dim() != 3
        or w2_sf.dim() != 3
        or not (w2.is_contiguous() and w2_sf.is_contiguous())
        or w2_sf.data_ptr() % 16 != 0
    ):
        return False
    hidden = int(w2.shape[1])
    inter = int(w2.shape[2]) * 2
    return hidden > 0 and hidden % 128 == 0 and inter >= 256 and (inter % 256) in (0, 64)


def sm103_lowm_fc2_applies(
    args: "FP4BlockScaleMoEInputs",
    act: torch.Tensor,
    act_sf: torch.Tensor,
) -> bool:
    """Return whether the native SM103 packed-sSFB 64-col TMEM FC2 kernel serves this call.

    Args:
        args: TRTLLM-Gen FP4 block-scale MoE input bundle containing FC2 weights and scales.
        act: Permuted NVFP4 FC1 output tensor ``[rows, inter // 2]``.
        act_sf: Swizzled 8x4 E4M3 activation scale tensor from FC1.
    """
    return (
        sm103_lowm_fc2_serves(args)
        and act.is_contiguous()
        and act_sf.is_contiguous()
        and act.data_ptr() % 16 == 0
        and act_sf.data_ptr() % 4 == 0
    )


def _launch_sm103_lowm_fc2(
    gemm1_output: torch.Tensor,
    gemm1_output_scale: torch.Tensor,
    args: "FP4BlockScaleMoEInputs",
    cta_batch: torch.Tensor,
    cta_limit: torch.Tensor,
    num_ctas: torch.Tensor,
    out: torch.Tensor,
    cubin_tile_k: Optional[int],
    variant_override: Optional[int],
) -> None:
    act_u8 = gemm1_output.view(torch.uint8)
    act_sf_u8 = gemm1_output_scale.view(torch.uint8)
    w2_u8 = args.gemm2_weights.view(torch.uint8)
    w2_sf_u8 = args.gemm2_weights_scale.view(torch.uint8)
    scale = args.output2_scale_scalar.contiguous()
    cta_batch_c = cta_batch.contiguous()
    cta_limit_c = cta_limit.contiguous()
    num_ctas_c = num_ctas.view(-1).contiguous()
    max_ctas = max(
        1,
        min(
            int(cta_batch_c.numel()),
            int(act_u8.shape[0]) // TILE_N,
            int(out.shape[0]) // TILE_N,
        ),
    )
    hidden = int(w2_u8.shape[1])
    inter = int(w2_u8.shape[2]) * 2
    zero_tail = inter % (cubin_tile_k or 256) != 0
    variant = (
        _sm103_fc2_default_variant(max_ctas) if variant_override is None else int(variant_override)
    )
    grid_ctas = _sm103_fc2_grid_ctas(variant, max_ctas, hidden, inter, w2_u8.device)
    torch.ops.trtllm.sm103_lowm_moe_fc2(
        act_u8,
        act_sf_u8,
        w2_u8,
        w2_sf_u8,
        scale,
        cta_batch_c,
        cta_limit_c,
        num_ctas_c,
        max_ctas,
        out,
        variant,
        grid_ctas,
        bool(get_env_enable_pdl()),
        0,
        zero_tail,
    )


def run_sm103_lowm_fc2(
    fc1_outputs: List[torch.Tensor],
    args: "FP4BlockScaleMoEInputs",
    lamport_out: Optional[torch.Tensor],
    cubin_tile_k: Optional[int] = None,
    record: bool = False,
    variant_override: Optional[int] = None,
) -> List[torch.Tensor]:
    """Run the SM103 packed-sSFB 64-col TMEM FC2 kernel on ``fc1_outputs``.

    Args:
        fc1_outputs: 8-tensor tuple produced by FC1 (native or TRTLLM-Gen FC1-only runner).
        args: TRTLLM-Gen FP4 block-scale MoE input bundle.
        lamport_out: Optional Lamport output buffer to write rows into directly.
        cubin_tile_k: Reference FC2 cubin K tile size for signed-zero tail parity (None = 256).
        record: Whether to record the launched node in ``_LAST_FC2`` for :func:`precedes`.
        variant_override: Optional explicit variant (0 = 3-CTA/SM, 1 = 2-CTA/SM); when ``None``,
            selects deterministically from ``max_ctas`` without collectives.
    """
    return _run_fc2(
        fc1_outputs,
        args,
        lamport_out,
        cubin_tile_k=cubin_tile_k,
        record=record,
        use_sm103=True,
        variant_override=variant_override,
    )


def sm103_lowm_fc1_applies(
    args: "FP4BlockScaleMoEInputs",
    act_type: int,
    *,
    top_k: int,
    local_num_experts: int,
    routing_tables: Optional[torch.Tensor],
    routing_tiles: Tuple[int, ...],
    prerouted: Optional[Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]],
    use_dp: bool,
    do_finalize: bool,
    output: Optional[torch.Tensor],
) -> bool:
    """Return whether the native SM103 tcgen05 NVFP4 FC1+SwiGLU+Quant kernel serves this call.

    Args:
        args: TRTLLM-Gen FP4 block-scale MoE input bundle.
        act_type: TRTLLM-Gen activation type enum integer.
        top_k: Number of experts selected per token.
        local_num_experts: Number of experts owned by this rank.
        routing_tables: Optional precomputed routing tables from fused route-quant.
        routing_tiles: Tile sizes present in ``routing_tables``.
        prerouted: Optional caller-owned tile-8 routing tables tuple.
        use_dp: Whether data-parallel communication is active.
        do_finalize: Whether FC2 finalize reduction is requested.
        output: Optional preallocated finalized output buffer.
    """
    x, w13, w13_sf = args.hidden_states, args.gemm1_weights, args.gemm1_weights_scale
    if (
        not sm103_lowm_moe_supported(w13.device)
        or use_dp
        or do_finalize
        or output is not None
        or act_type != int(ActType_TrtllmGen.SwiGlu)
        or args.hidden_states_scale is None
        or args.gemm1_bias is not None
        or args.gemm2_bias is not None
        or args.gemm1_alpha is not None
        or args.gemm1_beta is not None
        or args.output1_scale_scalar is None
        or args.output1_scale_gate_scalar is None
        or args.output2_scale_scalar is None
        or x.dim() != 2
        or w13.dim() != 3
        or w13_sf.dim() != 3
        or not (x.is_contiguous() and w13.is_contiguous() and w13_sf.is_contiguous())
        or x.data_ptr() % 16 != 0
        or args.hidden_states_scale.data_ptr() % 4 != 0
        or w13_sf.data_ptr() % 16 != 0
    ):
        return False
    m = int(x.shape[0])
    if not 1 <= m <= SM103_LOWM_FC1_MAX_TOKENS:
        return False
    hidden = int(w13.shape[2]) * 2
    inter = int(w13.shape[1]) // 2
    if (
        w13.shape[1] != 2 * inter
        or x.shape[1] * 2 != hidden
        or hidden % 512 != 0
        or inter == 0
        or inter % 64 != 0
    ):
        return False
    has_rt8 = routing_tables is not None and TILE_N in routing_tiles
    has_prerouted = prerouted is not None
    has_topk_ids = (
        args.topk_ids is not None
        and args.topk_weights is not None
        and tuple(args.topk_ids.shape) == (m, top_k)
        and m * top_k <= 1024
        and local_num_experts <= 512
    )
    return has_rt8 or has_prerouted or has_topk_ids


def run_sm103_lowm_fc1(
    args: "FP4BlockScaleMoEInputs",
    *,
    top_k: int,
    local_expert_offset: int,
    local_num_experts: int,
    routing_tables: Optional[torch.Tensor],
    routing_tiles: Tuple[int, ...],
    routing_max_ctas: int,
    prerouted: Optional[Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]],
    lamport_out: Optional[torch.Tensor],
) -> List[torch.Tensor]:
    """Run SM103 tcgen05 NVFP4 FC1+SwiGLU+Quant (5-stage K512 or compact 4-stage M<=2) and
    return the 8-tensor tuple consumed by :func:`run_cute_fc2`.

    Args:
        args: TRTLLM-Gen FP4 block-scale MoE input bundle.
        top_k: Number of experts selected per token.
        local_expert_offset: First global expert id owned by this rank.
        local_num_experts: Number of experts owned by this rank.
        routing_tables: Optional precomputed routing tables from fused route-quant.
        routing_tiles: Tile sizes present in ``routing_tables``.
        routing_max_ctas: Optional upper bound on active tile-8 CTAs from routing tables.
        prerouted: Optional caller-owned tile-8 routing tables tuple.
        lamport_out: Optional Lamport output buffer sized for FC2 output rows.
    """
    x = args.hidden_states
    w13 = args.gemm1_weights
    w2 = args.gemm2_weights
    dev = w13.device
    m = int(x.shape[0])
    hidden = int(w13.shape[2]) * 2
    inter = int(w13.shape[1]) // 2
    k_groups = inter // 64
    enable_pdl = bool(get_env_enable_pdl())

    has_rt8 = routing_tables is not None and TILE_N in routing_tiles
    if has_rt8:
        ti = list(routing_tiles).index(TILE_N)
        p2t = routing_tables[ti, 1].contiguous()
        cta_batch = routing_tables[ti, 2].contiguous()
        cta_limit = routing_tables[ti, 3].contiguous()
        num_ctas = routing_tables[ti, 4, :1].contiguous()
        bound = max_num_tiles(m, top_k, local_num_experts, TILE_N)
        eff_mc = min(int(cta_batch.numel()), bound)
        if routing_max_ctas > 0:
            eff_mc = min(eff_mc, int(routing_max_ctas))
        eff_mc = max(1, eff_mc)
        perm_out = torch.empty((0, TILE_N), dtype=torch.int32, device=dev)
    elif prerouted is not None:
        tables, _, _ = prerouted
        e2p_pr, p2t, cta_batch, cta_limit, num_ctas, _ = tables
        p2t = p2t.contiguous()
        cta_batch = cta_batch.contiguous()
        cta_limit = cta_limit.contiguous()
        num_ctas = num_ctas.view(-1).contiguous()
        eff_mc = max(
            1, min(int(cta_batch.numel()), max_num_tiles(m, top_k, local_num_experts, TILE_N))
        )
        perm_out = e2p_pr
    else:
        eff_mc = max(1, max_num_tiles(m, top_k, local_num_experts, TILE_N))
        p2t = torch.empty((eff_mc * TILE_N,), dtype=torch.int32, device=dev)
        cta_batch = torch.empty((eff_mc,), dtype=torch.int32, device=dev)
        cta_limit = torch.empty((eff_mc,), dtype=torch.int32, device=dev)
        num_ctas = torch.empty((1,), dtype=torch.int32, device=dev)
        perm_out = torch.empty((m, top_k), dtype=torch.int32, device=dev)
        assert args.topk_ids is not None
        torch.ops.trtllm.sm103_build_tile8_tables(
            args.topk_ids.contiguous(),
            int(local_expert_offset),
            int(local_num_experts),
            perm_out,
            p2t,
            cta_batch,
            cta_limit,
            num_ctas,
            enable_pdl,
        )

    cap_rows = max(eff_mc * TILE_N, TILE_N)
    h_ws = torch.empty((cap_rows, inter // 2), dtype=torch.uint8, device=dev)
    hsf_ws = torch.empty((eff_mc * k_groups * 32,), dtype=torch.uint8, device=dev)
    if lamport_out is not None and lamport_out.shape[0] >= cap_rows:
        gemm2_out = _lamport_out_view(lamport_out, cap_rows, int(w2.shape[1]))
    else:
        gemm2_out = torch.empty((cap_rows, int(w2.shape[1])), dtype=torch.bfloat16, device=dev)

    compact_m2 = m <= SM103_LOWM_FC1_COMPACT_M2_MAX_TOKENS
    avail_sms = _available_sms(dev)
    max_work = max(1, eff_mc * k_groups)
    # Both 4-stage (157 KB) and 5-stage (201 KB) FC1 fit 1 CTA/SM; cap the grid to 1 wave so
    # resident CTAs stream work without repeating barrier init, TMEM alloc, and pipeline fill.
    grid_ctas = min(max_work, avail_sms)
    k1_tiles = hidden // 512
    pdl_kt = (k1_tiles - 2) if compact_m2 else (k1_tiles - 3)
    pdl_kt = max(0, pdl_kt)

    torch.ops.trtllm.sm103_lowm_moe_fc1(
        x.view(torch.uint8),
        args.hidden_states_scale.view(torch.uint8).reshape(m, -1).contiguous(),
        p2t,
        cta_batch,
        cta_limit,
        num_ctas,
        eff_mc,
        w13.view(torch.uint8),
        args.gemm1_weights_scale.view(torch.uint8),
        args.output1_scale_scalar.contiguous(),
        args.output1_scale_gate_scalar.contiguous(),
        args.gemm1_clamp_limit.contiguous() if args.gemm1_clamp_limit is not None else None,
        h_ws,
        hsf_ws,
        compact_m2,
        grid_ctas,
        3,
        enable_pdl,
        pdl_kt,
    )
    empty_wts = torch.empty((m, top_k), dtype=torch.bfloat16, device=dev)
    return [h_ws, hsf_ws, gemm2_out, empty_wts, perm_out, cta_batch, cta_limit, num_ctas]


def run_fc1_for_cute_fc2(
    args: "FP4BlockScaleMoEInputs",
    act_type: int,
    *,
    top_k: int,
    local_expert_offset: int,
    local_num_experts: int,
    routing_tables: Optional[torch.Tensor],
    routing_tiles: Tuple[int, ...],
    routing_max_ctas: int,
    prerouted: Optional[Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]],
    use_dp: bool,
    do_finalize: bool,
    output: Optional[torch.Tensor],
    lamport_out: Optional[torch.Tensor],
    fallback_fc1: Callable[[], List[torch.Tensor]],
    use_sm103: bool = False,
) -> List[torch.Tensor]:
    """Run native SM103 low-M FC1 when opted in and applicable, else invoke ``fallback_fc1``."""
    if use_sm103 and sm103_lowm_fc1_applies(
        args,
        act_type,
        top_k=top_k,
        local_num_experts=local_num_experts,
        routing_tables=routing_tables,
        routing_tiles=routing_tiles,
        prerouted=prerouted,
        use_dp=use_dp,
        do_finalize=do_finalize,
        output=output,
    ):
        return run_sm103_lowm_fc1(
            args,
            top_k=top_k,
            local_expert_offset=local_expert_offset,
            local_num_experts=local_num_experts,
            routing_tables=routing_tables,
            routing_tiles=routing_tiles,
            routing_max_ctas=routing_max_ctas,
            prerouted=prerouted,
            lamport_out=lamport_out,
        )
    return fallback_fc1()


def _run_fc2(
    fc1_outputs: List[torch.Tensor],
    args: "FP4BlockScaleMoEInputs | MxE4m3MxE2m1BlockScaleMoEInputs",
    lamport_out: Optional[torch.Tensor],
    *,
    cubin_tile_k: Optional[int],
    mx: bool = False,
    valid_intermediate_size: Optional[int] = None,
    record: bool,
    use_sm103: bool,
    variant_override: Optional[int] = None,
) -> List[torch.Tensor]:
    (
        gemm1_output,
        gemm1_output_scale,
        gemm2_output,
        expert_weights,
        expanded_idx_to_permuted_idx,
        cta_batch,
        cta_limit,
        num_ctas,
    ) = fc1_outputs
    out = gemm2_output
    if lamport_out is not None:
        out = _lamport_out_view(lamport_out, gemm2_output.shape[0], gemm2_output.shape[1])
    if use_sm103 and not mx:
        _launch_sm103_lowm_fc2(
            gemm1_output,
            gemm1_output_scale,
            args,
            cta_batch,
            cta_limit,
            num_ctas,
            out,
            cubin_tile_k,
            variant_override,
        )
    else:
        from tensorrt_llm._torch.kernels.blackwell.moe_lowm_fc2 import moe_lowm_fc2

        moe_lowm_fc2(
            gemm1_output.view(torch.uint8),
            gemm1_output_scale.view(torch.uint8),
            args.gemm2_weights.view(torch.uint8),
            args.gemm2_weights_scale.view(torch.uint8),
            None if mx else getattr(args, "output2_scale_scalar", None),
            cta_batch,
            cta_limit,
            num_ctas.view(-1),
            out,
            cubin_k_tile=cubin_tile_k,
            mx=mx,
            k_valid=valid_intermediate_size,
            # SM107: the only FC2 cubin the CuTe FC2 stands in for is the K128 one (`fc2_cubin_tile_k`)
            mma_k=SM107_MMA_K if not mx and get_sm_version() == 107 else 0,
        )
    if record:
        record_fc2(out)
    return [out, expert_weights, expanded_idx_to_permuted_idx]


def run_cute_fc2(
    fc1_outputs: List[torch.Tensor],
    args: "FP4BlockScaleMoEInputs | MxE4m3MxE2m1BlockScaleMoEInputs",
    lamport_out: Optional[torch.Tensor],
    cubin_tile_k: Optional[int] = None,
    mx: bool = False,
    valid_intermediate_size: Optional[int] = None,
    record: bool = False,
    use_sm103: bool = False,
) -> List[torch.Tensor]:
    """Run ``CUTE_FC2`` on FC1 outputs (native SM103 packed-sSFB FC2 when ``use_sm103`` is set
    and eligible, else CuTe DSL ``moe_lowm_fc2``), bit for bit matching the FC2 cubin of tile K
    ``cubin_tile_k`` (None: 256). Returns the runner's ``do_finalize=False`` triple. ``record``
    records the launch for :func:`precedes`."""
    return _run_fc2(
        fc1_outputs,
        args,
        lamport_out,
        cubin_tile_k=cubin_tile_k,
        mx=mx,
        valid_intermediate_size=valid_intermediate_size,
        record=record,
        use_sm103=(
            use_sm103 and not mx and sm103_lowm_fc2_applies(args, fc1_outputs[0], fc1_outputs[1])
        ),
    )


@dataclass
class _Fc2Record:
    """A CuTe FC2 launch: its output address and, under graph capture, (capture id, kernel node)."""

    ptr: int = 0
    node: Optional[Tuple[int, int]] = None


#: The last recorded CuTe FC2 (:func:`record_fc2`).
_LAST_FC2 = _Fc2Record()


def _capture_state() -> Optional[Tuple[int, List[int]]]:
    """(capture id, dependency node addresses) of the current stream while a graph is captured."""
    if not torch.cuda.is_current_stream_capturing():
        return None
    from cuda.bindings import driver

    res = driver.cuStreamGetCaptureInfo(driver.CUstream(torch.cuda.current_stream().cuda_stream))
    if res[0] != driver.CUresult.CUDA_SUCCESS:
        return None
    if res[1] != driver.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE:
        return None
    deps = next((x for x in res[3:] if isinstance(x, (list, tuple))), None)
    if deps is None:
        return None
    return int(res[2]), [_node_id(d) for d in deps]


def _node_id(node: object) -> int:
    try:
        return int(node)
    except TypeError:
        return int(node.getPtr())


def record_fc2(out: torch.Tensor) -> None:
    """Record a CuTe FC2 launch's output and its CUDA graph dependency for the next fused reduction
    (:func:`precedes`)."""
    state = _capture_state()
    _LAST_FC2.ptr = out.data_ptr()
    _LAST_FC2.node = (state[0], state[1][0]) if state and len(state[1]) == 1 else None


def precedes(fc2: torch.Tensor) -> Tuple[bool, str]:
    """(Whether ``fc2`` is the last recorded CuTe FC2's output and that launch is a dependency of the current stream's
    next launch in the captured graph, reason). The FC2 releases its dependents after its own wait."""
    # Each FC2 launch vouches for one boundary at most.
    ptr, node = _LAST_FC2.ptr, _LAST_FC2.node
    _LAST_FC2.ptr, _LAST_FC2.node = 0, None
    if not ptr or fc2.data_ptr() != ptr:
        return False, "rows not from the last CuTe FC2"
    state = _capture_state()
    if state is None:
        return False, "not captured"
    if node is None or node[0] != state[0] or node[1] not in state[1]:
        return False, "CuTe FC2 not a dependency of the boundary"
    return True, "behind the CuTe FC2"


def rows_in_lamport(rows: torch.Tensor, lamport_out: Optional[torch.Tensor]) -> bool:
    """Whether an un-finalized call's FC2 ``rows`` are the Lamport buffer ``lamport_out`` (``ENGINE`` / ``CUTE_FC2``
    wrote them there); a ``CUBIN`` call returns rows of its own and leaves the buffer untouched."""
    return lamport_out is not None and rows.data_ptr() == lamport_out.data_ptr()


def _lamport_out_view(lamport_out: torch.Tensor, rows: int, hidden: int) -> torch.Tensor:
    """The first ``rows`` rows of the Lamport FC2 buffer, the FC2 output of a call of that many rows."""
    if lamport_out.shape[0] < rows or lamport_out.shape[1] != hidden:
        raise RuntimeError(
            f"Lamport FC2 buffer {tuple(lamport_out.shape)} cannot hold {rows} x {hidden}"
        )
    return lamport_out[:rows]


def lamport_buffer_rows(
    runner: "_MoETacticRunner",
    max_rows: int,
    hidden: int,
    inter: int,
    top_k: int,
    local_experts: int,
) -> int:
    """Rows of the largest Lamport call of up to ``max_rows`` tokens: at the largest tile the FP4 MoE ``runner``
    (``torch.classes.trtllm.FP4BlockScaleMoERunner``) offers for ``max_rows`` tokens (the tile-padded row count grows
    with tokens and tile, and so does the tile offered), or the CuTe FC2's MAX_TOKENS tokens at TILE_N."""
    tile = max(
        int(t[0]) for t in runner.get_valid_configs(top_k, hidden, inter, local_experts, max_rows)
    )
    return max(
        MAX_TOKENS * top_k + local_experts * (TILE_N - 1),
        max_num_tiles(max_rows, top_k, local_experts, tile) * tile,
    )


class LamportFc2Buffer:
    """The FC2 output buffer of the Lamport calls (up to ``max_rows`` tokens) of a model's MoE layers, which run one
    at a time and share it.

    It holds 0xFFFFFFFF wherever FC2 has not written: the MoE-output all-reduce's fold polls each word of the rows it
    reads (``MoEAllReduceParams.fc2_lamport``) instead of waiting for FC2, then writes the word back. Allocated at the
    first call, before CUDA-graph capture, and never reallocated, so graphs captured later keep a valid address."""

    max_rows = 0
    _buf: Optional[torch.Tensor] = None

    def __init__(self, max_rows: int) -> None:
        self.max_rows = max_rows
        self._buf: Optional[torch.Tensor] = None

    def get(
        self, hidden: int, inter: int, top_k: int, local_experts: int, device: torch.device
    ) -> torch.Tensor:
        """The buffer [>= lamport_buffer_rows(...), hidden] bf16 for the FP4 MoE layers of these shapes."""
        buf = self._buf
        if buf is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("allocate the Lamport FC2 buffer before CUDA graph capture")

            runner = torch.classes.trtllm.FP4BlockScaleMoERunner(int(ActType_TrtllmGen.SwiGlu))
            rows = lamport_buffer_rows(runner, self.max_rows, hidden, inter, top_k, local_experts)
            buf = torch.full((rows, hidden), -1, dtype=torch.int16, device=device).view(
                torch.bfloat16
            )
            self._buf = buf
        if buf.shape[1] != hidden:
            raise RuntimeError(
                f"Lamport FC2 buffer {tuple(buf.shape)} cannot hold {hidden} columns"
            )
        return buf
