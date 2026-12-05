# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__tep/ops/moe/moe_head_shard.py
# (main 2a309b2f7e): the two op wrappers as plain functions that take this rank's weight rows (a caller with
# separate router and latent projections passes views of them instead of a stacked copy), without the op
# catalog's cells, without the push variant of the rows whose latent projection sums the whole K (those rows
# take the gather variant: the same bits), and up to 96 rows instead of 176.
"""Kimi K3.1 MoE head above the sharded MoE front's rows, sharded over the attention-TP group: router logits and
routed latent of every row from 1 / TP of the head weight per rank, bit for bit the replicated head's; or, with the
routing and the MXFP8 quantization folded into the all-gather, the top-16 and the quantized latent.

Rank ``r`` of ``W`` multiplies ``hidden_states`` (the same on every rank) by its router rows ``[r * 896 / W, ...)``
and latent rows ``[r * 3584 / W, ...)`` (``w_router`` / ``w_latent``: :func:`rank_rows` of the two projection
weights, or :func:`shard_views` of a stacked head weight; ``moe/kernels/blackwell/k31_moe_head_shard``, K summed
in the replicated head's chunks, :data:`SPLITS`) and the ranks all-gather the slices over the group's MNNVL
Lamport workspace.

``workspace`` is the ``k3_lamport_ar.LamportWorkspace`` of the group's engine MNNVL all-reduce workspace (one-shot,
grown before CUDA-graph capture to :func:`gather_bytes` of the largest row count), shared with every MNNVL
all-reduce of the group: calls must be in the same order on every rank and ordered by stream. The GEMM JIT-compiles
per config on its first call, which must come before CUDA-graph capture (:func:`compile_shard`). ``pdl`` launches
the kernels with programmatic dependent launch (each waits for the previous grid before reading its inputs or the
rotation state); None reads the engine's PDL flag (``TRTLLM_ENABLE_PDL``).
"""

from typing import Optional, Tuple

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

HIDDEN = 7168
ROUTER_ROWS = 896
LATENT_ROWS = 3584
TOP_K = 16
#: Rows the sharded head serves: above the sharded MoE front's rows, up to the last row its tests cover.
MIN_ROWS = 33
MAX_ROWS = 96
#: The replicated head's K split per row range (K tiles of 128; 56 per row): the router GEMM (``dsv3_router_gemm_op``,
#: cuBLAS split-K with FP32 output) sums three K chunks of 19 / 19 / 18 tiles in order up to 64 rows and two halves
#: above; the latent down projection (``dsv3_fused_a_gemm_op``, cuBLAS at these rows) two halves at 33-48 and 65-96
#: rows and the whole K at 49-64. The splits are the choice of the cuBLAS this branch builds with on GB300; the unit
#: tests check them bit for bit.
#: ``(max rows, (latent K-tile bounds, router K-tile bounds))``.
SPLITS: Tuple[Tuple[int, Tuple[Tuple[int, ...], Tuple[int, ...]]], ...] = (
    (48, ((28,), (19, 38))),
    (64, ((), (19, 38))),
    (96, ((28,), (28,))),
)
#: Token tile and A/B stages of the sharded GEMM per row range. ``(max rows, (cta_n, stages))``.
TILES: Tuple[Tuple[int, Tuple[int, int]], ...] = (
    (64, (16, 12)),
    (96, (32, 11)),
)


def shard_config(rows: int) -> Optional[Tuple[int, int, Tuple[int, ...], Tuple[int, ...]]]:
    """``(cta_n, stages, latent bounds, router bounds)`` of the sharded GEMM at ``rows``, or None outside the rows."""
    if not MIN_ROWS <= rows <= MAX_ROWS:
        return None
    latent_bounds, router_bounds = next(s for bound, s in SPLITS if rows <= bound)
    tile = next(t for bound, t in TILES if rows <= bound)
    return tile + (latent_bounds, router_bounds)


def shard_serves(rows: int, world: int) -> bool:
    """Whether the sharded head serves ``rows`` rows on an attention-TP group of ``world`` ranks."""
    return (
        shard_config(rows) is not None
        and world > 1
        and ROUTER_ROWS % (4 * world) == 0
        and LATENT_ROWS % (8 * world) == 0
        # a rank's latent slice must be whole MXFP8 blocks (the routed variant quantizes it in place)
        and (LATENT_ROWS // world) % 32 == 0
    )


def shard_views(
    head_weight: torch.Tensor, rank: int, world: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(latent rows, router rows)`` of ``rank``: views of the stacked head weight ``[896 + 3584, 7168]``."""
    rw, lw = ROUTER_ROWS // world, LATENT_ROWS // world
    return (
        head_weight[ROUTER_ROWS + rank * lw : ROUTER_ROWS + (rank + 1) * lw],
        head_weight[rank * rw : (rank + 1) * rw],
    )


def rank_rows(
    latent_down_weight: torch.Tensor, router_weight: torch.Tensor, rank: int, world: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(latent rows, router rows)`` of ``rank``: views of the latent down projection ``[3584, 7168]`` and of the
    router ``[896, 7168]``. Detached, so a parameter can be passed: the kernels take the rows through DLPack, which
    refuses a tensor that tracks gradients."""
    rw, lw = ROUTER_ROWS // world, LATENT_ROWS // world
    return (
        latent_down_weight.detach()[rank * lw : (rank + 1) * lw],
        router_weight.detach()[rank * rw : (rank + 1) * rw],
    )


def gather_bytes(rows: int, world: int) -> int:
    """Bytes of one Lamport buffer the all-gather of ``rows`` rows over ``world`` ranks needs: the group's workspace is
    grown to ``gather_bytes(max rows, W)`` before CUDA-graph capture."""
    from ..moe.kernels.blackwell.k31_moe_head_shard import gather_bytes as _gather_bytes

    return _gather_bytes(rows, world)


def check_inputs(
    hidden_states: torch.Tensor,
    w_latent: torch.Tensor,
    w_router: torch.Tensor,
    world: int,
    e_score_correction_bias: Optional[torch.Tensor] = None,
) -> Optional[str]:
    """Why the sharded head cannot run this call, or None."""
    if not shard_serves(hidden_states.shape[0], world):
        return "rows or group outside the sharded head's range"
    if hidden_states.dtype != torch.bfloat16 or tuple(hidden_states.shape[1:]) != (HIDDEN,):
        return "hidden_states must be BF16 [M, 7168]"
    if not hidden_states.is_contiguous() or hidden_states.data_ptr() % 32:
        return "hidden_states must be contiguous and 32-byte aligned"
    for w, rows in ((w_latent, LATENT_ROWS // world), (w_router, ROUTER_ROWS // world)):
        if w.dtype != torch.bfloat16 or tuple(w.shape) != (rows, HIDDEN):
            return "the rank's weight rows must be BF16 [3584 / W, 7168] and [896 / W, 7168]"
        if not w.is_contiguous() or w.data_ptr() % 32:
            return "the rank's weight rows must be contiguous and 32-byte aligned"
    bias = e_score_correction_bias
    if bias is not None and (
        bias.dtype != torch.float32
        or tuple(bias.shape) != (ROUTER_ROWS,)
        or not bias.is_contiguous()
        or bias.data_ptr() % 16
    ):
        return "e_score_correction_bias must be a contiguous, 16-byte aligned FP32 [896]"
    return None


def compile_shard(
    world: int,
    hidden_states: torch.Tensor,
    w_latent: torch.Tensor,
    w_router: torch.Tensor,
    config: Tuple[int, int, Tuple[int, ...], Tuple[int, ...]],
    pdl: Optional[bool] = None,
    *,
    routed: bool,
) -> None:
    """JIT-compile the kernels of the sharded head's calls of ``hidden_states``' rows (``config = shard_config(rows)``)
    before CUDA-graph capture: the slice GEMM runs once on ``hidden_states`` (it compiles on its first launch), the
    all-gather of :func:`k31_moe_head_shard` compiles, and with ``routed`` the fused all-gather + routing +
    quantization of :func:`k31_moe_head_shard_routed`. ``w_latent`` / ``w_router``: this rank's weight rows.
    ``pdl``: compile for programmatic dependent launch (None reads the engine's PDL flag, as the calls do). Launches
    nothing besides the GEMM and reads no workspace."""
    from ..moe.kernels.blackwell import k31_moe_head_shard as _shard

    if pdl is None:
        pdl = get_env_enable_pdl()

    rows = hidden_states.shape[0]
    out_latent, out_router = _shard.head_planes(
        rows, w_latent, w_router, config[2], config[3], hidden_states.device
    )
    _shard.run_head_shard_gemm(
        hidden_states, w_latent, w_router, out_latent, out_router, config, pdl
    )
    _shard.compile_head_gather(world, out_router, out_latent, pdl)
    if routed:
        _shard.compile_head_route_quant(world, out_router, out_latent, pdl)


def _slices(
    hidden_states: torch.Tensor, w_latent: torch.Tensor, w_router: torch.Tensor, world: int, pdl
):
    """This rank's slice GEMM: ``(out_latent, out_router)`` planes for the all-gather."""
    from ..moe.kernels.blackwell.k31_moe_head_shard import head_planes, run_head_shard_gemm

    rows = hidden_states.shape[0]
    if not shard_serves(rows, world):
        raise ValueError(
            f"the sharded MoE head serves {MIN_ROWS}-{MAX_ROWS} rows on a TP group that divides its weight rows, "
            f"got {rows} rows on {world} ranks"
        )
    config = shard_config(rows)
    out_latent, out_router = head_planes(
        rows, w_latent, w_router, config[2], config[3], hidden_states.device
    )
    run_head_shard_gemm(hidden_states, w_latent, w_router, out_latent, out_router, config, pdl)
    return out_latent, out_router


def k31_moe_head_shard(
    hidden_states: torch.Tensor,
    w_latent: torch.Tensor,
    w_router: torch.Tensor,
    world: int,
    workspace,
    pdl: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(logits, latent)`` of ``hidden_states [M, 7168]`` BF16, identical on every rank of the attention-TP group:
    ``logits = hidden_states @ router.T`` FP32 ``[M, 896]`` and ``latent = hidden_states @ latent_down.T`` BF16
    ``[M, 3584]``, from this rank's rows ``w_router [896 / W, 7168]`` and ``w_latent [3584 / W, 7168]`` BF16.

    At ``MIN_ROWS``-``MAX_ROWS`` rows these are the bits of the router (``dsv3_router_gemm_op``, cuBLAS with FP32
    output) and of the latent down projection (``dsv3_fused_a_gemm_op``, cuBLAS at these rows) that the head runs
    replicated, except that a ``-0.0`` logit, or a latent pair word ``0x80000000``, arrives as ``+0.0`` (the Lamport
    sentinel; the values compare equal).
    """
    from ..moe.kernels.blackwell.k31_moe_head_shard import run_head_gather

    if pdl is None:
        pdl = get_env_enable_pdl()
    out_latent, out_router = _slices(hidden_states, w_latent, w_router, world, pdl)
    rows, dev = hidden_states.shape[0], hidden_states.device
    logits = torch.empty(rows, ROUTER_ROWS, dtype=torch.float32, device=dev)
    latent = torch.empty(rows, LATENT_ROWS, dtype=torch.bfloat16, device=dev)
    run_head_gather(workspace, out_router, out_latent, logits, latent, pdl)
    return logits, latent


def k31_moe_head_shard_routed(
    hidden_states: torch.Tensor,
    w_latent: torch.Tensor,
    w_router: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    world: int,
    workspace,
    pdl: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(topk_ids, topk_weights, x_fp8, x_sf)`` of the sharded head's rows: :func:`k31_moe_head_shard`'s ``(logits,
    latent)`` through the routing and the MXFP8 quantization with the TRTLLM-Gen runner's routing weights
    (``k31_moe_prologue(logits, bias, 1.0, latent, runner_weights=True)``: top-16 of ``sigmoid(logit) + bias``, unit
    scale; MXFP8 of the latent), with the all-gather, the routing and the quantization in one launch that reads the
    slices straight from the Lamport buffer (``k31_moe_head_shard.MoeHeadRouteQuantKernel``).

    Returns ``int32 [M, 16]``, ``bf16 [M, 16]``, ``float8_e4m3fn [M, 3584]``, ``uint8 [M, 112]``.
    """
    from ..moe.kernels.blackwell.k31_moe_head_shard import run_head_route_quant

    if pdl is None:
        pdl = get_env_enable_pdl()
    out_latent, out_router = _slices(hidden_states, w_latent, w_router, world, pdl)
    rows, dev = hidden_states.shape[0], hidden_states.device
    topk_ids = torch.empty(rows, TOP_K, dtype=torch.int32, device=dev)
    topk_weights = torch.empty(rows, TOP_K, dtype=torch.bfloat16, device=dev)
    x_fp8 = torch.empty(rows, LATENT_ROWS, dtype=torch.float8_e4m3fn, device=dev)
    x_sf = torch.empty(rows, LATENT_ROWS // 32, dtype=torch.uint8, device=dev)
    run_head_route_quant(
        workspace,
        out_router,
        out_latent,
        e_score_correction_bias,
        topk_ids,
        topk_weights,
        x_fp8,
        x_sf,
        pdl,
    )
    return topk_ids, topk_weights, x_fp8, x_sf
