# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3 decode router chain as one launch that stages the step's routes for MegaMoE.

The stock decode chain after the pre-MoE norm is `cat([x] * 3)`, the cuBLAS split-K router GEMM, its split-K reduce
and the route stage (`m31_gen_fuse.route_stage`). `stage` runs the router GEMM, its ordered split-K reduce and the
MiniMax-M3 top-k as one launch (the native op `minimax_m31_dep_router_chain_stage`, `csrc/layerRouterChain.cu`)
that writes the FP32 logits and the route stage's outputs straight into the MegaMoE launch bucket's staging buffers:
int64 ids (the slots holding the experts under an expert placement), FP32 weights, and the padding contract (-1 / 0)
for rows past the forward's live-row word and for the bucket's tail.

The split-K part count S of each row count (`plan.ROUTER_CHAIN_STAGE_KERNEL`) is that of cuBLAS's tactic, and the
parts are summed in part order, so the logits are cuBLAS's bit for bit. The reduce and top-k run either in a cluster of
S CTAs per 16-row tile (form 0) or in spinner CTAs gated on counters (32 / 64 rows per tile); the kernel source has the
details. On the DEP32 deployment a routed row's top-k weights are normalized by k lanes at once
(`plan.ROUTER_CHAIN_LANE_WEIGHTS`), with the same results.

The chain starts while the pre-MoE norm that feeds it still runs: that norm releases this launch right after its own
grid-dependency wait (`stage_early_release`), and the launch then asks L2 for its whole router-weight part before its
own wait. The chain reads x only after that wait.

A step at a row count `plan.ROUTER_CHAIN_STAGE_KERNEL` does not list, or whose cluster size cannot be resident on
the device, runs the stock chain.
"""

from typing import Optional, Tuple

import torch

from tensorrt_llm.logger import logger

from ..plan import ROUTER_CHAIN_LANE_WEIGHTS, ROUTER_CHAIN_STAGE_KERNEL
from . import m31_d16p_norm as _d16p

NUM_EXPERTS = 128
HIDDEN = 6144
TERMS = 3
KTOT = HIDDEN * TERMS

# split-K part count -> a cluster of that size is launchable (occupancy query at load).
_CLUSTER_OK: dict = {}
_scratch: dict = {}
# Whether a routed row's top-k weights are normalized by k lanes at once on this deployment; None before `load`.
_LANE_WEIGHTS: Optional[bool] = None


def _ops():
    from ... import native_ops

    return native_ops


def load(world_size: int) -> None:
    """Take this deployment's launch form and check which cluster sizes can be resident. Call at load, before any CUDA
    graph capture."""
    global _LANE_WEIGHTS
    ops = _ops()
    for part in sorted({s for s, form in ROUTER_CHAIN_STAGE_KERNEL.values() if form == 0}):
        _CLUSTER_OK[part] = int(ops.minimax_m31_dep_router_chain_max_active_clusters(part)) >= 1
    _LANE_WEIGHTS = ROUTER_CHAIN_LANE_WEIGHTS[world_size]
    logger.info(
        f"[M3.1 sm_103 DEP] router chain: resident clusters "
        f"{sorted(s for s, ok in _CLUSTER_OK.items() if ok)}"
    )


def _get_scratch(dev: torch.device):
    s = _scratch.get(dev)
    if s is None:
        s = (
            torch.empty(16 * 256 * NUM_EXPERTS, dtype=torch.float32, device=dev),
            torch.zeros(64, dtype=torch.int32, device=dev),
            torch.zeros(16, dtype=torch.int32, device=dev),
        )
        _scratch[dev] = s
    return s


def stage_kernel(rows: int) -> Optional[Tuple[int, int]]:
    """(S, form) the chain launches at `rows`, or None (the stock chain runs)."""
    if _LANE_WEIGHTS is None:
        return None
    entry = ROUTER_CHAIN_STAGE_KERNEL.get(int(rows))
    if entry is None:
        return None
    s, form = entry
    if form == 0 and not _CLUSTER_OK.get(s, False):
        return None
    return s, form


def stage_ready(rows: int) -> bool:
    """Whether the chain may launch at `rows`."""
    return stage_kernel(rows) is not None


def stage_early_release(rows: int) -> bool:
    """Whether the kernel that writes this chain's input may release the chain's launch right after its own
    grid-dependency wait. It is always safe: the chain reads its input only after its own wait."""
    return stage_ready(rows)


def stage(
    x: torch.Tensor,
    split_w: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    scaling: float,
    idx_buf: torch.Tensor,
    w_buf: torch.Tensor,
    live_word: Optional[torch.Tensor] = None,
    slot_of_expert: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Route `x` [M, 6144] (BF16) into `idx_buf` / `w_buf` (int64 / fp32 [max_T >= M, >= top_k]) as
    `m31_gen_fuse.route_stage(cublas_mm(cat([x] * 3), split_w.t()), ...)` does, and return the FP32 logits [M, 128];
    or None (nothing launched) where the stock chain runs (module docstring). The kernel reads `x` and `split_w`
    through TMA and, in the counter-gated form, `bias` with 16-byte loads, so each must start 16-byte aligned."""
    m = int(x.shape[0]) if x.dim() == 2 else -1
    kern = stage_kernel(m) if m > 0 else None
    dev = x.device
    if (
        kern is None
        or top_k not in (4, 8)
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.shape[1] != HIDDEN
        or x.data_ptr() % 16 != 0
        or split_w.dtype != torch.bfloat16
        or split_w.shape != (NUM_EXPERTS, KTOT)
        or not split_w.is_contiguous()
        or split_w.data_ptr() % 16 != 0
        or bias.dtype != torch.float32
        or bias.numel() != NUM_EXPERTS
        or not bias.is_contiguous()
        or (kern[1] != 0 and bias.data_ptr() % 16 != 0)
        or idx_buf.dtype != torch.int64
        or idx_buf.dim() != 2
        or idx_buf.stride(1) != 1
        or idx_buf.shape[0] < m
        or idx_buf.shape[1] < top_k
        or w_buf.dtype != torch.float32
        or w_buf.dim() != 2
        or w_buf.stride(1) != 1
        or w_buf.shape[0] != idx_buf.shape[0]
        or w_buf.shape[1] < top_k
        or any(t.device != dev for t in (split_w, bias, idx_buf, w_buf))
    ):
        return None
    s, form = kern
    partials, cnt1, cnt2 = _get_scratch(dev)
    logits = torch.empty((m, NUM_EXPERTS), dtype=torch.float32, device=dev)
    _ops().minimax_m31_dep_router_chain_stage(
        x,
        split_w,
        bias,
        logits,
        partials,
        cnt1,
        cnt2,
        idx_buf,
        w_buf,
        live_word,
        slot_of_expert,
        s,
        int(top_k),
        float(scaling),
        True,
        form,
        # The weight prefetch runs on the launches the pre-MoE norm released early.
        _d16p.early_released(x),
        _LANE_WEIGHTS,
    )
    return logits
