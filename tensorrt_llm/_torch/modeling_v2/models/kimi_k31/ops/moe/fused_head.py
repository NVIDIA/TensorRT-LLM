# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in one-launch MoE head of the SM103 DEP generation layer: BF16 router logits and the routed latent.

The chunked TGV GEMM computes the BF16 latent down projection and FP32 router logits in one launch.
Its K partitions must match the reductions selected by the DEP low-M plan or cuBLAS on the deployment
image. The small-row table specifies the split points for each output. Both DEP targets use the
full K at 129–144 rows. The wider decode ranges depend on the target's reference reductions.
"""

from __future__ import annotations

import os
from typing import Literal, Optional, Tuple

import torch

HeadProfile = Literal["nvfp4", "mxfp4", "nvfp4_dep24"]

#: Opt-in switch (default off): fuse the BF16 router and latent-down GEMMs into one launch on SM103
#: DEP generation steps. Read at layer construction; set to ``1`` (or legacy
#: ``TRTLLM_K31_NV_FUSED_MOE_HEAD=1``) on pinned GB300 containers where split-K matches cuBLAS.
ENV = "TRTLLM_K31_FUSED_MOE_HEAD"
_ENV_ALIAS = "TRTLLM_K31_NV_FUSED_MOE_HEAD"
HIDDEN = 7168
ROUTER_ROWS = 896
LATENT_ROWS = 3584
#: Upper row limit and K-tile split points for the NVFP4 latent and router GEMMs.
#: Each product spans 56 tiles of 128 elements. An empty tuple accumulates the full K.
SPLITS: Tuple[Tuple[int, Tuple[int, ...], Tuple[int, ...]], ...] = (
    (32, (28,), (19, 38)),
    (64, (), (19, 38)),
    (96, (28,), (28,)),
    (128, (), (28,)),
)
#: ``(max rows, (token tile, A/B stages))`` of the launch. GB300, cold L2, CUDA graph, us per layer against the
#: two-stream head (26.8-28.8 at 5-64 rows, 28.8 at 70-91, 30.9-32.9 at 98-126): 16-row tiles 21.7 at 5-16 rows
#: (33.9-36.0 above 32), 32-row tiles 23.7 at 17-64, 64-row tiles 26.8-27.8 at 65-128.
TILES: Tuple[Tuple[int, Tuple[int, int]], ...] = ((16, (16, 12)), (64, (32, 11)), (128, (64, 8)))
#: The smallest verify (one request at draft length four); fewer rows keep the two GEMMs.
MIN_ROWS = 5


def enabled() -> bool:
    for name in (ENV, _ENV_ALIAS):
        val = os.environ.get(name)
        if val is not None:
            return val.strip().lower() in ("1", "true", "yes", "on")
    return False


def _resolve_profile(
    profile: Optional[HeadProfile], *, mxfp4: bool = False, nvfp4_dep24: bool = False
) -> HeadProfile:
    if profile is not None:
        if mxfp4 or nvfp4_dep24:
            raise ValueError("Specify either profile or legacy mxfp4/nvfp4_dep24 flags, not both")
        if profile not in ("nvfp4", "mxfp4", "nvfp4_dep24"):
            raise ValueError(f"Unsupported fused_head profile: {profile!r}")
        return profile
    if mxfp4 and nvfp4_dep24:
        raise ValueError("mxfp4 and nvfp4_dep24 are mutually exclusive fused_head profiles")
    if mxfp4:
        return "mxfp4"
    if nvfp4_dep24:
        return "nvfp4_dep24"
    return "nvfp4"


def config(
    rows: int,
    *,
    profile: Optional[HeadProfile] = None,
    mxfp4: bool = False,
    nvfp4_dep24: bool = False,
) -> Optional[Tuple[int, int, Tuple[int, ...], Tuple[int, ...]]]:
    """``(cta_n, stages, latent bounds, router bounds)`` at ``rows``, or None where the head keeps its two GEMMs."""
    resolved = _resolve_profile(profile, mxfp4=mxfp4, nvfp4_dep24=nvfp4_dep24)
    if resolved == "mxfp4" and 33 <= rows <= 48:
        # The MXFP4 D1 plan explicitly splits the 48-row latent projection in two.
        return (32, 11, (28,), (19, 38)) if rows == 48 else None
    if 129 <= rows <= 144:
        return 128, 7, (), ()
    if resolved == "nvfp4_dep24" and 145 <= rows <= 192:
        # cuBLAS splits the FP32 router's K in half through 160 rows.
        return 128, 7, (), (28,) if rows <= 160 else ()
    # Both MXFP4 DEP projections sum the full K in order in these ranges. In the gaps
    # cuBLAS changes the reduction for the FP32 router logits.
    if resolved == "mxfp4" and rows > 128:
        if 161 <= rows <= 192 or 209 <= rows <= 256:
            return 128, 7, (), ()
        if 257 <= rows <= 336 or 353 <= rows <= 384:
            return 256, 4, (), ()
        return None
    if not SPLITS or not MIN_ROWS <= rows <= SPLITS[-1][0]:
        return None
    _, latent_bounds, router_bounds = next(s for s in SPLITS if rows <= s[0])
    tile = next((t for bound, t in TILES if rows <= bound), None)
    if tile is None:
        return None
    return tile + (latent_bounds, router_bounds)


def serves(
    x: torch.Tensor,
    router_w: torch.Tensor,
    latent_w: torch.Tensor,
    *,
    profile: Optional[HeadProfile] = None,
    mxfp4: bool = False,
    nvfp4_dep24: bool = False,
) -> bool:
    resolved = _resolve_profile(profile, mxfp4=mxfp4, nvfp4_dep24=nvfp4_dep24)
    return (
        x.dim() == 2
        and x.is_cuda
        and x.dtype == router_w.dtype == latent_w.dtype == torch.bfloat16
        and x.shape[1] == HIDDEN
        and tuple(router_w.shape) == (ROUTER_ROWS, HIDDEN)
        and tuple(latent_w.shape) == (LATENT_ROWS, HIDDEN)
        and all(t.is_contiguous() and t.data_ptr() % 32 == 0 for t in (x, router_w, latent_w))
        and config(x.shape[0], profile=resolved) is not None
    )


def run(
    x: torch.Tensor,
    router_w: torch.Tensor,
    latent_w: torch.Tensor,
    pdl: bool,
    *,
    profile: Optional[HeadProfile] = None,
    mxfp4: bool = False,
    nvfp4_dep24: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(logits [M, 896] FP32, latent [M, 3584] BF16)`` of ``x`` in one launch (``serves`` must hold)."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm.chunked_tgv_gemm import (
        run_chunked_tgv,
    )

    resolved = _resolve_profile(profile, mxfp4=mxfp4, nvfp4_dep24=nvfp4_dep24)
    cta_n, stages, latent_bounds, router_bounds = config(x.shape[0], profile=resolved)
    rows = x.shape[0]
    logits = torch.empty((rows, ROUTER_ROWS), dtype=torch.float32, device=x.device)
    latent = torch.empty((rows, LATENT_ROWS), dtype=torch.bfloat16, device=x.device)
    # DLPack export refuses tensors that require grad (module parameters).
    run_chunked_tgv(
        x.detach(),
        ((latent_w.detach(), latent, latent_bounds), (router_w.detach(), logits, router_bounds)),
        cta_n,
        stages,
        pdl,
    )
    return logits, latent
