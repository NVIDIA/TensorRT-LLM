# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 NVFP4 TEP MoE head above the front's rows with the NVFP4 prologue folded into the all-gather (patch 63).

``nvfp4_head_route_quant(x, head_weight, bias, global_scale, rank, world, workspace, config, push)`` returns
``(topk_ids int32 [M, 16], topk_weights bf16 [M, 16], x_fp4 uint8 [M, 1792], x_sf uint8 [M, 224])`` of the sharded
head's rows: the slice GEMM (``moe_head_shard.run_head_shard_gemm``, or with ``push`` and a multi-accumulator
config the push GEMM ``moe_head_push.run_head_push_gemm``) and one launch of the all-gather + routing + NVFP4
quantization (``kernels/moe/nvfp4_head_route_quant``) in place of the gather + ``k31_nvfp4_moe_prologue``: the same
bits as ``K31TepNvfp4RoutedExperts.route(latent, logits)`` on the gathered head (runner's weights, unit scale).

Flags (all unset = the default path: gather, then the NVFP4 prologue):

* ``TRTLLM_K31_NV_TEP_HEAD_ROUTE_QUANT_MAX_ROWS`` = N (33..176): the fused launch at 33..N rows. Exact.
* ``TRTLLM_K31_NV_TEP_HEAD_PUSH`` = 1: where the config is multi-accumulator (the latent sums its whole K in one
  chunk: 49-64 and 97-176 rows), the GEMM multicasts its slices itself and the fused launch only polls. Exact.
* ``TRTLLM_K31_NV_TEP_HEAD_WHOLE_K_MAX_ROWS`` = N (65..96): at 65..N rows the latent sums its whole K in one chunk
  (the 97-176-row config: same tiles and router split) instead of two K halves added in FP32, so the push serves
  those rows too. **Output-changing** (the latent's FP32 summation order; the router logits, and so the routing, are
  unchanged).
* ``TRTLLM_K31_NV_TEP_HEAD_SPLIT_K`` = 4 or 8 (default 2): at 65-96 rows (where the default path splits both kinds' K at
  tile 28 into FP32 partial planes) the slice GEMM splits K into 4 or 8 equal chunks, one CTA (pair) each, so 2x / 4x
  the CTAs stream the 4 MB head shard; the all-gather adds the planes in order. **Output-changing** (FP32 summation
  order of the logits and the latent: routing may flip on last-bit ties). Not with the whole-K flag at the same rows.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

#: Opt-in load-time tuning switches for the fused NVFP4 TEP MoE head (all default off / unset to
#: keep default behavior; see module docstring for per-variable ranges and accuracy notes).
ENV_ROUTE_QUANT_MAX_ROWS = "TRTLLM_K31_NV_TEP_HEAD_ROUTE_QUANT_MAX_ROWS"
ENV_PUSH = "TRTLLM_K31_NV_TEP_HEAD_PUSH"
ENV_WHOLE_K_MAX_ROWS = "TRTLLM_K31_NV_TEP_HEAD_WHOLE_K_MAX_ROWS"
ENV_SPLIT_K = "TRTLLM_K31_NV_TEP_HEAD_SPLIT_K"
#: K tiles of the head GEMM (7168 / 128).
K_TILES = 56
#: The sharded head's rows (``moe_head_shard.MIN_ROWS`` / ``MAX_ROWS``).
MIN_ROWS = 33
MAX_ROWS = 176
#: Rows whose latent the 65-96-row config splits in two K halves (``moe_head_shard.SPLITS``).
WHOLE_K_MIN_ROWS = 65
WHOLE_K_MAX_ROWS = 96
TOP_K = 16
LATENT = 3584
NVFP4_BLOCK = 16


def _env_rows(name: str, lo: int, hi: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw or raw == "0":
        return 0
    value = int(raw)
    if not lo <= value <= hi:
        raise ValueError(f"{name}={raw!r}: expected 0 (off) or a row bound in {lo}..{hi}")
    return value


def route_quant_max_rows() -> int:
    """``TRTLLM_K31_NV_TEP_HEAD_ROUTE_QUANT_MAX_ROWS``: 0 (off, unset) or the largest rows of the fused launch."""
    return _env_rows(ENV_ROUTE_QUANT_MAX_ROWS, MIN_ROWS, MAX_ROWS)


def push_enabled() -> bool:
    """``TRTLLM_K31_NV_TEP_HEAD_PUSH``: the push GEMM where the config is multi-accumulator (default off)."""
    return os.environ.get(ENV_PUSH, "").strip().lower() in ("1", "true", "yes", "on")


def whole_k_max_rows() -> int:
    """``TRTLLM_K31_NV_TEP_HEAD_WHOLE_K_MAX_ROWS``: 0 (off, unset) or the last row of the whole-K latent at 65+."""
    return _env_rows(ENV_WHOLE_K_MAX_ROWS, WHOLE_K_MIN_ROWS, WHOLE_K_MAX_ROWS)


def split_k() -> int:
    """``TRTLLM_K31_NV_TEP_HEAD_SPLIT_K``: K chunks of the 65-96-row slice GEMM, 2 (default, unset) / 4 / 8."""
    raw = os.environ.get(ENV_SPLIT_K, "").strip()
    if not raw:
        return 2
    chunks = int(raw)
    if chunks not in (2, 4, 8):
        raise ValueError(f"{ENV_SPLIT_K}={raw!r}: expected 2 (default), 4 or 8")
    return chunks


def head_config(
    rows: int, whole_k_max: int = 0, chunks: int = 2
) -> Optional[Tuple[int, int, Tuple[int, ...], Tuple[int, ...]]]:
    """``moe_head_shard.shard_config(rows)``, with the latent's whole K in one chunk at 65..``whole_k_max`` rows, or
    with both kinds' K in ``chunks`` equal chunks at 65-96 rows (``chunks`` 2 = default's split at tile 28)."""
    from ....ops.moe.moe_head_shard import shard_config

    config = shard_config(rows)
    if config is None or not WHOLE_K_MIN_ROWS <= rows <= WHOLE_K_MAX_ROWS:
        return config
    if whole_k_max and rows <= whole_k_max:
        if chunks != 2:
            raise ValueError(f"{ENV_WHOLE_K_MAX_ROWS} and {ENV_SPLIT_K} both set for {rows} rows")
        return (config[0], config[1], (), config[3])
    if chunks != 2:
        bounds = tuple(K_TILES * i // chunks for i in range(1, chunks))
        return (config[0], config[1], bounds, bounds)
    return config


def push_serves(config) -> bool:
    from ....kernels.moe.moe_head_push import push_serves as _ps

    return _ps(config)


def _planes(rows: int, w_latent: torch.Tensor, w_router: torch.Tensor, config, device):
    from ....kernels.moe.moe_head_shard import head_planes

    return head_planes(rows, w_latent, w_router, config[2], config[3], device)


def compile_head(
    world: int,
    hidden_states: torch.Tensor,
    w_latent: torch.Tensor,
    w_router: torch.Tensor,
    config,
    push: bool,
    pdl: Optional[bool] = None,
) -> None:
    """Compile what :func:`nvfp4_head_route_quant` launches for ``hidden_states``' rows at ``config`` (before
    CUDA-graph capture): the slice GEMM runs once on ``hidden_states`` (it compiles on its first launch), the push
    GEMM where it serves, and the fused launch compiles without launching. Reads no workspace."""
    from ....kernels.moe import moe_head_push as _push
    from ....kernels.moe.moe_head_shard import run_head_shard_gemm
    from ...kernels.moe.nvfp4_head_route_quant import compile_nvfp4_head_route_quant

    if pdl is None:
        pdl = get_env_enable_pdl()
    rows = hidden_states.shape[0]
    out_latent, out_router = _planes(rows, w_latent, w_router, config, hidden_states.device)
    run_head_shard_gemm(hidden_states, w_latent, w_router, out_latent, out_router, config, pdl)
    poll = bool(push) and push_serves(config)
    if poll:
        _push._push_compiled(
            world,
            hidden_states,
            w_latent,
            w_router,
            out_latent[0],
            out_router[0],
            config,
            bool(pdl),
        )
    compile_nvfp4_head_route_quant(world, out_router, out_latent, bool(pdl), poll=poll)


def is_compiled(rows: int, w_latent: torch.Tensor, w_router: torch.Tensor, world: int, config, push: bool,
                pdl: Optional[bool] = None) -> bool:  # fmt: skip
    """Whether :func:`nvfp4_head_route_quant`'s fused launch for these rows and config is compiled (the GEMMs compile
    with the sharded head's own ``_build_head_shard``, which covers every config this op uses)."""
    from ...kernels.moe.nvfp4_head_route_quant import is_nvfp4_head_route_quant_compiled

    if pdl is None:
        pdl = get_env_enable_pdl()
    out_latent, out_router = _planes(rows, w_latent, w_router, config, torch.device("meta"))
    return is_nvfp4_head_route_quant_compiled(
        world, out_router, out_latent, bool(pdl), poll=bool(push) and push_serves(config)
    )


def nvfp4_head_route_quant(
    hidden_states: torch.Tensor,
    head_weight: torch.Tensor,
    bias: torch.Tensor,
    global_scale: torch.Tensor,
    rank: int,
    world: int,
    workspace,
    config,
    push: bool = False,
    pdl: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The sharded head's routing and NVFP4 latent of every row (see the module docstring). ``config`` from
    :func:`head_config`; ``bias`` the FP32 correction bias ``[896]`` (16-byte aligned); ``global_scale`` the FP32
    NVFP4 input scale ``[1]``; ``workspace`` the TP group's Lamport view (``lamport_workspace``)."""
    from ....kernels.moe import moe_head_push as _push
    from ....kernels.moe.moe_head_shard import run_head_shard_gemm
    from ....ops.moe.moe_head_shard import shard_views
    from ...kernels.moe.nvfp4_head_route_quant import run_nvfp4_head_route_quant

    if pdl is None:
        pdl = get_env_enable_pdl()
    rows = hidden_states.shape[0]
    w_latent, w_router = shard_views(head_weight, rank, world)
    dev = hidden_states.device
    out_latent, out_router = _planes(rows, w_latent, w_router, config, dev)
    poll = bool(push) and push_serves(config)
    if poll:
        _push.run_head_push_gemm(
            workspace, hidden_states, w_latent, w_router, out_latent, out_router, config, pdl
        )
    else:
        run_head_shard_gemm(hidden_states, w_latent, w_router, out_latent, out_router, config, pdl)
    topk_ids = torch.empty(rows, TOP_K, dtype=torch.int32, device=dev)
    topk_weights = torch.empty(rows, TOP_K, dtype=torch.bfloat16, device=dev)
    x_fp4 = torch.empty(rows, LATENT // 2, dtype=torch.uint8, device=dev)
    x_sf = torch.empty(rows, LATENT // NVFP4_BLOCK, dtype=torch.uint8, device=dev)
    run_nvfp4_head_route_quant(
        workspace,
        out_router,
        out_latent,
        bias,
        global_scale,
        topk_ids,
        topk_weights,
        x_fp4,
        x_sf,
        bool(pdl),
        poll=poll,
    )
    return topk_ids, topk_weights, x_fp4, x_sf


def reference(
    hidden_states: torch.Tensor,
    head_weight: torch.Tensor,
    bias: torch.Tensor,
    global_scale: torch.Tensor,
    rank: int,
    world: int,
    workspace,
    config,
    pdl: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The unfused path at the same ``config``: the slice GEMM, the head all-gather (``run_head_gather``) and
    ``k31_nvfp4_moe_prologue(logits, bias, 1.0, latent, global_scale, runner_weights=True)`` (what the base path's
    ``K31TepNvfp4RoutedExperts.route`` runs). Uses the workspace like the fused call (one gather)."""
    from ....kernels.moe.moe_head_shard import run_head_gather, run_head_shard_gemm
    from ....ops.moe.moe_head_shard import shard_views
    from ...kernels.moe.nvfp4_prologue import k31_nvfp4_moe_prologue

    if pdl is None:
        pdl = get_env_enable_pdl()
    rows = hidden_states.shape[0]
    w_latent, w_router = shard_views(head_weight, rank, world)
    dev = hidden_states.device
    out_latent, out_router = _planes(rows, w_latent, w_router, config, dev)
    run_head_shard_gemm(hidden_states, w_latent, w_router, out_latent, out_router, config, pdl)
    logits = torch.empty(rows, 896, dtype=torch.float32, device=dev)
    latent = torch.empty(rows, LATENT, dtype=torch.bfloat16, device=dev)
    run_head_gather(workspace, out_router, out_latent, logits, latent, pdl)
    return k31_nvfp4_moe_prologue(
        logits, bias, 1.0, latent, global_scale, runner_weights=True, use_pdl=bool(pdl)
    )


__all__ = [
    "ENV_PUSH",
    "ENV_ROUTE_QUANT_MAX_ROWS",
    "ENV_SPLIT_K",
    "ENV_WHOLE_K_MAX_ROWS",
    "compile_head",
    "head_config",
    "is_compiled",
    "nvfp4_head_route_quant",
    "push_enabled",
    "push_serves",
    "reference",
    "route_quant_max_rows",
    "split_k",
    "whole_k_max_rows",
]
