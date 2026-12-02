# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_NORM_MXFP8: the qkv_proj after a layer boundary takes its MXFP8 activation from the boundary add + RMSNorm
instead of quantizing.

The stock boundary into layer i >= 1 runs FlashInfer's fused add + RMSNorm (layer i's ``input_layernorm``, layer i - 1's
``next_layer_layernorm``), then layer i's MXFP8 qkv_proj quantizes the normalized rows (``trtllm::mxfp8_quantize(x,
True)``). The Targets run every such boundary as the op ``ops/norm/m31_dep_norm_mxfp8`` (up to MAX_ROWS rows the family
``add_rmsnorm_mxfp8``, which also writes the rows' MXFP8 form into the buffers ``reserve`` holds, bitwise the stock pair
where ``megamoe_topk_reduce_add_rmsnorm_matches_flashinfer`` holds; more rows FlashInfer's norm and no hand-off) and
offer the op's hand-off in ``SLOT`` keyed by its output; ``DepNormMxfp8LinearMethod``
(``merge_mxfp8.DepMergeMxfp8LinearMethod`` on this slot) takes it when its input is that output. This module holds the
load-time part: which boundaries qualify (``site_decline_reason``), the consumer swap (``install``), the buffers.

NORM_L2PF: at 65..128 rows the op's CTAs also pull the first quarter of the next qkv_proj's MXFP8 weight and of its
weight scales into L2 before the PDL wait (``ops/add_rmsnorm.l2pf_ranges``); the outputs are unchanged.
"""

from __future__ import annotations

import functools
from typing import Iterable, Optional, Tuple

import torch

from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE
from tensorrt_llm._torch.modules.linear import MXFP8LinearMethod
from tensorrt_llm._torch.modules.rms_norm import RMSNorm
from tensorrt_llm.logger import logger

from .merge_mxfp8 import MAX_ROWS, DepMergeMxfp8LinearMethod, HandoffSlot, scale_bytes

# The (outcome, detail) pairs already logged: one line per distinct step width a qkv_proj takes or misses the
# hand-off, and per load-time decline.
_LOGGED: set = set()


def _log_once(outcome: str, detail: str) -> None:
    if (outcome, detail) not in _LOGGED:
        _LOGGED.add((outcome, detail))
        logger.info(f"[M3.1 DEP] DEP_NORM_MXFP8 {outcome}: {detail}")


def _log_l2pf_once(detail: str) -> None:
    if ("NORM_L2PF", detail) not in _LOGGED:
        _LOGGED.add(("NORM_L2PF", detail))
        logger.info(f"[M3.1 DEP] NORM_L2PF: {detail}")


SLOT = HandoffSlot()


@functools.cache
def _matches_flashinfer(device: torch.device, hidden_size: int) -> bool:
    """Whether the add + RMSNorm kernels here are bitwise FlashInfer's fused add + RMSNorm on ``device`` at
    ``hidden_size`` (probed once per pair, at load)."""
    from ..kernels.megamoe.megamoe_topk_reduce_tail import (
        megamoe_topk_reduce_add_rmsnorm_matches_flashinfer,
    )

    return megamoe_topk_reduce_add_rmsnorm_matches_flashinfer(device, hidden_size)


def boundary_norm_decline_reason(layer: torch.nn.Module) -> Optional[str]:
    """Why ``layer``'s boundary norm (its ``next_layer_layernorm``) is not ``flashinfer_fused_add_rmsnorm`` on BF16
    rows in the kernel form the hand-off kernels copy, or None if it is."""
    norm = getattr(layer, "next_layer_layernorm", None)
    if norm is None:
        return "no next-layer norm"
    if layer.post_feed_forward_fusion:
        return "the boundary norm is fused with an AllReduce"
    return flashinfer_norm_decline_reason(norm)


def flashinfer_norm_decline_reason(norm: torch.nn.Module) -> Optional[str]:
    """Why ``norm``'s add + RMSNorm is not ``flashinfer_fused_add_rmsnorm`` on BF16 rows in the kernel form the
    hand-off kernels copy (``megamoe_topk_reduce_add_rmsnorm_matches_flashinfer``), or None if it is."""
    if type(norm) is not RMSNorm:
        return f"norm {type(norm).__name__}"
    if norm.is_nvfp4 and norm.nvfp4_scale is not None:
        return "the norm is fused with an NVFP4 quantize"
    if norm.nvfp4_scale is not None:
        return "the norm carries an NVFP4 scale"
    if norm.return_hp_output or norm.use_cuda_tile or norm.use_gemma:
        return "the norm is not FlashInfer's fused add + RMSNorm"
    if getattr(norm, "fp8_per_token_out", False) or getattr(norm, "fp8_scale", None) is not None:
        return "the norm writes FP8"
    if not IS_FLASHINFER_AVAILABLE:
        return "FlashInfer is not available"
    weight = norm.weight
    if (
        weight.dtype != torch.bfloat16
        or not weight.is_cuda
        or not weight.is_contiguous()
        or weight.data_ptr() % 16
    ):
        return "the norm weight is not a contiguous 16-byte-aligned BF16 CUDA tensor"
    if not _matches_flashinfer(weight.device, weight.numel()):
        return "FlashInfer's fused add + RMSNorm is not the kernel form the hand-off kernels copy"
    return None


# Per (device, hidden size): (E4M3 [MAX_ROWS, H], scales of MAX_ROWS rows), allocated outside graph capture.
_BUFFERS: dict = {}


def reserve(device: torch.device, hidden_size: int) -> int:
    """Allocate the hand-off buffers of ``hidden_size``-wide rows on ``device`` (scales zeroed) once, outside any graph
    capture; returns their bytes."""
    key = (device, hidden_size)
    if key not in _BUFFERS:
        _BUFFERS[key] = (
            torch.empty((MAX_ROWS, hidden_size), dtype=torch.float8_e4m3fn, device=device),
            torch.zeros((scale_bytes(MAX_ROWS, hidden_size),), dtype=torch.uint8, device=device),
        )
    q8, sf = _BUFFERS[key]
    return q8.numel() + sf.numel()


def full_buffers(device: torch.device, hidden_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """The (q8 [MAX_ROWS, H], sf) buffers ``reserve`` allocated on ``device``: a step's hand-off is their leading
    rows."""
    return _BUFFERS[(device, hidden_size)]


class DepNormMxfp8LinearMethod(DepMergeMxfp8LinearMethod):
    """MXFP8LinearMethod that runs its GEMM on the boundary norm's MXFP8 hand-off when its input is the published
    normalized rows; every other call is the stock apply."""

    slot = SLOT
    consumer = "qkv_proj"
    producer = "boundary norm"
    _log = staticmethod(_log_once)


def site_decline_reason(layer: torch.nn.Module, next_layer: torch.nn.Module) -> Optional[str]:
    """Why the boundary from ``layer`` into ``next_layer`` carries no hand-off, or None if it may."""
    norm = getattr(next_layer, "input_layernorm", None)
    if norm is None or getattr(layer, "next_layer_layernorm", None) is not norm:
        return "the boundary norm is not the next layer's input norm"
    reason = boundary_norm_decline_reason(layer)
    if reason is not None:
        return reason
    if norm.weight.numel() % 128 != 0:
        return f"hidden size {norm.weight.numel()} is not a multiple of 128"
    qkv_proj = getattr(getattr(next_layer, "self_attn", None), "qkv_proj", None)
    method = getattr(qkv_proj, "quant_method", None)
    if type(method) not in (MXFP8LinearMethod, DepNormMxfp8LinearMethod):
        return f"qkv_proj runs {type(method).__name__}"
    return None


def install(layers: Iterable[torch.nn.Module]) -> Optional[str]:
    """Swap the qkv_proj after every layer boundary to ``DepNormMxfp8LinearMethod``, which the Targets' boundary op
    (``ops/norm/m31_dep_norm_mxfp8``) hands its MXFP8 rows; returns None, or why a boundary does not qualify (then
    nothing is swapped: the Targets run every boundary through the op)."""
    layers = list(layers)
    for layer, next_layer in zip(layers, layers[1:]):
        reason = site_decline_reason(layer, next_layer)
        if reason is not None:
            return f"layer {layer.layer_idx} -> {next_layer.layer_idx}: {reason}"
    for next_layer in layers[1:]:
        next_layer.self_attn.qkv_proj.quant_method.__class__ = DepNormMxfp8LinearMethod
    _log_l2pf_engagement(len(layers) - 1)
    return None


def _log_l2pf_engagement(sites: int) -> None:
    """The NORM_L2PF engagement line (once per distinct state)."""
    from ..ops.add_rmsnorm import L2PF_DIVISOR, L2PF_MAX_ROWS, L2PF_MIN_ROWS, takes_prefetch

    if not takes_prefetch():
        _log_l2pf_once(
            "not taken: the add + RMSNorm op has no prefetch arguments (or is not built)"
        )
    else:
        _log_l2pf_once(
            f"on: {sites} qkv boundary norms prefetch 1/{L2PF_DIVISOR} of the qkv weight + scales at "
            f"{L2PF_MIN_ROWS}..{L2PF_MAX_ROWS} rows"
        )
