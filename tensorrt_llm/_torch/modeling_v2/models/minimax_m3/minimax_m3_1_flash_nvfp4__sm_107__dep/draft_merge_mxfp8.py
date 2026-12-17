# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DRAFT_MERGE_MXFP8: the drafter's MXFP8 o_proj (DEP_MXDRAFT) takes its activation from the DFlash block merge before
it instead of quantizing it.

Each drafter layer's block attention ends with the DFlash merge of the later block keys (the drafter's native merge,
``DFlashForCausalLM._dflash_merge_future_op`` from ``ops/dspark/dflash_merge.install``, in place on the attention
output), and the routed o_proj then runs
``trtllm::mxfp8_quantize`` of those rows before its MXFP8 GEMM. At a served call the merge runs
``mv2_minimax_m3::minimax_m31_dflash_merge_later_keys_mxfp8`` instead: the same merged BF16 rows bit for bit, plus their
MXFP8 form (E4M3 rows, 128x4-swizzled UE8M0 scales, the padding rows' scales zeroed) bit for bit ``mxfp8_quantize(out,
True)``, into this module's buffers, published in ``drafter_mxfp8.MERGE_SLOT``; o_proj takes them when its input is that
output. The GEMM operands, and the drafter, are unchanged bit for bit, with one quantize launch fewer per layer (5 a
step).

A call the hand-off does not serve (rows outside DEP_MXDRAFT's band, operands outside the merge op's contract or not a
contiguous [rows, Hq, 128] output, or torch.compile) publishes nothing and the drafter's native merge runs; o_proj then
quantizes as before. Installed only when every drafter layer's o_proj is MXDRAFT-routed and the drafter has the native
merge, which it then wraps.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._torch.utils import is_torch_compiling
from tensorrt_llm.logger import logger

from ..ops.dspark import dflash_merge
from . import drafter_mxfp8
from .merge_mxfp8 import scale_bytes

TAG = "[M3.1 DEP] DRAFT_MERGE_MXFP8"
HEAD_DIM = 128

# Per (device, width): (E4M3 [drafter_mxfp8.MAX_ROWS, width], scales of drafter_mxfp8.MAX_ROWS rows), allocated outside
# capture.
_BUFFERS: dict = {}
_LOGGED: set = set()


def _log_once(detail: str) -> None:
    if detail not in _LOGGED:
        _LOGGED.add(detail)
        logger.info(f"{TAG}: {detail}")


def merge_op():
    """``mv2_minimax_m3::minimax_m31_dflash_merge_later_keys_mxfp8``, or None when this build lacks it."""
    import tensorrt_llm._torch.custom_ops  # noqa: F401 - registers torch.ops.trtllm.*

    return getattr(family_ops(), "minimax_m31_dflash_merge_later_keys_mxfp8", None)


def reserve(device: torch.device, width: int) -> int:
    """Allocate the hand-off buffers for o_proj inputs of ``width`` on ``device`` once; returns their bytes."""
    key = (device, width)
    if key not in _BUFFERS:
        _BUFFERS[key] = (
            torch.empty((drafter_mxfp8.MAX_ROWS, width), dtype=torch.float8_e4m3fn, device=device),
            torch.zeros(
                (scale_bytes(drafter_mxfp8.MAX_ROWS, width),), dtype=torch.uint8, device=device
            ),
        )
    q8, sf = _BUFFERS[key]
    return q8.numel() + sf.numel()


def buffers(out: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The (q8, sf) views the merge of ``out`` [rows, Hq, 128] writes, or None when the hand-off does not serve it."""
    if out.dim() != 3 or out.shape[2] != HEAD_DIM or not out.is_contiguous():
        return None
    rows, width = out.shape[0], out.shape[1] * HEAD_DIM
    if not drafter_mxfp8.served(out.view(rows, width)):
        return None
    full = _BUFFERS.get((out.device, width))
    if full is None:
        return None
    return full[0][:rows], full[1][: scale_bytes(rows, width)]


def handoff(out, lse_log2, query, block_key, block_value, scale, window_right) -> bool:
    """Runs the merge with the MXFP8 form and publishes it where the hand-off serves the call (True), else publishes
    nothing (False: the drafter's native merge runs)."""
    drafter_mxfp8.MERGE_SLOT.clear()
    if is_torch_compiling():
        return False
    pair = buffers(out)
    if pair is None:
        return False
    if dflash_merge.outside_contract(out, lse_log2, query, block_key, block_value) is not None:
        return False
    op = merge_op()
    if op is None:
        return False
    op(
        out,
        lse_log2,
        query,
        block_key,
        block_value,
        scale,
        window_right,
        *pair,
        pdl=get_env_enable_pdl(),
    )
    rows = out.shape[0]
    drafter_mxfp8.MERGE_SLOT.publish(out.view(rows, -1), *pair)
    _log_once(f"published at {rows} rows")
    return True


def _decline_reason(draft_model) -> Optional[str]:
    layers = list(getattr(getattr(draft_model, "model", None), "layers", []) or [])
    if not layers:
        return "no drafter layers"
    for layer in layers:
        o_proj = getattr(getattr(layer, "self_attn", None), "o_proj", None)
        if o_proj is None or o_proj.__dict__.get(drafter_mxfp8.ATTR) is None:
            return "a drafter o_proj is not MXDRAFT-routed"
        if o_proj.weight.shape[1] % HEAD_DIM:
            return "the o_proj input is not whole 128-wide heads"
    return None


def install(draft_model) -> int:
    """Install the hand-off for the drafter's merges when every layer's o_proj is MXDRAFT-routed (call after
    ``drafter_mxfp8.install``); returns the o_proj sites (0 with no drafter, no
    native op, or a declined layout)."""
    if draft_model is None or merge_op() is None:
        return 0
    native_merge = getattr(draft_model, "_dflash_merge_future_op", None)
    if native_merge is None:
        _log_once("not installed: the drafter has no native DFlash merge")
        return 0
    reason = _decline_reason(draft_model)
    if reason is not None:
        _log_once(f"not installed: {reason}")
        return 0
    sites = 0
    for layer in draft_model.model.layers:
        weight = layer.self_attn.o_proj.weight
        if weight.is_cuda:
            reserve(weight.device, weight.shape[1])
        sites += 1

    def merge_with_handoff(
        out, lse_log2, query, block_key, block_value, scale, window_right
    ) -> bool:
        if handoff(out, lse_log2, query, block_key, block_value, scale, window_right):
            return True
        return native_merge(out, lse_log2, query, block_key, block_value, scale, window_right)

    draft_model._dflash_merge_future_op = merge_with_handoff
    return sites


def engagement(sites: int) -> str:
    """The install line's state."""
    if not sites:
        return "not installed (no MXDRAFT-routed drafter o_proj, or no native MXFP8 merge op)"
    return f"on {sites} drafter o_proj (DFlash merge writes the MXFP8 rows the MXFP8 o_proj takes)"
