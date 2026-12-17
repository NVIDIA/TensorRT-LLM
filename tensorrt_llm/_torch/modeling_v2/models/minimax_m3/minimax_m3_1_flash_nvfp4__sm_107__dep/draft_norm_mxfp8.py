# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DRAFT_NORM_MXFP8: the drafter's MXFP8 qkv_proj / gate_up_proj (DEP_MXDRAFT) take their activation from the add +
RMSNorm before them instead of quantizing it.

Each drafter layer runs ``input_layernorm`` (with the residual from layer 1 on) before qkv_proj and
``post_attention_layernorm`` before the MLP's gate_up_proj; stock, each is FlashInfer's fused add + RMSNorm followed by
``trtllm::mxfp8_quantize`` of the normalized rows inside the routed projection. At a site, the norm runs the family
``add_rmsnorm_mxfp8`` (``minimax_m3/ops/add_rmsnorm``: the normalized rows and residual bit for bit FlashInfer's, plus
the rows' MXFP8 form bit for bit ``mxfp8_quantize(x, True)``) into this module's buffers and publishes them in
``drafter_mxfp8.NORM_SLOT``; the routed projection takes them when its input is that output, so the GEMM operands, and
the drafter, are unchanged bit for bit with one quantize launch fewer per site (9 a step). Five-layer drafter chain
microbenchmark (cold weights, CUDA graph, PDL, the served MXDRAFT GEMMs): -25.7 / -28.1 / -26.2 / -28.2 us a step at 35
/ 56 / 70 / 126 rows, bitwise at every site.

RMSNORM_MXFP8: layer 0's input norm has no residual (stock: FlashInfer's rmsnorm into a new tensor, then the
projection's quantize); at that site the norm runs the family ``rmsnorm_mxfp8`` (the same kernel without the add: the
normalized rows bit for bit FlashInfer's rmsnorm, their MXFP8 form bit for bit ``mxfp8_quantize(x, True)``) into a new
tensor and this module's buffers, and publishes them the same way: one launch fewer a step (microbenchmark at 35..126
rows: 4.5..4.7 -> 2.1..2.5 us).

A call the hand-off does not serve (no residual without the residual-less op, rows outside DEP_MXDRAFT's band,
operands the native op does not take, torch.compile) is the stock norm and publishes nothing; the projection then
quantizes as before. Sites: the norms whose next projection DEP_MXDRAFT routed.
"""

from __future__ import annotations

import types
from typing import Optional, Tuple

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modules.rms_norm import RMSNorm
from tensorrt_llm.logger import logger

from ..ops import add_rmsnorm as _native
from . import draft_norm_fold as _fold
from . import drafter_mxfp8
from .merge_mxfp8 import scale_bytes
from .norm_mxfp8 import LATE_TRIGGER_MIN_ROWS

TAG = "[M3.1 DEP] DRAFT_NORM_MXFP8"
#: The attribute a wrapped norm carries: the index of its hand-off buffers (0: input norms, 1: post-attention norms).
ATTR = "_m31_draft_norm_mxfp8"

# Per (device, buffer index): (E4M3 [drafter_mxfp8.MAX_ROWS, H], scales of drafter_mxfp8.MAX_ROWS rows), allocated
# outside capture.
_BUFFERS: dict = {}
_LOGGED: set = set()


def _log_once(detail: str) -> None:
    if detail not in _LOGGED:
        _LOGGED.add(detail)
        logger.info(f"{TAG}: {detail}")


def reserve(device: torch.device, hidden_size: int) -> int:
    """Allocate both hand-off buffer pairs on ``device`` (scales zeroed) once; returns their bytes."""
    total = 0
    for index in (0, 1):
        key = (device, hidden_size, index)
        if key not in _BUFFERS:
            _BUFFERS[key] = (
                torch.empty(
                    (drafter_mxfp8.MAX_ROWS, hidden_size), dtype=torch.float8_e4m3fn, device=device
                ),
                torch.zeros(
                    (scale_bytes(drafter_mxfp8.MAX_ROWS, hidden_size),),
                    dtype=torch.uint8,
                    device=device,
                ),
            )
        q8, sf = _BUFFERS[key]
        total += q8.numel() + sf.numel()
    return total


def handoff(
    norm: torch.nn.Module, x: torch.Tensor, residual
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The (q8, sf) views the site ``norm``'s add + RMSNorm of ``x`` and ``residual`` writes, or None when the hand-off
    does not serve the call."""
    index = norm.__dict__.get(ATTR)
    if index is None or not isinstance(residual, torch.Tensor) or not drafter_mxfp8.served(x):
        return None
    if residual.shape != x.shape or not _native.takes(x, residual, norm.weight):
        return None
    full = _BUFFERS.get((x.device, x.shape[1], index))
    if full is None:
        return None
    rows = x.shape[0]
    return full[0][:rows], full[1][: scale_bytes(rows, x.shape[1])]


def handoff_plain(
    norm: torch.nn.Module, x: torch.Tensor
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """RMSNORM_MXFP8: the (q8, sf) views the site ``norm``'s residual-less RMSNorm of ``x`` writes, or None when the
    hand-off does not serve the call."""
    index = norm.__dict__.get(ATTR)
    if index is None or not drafter_mxfp8.served(x) or not _native.takes_plain(x, norm.weight):
        return None
    full = _BUFFERS.get((x.device, x.shape[1], index))
    if full is None:
        return None
    rows = x.shape[0]
    return full[0][:rows], full[1][: scale_bytes(rows, x.shape[1])]


def _norm_forward(
    self: RMSNorm,
    hidden_states: torch.Tensor,
    residual=RMSNorm._ARGUMENT_NOT_SPECIFIED_SENTINEL,
    *,
    return_norm_out: bool = False,
):
    """``RMSNorm.forward``; the add + RMSNorm by ``add_rmsnorm_mxfp8`` with the hand-off where it serves the call.
    DRAFT_NORM_FOLD: no launch where the producer before it folded the norm (``draft_norm_fold.norm_take``); every
    form arms the fold of the producer after it."""
    drafter_mxfp8.NORM_SLOT.clear()
    if not return_norm_out:
        folded = _fold.norm_take(self, hidden_states, residual)
        if folded is not None:
            _fold.arm_after(self, hidden_states.shape[0], folded[1])
            return folded
    if residual is RMSNorm._ARGUMENT_NOT_SPECIFIED_SENTINEL and not return_norm_out:
        buffers = handoff_plain(self, hidden_states)
        if buffers is not None:
            rows = hidden_states.shape[0]
            out = torch.empty_like(hidden_states)
            _native.rmsnorm_mxfp8(
                hidden_states,
                self.weight,
                self.variance_epsilon,
                out,
                *buffers,
                enable_pdl=get_env_enable_pdl(),
                late_trigger=rows >= LATE_TRIGGER_MIN_ROWS,
            )
            drafter_mxfp8.NORM_SLOT.publish(out, *buffers)
            _log_once(f"RMSNORM_MXFP8 published at {rows} rows (no residual)")
            _fold.arm_after(self, rows, hidden_states)
            return out
    buffers = None if return_norm_out else handoff(self, hidden_states, residual)
    if buffers is None:
        result = RMSNorm.forward(self, hidden_states, residual, return_norm_out=return_norm_out)
        if (
            not return_norm_out
            and isinstance(hidden_states, torch.Tensor)
            and hidden_states.dim() == 2
        ):
            _fold.arm_after(
                self,
                hidden_states.shape[0],
                result[1] if isinstance(result, tuple) else hidden_states,
            )
        return result
    rows = hidden_states.shape[0]
    _native.add_rmsnorm_mxfp8(
        hidden_states,
        residual,
        self.weight,
        self.variance_epsilon,
        *buffers,
        enable_pdl=get_env_enable_pdl(),
        late_trigger=rows >= LATE_TRIGGER_MIN_ROWS,
    )
    drafter_mxfp8.NORM_SLOT.publish(hidden_states, *buffers)
    _log_once(f"published at {rows} rows")
    _fold.arm_after(self, rows, residual)
    return hidden_states, residual


def _site_decline_reason(norm, consumer) -> Optional[str]:
    if type(norm) is not RMSNorm:
        return f"the norm is a {type(norm).__name__}"
    if norm.weight is None or norm.weight.numel() != _native.HIDDEN:
        return "the norm is not 6144 wide"
    if getattr(norm, "use_gemma", False) or getattr(norm, "is_nvfp4", False):
        return "the norm is a Gemma / NVFP4 norm"
    if "forward" in norm.__dict__ and norm.__dict__.get(ATTR) is None:
        return "the norm's forward is already replaced"
    if consumer is None or consumer.__dict__.get(drafter_mxfp8.ATTR) is None:
        return "the projection after it is not MXDRAFT-routed"
    return None


def fold_gemma_norms(draft_model) -> int:
    """The drafter's Gemma norms ((1 + weight) * x) as plain norms: ``1 + weight`` rounded to the weight's dtype once,
    the form the drafter norm hand-offs, the drafter norm fold and FlashInfer's fused add + RMSNorm take (and the fold
    the target applies to its layer-boundary norms). Rerun after every weight load: a norm whose weight changed since
    its fold (``Tensor._version``) is folded again, an unchanged one is left. Returns the norms folded."""
    if draft_model is None:
        return 0
    folded = 0
    for norm in draft_model.modules():
        if type(norm) is not RMSNorm or getattr(norm, "is_nvfp4", False) or norm.weight is None:
            continue
        seen = norm.__dict__.get("_m31_gemma_folded_version")
        if not getattr(norm, "use_gemma", False) and seen is None:
            continue  # a plain norm from the checkpoint
        if seen is not None and seen == norm.weight._version:
            continue  # folded, and the weight did not change since
        with torch.no_grad():
            norm.weight.copy_((norm.weight.float() + 1.0).to(norm.weight.dtype))
        norm.use_gemma = False
        norm.__dict__["_m31_gemma_folded_version"] = norm.weight._version
        folded += 1
    if folded:
        _log_once(f"{folded} drafter Gemma norms folded to plain norms (1 + weight)")
    return folded


def install(draft_model) -> int:
    """Wrap each drafter layer's input / post-attention norm whose next projection (qkv_proj / gate_up_proj) DEP_MXDRAFT
    routed; call after ``drafter_mxfp8.install``. Returns the sites (0 with no drafter, or no native add + RMSNorm
    op)."""
    if draft_model is None or _native.add_rmsnorm_op() is None:
        return 0
    count = 0
    for layer in getattr(getattr(draft_model, "model", None), "layers", []) or []:
        attn, mlp = getattr(layer, "self_attn", None), getattr(layer, "mlp", None)
        for index, norm, consumer in (
            (0, getattr(layer, "input_layernorm", None), getattr(attn, "qkv_proj", None)),
            (
                1,
                getattr(layer, "post_attention_layernorm", None),
                getattr(mlp, "gate_up_proj", None),
            ),
        ):
            if norm is None:
                continue
            reason = _site_decline_reason(norm, consumer)
            if reason is not None:
                _log_once(f"not installed: {reason}")
                continue
            if not norm.weight.is_cuda:
                continue
            reserve(norm.weight.device, norm.weight.numel())
            norm.__dict__[ATTR] = index
            norm.forward = types.MethodType(_norm_forward, norm)
            count += 1
    return count


def engagement(sites: int) -> str:
    """The install line's state."""
    if not sites:
        return "not installed (no MXDRAFT-routed drafter projection, or no native add + RMSNorm op)"
    return f"on {sites} drafter norms (add_rmsnorm_mxfp8 hand-off into the MXFP8 qkv_proj / gate_up_proj)"
