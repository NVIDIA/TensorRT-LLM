# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_SHARED_MXFP8: the MoE shared expert's two MXFP8 GEMMs take their activations from the kernels before them
instead of quantizing.

* gate_up_proj: the Targets' post-attention norm op (``ops/norm/m31_dep_norm_router_operand``) also writes the
  normalized rows' MXFP8 form, offered in ``GATE_UP_SLOT`` keyed by its output.
* down_proj: the Targets' SwiGLU op (``ops/activation/m31_dep_swiglu_mxfp8``) also writes its output's MXFP8 form,
  offered in ``DOWN_SLOT`` keyed by that output.

The norm is bitwise FlashInfer's where ``megamoe_topk_reduce_add_rmsnorm_matches_flashinfer`` holds, the SwiGLU is
bitwise ``torch.ops.trtllm.silu_and_mul``, and both MXFP8 forms are bitwise both quantize tactics of the decode-graph
``mxfp8_quantize_gemm_autotuned``. Each consumer is a ``merge_mxfp8.DepMergeMxfp8LinearMethod`` on its slot, which runs
the GEMM the stock apply would run on the same operands when its input is the offered output and the stock apply
otherwise (the ops write no hand-off above MAX_ROWS rows). This module holds the load-time part: which shared experts
qualify (``shared_decline_reason``), the consumer swaps (``install``), the buffers. Each rank logs once per step width
whether a projection took the hand-off or missed an offered one.

DEP_SHARED_PIN: both GEMMs run inside ``mxfp8_cute_pinned_tactics.engaged_for``, so the SM107 pinned CuTe DSL table
serves them at 33..64 rows (65..128 rows stay on DEP_GEMM_PROVIDER's cuBLASLt) through the table's run() in the hand-off
apply. Both take the table's entries: gate_up's own bucket-64 tactic GATE_UP_PIN ((128, 64), (1, 4), no swap, prefetch,
split 1) is the faster tactic for the GEMM alone behind the post-attention norm, not inside the full chain (norm ->
gate_up -> SwiGLU -> down), so gate_up carries no override (GATE_UP_PIN stays defined, unused). Every pinned tactic is
non-split-K, so the outputs are the default tactic's bit for bit."""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm import (
    mxfp8_cute_pinned_tactics as _pin,
)
from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
from tensorrt_llm._torch.modules.linear import MXFP8LinearMethod
from tensorrt_llm.logger import logger

from .merge_mxfp8 import MAX_ROWS, DepMergeMxfp8LinearMethod, HandoffSlot, scale_bytes

#: gate_up's own bucket-64 tactic, not engaged (it does not help inside the full chain); gate_up takes the table's.
GATE_UP_PIN = {(6144, 6144, 64): ((128, 64), (1, 4), False, True, 1)}

# The (outcome, detail) pairs already logged: one line per distinct step width a projection takes or misses the
# hand-off.
_LOGGED: set = set()


def _log_once(outcome: str, detail: str) -> None:
    if (outcome, detail) not in _LOGGED:
        _LOGGED.add((outcome, detail))
        logger.info(f"[M3.1 DEP] DEP_SHARED_MXFP8 {outcome}: {detail}")


GATE_UP_SLOT = HandoffSlot()
DOWN_SLOT = HandoffSlot()

# Per (device, width): (E4M3 [MAX_ROWS, width], scales of MAX_ROWS rows), allocated outside graph capture. The widths
# are the ones ``install`` recorded: the hidden size for gate_up_proj, the shared intermediate size for down_proj.
_BUFFERS: dict = {}
_WIDTHS: set = set()


def reserve(device: torch.device) -> int:
    """Allocate the hand-off buffers of every width ``install`` recorded on ``device`` (scales zeroed) once, outside
    any graph capture; returns their bytes."""
    total = 0
    for width in sorted(_WIDTHS):
        key = (device, width)
        if key not in _BUFFERS:
            _BUFFERS[key] = (
                torch.empty((MAX_ROWS, width), dtype=torch.float8_e4m3fn, device=device),
                torch.zeros((scale_bytes(MAX_ROWS, width),), dtype=torch.uint8, device=device),
            )
        q8, sf = _BUFFERS[key]
        total += q8.numel() + sf.numel()
    return total


class _DepSharedPinnedMxfp8LinearMethod(DepMergeMxfp8LinearMethod):
    """The hand-off apply inside DEP_SHARED_PIN's engagement of the pinned table, with ``pin_overrides`` ahead of it."""

    pin_overrides = None

    def apply(self, module, input: torch.Tensor, bias: Optional[torch.Tensor]):
        with _pin.engaged_for(f"DEP_SHARED_PIN {self.consumer}", self.pin_overrides):
            return super().apply(module, input, bias)


class DepSharedGateUpMxfp8LinearMethod(_DepSharedPinnedMxfp8LinearMethod):
    """MXFP8LinearMethod that runs the shared gate_up_proj's GEMM on the post-attention norm's MXFP8 hand-off when
    its input is the published normalized rows; every other call is the stock apply."""

    slot = GATE_UP_SLOT
    consumer = "shared gate_up_proj"
    producer = "post-attention norm"
    pin_overrides = None  # not GATE_UP_PIN: it does not help inside the full chain
    _log = staticmethod(_log_once)


class DepSharedDownMxfp8LinearMethod(_DepSharedPinnedMxfp8LinearMethod):
    """MXFP8LinearMethod that runs the shared down_proj's GEMM on the SwiGLU's MXFP8 hand-off when its input is the
    published SwiGLU output; every other call is the stock apply."""

    slot = DOWN_SLOT
    consumer = "shared down_proj"
    producer = "SwiGLU"
    _log = staticmethod(_log_once)


def _mxfp8(linear: torch.nn.Module, method: type) -> bool:
    return type(getattr(linear, "quant_method", None)) in (MXFP8LinearMethod, method)


def shared_decline_reason(mlp: Optional[torch.nn.Module]) -> Optional[str]:
    """Why the shared expert ``mlp`` keeps both stock quantizes, or None if it is the MXFP8 SwiGLU GatedMLP whose
    forward runs gate_up_proj, ``_apply_activation`` and down_proj."""
    if type(mlp) is not GatedMLP:
        return f"shared expert {type(mlp).__name__}"
    if mlp.split_gate_up or mlp.activation is not F.silu:
        return "the shared expert is not one fused gate_up_proj with a SwiGLU"
    if mlp._can_fuse_gate_up_swiglu() or mlp._can_fuse_swiglu_fp8_quant():
        return "the shared expert fuses its SwiGLU elsewhere"
    if mlp.down_proj.has_fp8_qdq or mlp.down_proj.has_w4a8_nvfp4_fp8:
        return "the shared expert's SwiGLU writes FP8"
    if not _mxfp8(mlp.gate_up_proj, DepSharedGateUpMxfp8LinearMethod) or not _mxfp8(
        mlp.down_proj, DepSharedDownMxfp8LinearMethod
    ):
        return "the shared expert's projections are not MXFP8"
    if mlp.down_proj.in_features % 128 != 0 or mlp.gate_up_proj.in_features % 128 != 0:
        return "the shared expert's widths are not multiples of 128"
    return None


def full_buffers(device: torch.device, width: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """The (q8 [MAX_ROWS, width], sf) buffers ``reserve`` allocated on ``device`` for a hand-off of ``width``: a
    step's hand-off is their leading rows."""
    return _BUFFERS[(device, width)]


def install(layers: Iterable[torch.nn.Module]) -> Optional[str]:
    """Swap the gate_up_proj and down_proj of every MoE layer's shared expert to the hand-off linear methods and
    record their widths for ``reserve``; returns None, or the first layer whose shared expert does not qualify (then
    nothing is swapped)."""
    layers = [layer for layer in layers if getattr(layer, "block_sparse_moe", None) is not None]
    for layer in layers:
        mlp = getattr(layer.block_sparse_moe, "shared_experts", None)
        reason = shared_decline_reason(mlp)
        if (
            reason is None
            and layer.post_attention_layernorm.weight.numel() != mlp.gate_up_proj.in_features
        ):
            reason = "the post-attention norm and the shared expert disagree on the width"
        if reason is not None:
            return f"layer {layer.layer_idx}: {reason}"
    for layer in layers:
        mlp = layer.block_sparse_moe.shared_experts
        mlp.gate_up_proj.quant_method.__class__ = DepSharedGateUpMxfp8LinearMethod
        mlp.down_proj.quant_method.__class__ = DepSharedDownMxfp8LinearMethod
        _WIDTHS.add(mlp.gate_up_proj.in_features)
        _WIDTHS.add(mlp.down_proj.in_features)
    return None
