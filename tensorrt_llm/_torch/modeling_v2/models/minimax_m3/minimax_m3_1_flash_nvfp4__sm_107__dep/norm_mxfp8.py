# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_NORM_MXFP8: the qkv_proj after a layer boundary takes its MXFP8 activation from the boundary add + RMSNorm
instead of quantizing.

The stock boundary into layer i >= 1 runs FlashInfer's fused add + RMSNorm (layer i's ``input_layernorm``, layer i - 1's
``next_layer_layernorm``), then layer i's MXFP8 qkv_proj quantizes the normalized rows (``trtllm::mxfp8_quantize(x,
True)``). At a site, the norm runs ``add_rmsnorm_mxfp8`` (kernels/megamoe), which also writes the rows' MXFP8 form,
and a boundary DEP_TAIL's form (b) runs hands that form the same buffers (``tail``). Both are bitwise the stock pair
where ``megamoe_topk_reduce_add_rmsnorm_matches_flashinfer`` holds; the MXFP8 rows are bitwise both quantize tactics of
the decode-graph ``mxfp8_quantize_gemm_autotuned`` (``merge_mxfp8``). The norm publishes the pair in ``SLOT`` keyed by
its output; ``DepNormMxfp8LinearMethod`` (``merge_mxfp8.DepMergeMxfp8LinearMethod`` on this slot) takes it when its
input is that output. A call the kernel does not serve (no residual, more than MAX_ROWS rows, an operand that is not
contiguous 16-byte-aligned BF16 rows, torch.compile) is the stock norm and publishes nothing. Each rank logs once
which producers published and, per step width, whether a qkv_proj took the hand-off or missed a published one.

DEP_NORM0_MXFP8: layer 0's input norm has no residual (stock: FlashInfer's rmsnorm into a new tensor, then layer 0's
MXFP8 qkv_proj quantizes it). With the native residual-less op (``ops/add_rmsnorm.rmsnorm_mxfp8``: the rows bit for
bit FlashInfer's rmsnorm, their MXFP8 form bit for bit ``mxfp8_quantize(x, True)``, one launch) the norm writes both
and publishes the MXFP8 form in ``SLOT`` like a boundary site, and layer 0's qkv_proj takes it (one quantize launch
fewer a step). A call the op does not serve is the stock norm and publishes nothing.

NORM_L2PF: at a site, the norm's CTAs also pull the first quarter of the next qkv_proj's MXFP8 weight and of
its weight scales into L2 before the PDL wait, at 65..128 rows (``ops/add_rmsnorm.l2pf_ranges``); the outputs are
unchanged. A boundary whose norm a DEP_TAIL form (b) runs does not prefetch (the tail kernel runs that norm).

NORM_LATE_TRIGGER: at LATE_TRIGGER_MIN_ROWS rows and more, a site's norm releases its PDL dependents (the qkv_proj)
after its last store instead of right after its wait (chain microbenchmark, 40 layers of norm -> qkv GEMM route: 64
rows -0.46, 80 rows -0.68 us per layer; 24 rows +0.07, so not taken there). Outputs unchanged.
"""

from __future__ import annotations

import types
from typing import Iterable, Optional, Tuple

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modules.rms_norm import RMSNorm
from tensorrt_llm._torch.utils import is_torch_compiling
from tensorrt_llm.logger import logger

from .merge_mxfp8 import (
    MAX_ROWS,
    DepMergeMxfp8LinearMethod,
    HandoffSlot,
    is_stock_mxfp8,
    scale_bytes,
)

#: NORM_LATE_TRIGGER's lower row bound (the pinned / cuBLASLt qkv routes; 24 rows measured +0.07 us).
LATE_TRIGGER_MIN_ROWS = 33
# The site attribute holding (qkv_proj,) of the next layer when NORM_L2PF armed the site (a tuple: no submodule).
_L2PF_TARGET = "_m31_l2pf_qkv"

# The (outcome, detail) pairs already logged: one line per producer that publishes and per distinct step width a
# qkv_proj takes or misses the hand-off.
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

# Per (device, hidden size): (E4M3 [MAX_ROWS, H], scales of MAX_ROWS rows), allocated outside graph capture.
_BUFFERS: dict = {}


def kernel():
    """``add_rmsnorm_mxfp8``: the family CUDA C++ add + RMSNorm (NATIVE_ADD_RMSNORM, ``minimax_m3/ops/add_rmsnorm``,
    bitwise the CuTe DSL kernel it falls back to), imported on first use."""
    from ..ops.add_rmsnorm import add_rmsnorm_mxfp8

    return add_rmsnorm_mxfp8


def l2pf_prefetch(norm: torch.nn.Module, rows: int):
    """The ``prefetch`` argument for site ``norm``'s call of ``rows`` rows: the next qkv_proj's weight + scales when
    NORM_L2PF armed the site and ``rows`` is in the band, else None."""
    target = norm.__dict__.get(_L2PF_TARGET)
    if target is None:
        return None
    weight = getattr(target[0], "weight", None)
    weight_scale = getattr(target[0], "weight_scale", None)
    if not isinstance(weight, torch.Tensor) or not isinstance(weight_scale, torch.Tensor):
        return None
    from ..ops.add_rmsnorm import l2pf_ranges

    prefetch = l2pf_ranges(rows, weight, weight_scale)
    if prefetch is not None:
        _log_l2pf_once(f"taken at {rows} rows")
    return prefetch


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


def buffers(x: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The (q8, sf) views the MXFP8 form of the rows ``x`` goes to, or None when none are reserved for them."""
    rows, hidden_size = x.shape
    full = _BUFFERS.get((x.device, hidden_size))
    if full is None or not 0 < rows <= MAX_ROWS:
        return None
    return full[0][:rows], full[1][: scale_bytes(rows, hidden_size)]


def _handoff(
    x: torch.Tensor, residual: torch.Tensor
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The buffers of an add + RMSNorm of ``x`` and ``residual`` the kernel serves, or None."""
    if is_torch_compiling() or x.dim() != 2 or residual.shape != x.shape:
        return None
    for t in (x, residual):
        if t.dtype != torch.bfloat16 or not t.is_contiguous() or t.data_ptr() % 16 != 0:
            return None
    return buffers(x)


def publish(x: torch.Tensor, handoff: Tuple[torch.Tensor, torch.Tensor], producer: str) -> None:
    """Publish the MXFP8 form ``handoff`` of the normalized rows ``x`` for the next qkv_proj."""
    _log_once("published", producer)
    SLOT.publish(x, *handoff)


def _norm_forward(
    self: RMSNorm,
    hidden_states: torch.Tensor,
    residual=RMSNorm._ARGUMENT_NOT_SPECIFIED_SENTINEL,
    *,
    return_norm_out: bool = False,
):
    """``RMSNorm.forward``, the add + RMSNorm by ``add_rmsnorm_mxfp8`` with the hand-off where the kernel serves it."""
    handoff = None
    if isinstance(residual, torch.Tensor) and not return_norm_out and self.nvfp4_scale is None:
        handoff = _handoff(hidden_states, residual)
    if handoff is None:
        return RMSNorm.forward(self, hidden_states, residual, return_norm_out=return_norm_out)
    kernel()(
        hidden_states,
        residual,
        self.weight,
        self.variance_epsilon,
        *handoff,
        enable_pdl=get_env_enable_pdl(),
        prefetch=l2pf_prefetch(self, hidden_states.shape[0]),
        late_trigger=hidden_states.shape[0] >= LATE_TRIGGER_MIN_ROWS,
    )
    publish(hidden_states, handoff, "boundary add + RMSNorm")
    return hidden_states, residual


def _norm0_forward(
    self: RMSNorm,
    hidden_states: torch.Tensor,
    residual=RMSNorm._ARGUMENT_NOT_SPECIFIED_SENTINEL,
    *,
    return_norm_out: bool = False,
):
    """``RMSNorm.forward`` of layer 0's input norm; its residual-less call by ``rmsnorm_mxfp8`` with the hand-off
    where the op serves it (DEP_NORM0_MXFP8)."""
    if residual is RMSNorm._ARGUMENT_NOT_SPECIFIED_SENTINEL and not return_norm_out:
        handoff = _handoff0(self, hidden_states)
        if handoff is not None:
            from ..ops import add_rmsnorm as _native

            rows = hidden_states.shape[0]
            out = torch.empty_like(hidden_states)
            _native.rmsnorm_mxfp8(
                hidden_states,
                self.weight,
                self.variance_epsilon,
                out,
                *handoff,
                enable_pdl=get_env_enable_pdl(),
                late_trigger=rows >= LATE_TRIGGER_MIN_ROWS,
            )
            publish(out, handoff, "layer-0 RMSNorm (DEP_NORM0_MXFP8)")
            _log_once(
                "DEP_NORM0_MXFP8 taken", f"layer-0 input norm + MXFP8 in one launch, {rows} rows"
            )
            return out
    return RMSNorm.forward(self, hidden_states, residual, return_norm_out=return_norm_out)


def _handoff0(norm: RMSNorm, x: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The buffers of a residual-less RMSNorm of ``x`` the native op serves, or None."""
    if is_torch_compiling() or x.dim() != 2 or norm.nvfp4_scale is not None:
        return None
    from ..ops import add_rmsnorm as _native

    if not _native.takes_plain(x, norm.weight):
        return None
    return buffers(x)


def install_layer0(first_layer: torch.nn.Module) -> bool:
    """DEP_NORM0_MXFP8: wrap layer 0's input norm and swap its qkv_proj to ``DepNormMxfp8LinearMethod``; returns
    whether the site is installed (False without the native op). Logs a decline once."""
    from ..ops import add_rmsnorm as _native

    reason = None
    norm = getattr(first_layer, "input_layernorm", None)
    qkv_proj = getattr(getattr(first_layer, "self_attn", None), "qkv_proj", None)
    method = getattr(qkv_proj, "quant_method", None)
    if _native.rmsnorm_mxfp8_op() is None:
        reason = "the build has no residual-less RMSNorm + MXFP8 op"
    elif type(norm) is not RMSNorm or norm.weight is None or norm.weight.numel() != _native.HIDDEN:
        reason = "layer 0's input norm is not a 6144-wide RMSNorm"
    elif getattr(norm, "use_gemma", False) or getattr(norm, "is_nvfp4", False):
        reason = "layer 0's input norm is a Gemma / NVFP4 norm"
    elif "forward" in norm.__dict__ and norm.__dict__["forward"].__func__ is not _norm0_forward:
        reason = "layer 0's input norm forward is already replaced"
    elif not (is_stock_mxfp8(method) or type(method) is DepNormMxfp8LinearMethod):
        reason = f"layer 0's qkv_proj runs {type(method).__name__}"
    if reason is not None:
        _log_once("DEP_NORM0_MXFP8 not installed", reason)
        return False
    norm.forward = types.MethodType(_norm0_forward, norm)
    qkv_proj.quant_method.__class__ = DepNormMxfp8LinearMethod
    _log_once("DEP_NORM0_MXFP8 installed", "layer 0's input norm hands its qkv_proj the MXFP8 rows")
    return True


def is_site(norm: torch.nn.Module) -> bool:
    """Whether ``norm`` is a boundary norm ``install`` wrapped."""
    return getattr(norm.__dict__.get("forward"), "__func__", None) is _norm_forward


def site_handoff(
    norm: torch.nn.Module, x: torch.Tensor, residual: torch.Tensor
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The buffers another kernel running site ``norm``'s add + RMSNorm of ``x`` and ``residual`` writes the hand-off
    to, or None when ``norm`` is not a site or the kernel would not serve the call."""
    return _handoff(x, residual) if is_site(norm) else None


class DepNormMxfp8LinearMethod(DepMergeMxfp8LinearMethod):
    """MXFP8LinearMethod that runs its GEMM on the boundary norm's MXFP8 hand-off when its input is the published
    normalized rows; every other call is the stock apply."""

    slot = SLOT
    consumer = "qkv_proj"
    producer = "boundary norm"
    _log = staticmethod(_log_once)


def site_decline_reason(layer: torch.nn.Module, next_layer: torch.nn.Module) -> Optional[str]:
    """Why the boundary from ``layer`` into ``next_layer`` carries no hand-off, or None if it may."""
    from .tail import boundary_norm_decline_reason

    norm = getattr(next_layer, "input_layernorm", None)
    if norm is None or getattr(layer, "next_layer_layernorm", None) is not norm:
        return "the boundary norm is not the next layer's input norm"
    reason = boundary_norm_decline_reason(layer)
    if reason is not None:
        return reason
    if norm.weight.numel() % 128 != 0:
        return f"hidden size {norm.weight.numel()} is not a multiple of 128"
    if "forward" in norm.__dict__ and not is_site(norm):
        return "the norm's forward is already replaced"
    qkv_proj = getattr(getattr(next_layer, "self_attn", None), "qkv_proj", None)
    method = getattr(qkv_proj, "quant_method", None)
    if not (is_stock_mxfp8(method) or type(method) is DepNormMxfp8LinearMethod):
        return f"qkv_proj runs {type(method).__name__}"
    return None


def install(layers: Iterable[torch.nn.Module]) -> int:
    """Wrap each boundary norm ``site_decline_reason`` admits and swap the qkv_proj after it to
    ``DepNormMxfp8LinearMethod``; returns how many boundaries carry the hand-off, including any an earlier call
    installed. Logs each distinct decline once."""
    layers = list(layers)
    count = 0
    if layers:
        install_layer0(layers[0])
    for layer, next_layer in zip(layers, layers[1:]):
        reason = site_decline_reason(layer, next_layer)
        if reason is not None:
            _log_once("not installed", reason)
            continue
        norm = next_layer.input_layernorm
        norm.forward = types.MethodType(_norm_forward, norm)
        next_layer.self_attn.qkv_proj.quant_method.__class__ = DepNormMxfp8LinearMethod
        norm.__dict__[_L2PF_TARGET] = (next_layer.self_attn.qkv_proj,)
        count += 1
    _log_l2pf_engagement(count)
    return count


def _log_l2pf_engagement(sites: int) -> None:
    """The NORM_L2PF engagement line (once per distinct state)."""
    from ..ops.add_rmsnorm import L2PF_DIVISOR, L2PF_MAX_ROWS, L2PF_MIN_ROWS, takes_prefetch

    if not takes_prefetch():
        _log_l2pf_once("not taken: the add + RMSNorm op has no prefetch arguments (or is off)")
    else:
        _log_l2pf_once(
            f"on: {sites} qkv boundary norms prefetch 1/{L2PF_DIVISOR} of the qkv weight + scales at "
            f"{L2PF_MIN_ROWS}..{L2PF_MAX_ROWS} rows (DEP_TAIL form (b) boundaries do not)"
        )
