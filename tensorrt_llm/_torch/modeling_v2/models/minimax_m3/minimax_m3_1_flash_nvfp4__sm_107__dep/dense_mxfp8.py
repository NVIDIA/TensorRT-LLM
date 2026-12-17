# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_DENSE_MXFP8: the dense layers' two MLP GEMMs take their MXFP8 activations from the kernels before them instead
of quantizing, as DEP_SHARED_MXFP8 does for the MoE layers' shared expert.

* gate_up_proj: the dense layer's post-attention add + RMSNorm runs ``add_rmsnorm_mxfp8`` (the family CUDA C++ op,
  NATIVE_ADD_RMSNORM), which also writes the normalized rows' MXFP8 form, and publishes it in ``GATE_UP_SLOT`` keyed by
  its output.
* down_proj: the MLP's SwiGLU runs ``swiglu_mxfp8`` (kernels/megamoe), which also writes its output's MXFP8 form, and
  publishes it in ``DOWN_SLOT`` keyed by that output.

The norm is bitwise FlashInfer's fused add + RMSNorm, the SwiGLU bitwise ``torch.ops.trtllm.silu_and_mul``, and both
MXFP8 forms bitwise the decode-graph quantize the stock apply runs (the same kernels and the same claims as
DEP_NORM_MXFP8 / DEP_SHARED_MXFP8). Each consumer is a ``merge_mxfp8.DepMergeMxfp8LinearMethod`` on its slot: inside
DEP_DENSE_PIN's engagement it runs the pinned CuTe DSL tactic on the hand-off, every other call is the stock apply.
A norm call or a SwiGLU the kernels do not serve (more than MAX_ROWS rows, operands that are not contiguous
16-byte-aligned BF16 rows, torch.compile, LoRA) is stock and publishes nothing.

DENSE_SWIGLU_EPI (exact): where the gate_up GEMM takes the norm's hand-off at the provider's pre-wait rows (1..32), the
GEMM computes the SwiGLU and its MXFP8 rows in its epilogue
(``m31_prewait_mx.run_swiglu``) instead of storing the BF16 gate | up rows for ``swiglu_mxfp8``: one launch and one
round trip of the [rows, 2 I] intermediate fewer, the same bits (h, E4M3 rows and scales) as that pair. The epilogue
needs each 128-row weight tile to hold 64 gate rows and their up partners, so the install reorders the dense
gate_up weights (and their scales) in blocks of 64 once (``interleave_gate_up``, a row permutation); every other
gate_up call hands its interleaved output to ``swiglu_mxfp8`` as it is (``gate_up_block``), so it keeps its bits.
"""

from __future__ import annotations

import types
from typing import Iterable, Optional, Tuple

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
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
from .ops import m31_prewait_mx as _pw
from .shared_mxfp8 import swiglu_constants, swiglu_kernel, swiglu_reads_gate_up_blocks

_SWIGLU_EPI_TAG = "[M3.1 DEP] DENSE_SWIGLU_EPI"

# The (outcome, detail) pairs already logged: one line per producer that publishes and per distinct step width a
# projection takes or misses the hand-off.
_LOGGED: set = set()


def _log_once(outcome: str, detail: str) -> None:
    if (outcome, detail) not in _LOGGED:
        _LOGGED.add((outcome, detail))
        logger.info(f"[M3.1 DEP] DEP_DENSE_MXFP8 {outcome}: {detail}")


GATE_UP_SLOT = HandoffSlot()
DOWN_SLOT = HandoffSlot()

# Per (device, width): (E4M3 [MAX_ROWS, width], scales of MAX_ROWS rows), allocated outside graph capture. The widths
# are the ones ``install`` recorded: the hidden size for gate_up_proj, the MLP's intermediate size for down_proj.
_BUFFERS: dict = {}
_WIDTHS: set = set()
# The dense MLPs (by id) whose gate_up weight DENSE_SWIGLU_EPI reordered.
_SWIGLU_EPI_MLPS: set = set()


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


def _served(x: torch.Tensor) -> bool:
    return (
        not is_torch_compiling()
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
    )


def buffers(x: torch.Tensor, width: int) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The (q8, sf) views the MXFP8 form of ``x``'s rows at ``width`` goes to, or None when the kernels do not serve
    the rows or no buffers are reserved for them."""
    full = _BUFFERS.get((x.device, width))
    rows = x.shape[0] if x.dim() == 2 else 0
    if full is None or not 0 < rows <= MAX_ROWS or not _served(x):
        return None
    return full[0][:rows], full[1][: scale_bytes(rows, width)]


class DepDenseGateUpMxfp8LinearMethod(DepMergeMxfp8LinearMethod):
    """MXFP8LinearMethod that runs the dense gate_up_proj's GEMM on the post-attention norm's MXFP8 hand-off when its
    input is the published normalized rows; every other call is the stock apply."""

    slot = GATE_UP_SLOT
    consumer = "dense gate_up_proj"
    producer = "post-attention norm"
    _log = staticmethod(_log_once)


class DepDenseDownMxfp8LinearMethod(DepMergeMxfp8LinearMethod):
    """MXFP8LinearMethod that runs the dense down_proj's GEMM on the SwiGLU's MXFP8 hand-off when its input is the
    published SwiGLU output; every other call is the stock apply."""

    slot = DOWN_SLOT
    consumer = "dense down_proj"
    producer = "SwiGLU"
    _log = staticmethod(_log_once)


def _norm_forward(
    self: RMSNorm,
    hidden_states: torch.Tensor,
    residual=RMSNorm._ARGUMENT_NOT_SPECIFIED_SENTINEL,
    *,
    return_norm_out: bool = False,
):
    """``RMSNorm.forward``, the add + RMSNorm by ``add_rmsnorm_mxfp8`` with the gate_up_proj hand-off where the kernel
    serves it."""
    handoff = None
    if (
        isinstance(residual, torch.Tensor)
        and not return_norm_out
        and self.nvfp4_scale is None
        and residual.shape == hidden_states.shape
        and _served(residual)
    ):
        handoff = buffers(hidden_states, hidden_states.shape[-1])
    if handoff is None:
        return RMSNorm.forward(self, hidden_states, residual, return_norm_out=return_norm_out)
    from ..ops.add_rmsnorm import add_rmsnorm_mxfp8

    add_rmsnorm_mxfp8(
        hidden_states,
        residual,
        self.weight,
        self.variance_epsilon,
        *handoff,
        enable_pdl=get_env_enable_pdl(),
    )
    _log_once("published", "dense post-attention add + RMSNorm")
    GATE_UP_SLOT.publish(hidden_states, *handoff)
    return hidden_states, residual


def _mlp_forward(
    self: GatedMLP,
    x: torch.Tensor,
    all_rank_num_tokens=None,
    final_all_reduce_params=None,
    lora_params: Optional[dict] = None,
    **kwargs,
) -> torch.Tensor:
    """``GatedMLP.forward``, the SwiGLU by ``swiglu_mxfp8`` with the down_proj hand-off where the kernel serves the
    rows; LoRA calls and the rows it does not serve are stock."""
    inverse = getattr(self, "_swiglu_epi_inverse", None)
    if bool(lora_params):
        if inverse is not None:
            raise RuntimeError(
                "DENSE_SWIGLU_EPI reordered this dense gate_up_proj's weight rows; LoRA is not served on it"
            )
        return GatedMLP.forward(
            self, x, all_rank_num_tokens, final_all_reduce_params, lora_params, **kwargs
        )
    if inverse is not None:
        h2 = _swiglu_epilogue(self, x)
        if h2 is not None:
            return self.down_proj(
                h2, all_reduce_params=final_all_reduce_params, layer_idx=self.layer_idx
            )
    h1 = self.gate_up_proj(x)
    handoff = buffers(h1, h1.shape[1] // 2) if h1.dim() == 2 and h1.shape[1] % 2 == 0 else None
    if handoff is None:
        if inverse is not None:
            # the gate_up weight's rows are interleaved: put the output columns back in gate | up order
            h1 = h1.index_select(-1, inverse)
        h2 = self._apply_activation(h1)
    else:
        alpha, beta, limit = swiglu_constants(self)
        h2 = torch.empty((h1.shape[0], h1.shape[1] // 2), dtype=h1.dtype, device=h1.device)
        # outside the epilogue's rows the pair reads the interleaved gate_up output as it is
        swiglu_kernel()(
            h1,
            h2,
            *handoff,
            alpha=alpha,
            beta=beta,
            limit=limit,
            enable_pdl=get_env_enable_pdl(),
            **({} if inverse is None else {"gate_up_block": _pw.GATE_UP_BLOCK}),
        )
        _log_once(
            "published",
            "dense MLP SwiGLU" + (" (interleaved gate_up read)" if inverse is not None else ""),
        )
        DOWN_SLOT.publish(h2, *handoff)
    return self.down_proj(h2, all_reduce_params=final_all_reduce_params, layer_idx=self.layer_idx)


def _swiglu_epilogue(mlp: GatedMLP, x: torch.Tensor) -> Optional[torch.Tensor]:
    """DENSE_SWIGLU_EPI: the SwiGLU of the gate_up GEMM on the norm's published MXFP8 rows of ``x``, computed in
    the GEMM's epilogue, its MXFP8 rows published for down_proj; None (nothing launched, the slot left as it was)
    where the epilogue route does not serve the call."""
    pending = GATE_UP_SLOT.pending
    if (
        pending is None
        or x.dim() != 2
        or pending[0] != x.data_ptr()
        or pending[1] != x.shape[0]
        or pending[2].shape[1] != x.shape[1]
        or not 1 <= x.shape[0] <= _pw.MAX_ROWS
        or not get_env_enable_pdl()
    ):
        return None
    linear = mlp.gate_up_proj
    width = linear.weight.shape[0] // 2
    h2 = torch.empty((x.shape[0], width), dtype=x.dtype, device=x.device)
    handoff = buffers(h2, width)
    if handoff is None:
        return None
    alpha, beta, limit = swiglu_constants(mlp)
    if not _pw.run_swiglu(
        pending[2],
        pending[3],
        linear.weight,
        linear.weight_scale,
        h2,
        handoff[0],
        handoff[1],
        alpha,
        beta,
        limit,
        _SWIGLU_EPI_TAG,
    ):
        return None
    GATE_UP_SLOT.clear()
    _log_once("published", "dense MLP gate_up GEMM with the SwiGLU epilogue (DENSE_SWIGLU_EPI)")
    DOWN_SLOT.publish(h2, *handoff)
    return h2


def swiglu_epi_decline_reason(mlp: GatedMLP) -> Optional[str]:
    """Why DENSE_SWIGLU_EPI leaves an installed dense MLP's gate_up weight as it is, or None."""
    if not swiglu_reads_gate_up_blocks():
        return "swiglu_mxfp8 does not read interleaved gate_up blocks"
    if not getattr(mlp.gate_up_proj.quant_method, "use_cutlass", False):
        return "the gate_up projection keeps the reference MXFP8 path (natural scale layout)"
    weight = getattr(mlp.gate_up_proj, "weight", None)
    scale = getattr(mlp.gate_up_proj, "weight_scale", None)
    if weight is None or scale is None or weight.dim() != 2 or weight.dtype != torch.float8_e4m3fn:
        return "the gate_up weight is not a 2-D MXFP8 weight"
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if n % 256 or k % 128 or not weight.is_cuda:
        return f"the gate_up weight [{n}, {k}] is not a CUDA weight of whole 256 x 128 tiles"
    if scale.numel() * scale.element_size() != n * (k // 32) or not scale.is_contiguous():
        return "the gate_up weight scales are not the unpadded swizzled layout"
    return None


def _install_swiglu_epi(mlp: GatedMLP) -> bool:
    """Reorder ``mlp``'s gate_up weight for DENSE_SWIGLU_EPI once (a later call keeps it as it is)."""
    if getattr(mlp, "_swiglu_epi_inverse", None) is not None:
        return True
    reason = swiglu_epi_decline_reason(mlp)
    if reason is not None:
        _log_once("SwiGLU epilogue not installed", reason)
        return False
    linear = mlp.gate_up_proj
    with torch.no_grad():
        _pw.interleave_gate_up(linear.weight.data, linear.weight_scale.data)
    perm = _pw.gate_up_permutation(int(linear.weight.shape[0]), linear.weight.device)
    mlp._swiglu_epi_inverse = torch.argsort(perm)
    return True


def _replaced(module: torch.nn.Module, forward) -> bool:
    return getattr(module.__dict__.get("forward"), "__func__", None) is forward


def _mxfp8(linear: torch.nn.Module, method: type) -> bool:
    method_now = getattr(linear, "quant_method", None)
    return is_stock_mxfp8(method_now) or type(method_now) is method


def mlp_decline_reason(layer: torch.nn.Module) -> Optional[str]:
    """Why ``layer`` keeps its dense MLP's two stock quantizes, or None if it is a dense layer whose MLP is the MXFP8
    SwiGLU GatedMLP (one fused gate_up_proj, ``_apply_activation``, down_proj) after a plain add + RMSNorm."""
    from .tail import flashinfer_norm_decline_reason

    if getattr(layer, "block_sparse_moe", None) is not None:
        return "a MoE layer"
    mlp = getattr(layer, "mlp", None)
    if type(mlp) is not GatedMLP:
        return f"MLP {type(mlp).__name__}"
    if mlp.split_gate_up or mlp.activation is not F.silu:
        return "the MLP is not one fused gate_up_proj with a SwiGLU"
    if mlp._can_fuse_gate_up_swiglu() or mlp._can_fuse_swiglu_fp8_quant():
        return "the MLP fuses its SwiGLU elsewhere"
    if mlp.down_proj.has_fp8_qdq or mlp.down_proj.has_w4a8_nvfp4_fp8:
        return "the MLP's SwiGLU writes FP8"
    if not _mxfp8(mlp.gate_up_proj, DepDenseGateUpMxfp8LinearMethod) or not _mxfp8(
        mlp.down_proj, DepDenseDownMxfp8LinearMethod
    ):
        return "the MLP's projections are not MXFP8"
    if mlp.down_proj.in_features % 128 != 0 or mlp.gate_up_proj.in_features % 128 != 0:
        return "the MLP's widths are not multiples of 128"
    if getattr(layer, "pre_feed_forward_fusion", False):
        return "the post-attention norm is fused with an AllReduce"
    norm = getattr(layer, "post_attention_layernorm", None)
    if norm is None or norm.weight.numel() != mlp.gate_up_proj.in_features:
        return "the post-attention norm and the MLP disagree on the width"
    if "forward" in norm.__dict__ and not _replaced(norm, _norm_forward):
        return "the post-attention norm's forward is already replaced"
    if "forward" in mlp.__dict__ and not _replaced(mlp, _mlp_forward):
        return "the MLP's forward is already replaced"
    return flashinfer_norm_decline_reason(norm)


def install(layers: Iterable[torch.nn.Module]) -> int:
    """Install both hand-offs on each dense layer ``mlp_decline_reason`` admits; returns how many layers carry them,
    including any an earlier call installed. Logs each distinct decline once."""
    count = 0
    for layer in layers:
        if getattr(layer, "block_sparse_moe", None) is not None:
            continue
        reason = mlp_decline_reason(layer)
        if reason is not None:
            _log_once("not installed", reason)
            continue
        mlp, norm = layer.mlp, layer.post_attention_layernorm
        norm.forward = types.MethodType(_norm_forward, norm)
        mlp.forward = types.MethodType(_mlp_forward, mlp)
        mlp.gate_up_proj.quant_method.__class__ = DepDenseGateUpMxfp8LinearMethod
        mlp.down_proj.quant_method.__class__ = DepDenseDownMxfp8LinearMethod
        _WIDTHS.add(mlp.gate_up_proj.in_features)
        _WIDTHS.add(mlp.down_proj.in_features)
        if _install_swiglu_epi(mlp):
            _SWIGLU_EPI_MLPS.add(id(mlp))
        count += 1
    return count


def engagement(count: int) -> str:
    """The engagement line's state for ``count`` installed layers."""
    if not count:
        return "not installed"
    epi = (
        f"; DENSE_SWIGLU_EPI on {len(_SWIGLU_EPI_MLPS)} (gate_up GEMM with the SwiGLU + MXFP8 epilogue at 1.."
        f"{_pw.MAX_ROWS} rows)"
        if _SWIGLU_EPI_MLPS
        else "; DENSE_SWIGLU_EPI not installed"
    )
    return (
        f"on {count} dense layers (post-attention norm -> gate_up_proj, SwiGLU -> down_proj){epi}"
    )
