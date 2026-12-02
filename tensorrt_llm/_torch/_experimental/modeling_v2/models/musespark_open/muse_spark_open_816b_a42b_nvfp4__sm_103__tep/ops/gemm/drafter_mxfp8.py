# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MXFP8 W8A8 GEMMs for the DFlash drafter's decode step of many requests.

A decode step of ``B`` requests runs the drafter on ``8 B`` rows (one K + 1 = 8 row block per request).
Above 32 rows the drafter's chain GEMMs (the ten convolution coefficient projections, and per layer
``qkv_proj``, ``o_proj``, ``gate_up_proj`` and ``down_proj``) run bf16 cuBLAS, and at a few hundred
rows of a loaded decode step they are FLOP-bound.

With ``TRTLLM_DFLASH_DRAFTER_MXFP8=1`` the install keeps an MXFP8 copy of each of those weights (e4m3
values, one UE8M0 scale per 32 along K, built once at install from the bf16 weight, which stays). While a
CUDA graph is being captured, a call of at least ``MIN_ROWS`` rows quantises its bf16 activation the same
way and runs the block-scaled e4m3 x e4m3 GEMM (``torch._scaled_mm``). Every other call (eager, fewer rows,
a bias, a non-bf16 input, a module without a copy) returns ``None`` and takes the caller's own path, so with
the variable unset nothing differs from the built-in methods. Eager calls stay bf16 because the quantise and
the scaled GEMM are two launches instead of one, which only pays inside a graph.

Numerics: weights and activations are rounded to e4m3 with a block scale and accumulated in fp32; only the
draft's proposals can change, the target verifies every token.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
from torch import nn

ENV = "TRTLLM_DFLASH_DRAFTER_MXFP8"
#: Fewest rows of a call that takes the MXFP8 GEMM (up to 32 rows the fixed tactics serve).
MIN_ROWS = 320
#: Buffers a converted module holds.
WEIGHT = "_drafter_mxfp8_weight"
SCALE = "_drafter_mxfp8_scale"
SOURCE_ATTR = "_drafter_mxfp8_source"


def enabled() -> bool:
    """Whether ``TRTLLM_DFLASH_DRAFTER_MXFP8`` asks for the MXFP8 drafter GEMMs."""
    return os.environ.get(ENV, "0") == "1"


def _version_or_none(tensor: torch.Tensor) -> Optional[int]:
    """``tensor._version``, or None for an inference tensor (it has no version counter)."""
    try:
        return None if tensor.is_inference() else tensor._version
    except RuntimeError:
        return None


def _triton_quantizer():
    """The target's one-pass Triton MXFP8 quantiser, or None where it is not available."""
    try:
        from tensorrt_llm._torch.models.modeling_musespark_open import _mxfp8_quantize_triton
    except ImportError:
        return None
    return _mxfp8_quantize_triton


def quantize(x: torch.Tensor):
    """The MXFP8 activation (values, swizzled scales) of a contiguous 2-D bf16 ``x`` whose K is a multiple of 256."""
    fn = _triton_quantizer()
    if fn is not None:
        return fn(x)
    return torch.ops.trtllm.mxfp8_quantize(x, True)


def convert(module: nn.Module) -> bool:
    """Give ``module`` (a bias-free bf16 ``Linear``) its MXFP8 weight copy; False when it stays as it is.

    Idempotent: a module whose bf16 weight is the one its copy was made from (same storage, same in-place
    version) is left alone; a reloaded weight gets a fresh copy. The copy is built at install, before any
    CUDA graph is captured and before the KV cache is sized.
    """
    weight = getattr(module, "weight", None)
    if getattr(module, WEIGHT, None) is not None:
        if weight is not None and getattr(module, SOURCE_ATTR, None) == (
            weight.data_ptr(),
            _version_or_none(weight),
        ):
            return False
    if (
        weight is None
        or weight.dtype != torch.bfloat16
        or not weight.is_cuda
        or weight.dim() != 2
        or weight.shape[1] % 256 != 0
        or weight.shape[0] % 16 != 0
        or getattr(module, "bias", None) is not None
        or not hasattr(torch.ops.trtllm, "mxfp8_quantize")
    ):
        return False
    with torch.no_grad():
        qweight, qscale = torch.ops.trtllm.mxfp8_quantize(weight.contiguous(), True)
    module.register_buffer(WEIGHT, qweight, persistent=False)
    module.register_buffer(SCALE, qscale.view(torch.float8_e8m0fnu), persistent=False)
    setattr(module, SOURCE_ATTR, (weight.data_ptr(), _version_or_none(weight)))
    # The first call of this GEMM is the one recorded in a capture: run it once here, outside
    # capture, at the row count it serves, so the capture meets no first-use state (e.g. a Triton compile).
    _scaled_gemm(
        module, torch.zeros((MIN_ROWS, weight.shape[1]), dtype=torch.bfloat16, device=weight.device)
    )
    torch.cuda.synchronize(weight.device)
    return True


def apply(
    module: nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None
) -> Optional[torch.Tensor]:
    """``x @ module.weight.T`` as an MXFP8 W8A8 GEMM, or None when the call stays with the caller's path.

    Takes a bf16 ``x`` of at least ``MIN_ROWS`` rows ([..., K]; the leading dimensions are flattened) while
    a CUDA graph is captured, when ``module`` holds a copy (``convert``) and the call has no bias.
    """
    weight = getattr(module, WEIGHT, None)
    if (
        weight is None
        or bias is not None
        or x.dtype != torch.bfloat16
        or x.dim() < 2
        or not x.is_cuda
        or x.shape[-1] != weight.shape[1]
        or not torch.cuda.is_current_stream_capturing()
    ):
        return None
    rows = x.numel() // x.shape[-1]
    if rows < MIN_ROWS:
        return None
    out = _scaled_gemm(module, x.reshape(rows, x.shape[-1]).contiguous())
    return out.reshape(*x.shape[:-1], out.shape[-1])


def _scaled_gemm(module: nn.Module, x2: torch.Tensor) -> torch.Tensor:
    """The MXFP8 W8A8 product of the contiguous bf16 ``x2`` [rows, K] with ``module``'s weight copy."""
    act, act_scale = quantize(x2)
    return torch._scaled_mm(
        act,
        getattr(module, WEIGHT).t(),
        scale_a=act_scale.view(torch.float8_e8m0fnu),
        scale_b=getattr(module, SCALE),
        out_dtype=torch.bfloat16,
    )
