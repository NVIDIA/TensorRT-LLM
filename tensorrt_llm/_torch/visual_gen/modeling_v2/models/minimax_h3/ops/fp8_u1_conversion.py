# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load the prebuilt SM107 conversion ops before compiling H3 blocks."""

from types import SimpleNamespace

import torch

from ...._native import load_native_op

THREADS = 256
BLOCKS = 848
_SCOPE = "models/minimax_h3/fp8_u1"
_MODULES: dict[int, tuple[SimpleNamespace | None, SimpleNamespace | None]] = {}


def prepare(scales: torch.Tensor, *, pdl: bool = True) -> torch.Tensor:
    """Load native ops and prepare reciprocal factors; no build or inference runs here.

    The caller supplies the immutable FP32 projection scales on the target device.
    Missing build artifacts fail explicitly. Device qualification belongs to the
    conversion tests, not to runtime extension compilation.
    """
    if (
        not scales.is_cuda
        or scales.dtype != torch.float32
        or scales.ndim != 1
        or not scales.is_contiguous()
        or scales.numel() == 0
        or not bool((scales.isfinite() & (scales > 0)).all())
    ):
        raise ValueError(
            "FP8 conversion scales must be a positive finite contiguous CUDA FP32 vector"
        )
    if torch.cuda.get_device_capability(scales.device) != (10, 7):
        raise ValueError("FP8 U1 conversions require SM107")
    quant = SimpleNamespace(
        quantize_config=load_native_op(_SCOPE, "quantize_config"),
        out_config=load_native_op(_SCOPE, "quant_out_config"),
        factors=load_native_op(_SCOPE, "factors"),
        pdl=pdl,
    )
    cast = SimpleNamespace(
        cast=load_native_op(_SCOPE, "cast"),
        out=load_native_op(_SCOPE, "cast_out"),
    )
    factors = quant.factors(scales, True, pdl)
    _MODULES[scales.device.index] = quant, cast
    return factors


def modules_for_device(device_index: int) -> tuple[SimpleNamespace | None, SimpleNamespace | None]:
    """Get conversion ops prepared outside compilation and CUDA graph capture."""
    if device_index not in _MODULES:
        raise RuntimeError("Prepare FP8 U1 conversion ops before inference")
    return _MODULES[device_index]
