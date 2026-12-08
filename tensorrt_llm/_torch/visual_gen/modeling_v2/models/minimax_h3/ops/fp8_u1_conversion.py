# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load the prebuilt SM107 conversion ops before compiling H3 blocks."""

from types import SimpleNamespace

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper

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


def _check_input(input, rank):
    assert input.is_cuda and input.dtype == torch.bfloat16
    assert input.ndim >= rank and input.numel() > 0 and input.is_contiguous()
    assert input.data_ptr() % 16 == 0


def _check_launch(blocks, threads):
    assert blocks > 0 and threads in (128, 256, 512)


def _check_quant(input, scale, factor, mode, blocks, threads):
    _check_input(input, 2)
    _check_launch(blocks, threads)
    assert mode in (0, 1, 2)
    for value in (scale, factor):
        assert value.device == input.device and value.dtype == torch.float32
        assert value.numel() == 1 and value.is_contiguous() and value.data_ptr() % 4 == 0


def _check_output(input, output, dtype, alignment, *others):
    assert output.device == input.device and output.dtype == dtype
    assert output.shape == input.shape and output.is_contiguous()
    assert output.data_ptr() % alignment == 0
    start, end = output.data_ptr(), output.data_ptr() + output.numel() * output.element_size()
    for value in (input, *others):
        vstart = value.data_ptr()
        vend = vstart + value.numel() * value.element_size()
        assert end <= vstart or vend <= start


class Fp8U1Quantize(OpWrapper):
    """Native static E4M3 quantization; the prepared callable is a load-time artifact."""

    ARCHS = frozenset()
    note = "Built for SM107 only; device qualification pending."
    CELLS = tuple(
        Cell("BF16 encodings and vector tails", dict(length=length))
        for length in (1, 7, 8, 9, 255, 256, 257, 65537)
    )

    def __call__(self, native, input, scale, factor, mode, pdl, blocks, threads):
        return native(input, scale, factor, mode, pdl, blocks, threads)

    def reference(self, native, input, scale, factor, mode, pdl, blocks, threads):
        """Launch controls/native do not affect values; mode 2 uses the supplied factor."""
        multiplier = factor if mode == 2 else scale.reciprocal()
        return (input.float() * multiplier).clamp(-448, 448).to(torch.float8_e4m3fn)

    def is_valid(self, native, input, scale, factor, mode, pdl, blocks, threads):
        _check_quant(input, scale, factor, mode, blocks, threads)


class Fp8U1QuantizeOut(OpWrapper):
    """Write quantized codes into caller-owned, nonaliasing output storage."""

    ARCHS = frozenset()
    note = Fp8U1Quantize.note
    CELLS = Fp8U1Quantize.CELLS

    def __call__(self, native, input, scale, factor, output, mode, pdl, blocks, threads):
        return native(input, scale, factor, output, mode, pdl, blocks, threads)

    def reference(self, native, input, scale, factor, output, mode, pdl, blocks, threads):
        output.copy_(
            fp8_u1_quantize.reference(native, input, scale, factor, mode, pdl, blocks, threads)
        )

    def is_valid(self, native, input, scale, factor, output, mode, pdl, blocks, threads):
        _check_quant(input, scale, factor, mode, blocks, threads)
        _check_output(input, output, torch.float8_e4m3fn, 8, scale, factor)


class Fp8U1Cast(OpWrapper):
    """Expand BF16 to FP32 without changing signed zero or NaN payload bits."""

    ARCHS = frozenset()
    note = Fp8U1Quantize.note
    CELLS = Fp8U1Quantize.CELLS

    def __call__(self, native, input, mode, blocks, threads):
        return native(input, mode, blocks, threads)

    def reference(self, native, input, mode, blocks, threads):
        """Both native launch modes perform the same BF16-to-FP32 conversion."""
        return input.float()

    def is_valid(self, native, input, mode, blocks, threads):
        _check_input(input, 1)
        _check_launch(blocks, threads)
        assert mode in (0, 1)


class Fp8U1CastOut(OpWrapper):
    """Expand BF16 into caller-owned, nonaliasing FP32 output storage."""

    ARCHS = frozenset()
    note = Fp8U1Quantize.note
    CELLS = Fp8U1Quantize.CELLS

    def __call__(self, native, input, output, mode, blocks, threads):
        return native(input, output, mode, blocks, threads)

    def reference(self, native, input, output, mode, blocks, threads):
        output.copy_(input.float())

    def is_valid(self, native, input, output, mode, blocks, threads):
        fp8_u1_cast.is_valid(native, input, mode, blocks, threads)
        _check_output(input, output, torch.float32, 16)


fp8_u1_quantize = Fp8U1Quantize()
fp8_u1_quantize_out = Fp8U1QuantizeOut()
fp8_u1_cast = Fp8U1Cast()
fp8_u1_cast_out = Fp8U1CastOut()
