# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Soft-clamped squared ReLU of BF16 rows in one pass, with an optional FP32 row scale.

The reference is ``(c * tanh(x / c)).to(bf16).relu().square()``; a routed expert then
computes ``(y.float() * scale).to(bf16)``. ATen divides by the scalar ``c`` as a multiply by
its FP32 reciprocal. Below ``c / 16`` the clamp moves a BF16 value by less than half a unit
in the last place, so it rounds back to the input and the kernel skips the hyperbolic
tangent there. Above it the kernel uses the approximate tangent, which can round a result
differently for some clamps, so each clamp is checked once on every BF16 input and keeps
the ATen expression if any output bit differs. Without a row scale the kernel can also write
its output quantized for the next projection (``act_quant``).
"""

import functools
import math
from typing import Optional

import cutlass
import cutlass.cute as cute
import numpy as np
import torch
from cutlass import BFloat16, Float32, Int32

from . import act_quant
from .act_quant import (
    FP8,
    NONE,
    NVFP4,
    QuantConstants,
    abs_max4,
    e2m1x4,
    e4m3x4,
    max_f32,
    nvfp4_block_scale,
    store_scale,
)
from .ptx_math import tanh_approx

_VEC = 8  # BF16 elements per 128-bit access


class ClampedRelu2Kernel:
    """One CTA per row; the clamp is a compile-time constant."""

    def __init__(self, cols: int, has_scale: bool, clamp: float, quant: int = NONE):
        assert quant == NONE or (not has_scale and cols % 64 == 0)
        self.quant = quant
        self.padded_cols = act_quant.padded_scale_cols(cols)
        self.has_scale = has_scale
        self.clamp = clamp
        self.inverse = float(np.float32(1.0 / clamp))
        self.vectors = cols // _VEC
        self.num_threads = min(128, -(-self.vectors // 32) * 32)
        self.chunks = -(-self.vectors // self.num_threads)

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        out: cute.Tensor,
        row_scale: Optional[cute.Tensor],
        q_scale: Optional[cute.Tensor],
        q_data: Optional[cute.Tensor],
        q_sf: Optional[cute.Tensor],
        stream,
    ):
        self.kernel(x, out, row_scale, q_scale, q_data, q_sf).launch(
            grid=[x.shape[0], 1, 1], block=[self.num_threads, 1, 1], stream=stream
        )

    def _activate(self, x_vecs, out_vecs, j, scale, result):
        frag = cute.make_rmem_tensor((_VEC,), BFloat16)
        cute.autovec_copy(x_vecs[(None, j)], frag)
        v = frag.load().to(Float32)
        # Selecting v for unordered comparisons preserves PyTorch's NaN propagation.
        positive = cute.where(v < Float32(0.0), Float32(0.0), v)
        t = cute.make_rmem_tensor((_VEC,), Float32)
        t.store(positive * Float32(self.inverse))
        for e in range(_VEC):
            t[e] = Float32(self.clamp) * tanh_approx(t[e])
        small = positive < Float32(self.clamp / 16.0)
        y = cute.where(small, positive, t.load()).to(BFloat16).to(Float32)
        # BF16 square: an FP32 product rounded to BF16.
        y = (y * y).to(BFloat16)
        if cutlass.const_expr(self.has_scale):
            y = (y.to(Float32) * scale).to(BFloat16)
        result.store(y)
        cute.autovec_copy(result, out_vecs[(None, j)])

    def _quantize(self, qc, result):
        """Quantize the thread's eight output values.

        Returns two FP8 words, or one NVFP4 word and its 16-value block scale byte.
        """
        v = cute.make_rmem_tensor((_VEC,), Float32)
        v.store(result.load().to(Float32))
        if cutlass.const_expr(self.quant == FP8):
            return (
                e4m3x4(v[0], v[1], v[2], v[3], qc.factor),
                e4m3x4(v[4], v[5], v[6], v[7], qc.factor),
                None,
            )
        vmax = max_f32(abs_max4(v[0], v[1], v[2], v[3]), abs_max4(v[4], v[5], v[6], v[7]))
        vmax = max_f32(vmax, cute.arch.shuffle_sync_bfly(vmax, offset=1))
        byte, out_scale = nvfp4_block_scale(vmax, qc.sf_scale, qc.rcp_sf_scale, qc.rcp_six)
        lo = e2m1x4(v[0], v[1], v[2], v[3], out_scale)
        hi = e2m1x4(v[4], v[5], v[6], v[7], out_scale)
        return lo | (hi << 16), None, byte

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        out: cute.Tensor,
        row_scale: Optional[cute.Tensor],
        q_scale: Optional[cute.Tensor],
        q_data: Optional[cute.Tensor],
        q_sf: Optional[cute.Tensor],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        x_vecs = cute.zipped_divide(x[row, None], (_VEC,))
        out_vecs = cute.zipped_divide(out[row, None], (_VEC,))
        scale = Float32(1.0)
        if cutlass.const_expr(self.has_scale):
            scale = Float32(row_scale[row])
        qc = None
        if cutlass.const_expr(self.quant != NONE):
            qc = QuantConstants(self.quant, q_scale)
        for c in cutlass.range_constexpr(self.chunks):
            j = c * self.num_threads + tidx
            full = (c + 1) * self.num_threads <= self.vectors
            # Threads past the row's end keep zeros: the quantizer's block maximum reads them.
            result = cute.make_rmem_tensor((_VEC,), BFloat16)
            result.fill(0.0)
            if cutlass.const_expr(full):
                self._activate(x_vecs, out_vecs, j, scale, result)
            else:
                if j < self.vectors:
                    self._activate(x_vecs, out_vecs, j, scale, result)
            if cutlass.const_expr(self.quant != NONE):
                first, second, byte = self._quantize(qc, result)
                if cutlass.const_expr(full) or j < self.vectors:
                    if cutlass.const_expr(self.quant == FP8):
                        q_data[row, 2 * j] = first
                        q_data[row, 2 * j + 1] = second
                    else:
                        q_data[row, j] = first
                        if j % 2 == 0:
                            store_scale(q_sf, row, 2 * j, self.padded_cols, byte)
        if cutlass.const_expr(self.quant == NVFP4):
            # The swizzle pads the scales to 128 rows; row r zeros rows + r, rows + r + rows, ...
            rows = x.shape[0]
            padded = (rows + 127) // 128 * 128
            for prow in cutlass.range(rows + row, padded, rows, unroll=1):
                for zc in cutlass.range_constexpr(self.chunks):
                    jz = zc * self.num_threads + tidx
                    if (
                        cutlass.const_expr((zc + 1) * self.num_threads <= self.vectors)
                        or jz < self.vectors
                    ):
                        if jz % 2 == 0:
                            store_scale(q_sf, prow, 2 * jz, self.padded_cols, Int32(0))


ClampedRelu2Kernel.kernel.set_name_prefix(
    ClampedRelu2Kernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.cache
def _compile(cols: int, has_scale: bool, clamp: float, quant: int = NONE):
    # Sizes stay symbolic in the compiled signature (and kernel name); the kernel object
    # carries the width it loops over.
    rows, width = cute.sym_int(), cute.sym_int(divisibility=_VEC)

    def matrix():
        return cute.runtime.make_fake_tensor(
            BFloat16, (rows, width), stride=(cute.sym_int64(divisibility=_VEC), 1), assumed_align=16
        )

    scale = cute.runtime.make_fake_compact_tensor(Float32, (rows,)) if has_scale else None
    quantized = (None, None, None)
    if quant != NONE:
        quantized = (
            cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4),
            cute.runtime.make_fake_tensor(
                Int32, (rows, cute.sym_int()), stride=(cute.sym_int64(), 1), assumed_align=4
            ),
            cute.runtime.make_fake_compact_tensor(cutlass.Int8, (cute.sym_int(),), assumed_align=4)
            if quant == NVFP4
            else None,
        )
    return cute.compile(
        ClampedRelu2Kernel(cols, has_scale, clamp, quant),
        matrix(),
        matrix(),
        scale,
        *quantized,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def clamped_relu2_expr(x: torch.Tensor, clamp: float) -> torch.Tensor:
    """Compute ATen soft-clamped squared ReLU with the family BF16 rounding point."""
    return (clamp * torch.tanh(x.float() / clamp)).to(torch.bfloat16).relu().square()


def _flatten_rows_stride(shape: tuple[int, ...], stride: tuple[int, ...]) -> Optional[int]:
    """Return row stride for a zero-copy 2-D view ``(-1, shape[-1])``, or None if a copy is needed."""
    cols = shape[-1]
    if math.prod(shape[:-1]) == 0:
        return cols
    if len(shape) == 2:
        return stride[0]
    non_one = [(size, st) for size, st in zip(shape[:-1], stride[:-1]) if size > 1]
    if not non_one:
        return cols
    row_stride = non_one[-1][1]
    expected = non_one[-1][0] * row_stride
    for size, st in reversed(non_one[:-1]):
        if st != expected:
            return None
        expected *= size
    return row_stride


_EXACT_CLAMPS = {}


def is_exact_clamp(clamp: float, device: torch.device) -> bool:
    """Return True when the kernel matches ATen bit-for-bit on all BF16 inputs."""
    if clamp not in _EXACT_CLAMPS:
        if torch.cuda.is_current_stream_capturing():
            return False
        codes = torch.arange(1 << 16, dtype=torch.int32, device=device).to(torch.int16)
        values = codes.view(torch.bfloat16).view(256, 256)
        want = clamped_relu2_expr(values, clamp)
        got = torch.empty_like(values)
        _compile(values.shape[1], False, clamp)(values, got, None, None, None, None)
        same = (got.view(torch.int16) == want.view(torch.int16)) | (got.isnan() & want.isnan())
        _EXACT_CLAMPS[clamp] = bool(same.all())
    return _EXACT_CLAMPS[clamp]


def supports_clamped_relu2(
    x: torch.Tensor,
    clamp: float,
    row_scale: Optional[torch.Tensor] = None,
    quant: int = NONE,
    q_scale: Optional[torch.Tensor] = None,
) -> bool:
    """Return True when ``ClampedRelu2Kernel`` supports these arguments without copying ``x``."""
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim >= 2
        and x.shape[-1] > 0
        and x.shape[-1] % _VEC == 0
        and x.stride(-1) == 1
        and math.isfinite(clamp)
        and clamp > 0
    ):
        return False
    row_stride = _flatten_rows_stride(tuple(x.shape), tuple(x.stride()))
    if row_stride is None or row_stride < 0 or row_stride % _VEC != 0 or x.data_ptr() % 16 != 0:
        return False
    if row_scale is not None:
        if not (
            row_scale.dtype == torch.float32
            and row_scale.device == x.device
            and row_scale.shape == x.shape[:-1]
        ):
            return False
    if quant != NONE:
        if not (
            row_scale is None
            and x.ndim == 2
            and x.shape[-1] % 64 == 0
            and q_scale is not None
            and q_scale.is_cuda
            and q_scale.device == x.device
            and q_scale.dtype == torch.float32
            and q_scale.numel() == 1
        ):
            return False
    return True


def launch_clamped_relu2(
    x: torch.Tensor,
    clamp: float,
    row_scale: Optional[torch.Tensor] = None,
    quant: int = NONE,
    q_scale: Optional[torch.Tensor] = None,
) -> Optional[tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]]:
    """Run ``ClampedRelu2Kernel`` and return ``(out, q_data, q_sf)``, or None if unsupported."""
    if not supports_clamped_relu2(x, clamp, row_scale=row_scale, quant=quant, q_scale=q_scale):
        return None
    if not is_exact_clamp(float(clamp), x.device):
        return None
    cols = x.shape[-1]
    num_rows = math.prod(x.shape[:-1])
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    q_data, q_sf = None, None
    if quant == FP8:
        q_data = act_quant.alloc_fp8(num_rows, cols, x.device)
    elif quant == NVFP4:
        q_data, q_sf = act_quant.alloc_nvfp4(num_rows, cols, x.device)
    if num_rows:
        row_stride = _flatten_rows_stride(tuple(x.shape), tuple(x.stride()))
        rows = torch.as_strided(x, (num_rows, cols), (row_stride, 1), x.storage_offset())
        scale = row_scale.reshape(-1).contiguous() if row_scale is not None else None
        q_args = (None, None, None)
        if quant == FP8:
            q_args = (q_scale.reshape(1), q_data.view(torch.int32), None)
        elif quant == NVFP4:
            q_args = (q_scale.reshape(1), q_data.view(torch.int32), q_sf.view(torch.int8))
        kernel = _compile(cols, scale is not None, float(clamp), quant)
        kernel(rows, out.view(num_rows, cols), scale, *q_args)
    return out, q_data, q_sf
