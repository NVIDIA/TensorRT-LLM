# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepared single-token and linear verify attention for SM103 TP8 and TP16 decode ranks."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

QUERY_ROWS = 9  # One anchor and eight DSpark draft tokens.
HEADS = 8
HEAD_DIM = 128
PAGE = 32
MAX_UNITS = 128
PARTIAL_WORDS = HEAD_DIM + 4  # Normalized O, log2-sum-exp, and alignment padding.


def workspace_shape(ctas: int, max_batch: int) -> tuple[int, int, int]:
    if ctas < 1 or not 1 <= max_batch <= MAX_UNITS:
        raise ValueError("Invalid number of CTAs or request capacity")
    # Each contributing pair uses slot cta + unit. Both indices are zero-based.
    return (ctas + max_batch - 1, QUERY_ROWS * HEADS, PARTIAL_WORDS)


def validate_views(q, pages, out, table, lengths, max_batch, *, width: int = QUERY_ROWS):
    """Check tensor metadata without reading live lengths or page IDs back to the host."""
    if lengths.dtype != torch.int32 or lengths.ndim != 1 or not lengths.is_contiguous():
        raise ValueError("Lengths must be a contiguous int32 vector")
    batch = lengths.numel()
    if not 1 <= batch <= max_batch or max_batch > MAX_UNITS:
        raise ValueError("Batch does not fit the prepared workspace")
    if width not in (1, QUERY_ROWS):
        raise ValueError("Only single-token and full linear verify steps are supported")
    shape = (batch * width, HEADS, HEAD_DIM)
    for tensor in (q, out):
        if (
            tensor.dtype != torch.bfloat16
            or tuple(tensor.shape) != shape
            or tensor.stride()[1:] != (HEAD_DIM, 1)
            or tensor.stride(0) < HEADS * HEAD_DIM
            or tensor.stride(0) % 8
            or tensor.data_ptr() % 16
        ):
            raise ValueError("Unaligned or incompatible BF16 query/output view")
    if (
        pages.ndim != 4
        or pages.shape[1:] != (1, PAGE, HEAD_DIM)
        or pages.shape[0] < 2
        or pages.dtype != torch.float8_e4m3fn
        or not pages.is_contiguous()
        or pages.data_ptr() % 128
    ):
        raise ValueError("A contiguous, aligned E4M3 [blocks, 1, 32, 128] pool is required")
    if (
        table.dtype != torch.int32
        or table.ndim != 3
        or table.shape[:2] != (batch, 2)
        or table.shape[2] < 1
        or table.stride(2) != 1
        or table.stride(1) < table.shape[2]
        or table.stride(0) < table.stride(1) + table.shape[2]
    ):
        raise ValueError("Expected a per-request int32 K/V page table with distinct rows")
    if any(t.device != q.device for t in (pages, out, table, lengths)):
        raise ValueError("Operands must share a device")

    def occupied(tensor):
        size = 1 + sum((n - 1) * stride for n, stride in zip(tensor.shape, tensor.stride()))
        return tensor.data_ptr(), tensor.data_ptr() + size * tensor.element_size()

    lo, hi = occupied(out)
    for tensor in (q, pages, table, lengths):
        src_lo, src_hi = occupied(tensor)
        if lo < src_hi and src_lo < hi:
            raise ValueError("Output may not alias an input")

    if max(pages.shape[0] * PAGE, q.stride(0), out.stride(0), *table.stride()) >= 2**31:
        raise ValueError("Operand exceeds the kernel int32 launch ABI")


def _compile_read(width: int, ctas: int, heads_per_kv: int) -> Callable:
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver

    from .paged_attention_kernel import PagedGlobalAttentionKernel

    z, i = cutlass.Int64(0), cutlass.Int32
    stream = driver.CUstream(torch.cuda.current_stream().cuda_stream)
    args = (
        z,
        i(1280),
        z,
        i(1024),
        z,
        i(1 << 20),
        z,
        i(4096),
        i(2048),
        z,
        i(1),
        z,
        z,
        cutlass.Float32(0.1),
        i(8),
        stream,
    )
    kernel = PagedGlobalAttentionKernel(width, 1, ctas, pdl=True, heads_per_kv=heads_per_kv)
    return cute.compile(kernel, *args)


def _read_args(q, pages, out, table, lengths, partials, counters, scale_log2):
    import cutlass

    i64, i32 = cutlass.Int64, cutlass.Int32
    return (
        i64(q.data_ptr()),
        i32(q.stride(0)),
        i64(out.data_ptr()),
        i32(out.stride(0)),
        i64(pages.data_ptr()),
        i32(pages.shape[0] * PAGE),
        i64(table.data_ptr()),
        i32(table.stride(0)),
        i32(table.stride(1)),
        i64(lengths.data_ptr()),
        i32(lengths.numel()),
        i64(partials.data_ptr()),
        i64(counters.data_ptr() if counters is not None else 0),
        cutlass.Float32(scale_log2),
        i32(8),
    )


def compile_single_tep16(ctas: int) -> Callable:
    """Adapt the two-grid, four-head kernel to the single-request verification plan."""
    from cuda.bindings import driver

    read = _compile_read(QUERY_ROWS, ctas, 4)

    def launch(q, pages, table, lengths, out, workspace, scale_log2) -> None:
        if (
            lengths.numel() != 1
            or max(pages.shape[0] * PAGE, q.stride(0), out.stride(0), *table.stride()) >= 2**31
        ):
            raise ValueError("TP16 verification needs one request and int32 extents and strides")
        args = _read_args(q, pages, out, table, lengths, workspace, None, scale_log2)
        stream = torch.cuda.current_stream(q.device)
        read(*args, driver.CUstream(stream.cuda_stream))

    return launch


@dataclass(frozen=True)
class BoundVerify:
    """The owner keeps these static views unresized, and orders calls sharing workspace on one stream."""

    fn: object
    args: tuple
    operands: tuple

    def __call__(self):
        from cuda.bindings import driver

        stream = torch.cuda.current_stream(self.operands[0].device)
        self.fn(*self.args, driver.CUstream(stream.cuda_stream))
        return self.operands[2]


@dataclass(frozen=True)
class VerifyPlan:
    single: Callable
    verify: Callable
    partials: torch.Tensor
    counters: torch.Tensor
    max_batch: int

    @classmethod
    def prepare(cls, device, max_batch):
        """Compile both decode widths; their ordered launches share one FP32 workspace."""
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing() or torch.cuda.get_device_capability(
                device
            ) != (10, 3):
                raise RuntimeError("Prepare on SM103 before capture")
            ctas = torch.cuda.get_device_properties(device).multi_processor_count
            shape = workspace_shape(ctas, max_batch)
            return cls(
                _compile_read(1, ctas, HEADS),
                _compile_read(QUERY_ROWS, ctas, HEADS),
                torch.empty(shape, dtype=torch.float32, device=device),
                torch.zeros(2 * max_batch, dtype=torch.int32, device=device),
                max_batch,
            )

    def bind(self, q, pages, out, table, lengths, sm_scale, *, width: int = QUERY_ROWS):
        """Bind a static view, not its contents. Page IDs and lengths remain device inputs on replay."""
        validate_views(q, pages, out, table, lengths, self.max_batch, width=width)
        if q.device != self.partials.device or not math.isfinite(sm_scale) or sm_scale <= 0:
            raise ValueError("Invalid device or attention scale")
        args = _read_args(
            q,
            pages,
            out,
            table,
            lengths,
            self.partials,
            self.counters,
            sm_scale * math.log2(math.e),
        )
        return BoundVerify(
            self.single if width == 1 else self.verify,
            args,
            (q, pages, out, table, lengths, self.partials, self.counters),
        )
