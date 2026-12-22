# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compiled SM103 paged attention launches for the two local KV heads of a TP4 rank."""

import math

import torch

from .paged_verify_launch import HEAD_DIM, PAGE

KV_HEADS = 2
GROUP = 8
MAX_QUERY = 16


def compile_read(width, ctas, stream, *, pdl, compensate_pv=False):
    import cutlass
    import cutlass.cute as cute

    from .paged_attention_kernel import PagedGlobalAttentionKernel

    kernel = PagedGlobalAttentionKernel(width, KV_HEADS, ctas, pdl=pdl, compensate_pv=compensate_pv)
    z, i = cutlass.Int64(0), cutlass.Int32
    return cute.compile(
        kernel,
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


def check_data_views(rows, q, out, pages):
    expected = (rows, KV_HEADS * GROUP, HEAD_DIM)
    for t in (q, out):
        if (
            t.shape != expected
            or t.dtype != torch.bfloat16
            or t.stride()[1:] != (HEAD_DIM, 1)
            or not expected[1] * HEAD_DIM <= t.stride(0) < 2**31
            or t.stride(0) % 8
            or t.data_ptr() % 16
        ):
            raise ValueError("Expected aligned BF16 query/output rows")
    if (
        pages.ndim != 4
        or pages.shape[1:] != (KV_HEADS, PAGE, HEAD_DIM)
        or not pages.is_contiguous()
        or pages.dtype != torch.float8_e4m3fn
        or pages.data_ptr() % 128
        or not 0 < pages.size(0) * KV_HEADS * PAGE < 2**31
    ):
        raise ValueError("Expected contiguous HND E4M3 global pages within the kernel index range")
    if pages.device != q.device or out.device != q.device:
        raise ValueError("Query, output and KV data must share a device")


def launch_read(kernel, q, out, pages, table, lengths, partials, counters, stream):
    import cutlass

    i64, i32 = cutlass.Int64, cutlass.Int32
    kernel(
        i64(q.data_ptr()),
        i32(q.stride(0)),
        i64(out.data_ptr()),
        i32(out.stride(0)),
        i64(pages.data_ptr()),
        i32(pages.size(0) * KV_HEADS * PAGE),
        i64(table.data_ptr()),
        i32(table.stride(0)),
        i32(table.stride(1)),
        i64(lengths.data_ptr()),
        i32(lengths.numel()),
        i64(partials.data_ptr()),
        i64(counters.data_ptr()),
        cutlass.Float32(HEAD_DIM**-0.5 * math.log2(math.e)),
        i32(8),
        stream,
    )
