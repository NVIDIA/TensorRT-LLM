# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compiled SM103 paged attention launches for the two local KV heads of a TP4 rank."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from .paged_verify_launch import HEAD_DIM, HEADS, PAGE, compile_paged_read, paged_read_args

if TYPE_CHECKING:
    from cuda.bindings import driver

KV_HEADS = 2
GROUP = HEADS
MAX_QUERY = 16


def compile_read(
    width: int, ctas: int, stream: driver.CUstream, *, pdl: bool, compensate_pv: bool = False
) -> Callable:
    return compile_paged_read(
        width, ctas, stream, kv_heads=KV_HEADS, pdl=pdl, compensate_pv=compensate_pv
    )


def check_data_views(rows: int, q: torch.Tensor, out: torch.Tensor, pages: torch.Tensor) -> None:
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


def launch_read(
    kernel: Callable,
    q: torch.Tensor,
    out: torch.Tensor,
    pages: torch.Tensor,
    table: torch.Tensor,
    lengths: torch.Tensor,
    partials: torch.Tensor,
    counters: torch.Tensor,
    stream: driver.CUstream,
) -> None:
    args = paged_read_args(
        q, pages, out, table, lengths, partials, counters, HEAD_DIM**-0.5 * math.log2(math.e)
    )
    kernel(*args, stream)
