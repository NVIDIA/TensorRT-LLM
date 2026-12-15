# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inputs of the Kimi K3 MLA op tests: one DEP16 rank (96 heads), a dense BF16 latent pool of 576-element rows."""

import math
import zlib

import pytest
import torch

H, NOPE, ROPE, LAT, DV, QLORA = 96, 128, 64, 512, 128, 1536
D = NOPE + ROPE
ROW = LAT + ROPE
QKV_A = QLORA + LAT + ROPE
SCALE = 1.0 / math.sqrt(D)


def driven_here(op) -> bool:
    """Whether this GPU is one the op is certified on (CuTe DSL with TMA report_valid present)."""
    if not torch.cuda.is_available():
        return False
    cute = pytest.importorskip("cutlass.cute")
    if not hasattr(cute.arch, "mbarrier_v1_init"):
        return False
    major, minor = torch.cuda.get_device_capability()
    return f"sm_{major}{minor}" in {arch.value for arch in op.ARCHS}


def generator(why: str) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(zlib.crc32(why.encode()) % 2**31)


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t


def no_sentinel(t: torch.Tensor) -> torch.Tensor:
    """``t`` with every bf16 -0.0 (the FGS sentinel, which no producer writes as data) made +0.0, in place."""
    t[bits(t) == -32768] = 0.0
    return t


def paged_cache(kv_lens, page_size: int, gen: torch.Generator, spare_pages: int = 3):
    """A random dense pool ``[pages, 1, page_size, 1, 576]`` and a ``[B, max_blocks]`` int32 table whose rows name
    distinct pages in a shuffled order (entries past a request's pages are -1)."""
    blocks = [max(math.ceil(n / page_size), 1) for n in kv_lens]
    max_blocks = max(blocks) + 1
    pages = sum(blocks) + spare_pages
    pool = no_sentinel(
        (torch.randn(pages, 1, page_size, 1, ROW, generator=gen, device="cuda") * 0.5).to(
            torch.bfloat16
        )
    )
    order = torch.randperm(pages, generator=gen, device="cuda").to(torch.int32)
    table = torch.full((len(kv_lens), max_blocks), -1, dtype=torch.int32, device="cuda")
    start = 0
    for b, count in enumerate(blocks):
        table[b, :count] = order[start : start + count]
        start += count
    return pool, table
