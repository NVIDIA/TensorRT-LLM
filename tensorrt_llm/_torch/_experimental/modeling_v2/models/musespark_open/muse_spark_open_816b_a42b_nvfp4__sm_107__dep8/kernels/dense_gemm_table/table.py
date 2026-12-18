# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``DENSE_GEMM_TABLE``: the kernel each dense projection runs at 1..32 rows, the same on every rank.

Key: (site, M bucket), the bucket being the built-in low-M dispatcher's own
(``low_m_gemm._map_m_to_tuning_bucket``: 1..8 exact, 9..16 -> 16, 17..32 -> 32). Value:
(runner family, tactic). The values are the picks of a tuned autotuner cache for these
shapes, whose low-M entries are rank 0's on every rank, read in the low-M dispatcher's race
order (cuBLAS, the row-balanced kernel, split-K, direct;
the autotuner takes the first runner with an entry). For qkv+gate at buckets 8, 16 and 32
that is the row-balanced kernel (``ops/gemm/rowk_gemm``); every other cell is a built-in
runner (``ops/gemm/low_m_named``). Families: ``cublas``, ``splitk``, ``direct``, ``rowk``.

Sites, as ``(N, K)`` of the weight: qkv+gate 18432 x 8192 (128 query + 128 gate + 16 key +
16 value heads of 64), the attention output projection 8192 x 8192, the MoE pooler
4096 x 8192 and unpooler 8192 x 4096 -- every layer's, all 62 the same.
"""

from __future__ import annotations

from typing import Dict, Tuple

#: The four sites and their weight shape ``(N, K)``.
SITE_SHAPES: Dict[str, Tuple[int, int]] = {
    "qkv": (18432, 8192),
    "o_proj": (8192, 8192),
    "pool": (4096, 8192),
    "unpool": (8192, 4096),
}
SITES: Tuple[str, ...] = tuple(SITE_SHAPES)
#: The dispatcher's M buckets.
BUCKETS: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 16, 32)
#: The table's row limit.
MAX_ROWS = 32
ROWK = "rowk"

DENSE_GEMM_TABLE: Dict[Tuple[str, int], Tuple[str, Tuple]] = {
    ("qkv", 1): ("direct", (256, 2, 1)),
    ("qkv", 2): ("direct", (32, 4, 2)),
    ("qkv", 3): ("splitk", (64, 8, 1, 12)),
    ("qkv", 4): ("splitk", (64, 8, 1, 12)),
    ("qkv", 5): ("splitk", (128, 16, 1, 6)),
    ("qkv", 6): ("splitk", (64, 8, 1, 12)),
    ("qkv", 7): ("splitk", (64, 8, 1, 12)),
    ("qkv", 8): ("rowk", (1, 13, 212)),
    ("qkv", 16): ("rowk", (1, 12, 212)),
    ("qkv", 32): ("rowk", (1, 11, 212)),
    ("o_proj", 1): ("direct", (256, 2, 1)),
    ("o_proj", 2): ("direct", (32, 4, 2)),
    ("o_proj", 3): ("direct", (32, 4, 3)),
    ("o_proj", 4): ("splitk", (128, 8, 4, 6)),
    ("o_proj", 5): ("splitk", (128, 8, 4, 6)),
    ("o_proj", 6): ("splitk", (128, 8, 4, 6)),
    ("o_proj", 7): ("splitk", (128, 8, 4, 6)),
    ("o_proj", 8): ("splitk", (128, 8, 4, 6)),
    ("o_proj", 16): ("cublas", ("cublas",)),
    ("o_proj", 32): ("splitk", (64, 32, 1, 8)),
    ("pool", 1): ("direct", (256, 2, 1)),
    ("pool", 2): ("direct", (64, 4, 2)),
    ("pool", 3): ("splitk", (128, 8, 4, 6)),
    ("pool", 4): ("splitk", (128, 8, 4, 6)),
    ("pool", 5): ("splitk", (128, 8, 4, 6)),
    ("pool", 6): ("splitk", (128, 8, 4, 6)),
    ("pool", 7): ("splitk", (128, 8, 4, 6)),
    ("pool", 8): ("splitk", (128, 8, 4, 6)),
    ("pool", 16): ("splitk", (128, 16, 4, 5)),
    ("pool", 32): ("splitk", (64, 32, 2, 8)),
    ("unpool", 1): ("direct", (128, 2, 1)),
    ("unpool", 2): ("direct", (128, 4, 2)),
    ("unpool", 3): ("splitk", (128, 8, 2, 6)),
    ("unpool", 4): ("splitk", (128, 8, 2, 6)),
    ("unpool", 5): ("splitk", (128, 8, 2, 6)),
    ("unpool", 6): ("splitk", (64, 8, 1, 11)),
    ("unpool", 7): ("splitk", (64, 8, 1, 12)),
    ("unpool", 8): ("splitk", (128, 8, 2, 6)),
    ("unpool", 16): ("splitk", (64, 16, 1, 10)),
    ("unpool", 32): ("cublas", ("cublas",)),
}


def bucket(rows: int) -> int:
    """The dispatcher's M bucket of ``rows`` (1..32): exact up to 8, then 16, then 32."""
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"dense_gemm_table serves 1..{MAX_ROWS} rows, got {rows}")
    return rows if rows <= 8 else (16 if rows <= 16 else 32)


def entry(site: str, rows: int) -> Tuple[str, Tuple]:
    """``(family, tactic)`` of ``site`` at ``rows`` rows."""
    return DENSE_GEMM_TABLE[site, bucket(rows)]


def describe() -> str:
    """One line per site: the family of each bucket, e.g. ``qkv=direct@1-2,splitk@3-7,rowk@8-32``."""
    parts = []
    for site in SITES:
        runs = []
        for b in BUCKETS:
            family = DENSE_GEMM_TABLE[site, b][0]
            low = 1 if b == 1 else (b if b <= 8 else (9 if b == 16 else 17))
            if runs and runs[-1][0] == family:
                runs[-1][2] = b
            else:
                runs.append([family, low, b])
        parts.append(f"{site}=" + ",".join(f"{f}@{lo}-{hi}" for f, lo, hi in runs))
    return "; ".join(parts)
