# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): same code as the MiniMax-M3.1 sm_103 DEP ModelCore's attention/cost_partition.py; a ModelCore
# cannot import a sibling, and moving the shared file into the family changes that ModelCore too.
"""The Q8KV4 decode indexer's cost-aware page partition, on the host: what `cost_plan`'s kernel writes as the
worker boundaries.

Kept free of torch and the CuTe DSL so it runs on CPU.
"""

from __future__ import annotations

from typing import List, Sequence

PAGE_TOKENS = 128


def page_counts(lengths: Sequence[int], max_pages: int) -> List[int]:
    """The pages a request's score row covers: the full pages before its last token's page, at most `max_pages`."""
    return [min(max((int(length) - 1) // PAGE_TOKENS, 0), int(max_pages)) for length in lengths]


def _virtual_start(worker: int, quotient: int, remainder: int) -> int:
    return worker * quotient + min(worker, remainder)


def share_starts(lengths: Sequence[int], *, workers: int, cost: int, max_pages: int) -> List[int]:
    """The first page (in the step's flattened page order) of each worker's share, then the total: `workers + 1`
    values, non-decreasing, from 0 to the total.

    The pages of the step's requests, in order, form a stream with `cost` virtual units between consecutive
    non-empty requests; the stream is cut into `workers` shares of equal size (the first `remainder` one unit
    larger), and a share starting inside a gap starts at the next request's first page. With `cost` 0 these are the
    equal shares."""
    if workers <= 0:
        raise ValueError("workers must be positive")
    counts = page_counts(lengths, max_pages)
    total = sum(counts)
    nonempty = sum(1 for count in counts if count > 0)
    vtotal = total + int(cost) * max(nonempty - 1, 0)
    quotient, remainder = divmod(vtotal, workers)
    starts = [total] * (workers + 1)
    vhigh = 0
    first_page = 0
    seen = 0
    for count in counts:
        gap = 0
        if count > 0:
            seen += 1
            if seen > 1:
                gap = int(cost)
        units = count + gap
        vlow, vhigh = vhigh, vhigh + units
        for worker in range(workers):
            start = _virtual_start(worker, quotient, remainder)
            if start >= vtotal:
                continue
            if vlow <= start < vhigh:
                starts[worker] = first_page + max(start - vlow - gap, 0)
        first_page += count
    return starts


__all__ = ["PAGE_TOKENS", "page_counts", "share_starts"]
