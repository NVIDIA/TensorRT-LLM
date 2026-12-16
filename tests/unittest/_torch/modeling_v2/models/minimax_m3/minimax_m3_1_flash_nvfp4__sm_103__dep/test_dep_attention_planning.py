# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The host-side planning of the sm_103 DEP ModelCore's sparse attention, CPU only: the Q8KV4 decode indexer's
cost-aware page partition and the decode producer's cache-layout check."""

import math

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.attention import (  # noqa: E501
        cost_partition,
        producer,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.cpu_only

PAGE = cost_partition.PAGE_TOKENS


def _virtual_cost(lengths, starts, cost, max_pages):
    """Each share's cost: its pages plus `cost` per request boundary strictly inside it."""
    counts = cost_partition.page_counts(lengths, max_pages)
    firsts = []
    page = 0
    for count in counts:
        if count > 0:
            firsts.append(page)
        page += count
    costs = []
    for begin, end in zip(starts, starts[1:]):
        inner = sum(1 for first in firsts if begin < first < end)
        costs.append(end - begin + cost * inner)
    return costs


@pytest.mark.parametrize(
    "lengths",
    [[PAGE * 900 + 1, PAGE * 3, 1, PAGE * 2000 + 64, PAGE * 17], [8] * 8],
    ids=["mixed", "short"],
)
@pytest.mark.parametrize("workers", [1, 304])
def test_zero_cost_is_the_equal_partition(lengths, workers):
    starts = cost_partition.share_starts(lengths, workers=workers, cost=0, max_pages=16384)
    total = sum(cost_partition.page_counts(lengths, 16384))
    quotient, remainder = divmod(total, workers)
    assert starts == [w * quotient + min(w, remainder) for w in range(workers)] + [total]


@pytest.mark.parametrize(
    "lengths",
    [[PAGE * 900 + 1, PAGE * 3, 1, PAGE * 2000 + 64, PAGE * 17], [PAGE * 8193] * 24],
    ids=["mixed", "long"],
)
@pytest.mark.parametrize("workers", [7, 304])
@pytest.mark.parametrize("cost", [1, 1024])
def test_cost_partition_shares(lengths, workers, cost):
    max_pages = 16384
    starts = cost_partition.share_starts(lengths, workers=workers, cost=cost, max_pages=max_pages)
    total = sum(cost_partition.page_counts(lengths, max_pages))
    assert len(starts) == workers + 1
    assert starts[0] == 0 and starts[-1] == total
    assert all(a <= b for a, b in zip(starts, starts[1:]))
    nonempty = sum(1 for c in cost_partition.page_counts(lengths, max_pages) if c > 0)
    bound = math.ceil((total + cost * max(nonempty - 1, 0)) / workers)
    assert max(_virtual_cost(lengths, starts, cost, max_pages)) <= bound


def test_page_counts_clamp():
    assert cost_partition.page_counts([0, 1, PAGE, PAGE + 1, PAGE * 3 + 7], 2) == [0, 0, 0, 1, 2]


def _caches(pages=6, heads=4):
    kv_data = torch.empty((pages, 2, heads, 128, 64), dtype=torch.uint8)
    kv_scale = torch.empty((pages, 2, heads, 128, 8), dtype=torch.uint8)
    index_k = torch.empty((pages, 1, 128, 72), dtype=torch.uint8)
    return kv_data, kv_scale, index_k


def test_producer_takes_only_the_nvfp4_pools():
    kv_data, kv_scale, index_k = _caches()
    assert producer.cache_layout_decline_reason(kv_data, kv_scale, index_k, 4) is None
    assert producer.cache_layout_decline_reason(kv_data, kv_scale, index_k, 8) is not None
    fp8_index = torch.empty((6, 1, 128, 128), dtype=torch.uint8)
    assert producer.cache_layout_decline_reason(kv_data, kv_scale, fp8_index, 4) is not None
    assert producer.cache_layout_decline_reason(kv_data, kv_scale, index_k[:5], 4) is not None
