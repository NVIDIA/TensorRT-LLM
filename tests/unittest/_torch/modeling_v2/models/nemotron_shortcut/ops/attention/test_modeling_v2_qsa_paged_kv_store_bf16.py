# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for `qsa_paged_kv_store_bf16`."""

from __future__ import annotations

import zlib
from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import archs
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_kv_store_bf16 import (
    qsa_paged_kv_store_bf16,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not archs.served(torch.cuda.get_device_capability()),
    reason=f"requires {archs.served_names()} GPU",
)


@pytest.mark.parametrize("cell", qsa_paged_kv_store_bf16.CELLS, ids=lambda c: c.why)
def test_certified_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    certifying(qsa_paged_kv_store_bf16)
    spec = cell.spec
    gen = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()))
    hkv, head_dim, tpb = spec["hkv"], spec["head_dim"], spec["tokens_per_block"]
    pages, slots, width = spec["pages"], spec["slots"], spec["width"]
    slot_pages = spec.get("slot_pages", 2)
    layer = spec.get("layer", 0)

    pool = torch.full(
        (pages, slot_pages, hkv, tpb, head_dim), -7.5, dtype=torch.bfloat16, device="cuda"
    )
    ref_pool = pool.clone()
    k_cache, v_cache = pool[:, 2 * layer], pool[:, 2 * layer + 1]
    ref_k, ref_v = ref_pool[:, 2 * layer], ref_pool[:, 2 * layer + 1]

    req_list, pos_list = [], []
    for req_id, (start, count) in enumerate(spec["segments"]):
        req_list.extend([req_id] * count)
        pos_list.extend(range(start, start + count))
    rows = len(req_list)
    k = torch.randn((rows, hkv, head_dim), generator=gen, dtype=torch.bfloat16, device="cuda")
    v = torch.randn((rows, hkv, head_dim), generator=gen, dtype=torch.bfloat16, device="cuda")
    request_indices = torch.tensor(req_list, dtype=torch.int32, device="cuda")
    logical_positions = torch.tensor(pos_list, dtype=torch.int64, device="cuda")
    block_table = torch.full((slots, width), -1, dtype=torch.int32, device="cuda")
    perm = torch.randperm(pages, generator=gen, device="cuda").to(torch.int32)
    used = 0
    for req_id, (start, count) in enumerate(spec["segments"]):
        last_page = (start + count - 1) // tpb + 1
        block_table[req_id, :last_page] = perm[used : used + last_page]
        used += last_page
    if "unallocated_row" in spec:
        r = spec["unallocated_row"]
        block_table[int(request_indices[r]), int(logical_positions[r]) // tpb] = -1

    qsa_paged_kv_store_bf16(
        k, v, k_cache, v_cache, request_indices, logical_positions, block_table, tpb
    )
    qsa_paged_kv_store_bf16.reference(
        k, v, ref_k, ref_v, request_indices, logical_positions, block_table, tpb
    )
    assert torch.equal(pool, ref_pool)


def test_rejects_strided_metadata() -> None:
    """Non-contiguous request_indices or logical_positions must fail loudly instead of scattering wrong slots."""
    k = torch.zeros((4, 1, 256), dtype=torch.bfloat16, device="cuda")
    v = torch.zeros_like(k)
    cache = torch.zeros((8, 1, 32, 256), dtype=torch.bfloat16, device="cuda")
    table = torch.zeros((4, 4), dtype=torch.int32, device="cuda")
    req = torch.arange(8, dtype=torch.int32, device="cuda")[::2]
    pos = torch.arange(4, dtype=torch.int64, device="cuda")
    strided_pos = torch.arange(8, dtype=torch.int64, device="cuda")[::2]
    with pytest.raises(ValueError, match="must be contiguous"):
        qsa_paged_kv_store_bf16(k, v, cache, cache, req, pos, table, 32)
    with pytest.raises(ValueError, match="must be contiguous"):
        qsa_paged_kv_store_bf16(k, v, cache, cache, pos.int(), strided_pos, table, 32)


def test_skips_out_of_range_int64_metadata() -> None:
    """Out-of-range int64 indices that wrap mod 2^32 must be skipped without aliasing slot 0."""
    rows = 5
    k = torch.ones((rows, 1, 256), dtype=torch.bfloat16, device="cuda") * 3.0
    v = torch.ones_like(k) * -2.0
    pool = torch.full((1, 2, 1, 32, 256), -7.5, dtype=torch.bfloat16, device="cuda")
    ref_pool = pool.clone()
    table = torch.zeros((1, 1), dtype=torch.int32, device="cuda")
    # First four rows alias (0, 0) if narrowed to int32; the final row writes slot (0, 1).
    req = torch.tensor([0, 2**32, 0, -(2**32), 0], dtype=torch.int64, device="cuda")
    pos = torch.tensor([2**32, 0, -(2**32), 0, 1], dtype=torch.int64, device="cuda")
    qsa_paged_kv_store_bf16(k, v, pool[:, 0], pool[:, 1], req, pos, table, 32)
    qsa_paged_kv_store_bf16.reference(k, v, ref_pool[:, 0], ref_pool[:, 1], req, pos, table, 32)
    assert torch.equal(pool, ref_pool)
    assert bool((pool[0, 0, 0, 0] == -7.5).all())
    assert bool((pool[0, 0, 0, 1] == 3.0).all())
