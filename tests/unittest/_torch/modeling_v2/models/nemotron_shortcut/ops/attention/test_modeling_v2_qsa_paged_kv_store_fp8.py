# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests of `qsa_paged_kv_store_fp8`.

The K/V planes of several layers share one E4M3 pool, and the packed FP8 index pages are a
view of wider rows. The test compares every byte of both buffers with the reference, so a
stray write into another layer, another scale word or the gap shows as well as a missing one.
One written row of each cell has a zero K row and another a zero V row, so each of the two
scales takes its 1e-12 floor on its own. A CPU test checks that the op rejects rows that race
on one token and caches that overlap.
"""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_key_store_fp8 import (
    FP8_PAGE_SCALE_BYTES,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_kv_store_fp8 import (
    qsa_paged_kv_store_fp8,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="qsa_paged_kv_store_fp8 is certified on SM90",
)

DEV = "cuda"
#: The dtype of the K/V rows the projection produces.
DTYPE = torch.bfloat16
#: Pre-fill byte of the pools, a finite E4M3 value; and bytes past each packed index page.
FILL, GAP = 0x3A, 48


@requires_sm90
@pytest.mark.parametrize("cell", qsa_paged_kv_store_fp8.CELLS, ids=lambda c: c.why)
def test_certified_cells(cell: Cell, certifying) -> None:  # noqa: F811
    certifying(qsa_paged_kv_store_fp8)
    spec = cell.spec
    gen = torch.Generator(device=DEV).manual_seed(cell.seed_base())
    head_dim, index_dim, tpb = spec["head_dim"], spec["index_dim"], spec["tokens_per_block"]
    pages, slots, width = spec["pages"], spec["slots"], spec["width"]
    slot_pages, layer = spec.get("slot_pages", 2), spec.get("layer", 0)

    pool = torch.full((pages, slot_pages, 1, tpb, head_dim), FILL, dtype=torch.uint8, device=DEV)
    k_cache = pool[:, 2 * layer].view(torch.float8_e4m3fn)
    v_cache = pool[:, 2 * layer + 1].view(torch.float8_e4m3fn)
    page_bytes = tpb * (index_dim + FP8_PAGE_SCALE_BYTES)
    wide = torch.full((pages, page_bytes + GAP), FILL, dtype=torch.uint8, device=DEV)
    index_page = wide[:, :page_bytes].view(pages, tpb, 1, index_dim + FP8_PAGE_SCALE_BYTES)

    req_list, pos_list = [], []
    for req_id, (start, count) in enumerate(spec["segments"]):
        req_list.extend([req_id] * count)
        pos_list.extend(range(start, start + count))
    rows = len(req_list)
    # K and V are column slices of the fused QKV rows. Every cell writes rows 0 and 1. Row 0
    # has a zero K row and row 1 a zero V row, so each scale takes the 1e-12 floor on its own.
    qkv = torch.randn((rows, 4, head_dim), generator=gen, device=DEV).to(DTYPE)
    qkv[0, 2] = 0
    qkv[1, 3] = 0
    k, v = qkv[:, 2:3], qkv[:, 3:4]
    request_indices = torch.tensor(req_list, dtype=torch.int32, device=DEV)
    logical_positions = torch.tensor(pos_list, dtype=torch.int64, device=DEV)
    block_table = torch.full((slots, width), -1, dtype=torch.int32, device=DEV)
    perm = torch.randperm(pages, generator=gen, device=DEV).to(torch.int32)
    used = 0
    for req_id, (start, count) in enumerate(spec["segments"]):
        last_page = (start + count - 1) // tpb + 1
        block_table[req_id, :last_page] = perm[used : used + last_page]
        used += last_page
    if "unallocated_row" in spec:
        r = spec["unallocated_row"]
        block_table[int(request_indices[r]), int(logical_positions[r]) // tpb] = -1

    args = (k, v, k_cache, v_cache, index_page, request_indices, logical_positions, block_table)
    ref_k, ref_v, ref_page = qsa_paged_kv_store_fp8.reference(*args, tpb)
    expected_pool, expected_wide = pool.clone(), wide.clone()
    expected_pool[:, 2 * layer] = ref_k.view(torch.uint8)
    expected_pool[:, 2 * layer + 1] = ref_v.view(torch.uint8)
    expected_wide[:, :page_bytes] = ref_page.flatten(1)
    returned = qsa_paged_kv_store_fp8(*args, tpb)
    assert len(returned) == 3
    assert all(a is b for a, b in zip(returned, (k_cache, v_cache, index_page)))
    assert torch.equal(pool, expected_pool)
    assert torch.equal(wide, expected_wide)


@pytest.mark.cpu_only
def test_qsa_paged_kv_store_fp8_rejects_racing_rows_and_overlapping_caches() -> None:
    """Rows are written independently, so two rows that write one token of one page race, and
    so do the tokens of caches that share bytes, with each other or with an input, also when
    they are separate imports of one allocation. Rows the kernel skips may share a target and
    hold any value; a written row is finite. The kernel reads the stored bits of its inputs, so
    a lazily negated view gives it other values. It reads every tensor on the device of the
    launch."""
    tpb, head_dim, index_dim, pages = 16, 64, 128, 4
    pool = torch.zeros(pages, 2, 1, tpb, head_dim, dtype=torch.float8_e4m3fn)
    k_cache, v_cache = pool[:, 0], pool[:, 1]
    index_page = torch.zeros(pages, tpb, 1, index_dim + FP8_PAGE_SCALE_BYTES, dtype=torch.uint8)
    k = v = torch.zeros(3, 1, head_dim, dtype=DTYPE)
    requests = torch.tensor([0, 0, 1], dtype=torch.int32)
    positions = torch.tensor([3, 4, 20], dtype=torch.int64)
    table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)

    def check(
        caches=(k_cache, v_cache),
        rows=requests,
        where=positions,
        pages=table,
        index=index_page,
        keys=k,
    ):
        qsa_paged_kv_store_fp8.is_valid(keys, v, *caches, index, rows, where, pages, tpb)

    check()
    stored = torch.tensor([-3, -4, -20], dtype=torch.int64)
    with pytest.raises(AssertionError, match="no negated or conjugated view"):
        check(where=torch._neg_view(stored))
    with pytest.raises(AssertionError, match="one token of one page"):
        check(where=torch.tensor([3, 3, 20]))
    with pytest.raises(AssertionError, match="one token of one page"):
        check(pages=torch.tensor([[0, 1], [2, 0]], dtype=torch.int32))
    # Rows the kernel skips do not count: one without a request may repeat the target of another
    # row, and one whose page is free writes nothing.
    check(rows=torch.tensor([0, -1, 1], dtype=torch.int32), where=torch.tensor([3, 3, 20]))
    check(pages=torch.tensor([[0, 1], [2, -1]], dtype=torch.int32))
    with pytest.raises(AssertionError, match="do not overlap"):
        check(caches=(k_cache[:1].expand(pages, -1, -1, -1), v_cache))
    with pytest.raises(AssertionError, match="two caches"):
        check(caches=(k_cache, k_cache))
    # Two allocations pass, and so do the two planes of each page of one pool, as above. A view
    # one token further along makes V's first token K's second.
    check(caches=(k_cache.clone(), v_cache.clone()))
    backing = torch.zeros(pages, 1, tpb + 1, head_dim, dtype=torch.float8_e4m3fn)
    with pytest.raises(AssertionError, match="two caches"):
        check(caches=(backing[:, :, :tpb], backing[:, :, 1:]))
    # Index pages whose bytes reach into the K pages.
    width = index_dim + FP8_PAGE_SCALE_BYTES
    shared = torch.zeros(pages * tpb * width + 4096, dtype=torch.uint8)
    pages_over_k = shared[: pages * tpb * width].view(pages, tpb, 1, width)
    k_over_pages = shared[4096 : 4096 + pages * tpb * head_dim].view(torch.float8_e4m3fn)
    with pytest.raises(AssertionError, match="share no byte with K or V"):
        check(caches=(k_over_pages.view(pages, 1, tpb, head_dim), v_cache), index=pages_over_k)
    # K rows read from the bytes of the K pages.
    over = pool.view(torch.uint8).flatten()[: k.numel() * 2].view(torch.bfloat16).view(k.shape)
    with pytest.raises(AssertionError, match="share no byte with an input"):
        check(keys=over)
    # A written row is finite; a row the kernel skips may hold anything.
    nan = k.clone()
    nan[1, 0, 0] = float("nan")
    with pytest.raises(AssertionError, match="finite"):
        check(keys=nan)
    check(keys=nan, rows=torch.tensor([0, -1, 1], dtype=torch.int32))
    with pytest.raises(AssertionError, match="index pages do not overlap"):
        check(index=index_page[:1].expand(pages, -1, -1, -1))
    # Two DLPack imports have storages of their own. Imports of K and V a token apart share
    # bytes; imports of the two planes of a pool are K and V planes, from their data pointers.
    flat = pool.view(torch.uint8).flatten()
    k_import = torch.from_dlpack(flat[: pages * tpb * head_dim])
    v_import = torch.from_dlpack(flat[head_dim : head_dim + pages * tpb * head_dim])
    assert k_import.untyped_storage().data_ptr() != v_import.untyped_storage().data_ptr()
    shifted = [
        t.view(torch.float8_e4m3fn).view(pages, 1, tpb, head_dim) for t in (k_import, v_import)
    ]
    with pytest.raises(AssertionError, match="two caches"):
        check(caches=shifted)
    planes = tuple(
        torch.from_dlpack(c.view(torch.uint8)).view(torch.float8_e4m3fn) for c in (k_cache, v_cache)
    )
    assert planes[0].untyped_storage().data_ptr() != planes[1].untyped_storage().data_ptr()
    check(caches=planes)
    # Token rows half a row apart overlap, so two rows of one page write the same bytes.
    halves = torch.zeros(pages * tpb * head_dim, dtype=torch.float8_e4m3fn)
    overlapping = halves.as_strided(
        (pages, 1, tpb, head_dim), (tpb * head_dim, 0, head_dim // 2, 1)
    )
    with pytest.raises(AssertionError, match="dense token rows"):
        check(caches=(overlapping, v_cache))
    # A meta block table stands for one on another device than the caches.
    with pytest.raises(AssertionError, match="on one device"):
        check(pages=table.to("meta"))
