# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contract and SM107 GPU parity tests for fused sparse decode metadata kernels."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse import offload as offload_mod
from tensorrt_llm._torch.attention.backends.sparse import offload_kernels as offload_kernels_mod
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.cache.sparse_meta_fused import (  # noqa: E501
    fused_remap_verify_slots_group,
    fused_select_sparse_history_units,
)

_IS_SM107 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)
_HAS_SPARSE_OFFLOAD_RUNTIME = (
    hasattr(offload_mod, "SparseOffloadLayerDescriptor")
    and hasattr(offload_mod, "build_offload_layer_plan")
    and hasattr(offload_kernels_mod, "remap_verify_slots")
    and hasattr(offload_kernels_mod, "offset_sparse_slots_inplace")
    and hasattr(offload_kernels_mod, "select_sparse_history_units")
)
_requires_sparse_runtime = pytest.mark.skipif(
    not _HAS_SPARSE_OFFLOAD_RUNTIME,
    reason="requires sparse KV offload runtime helpers",
)
_requires_sm107_sparse = pytest.mark.skipif(
    not _IS_SM107 or not _HAS_SPARSE_OFFLOAD_RUNTIME,
    reason="requires VR200/SM107 and sparse KV offload runtime helpers",
)


@pytest.mark.cpu_only
def test_sparse_meta_op_wrapper_contracts() -> None:
    """Both sparse metadata ops expose stateless OpWrapper contracts (ARCHS, CELLS, reference, is_valid)."""
    assert fused_remap_verify_slots_group.ARCHS
    assert fused_select_sparse_history_units.ARCHS
    assert len(fused_remap_verify_slots_group.CELLS) >= 1
    assert len(fused_select_sparse_history_units.CELLS) >= 1

    num_rows, batch, q_len, topk, max_inf = 4, 2, 4, 16, 4
    fetched = torch.arange(num_rows * q_len * topk, dtype=torch.int32).view(num_rows, q_len * topk)
    in_flight = torch.full((num_rows, max_inf), 9000, dtype=torch.int32)
    batch_rows = torch.tensor([1, -1], dtype=torch.int32)
    history_lengths = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
    topk_indices = torch.full((batch, q_len, topk), -1, dtype=torch.int32)
    topk_indices[0, 0, 0] = 5
    topk_indices[0, 0, 1] = 20
    remap = torch.zeros((batch, q_len, topk), dtype=torch.int32)
    out_group = torch.full((2, batch * q_len, topk), -99, dtype=torch.int32)
    ref_out = torch.full_like(out_group, -99)
    offsets = (0, 1000)

    fused_remap_verify_slots_group.is_valid(
        fetched,
        in_flight,
        batch_rows,
        history_lengths,
        topk_indices,
        remap,
        out_group,
        offsets,
        unit_tokens=1,
    )
    fused_remap_verify_slots_group(
        fetched,
        in_flight,
        batch_rows,
        history_lengths,
        topk_indices,
        remap,
        out_group,
        offsets,
        unit_tokens=1,
    )
    ref_out = fused_remap_verify_slots_group.reference(
        fetched,
        in_flight,
        batch_rows,
        history_lengths,
        topk_indices,
        remap,
        ref_out,
        offsets,
        unit_tokens=1,
    )
    assert torch.equal(out_group, ref_out)

    with pytest.raises(ValueError, match="out_group_slots shape"):
        fused_remap_verify_slots_group.is_valid(
            fetched,
            in_flight,
            batch_rows,
            history_lengths,
            topk_indices,
            remap,
            out_group,
            (0, 1, 2, 3),
            unit_tokens=1,
        )

    sel_topk = torch.tensor([[0, 5, 99, -1]], dtype=torch.int32)
    req_idx = torch.tensor([0], dtype=torch.int32)
    sel_rows = torch.tensor([1, -1], dtype=torch.int32)
    active = torch.tensor([1], dtype=torch.int32)
    ulens = torch.tensor([10], dtype=torch.int32)
    hlens = torch.tensor([10, 8], dtype=torch.int32)
    sel_out = torch.zeros((2, 4), dtype=torch.int32)
    sel_ref = torch.zeros_like(sel_out)
    fused_select_sparse_history_units.is_valid(
        sel_topk, req_idx, sel_rows, active, ulens, hlens, sel_out, unit_tokens=1
    )
    fused_select_sparse_history_units(
        sel_topk, req_idx, sel_rows, active, ulens, hlens, sel_out, unit_tokens=1
    )
    sel_ref = fused_select_sparse_history_units.reference(
        sel_topk, req_idx, sel_rows, active, ulens, hlens, sel_ref, unit_tokens=1
    )
    assert torch.equal(sel_out, sel_ref)
    with pytest.raises(ValueError, match="unit_tokens"):
        fused_select_sparse_history_units.is_valid(
            sel_topk, req_idx, sel_rows, active, ulens, hlens, sel_out, unit_tokens=0
        )


@pytest.mark.cpu_only
@_requires_sparse_runtime
@pytest.mark.parametrize("group_size", [1, 2, 3])
def test_fused_remap_verify_slots_group_cpu_parity(group_size: int) -> None:
    """CPU reference of fused_remap_verify_slots_group matches sequential remap and offset."""
    torch.manual_seed(42 + group_size)
    num_rows, batch, q_len, topk, max_inf = 6, 4, 4, 32, 8
    fetched = torch.randint(0, 10000, (num_rows, q_len * topk), dtype=torch.int32)
    fetched[0, ::7] = -1
    in_flight = torch.randint(10000, 12000, (num_rows, max_inf), dtype=torch.int32)
    in_flight[2, 3] = -1
    batch_rows = torch.tensor([3, 0, -1, 5], dtype=torch.int32)
    history_lengths = torch.tensor([100, 200, 50, 150, 0, 80], dtype=torch.int32)

    topk_indices = torch.randint(-2, 160, (batch, q_len, topk), dtype=torch.int32)
    topk_indices[0, 1, 0] = 150
    topk_indices[0, 1, 1] = 157
    topk_indices[0, 1, 2] = 158
    topk_indices[1, 0, 0] = -1
    remap = torch.randint(-1, q_len * topk, (batch, q_len, topk), dtype=torch.int32)
    remap[0, 1, :3] = torch.tensor([0, 1, 2], dtype=torch.int32)

    offsets = (0, 12320, 24640)[:group_size]
    out_group = torch.full((group_size, batch * q_len, topk), -999, dtype=torch.int32)
    fused_remap_verify_slots_group(
        fetched,
        in_flight,
        batch_rows,
        history_lengths,
        topk_indices,
        remap,
        out_group,
        offsets,
        unit_tokens=1,
    )

    ref_owner = torch.empty((batch * q_len, topk), dtype=torch.int32)
    offload_kernels_mod.remap_verify_slots(
        fetched,
        in_flight,
        batch_rows,
        history_lengths,
        topk_indices,
        remap,
        ref_owner,
        unit_tokens=1,
    )
    assert torch.equal(out_group[0], ref_owner)
    running = ref_owner.clone()
    prev_off = 0
    for g_idx in range(1, group_size):
        offload_kernels_mod.offset_sparse_slots_inplace(running, offsets[g_idx] - prev_off)
        prev_off = offsets[g_idx]
        assert torch.equal(out_group[g_idx], running)


@pytest.mark.cpu_only
def test_fused_select_sparse_history_units_cpu_parity() -> None:
    """CPU reference of fused_select_sparse_history_units masks active rows and clears inactive ones."""
    torch.manual_seed(123)
    num_rows, num_queries, topk = 8, 5, 32
    topk_indices = torch.randint(-2, 120, (num_queries, topk), dtype=torch.int32)
    request_indices = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32)
    batch_rows = torch.tensor([6, 2, 0, -1, -1, -1, -1, -1], dtype=torch.int32)
    active_count = torch.tensor([3], dtype=torch.int32)
    unit_lengths = torch.tensor([90, 60, 110, 50, 50], dtype=torch.int32)
    history_lengths = torch.tensor([100, 50, 80, 70, 90, 40, 75, 200], dtype=torch.int32)

    out = torch.full((num_rows, topk), 555, dtype=torch.int32)
    fused_select_sparse_history_units(
        topk_indices,
        request_indices,
        batch_rows,
        active_count,
        unit_lengths,
        history_lengths,
        out,
        unit_tokens=1,
    )
    for inactive_row in (1, 3, 4, 5, 7):
        assert torch.all(out[inactive_row] == -1)
    for q, row, ulen in ((0, 6, 90), (1, 2, 60), (2, 0, 110)):
        limit = min(ulen, int(history_lengths[row].item()))
        expected = torch.where(
            (topk_indices[q] >= 0) & (topk_indices[q] < limit), topk_indices[q], -1
        )
        assert torch.equal(out[row], expected)


@pytest.mark.cpu_only
@_requires_sparse_runtime
def test_group_offsets_match_build_offload_layer_plan() -> None:
    """Owner group offsets match plan.offset_from_owner across G=1,2,3 shared-indexer groups."""
    descs = {}
    specs = {
        17: (17, 0),
        18: (18, 12320),
        19: (18, 24640),
        20: (18, 36960),
        21: (21, 49280),
        22: (21, 61600),
    }
    for layer_idx, (owner, slot_off) in specs.items():
        descs[layer_idx] = offload_mod.SparseOffloadLayerDescriptor(
            buffer_ids=(SimpleNamespace(layer_id=layer_idx, role=0),),
            arena_base_addresses=(0x100000,),
            arena_row_counts=(1_000_000,),
            data_buffer_index=0,
            scale_buffer_index=None,
            group_id=0,
            unit_tokens=1,
            selection_owner=owner if layer_idx != 17 else None,
            arena_slot_offset=slot_off,
        )
    plan, max_g = offload_mod.build_offload_layer_plan(descs)
    assert max_g == 3
    group_offsets = {
        layer_idx: (0, *(plan[f].offset_from_owner for f in p.prefetch_followers))
        for layer_idx, p in plan.items()
        if p.is_group_owner
    }
    assert group_offsets[17] == (0,)
    assert group_offsets[18] == (0, 12320, 24640)
    assert group_offsets[21] == (0, 12320)


@_requires_sm107_sparse
@pytest.mark.parametrize("group_size", [1, 2, 3])
@pytest.mark.parametrize("batch", [1, 16, 32, 64])
def test_gpu_fused_remap_verify_slots_group_bitwise_parity(group_size: int, batch: int) -> None:
    """Bitwise parity of fused_remap_verify_slots_group vs remap_verify_slots + offset."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(1000 + group_size * 100 + batch)
    num_rows = 64
    q_len = 4
    topk = 2048
    max_inf = 8
    width = q_len * topk

    fetched = torch.randint(
        0, 500_000, (num_rows, width), dtype=torch.int32, device=dev, generator=g
    )
    hole_mask = torch.rand((num_rows, width), device=dev, generator=g) < 0.05
    fetched = torch.where(hole_mask, torch.tensor(-1, dtype=torch.int32, device=dev), fetched)

    in_flight = torch.randint(
        500_000, 600_000, (num_rows, max_inf), dtype=torch.int32, device=dev, generator=g
    )
    in_flight[:, -1] = -1

    perm = torch.randperm(num_rows, dtype=torch.int32, device=dev, generator=g)
    batch_rows = torch.full((batch,), -1, dtype=torch.int32, device=dev)
    live = max(1, (batch * 3) // 4)
    batch_rows[:live] = perm[:live]

    history_lengths = torch.randint(
        2048, 32768, (num_rows,), dtype=torch.int32, device=dev, generator=g
    )
    topk_indices = torch.randint(
        -100, 33000, (batch, q_len, topk), dtype=torch.int32, device=dev, generator=g
    )
    for b_idx in range(min(live, 4)):
        r = int(batch_rows[b_idx].item())
        h_u = int(history_lengths[r].item())
        topk_indices[b_idx, :, :max_inf] = torch.arange(
            h_u, h_u + max_inf, dtype=torch.int32, device=dev
        )
        topk_indices[b_idx, :, max_inf] = h_u + max_inf + 2
        topk_indices[b_idx, :, max_inf + 1] = -1

    remap = torch.randint(
        -1, width, (batch, q_len, topk), dtype=torch.int32, device=dev, generator=g
    )
    for b_idx in range(min(live, 4)):
        remap[b_idx, :, : max_inf + 1] = torch.arange(max_inf + 1, dtype=torch.int32, device=dev)

    offsets = (0, 12320, 24640)[:group_size]
    out_group = torch.full((group_size, batch * q_len, topk), -777, dtype=torch.int32, device=dev)
    fused_remap_verify_slots_group(
        fetched,
        in_flight,
        batch_rows,
        history_lengths,
        topk_indices,
        remap,
        out_group,
        offsets,
        unit_tokens=1,
    )

    ref_owner = torch.empty((batch * q_len, topk), dtype=torch.int32, device=dev)
    offload_kernels_mod.remap_verify_slots(
        fetched,
        in_flight,
        batch_rows,
        history_lengths,
        topk_indices,
        remap,
        ref_owner,
        unit_tokens=1,
    )
    assert torch.equal(out_group[0], ref_owner)
    running = ref_owner.clone()
    prev_off = 0
    for g_idx in range(1, group_size):
        offload_kernels_mod.offset_sparse_slots_inplace(running, offsets[g_idx] - prev_off)
        prev_off = offsets[g_idx]
        assert torch.equal(out_group[g_idx], running)


@_requires_sm107_sparse
@pytest.mark.parametrize("num_queries,active", [(64, 64), (64, 41), (32, 19), (16, 0), (1, 1)])
def test_gpu_fused_select_sparse_history_units_bitwise_parity(
    num_queries: int, active: int
) -> None:
    """Bitwise parity of fused_select_sparse_history_units vs select_sparse_history_units."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(2000 + num_queries * 10 + active)
    num_rows = 64
    topk = 8192

    topk_indices = torch.randint(
        -50, 20000, (num_queries, topk), dtype=torch.int32, device=dev, generator=g
    )
    request_indices = torch.arange(num_queries, dtype=torch.int32, device=dev)
    perm = torch.randperm(num_rows, dtype=torch.int32, device=dev, generator=g)
    batch_rows = torch.full((num_rows,), -1, dtype=torch.int32, device=dev)
    if active > 0:
        batch_rows[:active] = perm[:active]
    active_count = torch.tensor([active], dtype=torch.int32, device=dev)
    unit_lengths = torch.randint(
        100, 18000, (num_queries,), dtype=torch.int32, device=dev, generator=g
    )
    history_lengths = torch.randint(
        100, 18000, (num_rows,), dtype=torch.int32, device=dev, generator=g
    )

    out_ref = torch.full((num_rows, topk), 12345, dtype=torch.int32, device=dev)
    out_fused = torch.full((num_rows, topk), 54321, dtype=torch.int32, device=dev)

    offload_kernels_mod.select_sparse_history_units(
        topk_indices,
        request_indices,
        batch_rows,
        active_count,
        unit_lengths,
        history_lengths,
        out_ref,
        unit_tokens=1,
    )
    fused_select_sparse_history_units(
        topk_indices,
        request_indices,
        batch_rows,
        active_count,
        unit_lengths,
        history_lengths,
        out_fused,
        unit_tokens=1,
    )
    assert torch.equal(out_fused, out_ref)
