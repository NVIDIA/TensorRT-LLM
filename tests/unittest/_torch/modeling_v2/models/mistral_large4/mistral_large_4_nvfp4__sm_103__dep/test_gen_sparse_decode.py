# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sparse verification union, Batch row addressing and FP8 arena writes."""

import warnings
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse import offload as _sparse_offload
from tensorrt_llm._torch.attention.backends.sparse import offload_kernels
from tensorrt_llm._torch.attention.backends.sparse.offload import (
    SparseOffloadCacheMixin,
    SparseOffloadLayerDescriptor,
    SparseOffloadState,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.sparse_decode import (  # noqa: E501
    SparseDecode,
    SparseDecodeStep,
    _merge_selection,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ds_mla_rope_append import (
    ds_mla_rope_append,
    ds_mla_rope_append_arena,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.flash_mla_sparse_decode import (  # noqa: E501
    flash_mla_sparse_decode,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.sparse_layout import (
    plan_sparse_layout,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.flash_mla import get_mla_metadata
from tensorrt_llm.runtime.kv_cache_manager_v2 import BufferId, LayerGroupId, LayerId

_verify_followers = getattr(_sparse_offload, "_verify_followers", None)

_SM103 = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 103, reason="requires SM103"
)
_LIFECYCLE = pytest.mark.skipif(
    not hasattr(offload_kernels, "merge_verify_selections") or _verify_followers is None,
    reason="requires the multi-token sparse offload lifecycle runtime",
)


@_SM103
@_LIFECYCLE
@pytest.mark.parametrize("queries", [1, 4])
def test_union_inverse_and_unused_tail(queries: int) -> None:
    i32 = dict(device="cuda", dtype=torch.int32)
    topk = torch.tensor(
        [
            [[7, 1, -1], [7, 4, 1], [2, 4, 7], [1, 3, 6]],
            [[0, 2, 4], [2, 4, -1], [1, 3, 4], [1, 3, 2]],
        ],
        **i32,
    )[:, :queries]
    original = topk.clone()
    selected = torch.full((2, 12), 999, **i32)
    remap = torch.empty_like(topk)
    lengths = torch.tensor([8, 5], **i32)
    units = torch.empty_like(lengths)
    _merge_selection(topk, lengths, selected, units, remap)
    assert torch.equal(units, lengths)
    assert torch.equal(topk, original)
    for req in range(2):
        ordinals = original[req]
        valid = ordinals >= 0
        expected = ordinals[valid]
        assert torch.equal(selected[req][selected[req] >= 0].sort().values, expected.unique())
        assert torch.equal(selected[req][remap[req][valid].long()], expected)
    assert (selected[:, queries * 3 :] == -1).all()


class _BatchTables:
    """One nontrivial arena permutation and a sparse table reused by every member."""

    max_batch_size = 3
    _prefetch_sparse_followers = False
    _sparse_offload_topk = 2048
    sparse_layout = SimpleNamespace(groups=((68, 69, 70),))
    _sparse_offload_descriptors = {
        layer: SimpleNamespace(data_buffer_index=0) for layer in (68, 69, 70)
    }

    def __init__(self) -> None:
        self.reservations = []
        self.fetches = []
        self.payload = torch.zeros(3, device="cuda", dtype=torch.int32)

    def sparse_arena(self) -> tuple[torch.Tensor, dict[int, int]]:
        arena = torch.empty((288, 1, 1, 656), device="cuda", dtype=torch.uint8)
        return arena, {68: 32, 69: 64, 70: 0}

    def prepare_sparse_write_indices(self, state: SimpleNamespace, layer: int) -> torch.Tensor:
        self.reservations.append(layer)
        return state.write_indices[1]

    def fetch_sparse_indices(
        self,
        state: SimpleNamespace,
        layer: int,
        selected: torch.Tensor,
        request_indices: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        self.fetches.append(layer)
        self.payload[layer - 68].fill_(layer)
        output = state.fetched_indices[1]
        output.fill_(-1)
        if layer == 68:
            # History ordinal 3 is resident at leader slot 38 on each lease.
            for request, row in enumerate((2, 0)):
                output[row, 0].masked_fill_(selected[request] == 3, 96 * row + 38)
        return output


@_SM103
@_LIFECYCLE
def test_shared_selection_and_pending_positions() -> None:
    manager = _BatchTables()
    # Eager is the synchronous reference even when capture can prefetch.
    manager._prefetch_sparse_followers = True
    cache = SparseDecode(manager)
    i32 = dict(device="cuda", dtype=torch.int32)
    state = SimpleNamespace(
        prepared=True,
        batch=object(),
        layers=manager._sparse_offload_descriptors,
        active_request_count=torch.tensor([2], **i32),
        batch_rows=torch.tensor([2, 0, -1], **i32),
        history_lengths=torch.tensor([41, 0, 10], **i32),
        selected_history_units=torch.empty((3, 8192), **i32),
        write_indices={
            1: torch.tensor([list(range(i, i + 10)) for i in (48, 144, 240)], **i32).view(3, 1, 10)
        },
        fetched_indices={1: torch.empty((3, 1, 8192), **i32)},
        out_slots={layer: (0,) for layer in (68, 69, 70)},
        coverage=torch.ones(1, **i32),
    )
    positions = torch.tensor([14, 15, 16, 17, 41, 42, 43, 44, 0, 1, 2, 3], **i32)
    lengths = torch.tensor([18, 45, 4], **i32)
    topk = torch.full((12, 2056), -1, **i32)[:, :2048]
    topk[:, 0] = 3
    topk[:4, 1] = 10
    topk[:, 2] = positions
    step = SparseDecodeStep(cache, state, positions, lengths, topk)
    assert cache.storage.numel() == 3 * (3 * 8192 + 4 + 2)
    assert step.topk.stride() == (4 * 2056, 2056, 1)
    with pytest.raises(RuntimeError, match="before its selection owner"):
        step.prepare(69)
    for layer, offset in ((68, 0), (69, 32), (70, -32)):
        step.prepare(layer)
        slots = step.select(layer)
        if layer == 68:
            with pytest.raises(RuntimeError, match="previous member"):
                step.prepare(70)
        assert step.write_slots.tolist() == [244, 245, 246, 247, 48, 49, 50, 51] + [-1] * 4
        assert slots[:4, 0].tolist() == [230 + offset] * 4
        assert slots[:4, 1].tolist() == [240 + offset] * 4
        assert slots[4:8, 0].tolist() == [38 + offset] * 4
        assert (slots[4:8, 1] == -1).all()
        assert torch.equal(slots[:8, 2], step.write_slots[:8] + offset)
        assert (slots[8:] == -1).all() and (slots[:, 3:] == -1).all()
    assert manager.reservations == [68] and manager.fetches == [68, 69, 70]

    observed = torch.zeros_like(manager.payload)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = SparseDecodeStep(cache, state, positions, lengths, topk)
        for name in ("slots", "write_slots", "selected", "units", "request_indices", "remap"):
            assert getattr(replay, name).data_ptr() == getattr(step, name).data_ptr()
        for layer in (68, 69, 70):
            replay.prepare(layer)
            slots = replay.select(layer)
            replay.wait_for_fetch(layer)
            observed[layer - 68] = manager.payload[layer - 68] + slots[0, 2]
    # Both followers were submitted with the leader. Replay must use new
    # in-flight indices and join each payload before the simulated reader.
    assert manager.reservations == [68, 68]
    assert manager.fetches == [68, 69, 70] * 2
    assert set(cache.ready) == {69, 70}
    manager.payload.zero_()
    state.write_indices[1][2, 0].sub_(1)
    graph.replay()
    assert observed.tolist() == [68 + 243, 69 + 275, 70 + 211]


@_SM103
def test_arena_append_replay_preserves_padding() -> None:
    latent = torch.randn((4, 576), dtype=torch.bfloat16, device="cuda")
    query = torch.randn((4, 64, 576), dtype=torch.bfloat16, device="cuda")
    table = torch.zeros((32, 64), device="cuda")
    table[:, 32:] = 1  # A quarter turn is exact in bf16.
    pos = torch.tensor([9, 0, 3, 0, 5, 0, 7, 0], dtype=torch.int32, device="cuda")[::2]
    slots = torch.arange(4, dtype=torch.int32, device="cuda")
    arena = torch.full((16, 1, 1, 656), 211, dtype=torch.uint8, device="cuda")

    def append() -> None:
        ds_mla_rope_append_arena(latent, query, pos, table, slots, arena, True, 4)

    append()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        append()
    slots.copy_(torch.tensor([2, -1, 7, 12], device="cuda", dtype=torch.int32))
    arena.fill_(211)
    # The dense oracle addresses the packed rows by logical position.
    req = torch.zeros_like(pos)
    blocks = torch.arange(32, dtype=torch.int32, device="cuda").view(1, 32)
    pool, expected_query = ds_mla_rope_append.reference(
        latent, query, pos, table, req, blocks, arena, 0, True
    )
    expected = arena.clone()
    expected[6] = pool[9]
    expected[11] = pool[5]
    graph.replay()
    assert torch.equal(arena, expected)
    assert torch.equal(query, expected_query)


@_SM103
def test_grouped_attention_across_page_sizes() -> None:
    # With zero queries, each causal prefix returns the mean of its NoPE rows.
    # Poison the unused rows and cross a 32-token page boundary in the prefix.
    # Also verify all-(-1) padding rows with topk_length>0, s_q=1 and s_q=4,
    # and interleaved 32-token + 1-token pages inside a single captured CUDA graph.
    packed = torch.full((64, 656), 255, dtype=torch.uint8, device="cuda")
    selected = [3, 31, 32, 63]
    for i, slot in enumerate(selected):
        codes = torch.full((512,), 2 * i + 1, device="cuda", dtype=torch.float32)
        packed[slot, :512] = codes.to(torch.float8_e4m3fn).view(torch.uint8)
        packed[slot, 512:528].view(torch.float32).fill_(1)
        packed[slot, 528:].zero_()
    active_seqs = 16
    total_seqs = 20
    indices = torch.full((total_seqs, 4, 2048), -1, device="cuda", dtype=torch.int32)
    for q in range(4):
        indices[:active_seqs, q, : q + 1] = torch.tensor(selected[: q + 1], device="cuda")
    # Trailing sequences 16..19 have all-(-1) slots while topk_length remains > 0 (padding dummies).
    lengths_sq4 = torch.full((total_seqs,), 4, device="cuda", dtype=torch.int32)
    lengths_sq1 = torch.full((total_seqs * 4,), 4, device="cuda", dtype=torch.int32)
    query = torch.zeros((total_seqs * 4, 64, 576), device="cuda", dtype=torch.bfloat16)
    means = torch.arange(1, 5, device="cuda").repeat(active_seqs).view(-1, 1, 1).float()
    kv_32 = packed.view(-1, 32, 1, 656)
    kv_1 = packed.view(-1, 1, 1, 656)
    flat_indices = indices.view(total_seqs * 4, 2048)

    for s_q, lengths in ((1, lengths_sq1), (4, lengths_sq4)):
        for kv in (kv_32, kv_1):
            out = flash_mla_sparse_decode(
                query,
                kv,
                flat_indices,
                get_mla_metadata()[0],
                128**-0.5,
                None,
                topk_length=lengths,
                s_q=s_q,
            )
            assert torch.isfinite(out).all()
            torch.testing.assert_close(
                out[: active_seqs * 4].float(),
                means.expand_as(out[: active_seqs * 4]),
                atol=0,
                rtol=0.004,
            )
            assert (out[active_seqs * 4 :] == 0).all()

    # Interleaved 32-token and 1-token pages in one captured CUDA graph with distinct sched handles.
    sched_32 = get_mla_metadata()[0]
    sched_1 = get_mla_metadata()[0]
    out_32 = torch.empty((total_seqs * 4, 64, 512), device="cuda", dtype=torch.bfloat16)
    out_1 = torch.empty((total_seqs * 4, 64, 512), device="cuda", dtype=torch.bfloat16)

    def _run_interleaved() -> None:
        flash_mla_sparse_decode(
            query, kv_32, flat_indices, sched_32, 128**-0.5, out_32, topk_length=lengths_sq4, s_q=4
        )
        flash_mla_sparse_decode(
            query, kv_1, flat_indices, sched_1, 128**-0.5, out_1, topk_length=lengths_sq4, s_q=4
        )

    _run_interleaved()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run_interleaved()
    out_32.zero_()
    out_1.zero_()
    graph.replay()
    for out in (out_32, out_1):
        assert torch.isfinite(out).all()
        torch.testing.assert_close(
            out[: active_seqs * 4].float(),
            means.expand_as(out[: active_seqs * 4]),
            atol=0,
            rtol=0.004,
        )
        assert (out[active_seqs * 4 :] == 0).all()


@_SM103
def test_arena_append_and_step_stride_validation() -> None:
    """ds_mla_rope_append_arena and SparseDecodeStep reject invalid dtypes/shapes/strides."""
    latent = torch.randn((4, 576), dtype=torch.bfloat16, device="cuda")
    query = torch.randn((4, 64, 576), dtype=torch.bfloat16, device="cuda")
    table = torch.zeros((32, 64), dtype=torch.float32, device="cuda")
    pos = torch.arange(4, dtype=torch.int32, device="cuda")
    slots = torch.arange(4, dtype=torch.int32, device="cuda")
    arena = torch.zeros((16, 1, 1, 656), dtype=torch.uint8, device="cuda")

    with pytest.raises(ValueError, match="latent"):
        ds_mla_rope_append_arena(latent.float(), query, pos, table, slots, arena, True, 0)
    with pytest.raises(ValueError, match="latent rows must be contiguous"):
        ds_mla_rope_append_arena(
            torch.randn((4, 576 * 2), dtype=torch.bfloat16, device="cuda")[:, ::2],
            query,
            pos,
            table,
            slots,
            arena,
            True,
            0,
        )
    with pytest.raises(ValueError, match="pos"):
        ds_mla_rope_append_arena(latent, query, pos.cpu(), table, slots, arena, True, 0)
    with pytest.raises(ValueError, match="pos"):
        ds_mla_rope_append_arena(latent, query, pos[:1].expand(4), table, slots, arena, True, 0)
    with pytest.raises(ValueError, match="table"):
        ds_mla_rope_append_arena(latent, query, pos, table.bfloat16(), slots, arena, True, 0)
    with pytest.raises(ValueError, match="q"):
        ds_mla_rope_append_arena(
            latent,
            torch.randn((4, 64, 576 * 2), dtype=torch.bfloat16, device="cuda")[:, :, ::2],
            pos,
            table,
            slots,
            arena,
            True,
            0,
        )

    manager = _BatchTables()
    cache = SparseDecode(manager)
    i32 = dict(device="cuda", dtype=torch.int32)
    state = SimpleNamespace(
        prepared=True,
        batch=object(),
        layers=manager._sparse_offload_descriptors,
        active_request_count=torch.tensor([1], **i32),
        batch_rows=torch.tensor([0, -1, -1], **i32),
        history_lengths=torch.tensor([0, 0, 0], **i32),
        selected_history_units=torch.empty((3, 8192), **i32),
        write_indices={1: torch.zeros((3, 1, 10), **i32)},
        fetched_indices={1: torch.empty((3, 1, 8192), **i32)},
        out_slots={layer: (0,) for layer in (68, 69, 70)},
        coverage=torch.ones(1, **i32),
    )
    valid_pos = torch.arange(4, **i32)
    valid_lengths = torch.tensor([4], **i32)
    valid_topk = torch.full((4, 2048), -1, **i32)
    # Zero/broadcast strides on positions or topk must be rejected.
    with pytest.raises(ValueError, match="Incompatible ML4 sparse verify"):
        SparseDecodeStep(cache, state, valid_pos[:1].expand(4), valid_lengths, valid_topk)
    with pytest.raises(ValueError, match="Incompatible ML4 sparse verify"):
        SparseDecodeStep(cache, state, valid_pos, valid_lengths, valid_topk[:1].expand(4, 2048))
    with pytest.raises(ValueError, match="Incompatible ML4 sparse verify"):
        SparseDecodeStep(cache, state, valid_pos, valid_lengths, valid_topk[:, :1].expand(4, 2048))


@_SM103
@_LIFECYCLE
def test_multigroup_singleton_and_replay_without_prefetch() -> None:
    """Exercise multiple groups + singleton (as in depth=33) through eager and CUDA graph replay."""
    groups = ((29, 30), (31,), (32, 33, 34))
    order = tuple(layer for group in groups for layer in group)
    count = len(order)  # 6
    member_rows = 32
    lease_rows = count * member_rows  # 192
    max_batch_size = 3
    # Non-trivial reversed origin permutation across groups and singleton.
    origins = {layer: (count - 1 - idx) * member_rows for idx, layer in enumerate(order)}

    class _MultiGroupTables:
        _prefetch_sparse_followers = False
        _sparse_offload_topk = 2048
        sparse_layout = SimpleNamespace(groups=groups)
        _sparse_offload_descriptors = {
            layer: SimpleNamespace(data_buffer_index=0) for layer in order
        }

        def __init__(self) -> None:
            self.max_batch_size = max_batch_size
            self.reservations: list[int] = []
            self.fetches: list[int] = []

        def sparse_arena(self) -> tuple[torch.Tensor, dict[int, int]]:
            arena = torch.empty(
                (max_batch_size * lease_rows, 1, 1, 656), device="cuda", dtype=torch.uint8
            )
            return arena, dict(origins)

        def prepare_sparse_write_indices(self, state: SimpleNamespace, layer: int) -> torch.Tensor:
            self.reservations.append(layer)
            origin = origins[layer]
            out = state.write_indices[1]
            # Write each lease's in-flight span starting at origin + 16.
            base = torch.arange(10, device="cuda", dtype=torch.int32).view(1, 1, 10)
            leases = (
                torch.arange(max_batch_size, device="cuda", dtype=torch.int32).view(-1, 1, 1)
                * lease_rows
            )
            out.copy_(leases + origin + 16 + base)
            return out

        def fetch_sparse_indices(
            self,
            state: SimpleNamespace,
            layer: int,
            selected: torch.Tensor,
            request_indices: torch.Tensor,
            lengths: torch.Tensor,
        ) -> torch.Tensor:
            self.fetches.append(layer)
            output = state.fetched_indices[1]
            output.fill_(-1)
            origin = origins[layer]
            if layer in (29, 31, 32):
                # History ordinal 3 sits at offset 6 within the leader's member slice.
                for req, row in enumerate((2, 0)):
                    output[row, 0].masked_fill_(selected[req] == 3, lease_rows * row + origin + 6)
            return output

    manager = _MultiGroupTables()
    cache = SparseDecode(manager)
    assert cache.fetch_stream is None and cache.ready == {}
    assert cache.order == order
    assert cache.leaders == {29: 29, 30: 29, 31: 31, 32: 32, 33: 32, 34: 32}
    assert cache.followers == {29: (30,), 32: (33, 34)}

    i32 = dict(device="cuda", dtype=torch.int32)
    state = SimpleNamespace(
        prepared=True,
        batch=object(),
        layers=manager._sparse_offload_descriptors,
        active_request_count=torch.tensor([2], **i32),
        batch_rows=torch.tensor([2, 0, -1], **i32),
        history_lengths=torch.tensor([41, 0, 10], **i32),
        selected_history_units=torch.empty((max_batch_size, 8192), **i32),
        write_indices={1: torch.empty((max_batch_size, 1, 10), **i32)},
        fetched_indices={1: torch.empty((max_batch_size, 1, 8192), **i32)},
        out_slots={layer: (0,) for layer in order},
        coverage=torch.ones(1, **i32),
    )
    positions = torch.tensor([14, 15, 16, 17, 41, 42, 43, 44, 0, 1, 2, 3], **i32)
    lengths = torch.tensor([18, 45, 4], **i32)
    topk = torch.full((12, 2048), -1, **i32)
    topk[:, 0] = 3
    topk[:, 1] = positions

    step = SparseDecodeStep(cache, state, positions, lengths, topk)
    for layer in order:
        leader = cache.leaders[layer]
        step.prepare(layer)
        slots = step.select(layer)
        step.wait_for_fetch(layer)
        # Req 0 -> row 2 (history=10, pos=14..17 -> in-flight offset 4..7);
        # Req 1 -> row 0 (history=41, pos=41..44 -> offset 0..3).
        expected_w_req0 = [2 * lease_rows + origins[leader] + 16 + d for d in (4, 5, 6, 7)]
        expected_w_req1 = [0 * lease_rows + origins[leader] + 16 + d for d in (0, 1, 2, 3)]
        assert step.write_slots.tolist() == expected_w_req0 + expected_w_req1 + [-1] * 4
        assert slots[:4, 0].tolist() == [2 * lease_rows + origins[layer] + 6] * 4
        assert slots[4:8, 0].tolist() == [0 * lease_rows + origins[layer] + 6] * 4
        assert torch.equal(slots[:8, 1], step.write_slots[:8] + cache.offsets[layer])
        assert (slots[8:] == -1).all() and (slots[:, 2:] == -1).all()
    assert manager.reservations == [29, 31, 32]
    assert manager.fetches == list(order)

    # Capture and replay across all 3 groups (including singleton 31) with prefetch disabled.
    captured_hist = torch.empty((count,), **i32)
    captured_write = torch.empty((count,), **i32)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = SparseDecodeStep(cache, state, positions, lengths, topk)
        for idx, layer in enumerate(order):
            replay.prepare(layer)
            slots = replay.select(layer)
            replay.wait_for_fetch(layer)
            captured_hist[idx] = slots[0, 0]
            captured_write[idx] = replay.write_slots[0] + cache.offsets[layer]
    assert manager.reservations == [29, 31, 32] * 2
    assert manager.fetches == list(order) * 2
    captured_hist.zero_()
    captured_write.zero_()
    graph.replay()
    assert captured_hist.tolist() == [2 * lease_rows + origins[layer] + 6 for layer in order]
    assert captured_write.tolist() == [2 * lease_rows + origins[layer] + 20 for layer in order]


@_SM103
@_LIFECYCLE
@pytest.mark.parametrize("depth", [24, 33, 39, 45])
def test_multidepth_follower_prefetch_graph_equivalence_with_real_mixin(depth: int) -> None:
    """Verify CUDA-graph capture + multi-step replay equivalence for prefetch OFF vs ON.

    Exercises real ``SparseOffloadCacheMixin.fetch_sparse_indices`` (including
    ``state.expected_follower`` and ``state.resolve_stream`` enforcement) over
    full ML4 depth=24 (8 groups), depth=33 (12 groups, singleton 31), depth=39
    (15 groups, singletons 23/27/31), and depth=45 (18 groups, singletons
    19/23/27/31) layouts, proving:
    - eager execution stays synchronous on the compute stream even when prefetch=True;
    - capture properly forks and joins ``fetch_stream`` across all groups without
      ``cudaErrorStreamCaptureUnjoined``;
    - multi-step graph replays with mutated topk/write/host-copy inputs produce
      bit-exact arena contents and attention slot tables between prefetch=False and True.
    """
    sources = [35 if i > 35 and i % 4 == 3 else i for i in range(72)]
    indexers = [i <= 16 or i % 4 in (0, 3) for i in range(72)]
    layout = plan_sparse_layout(sources, indexers, depth=depth)
    order = layout.offloaded
    count = len(order)
    sel_owners = layout.selection_owners()
    member_rows = 32
    lease_rows = count * member_rows
    max_batch_size = 3
    # Non-trivial reversed origin permutation across all depth=24/33 layers.
    origins = {layer: (count - 1 - idx) * member_rows for idx, layer in enumerate(order)}
    layer_by_buf = {BufferId(LayerId(layer), Role.KEY): layer for layer in order}

    i32 = dict(device="cuda", dtype=torch.int32)
    step_tag = torch.tensor([101], **i32)

    class _FakeNativeBatch:
        def __init__(self, arena: torch.Tensor) -> None:
            self.max_batch_size = max_batch_size
            self.arena = arena
            self.resolve_streams: list[tuple[int, int]] = []
            self.fetch_streams: list[tuple[int, int]] = []
            self.miss_selection = torch.empty((max_batch_size, 8192), **i32)
            self._write_base = torch.arange(10, **i32).view(1, 1, 10)
            self._write_leases = torch.arange(max_batch_size, **i32).view(-1, 1, 1) * lease_rows
            self.fail_on_layer: int | None = None

        def sparse_out_slots(self, buffers: list[BufferId]) -> list[int]:
            return [0] * len(buffers)

        def prepare_sparse_write_indices(self, buffers, out, stream) -> None:
            assert torch.cuda.current_stream().cuda_stream == int(stream)
            layer = layer_by_buf[buffers[0]]
            origin = origins[layer]
            out.copy_(self._write_leases + origin + 16 + self._write_base)

        def resolve_sparse_selection(self, buffers, selected, stream, **kwargs) -> None:
            del kwargs
            assert torch.cuda.current_stream().cuda_stream == int(stream)
            layer = layer_by_buf[buffers[0]]
            self.resolve_streams.append((layer, int(stream)))
            # Persist the active group's resolved selection snapshot on GPU so a race
            # from the next group's resolve before follower fetches finish would corrupt it.
            self.miss_selection.copy_(selected)

        def fetch_resolved_pages(self, buffers, selected, out, stream) -> None:
            assert torch.cuda.current_stream().cuda_stream == int(stream)
            layer = layer_by_buf[buffers[0]]
            if self.fail_on_layer == layer:
                raise RuntimeError(f"injected follower failure on layer {layer}")
            self.fetch_streams.append((layer, int(stream)))
            origin = origins[layer]
            out.fill_(-1)
            # Copy per-layer payload into each active lease's fetched history cell (offset 6 for
            # ordinal 3, offset 7 for ordinal 5) using the live miss_selection and mutable step_tag,
            # and write arena slot indices.
            for row in (2, 0):
                cell3 = lease_rows * row + origin + 6
                cell5 = lease_rows * row + origin + 7
                has3 = (self.miss_selection[row] == 3).any().to(torch.int32)
                has5 = (self.miss_selection[row] == 5).any().to(torch.int32)
                self.arena[cell3, 0, 0, :4].view(torch.int32).copy_(
                    has3 * (step_tag * 1000 + layer * 10 + row)
                )
                self.arena[cell5, 0, 0, :4].view(torch.int32).copy_(
                    has5 * (step_tag * 1000 + layer * 10 + row + 500)
                )
                out[row, 0].masked_fill_(selected[row] == 3, cell3)
                out[row, 0].masked_fill_(selected[row] == 5, cell5)

        def fetch_sparse_pages(self, buffers, selected, out, stream, **kwargs) -> None:
            # Singleton layer (e.g. layer 31 at depth=33) uses fused resolve + fetch.
            self.resolve_sparse_selection(buffers, selected, stream, **kwargs)
            self.fetch_resolved_pages(buffers, selected, out, stream)

    class _MixinManager(SparseOffloadCacheMixin):
        _sparse_offload_topk = 2048

        def __init__(self, prefetch: bool) -> None:
            self._init_sparse_offload(enabled=True, topk=2048, verify_tokens=4, max_input_tokens=10)
            self.max_batch_size = max_batch_size
            self.sparse_layout = layout
            self._prefetch_sparse_followers = prefetch
            self._arena = torch.zeros(
                (max_batch_size * lease_rows, 1, 1, 656), device="cuda", dtype=torch.uint8
            )
            self._sparse_offload_descriptors = {
                layer: SparseOffloadLayerDescriptor(
                    buffer_ids=(BufferId(LayerId(layer), Role.KEY),),
                    arena_base_addresses=(int(self._arena.data_ptr()),),
                    arena_row_counts=(int(self._arena.shape[0]),),
                    data_buffer_index=0,
                    scale_buffer_index=None,
                    group_id=LayerGroupId(0),
                    unit_tokens=1,
                    selection_owner=sel_owners[layer],
                    selection_id=None if sel_owners[layer] is None else -(sel_owners[layer] + 1),
                )
                for layer in order
            }

        def sparse_arena(self) -> tuple[torch.Tensor, dict[int, int]]:
            return self._arena, dict(origins)

    def _run_mode(
        prefetch: bool,
    ) -> tuple[
        list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], _FakeNativeBatch, SparseDecode
    ]:
        mgr = _MixinManager(prefetch=prefetch)
        cache = SparseDecode(mgr)
        batch = _FakeNativeBatch(cache.arena)
        state = SparseOffloadState(
            layers=mgr._sparse_offload_descriptors,
            active_request_count=torch.tensor([2], **i32),
            batch_rows=torch.tensor([2, 0, -1], **i32),
            selected_history_units=torch.full((max_batch_size, 8192), -1, **i32),
            fetched_indices={1: torch.full((max_batch_size, 1, 8192), -1, **i32)},
            write_indices={1: torch.full((max_batch_size, 1, 10), -1, **i32)},
            scatter_start_positions=torch.zeros((max_batch_size,), **i32),
            coverage=torch.ones(1, **i32),
            batch=batch,
            history_lengths=torch.tensor([41, 0, 10], **i32),
            prepared=True,
            next_follower=_verify_followers(mgr._sparse_offload_descriptors),
        )
        positions = torch.tensor([14, 15, 16, 17, 41, 42, 43, 44, 0, 1, 2, 3], **i32)
        lengths = torch.tensor([18, 45, 4], **i32)
        topk = torch.full((12, 2048), -1, **i32)
        topk[:, 0] = 3
        topk[:, 1] = positions

        # Eager pass must always run synchronously on the current stream.
        step_tag.fill_(101)
        eager = SparseDecodeStep(cache, state, positions, lengths, topk)
        assert eager._prefetch is None
        eager_slots = []
        for layer in order:
            eager.prepare(layer)
            slots = eager.select(layer)
            eager.wait_for_fetch(layer)
            eager_slots.append(slots[:, :2].clone())
        assert state.expected_follower is None and state.resolve_stream is None
        eager_streams = {sid for _, sid in batch.fetch_streams}
        assert len(eager_streams) == 1

        # Capture full multi-group loop (including singleton layer 31 for depth=33).
        batch.resolve_streams.clear()
        batch.fetch_streams.clear()
        obs_hist_slots = torch.empty((count, 12), **i32)
        obs_write_slots = torch.empty((count, 12), **i32)
        obs_payload = torch.empty((count, 2), **i32)
        # Live non-copying int32 view of the first 4 bytes of every arena row (656 B stride = 164 int32).
        arena_i32 = cache.arena.view(torch.int32)[:, 0, 0, 0]
        # Warm up kernels/streams before graph capture.
        torch.cuda.synchronize()
        capture_stream = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            captured = SparseDecodeStep(cache, state, positions, lengths, topk)
            assert (captured._prefetch is not None) is prefetch
            for idx, layer in enumerate(order):
                captured.prepare(layer)
                slots = captured.select(layer)
                captured.wait_for_fetch(layer)
                obs_hist_slots[idx].copy_(slots[:, 0])
                obs_write_slots[idx].copy_(captured.write_slots + cache.offsets[layer])
                # Read fetched arena payload on the main stream immediately after wait_for_fetch
                # using device-side gather (capture-safe, zero host-device sync).
                obs_payload[idx, 0].copy_(arena_i32.index_select(0, slots[0:1, 0]).squeeze(0))
                obs_payload[idx, 1].copy_(arena_i32.index_select(0, slots[4:5, 0]).squeeze(0))
        assert state.expected_follower is None and state.resolve_stream is None

        # Verify stream placement during capture: followers use fetch_stream iff prefetch=True.
        main_capture_stream = batch.resolve_streams[0][1]
        follower_set = {f for members in cache.followers.values() for f in members}
        for layer, sid in batch.fetch_streams:
            if prefetch and layer in follower_set:
                assert sid == cache.fetch_stream.cuda_stream
                assert sid != main_capture_stream
            else:
                assert sid == main_capture_stream

        # Multi-step replays with mutated inputs (both step_tag and topk history ordinal)
        # and cleared arena prove replay determinism and zero stale scratch reuse.
        replay_hist = []
        replay_write = []
        replay_payload = []
        for tag, hist_ordinal in ((202, 3), (303, 3), (404, 5)):
            step_tag.fill_(tag)
            topk[:, 0].fill_(hist_ordinal)
            cache.arena.zero_()
            obs_hist_slots.zero_()
            obs_write_slots.zero_()
            obs_payload.zero_()
            graph.replay()
            torch.cuda.synchronize()
            replay_hist.append(obs_hist_slots.clone())
            replay_write.append(obs_write_slots.clone())
            replay_payload.append(obs_payload.clone())

        if prefetch:
            # Verify mid-group follower failure during capture restores state.resolve_stream
            # back to the main capture stream and joins fetch_stream cleanly before unwinding
            # (both on the first follower, where no ready event was recorded yet, and on a later
            # follower after an earlier follower already recorded its ready event).
            first_leader = next(iter(cache.followers))
            followers = cache.followers[first_leader]
            for fail_follower in (followers[0], followers[-1]):
                batch.fail_on_layer = fail_follower
                err_stream = torch.cuda.Stream()
                err_graph = torch.cuda.CUDAGraph()
                try:
                    with pytest.raises(
                        RuntimeError, match=f"injected follower failure on layer {fail_follower}"
                    ):
                        with torch.cuda.graph(err_graph, stream=err_stream):
                            err_step = SparseDecodeStep(cache, state, positions, lengths, topk)
                            for layer in order:
                                err_step.prepare(layer)
                                err_step.select(layer)
                                err_step.wait_for_fetch(layer)
                    assert state.expected_follower == fail_follower
                    assert state.resolve_stream == err_stream.cuda_stream
                finally:
                    batch.fail_on_layer = None
                    state.expected_follower = None
                    state.resolve_stream = None
                    torch.cuda.synchronize()
        return replay_hist, replay_write, replay_payload, batch, cache

    sync_hist, sync_write, sync_payload, _, sync_cache = _run_mode(prefetch=False)
    pref_hist, pref_write, pref_payload, _, pref_cache = _run_mode(prefetch=True)

    assert sync_cache.fetch_stream is None and sync_cache.ready == {}
    assert pref_cache.fetch_stream is not None
    expected_followers = {f for g in layout.groups if len(g) > 1 for f in g[1:]}
    assert set(pref_cache.ready) == expected_followers
    expected_singletons = {
        24: (),
        33: (31,),
        39: (23, 27, 31),
        45: (19, 23, 27, 31),
    }[depth]
    for singleton in expected_singletons:
        assert singleton not in pref_cache.ready
        assert singleton not in pref_cache.followers

    for step_idx, (tag, hist_ordinal) in enumerate(((202, 3), (303, 3), (404, 5))):
        assert torch.equal(pref_hist[step_idx], sync_hist[step_idx])
        assert torch.equal(pref_write[step_idx], sync_write[step_idx])
        assert torch.equal(pref_payload[step_idx], sync_payload[step_idx])
        expected_p = torch.tensor(
            [
                [
                    tag * 1000 + layer * 10 + 2 + (500 if hist_ordinal == 5 else 0),
                    tag * 1000 + layer * 10 + 0 + (500 if hist_ordinal == 5 else 0),
                ]
                for layer in order
            ],
            **i32,
        )
        assert torch.equal(pref_payload[step_idx], expected_p)


@_SM103
@_LIFECYCLE
def test_async_sparse_write_prepare_graph_equivalence_and_error_cleanup() -> None:
    """Verify async `prepare(..., async_on_fetch=True)` + `wait_for_write()` + `select()` +
    `wait_for_fetch()` inside CUDA graph capture produces bit-identical `write_slots`, `slots`,
    arena data, and FlashMLA attention outputs vs synchronous `prepare(async_on_fetch=False)`
    across consecutive groups (leader -> followers -> non-indexed leader -> next indexed leader)
    and joins `fetch_stream` cleanly on error."""
    # Multi-group layout modeled on depth=33:
    # - Group 0: (29, 30) where leader 29 has NO indexer (must stay synchronous)
    # - Group 1: (31,) singleton leader WITH indexer (async write on fetch_stream)
    # - Group 2: (32, 33, 34) leader 32 WITH indexer + followers 33, 34
    # - Group 3: (36, 37, 38) leader 36 WITH indexer + followers 37, 38
    groups = ((29, 30), (31,), (32, 33, 34), (36, 37, 38))
    order = tuple(layer for g in groups for layer in g)
    indexed_leaders = {31, 32, 36}
    sel_owners = {layer: (g[0] if len(g) > 1 else None) for g in groups for layer in g}
    count = len(order)
    member_rows = 32
    lease_rows = count * member_rows
    max_batch_size = 3
    origins = {layer: (count - 1 - idx) * member_rows for idx, layer in enumerate(order)}
    layer_by_buf = {BufferId(LayerId(layer), Role.KEY): layer for layer in order}

    i32 = dict(device="cuda", dtype=torch.int32)
    rope_table = torch.zeros((64, 64), device="cuda", dtype=torch.float32)
    rope_table[:, 32:] = 1.0
    gen = torch.Generator(device="cuda").manual_seed(1234)
    # Per-layer deterministic latent inputs and queries for FlashMLA verification.
    latents = {
        layer: torch.randn((12, 576), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.25
        for layer in order
    }
    queries = {
        layer: torch.randn((12, 64, 576), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.25
        for layer in order
    }

    class _FakeNativeBatch:
        def __init__(self, arena: torch.Tensor) -> None:
            self.max_batch_size = max_batch_size
            self.arena = arena
            self.write_streams: list[tuple[int, int]] = []
            self.resolve_streams: list[tuple[int, int]] = []
            self.fetch_streams: list[tuple[int, int]] = []
            self.miss_selection = torch.empty((max_batch_size, 8192), **i32)
            self._write_base = torch.arange(10, **i32).view(1, 1, 10)
            self._write_leases = torch.arange(max_batch_size, **i32).view(-1, 1, 1) * lease_rows
            self._hist_code = (
                torch.full((512,), 3, device="cuda", dtype=torch.float32)
                .to(torch.float8_e4m3fn)
                .view(torch.uint8)
            )
            self._hist_scale = torch.ones((4,), device="cuda", dtype=torch.float32).view(
                torch.uint8
            )
            self.fail_write_on_layer: int | None = None

        def sparse_out_slots(self, buffers: list[BufferId]) -> list[int]:
            return [0] * len(buffers)

        def prepare_sparse_write_indices(self, buffers, out, stream) -> None:
            assert torch.cuda.current_stream().cuda_stream == int(stream)
            layer = layer_by_buf[buffers[0]]
            if self.fail_write_on_layer == layer:
                raise RuntimeError(f"injected write failure on layer {layer}")
            self.write_streams.append((layer, int(stream)))
            origin = origins[layer]
            out.copy_(self._write_leases + origin + 16 + self._write_base)

        def resolve_sparse_selection(self, buffers, selected, stream, **kwargs) -> None:
            del kwargs
            assert torch.cuda.current_stream().cuda_stream == int(stream)
            layer = layer_by_buf[buffers[0]]
            self.resolve_streams.append((layer, int(stream)))
            self.miss_selection.copy_(selected)

        def fetch_resolved_pages(self, buffers, selected, out, stream) -> None:
            assert torch.cuda.current_stream().cuda_stream == int(stream)
            layer = layer_by_buf[buffers[0]]
            self.fetch_streams.append((layer, int(stream)))
            origin = origins[layer]
            out.fill_(-1)
            for row in (2, 0):
                cell = lease_rows * row + origin + 6
                self.arena[cell, 0, 0, :512].copy_(self._hist_code)
                self.arena[cell, 0, 0, 512:528].copy_(self._hist_scale)
                self.arena[cell, 0, 0, 528:].zero_()
                out[row, 0].masked_fill_(selected[row] == 3, cell)

        def fetch_sparse_pages(self, buffers, selected, out, stream, **kwargs) -> None:
            self.resolve_sparse_selection(buffers, selected, stream, **kwargs)
            self.fetch_resolved_pages(buffers, selected, out, stream)

    class _MixinManager(SparseOffloadCacheMixin):
        _sparse_offload_topk = 2048

        def __init__(self) -> None:
            self._init_sparse_offload(enabled=True, topk=2048, verify_tokens=4, max_input_tokens=10)
            self.max_batch_size = max_batch_size
            self.sparse_layout = SimpleNamespace(groups=groups)
            self._prefetch_sparse_followers = True
            self._arena = torch.zeros(
                (max_batch_size * lease_rows, 1, 1, 656), device="cuda", dtype=torch.uint8
            )
            self._sparse_offload_descriptors = {
                layer: SparseOffloadLayerDescriptor(
                    buffer_ids=(BufferId(LayerId(layer), Role.KEY),),
                    arena_base_addresses=(int(self._arena.data_ptr()),),
                    arena_row_counts=(int(self._arena.shape[0]),),
                    data_buffer_index=0,
                    scale_buffer_index=None,
                    group_id=LayerGroupId(0),
                    unit_tokens=1,
                    selection_owner=sel_owners[layer],
                    selection_id=None if sel_owners[layer] is None else -(sel_owners[layer] + 1),
                )
                for layer in order
            }

        def sparse_arena(self) -> tuple[torch.Tensor, dict[int, int]]:
            return self._arena, dict(origins)

    def _run_mode(use_async_write: bool):
        mgr = _MixinManager()
        cache = SparseDecode(mgr)
        assert cache.fetch_stream is not None
        assert cache.write_fork is not None and cache.write_ready is not None
        batch = _FakeNativeBatch(cache.arena)
        state = SparseOffloadState(
            layers=mgr._sparse_offload_descriptors,
            active_request_count=torch.tensor([2], **i32),
            batch_rows=torch.tensor([2, 0, -1], **i32),
            selected_history_units=torch.full((max_batch_size, 8192), -1, **i32),
            fetched_indices={1: torch.full((max_batch_size, 1, 8192), -1, **i32)},
            write_indices={1: torch.full((max_batch_size, 1, 10), -1, **i32)},
            scatter_start_positions=torch.zeros((max_batch_size,), **i32),
            coverage=torch.ones(1, **i32),
            batch=batch,
            history_lengths=torch.tensor([41, 0, 10], **i32),
            prepared=True,
            next_follower=_verify_followers(mgr._sparse_offload_descriptors),
        )
        positions = torch.tensor([14, 15, 16, 17, 41, 42, 43, 44, 0, 1, 2, 3], **i32)
        lengths = torch.tensor([18, 45, 4], **i32)
        topk = torch.full((12, 2048), -1, **i32)
        topk[:, 0] = 3
        topk[:, 1] = positions
        topk_len = torch.full((12,), 2, **i32)

        obs_write_slots = torch.empty((count, 12), **i32)
        obs_slots = torch.empty((count, 12, 4), **i32)
        obs_attn = torch.empty((count, 12, 64, 512), device="cuda", dtype=torch.bfloat16)

        side_stream = torch.cuda.Stream()
        latent_fork = torch.cuda.Event()
        latent_join = torch.cuda.Event()
        capture_stream = torch.cuda.Stream()

        # Eager warmup (async_on_fetch=True must stay synchronous when not capturing).
        warm_step = SparseDecodeStep(cache, state, positions, lengths, topk)
        assert warm_step._prefetch is None
        for idx, layer in enumerate(order):
            warm_step.prepare(layer, async_on_fetch=use_async_write and layer in indexed_leaders)
            assert warm_step._write_pending is False
            warm_step.wait_for_write(layer)
            ds_mla_rope_append_arena(
                latents[layer],
                None,
                warm_step.positions,
                rope_table,
                warm_step.write_slots,
                cache.arena,
                True,
                cache.offsets[layer],
            )
            slots = warm_step.select(layer)
            warm_step.wait_for_fetch(layer)
            flash_mla_sparse_decode(
                queries[layer],
                cache.arena,
                slots,
                warm_step.sched,
                128**-0.5,
                obs_attn[idx],
                topk_length=topk_len,
                s_q=1,
            )
        torch.cuda.synchronize()

        batch.write_streams.clear()
        batch.resolve_streams.clear()
        batch.fetch_streams.clear()
        cache.arena.zero_()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            step = SparseDecodeStep(cache, state, positions, lengths, topk)
            assert step._prefetch is cache.fetch_stream
            for idx, layer in enumerate(order):
                is_async = use_async_write and layer in indexed_leaders
                step.prepare(layer, async_on_fetch=is_async)
                assert step._write_pending is is_async
                # Mirror _run_parallel_in_capture exact Python execution order:
                #   1. latent_fork.record() on main
                #   2. select() runs on main (calls wait_for_write(consume=True) and _prefetch_followers)
                #   3. query() runs on side_stream (waits on latent_fork, then calls
                #      wait_for_write(layer) BEFORE ds_mla_rope_append_arena — even though
                #      select() already consumed _write_pending on main!)
                #   4. latent_join.record() on side_stream; latent_join.wait() on main
                latent_fork.record()
                slots = step.select(layer)
                assert step._write_pending is False
                assert step._write_ready_layer == (layer if is_async else None)
                with torch.cuda.stream(side_stream):
                    latent_fork.wait()
                    step.wait_for_write(layer)
                    ds_mla_rope_append_arena(
                        latents[layer],
                        None,
                        step.positions,
                        rope_table,
                        step.write_slots,
                        cache.arena,
                        True,
                        cache.offsets[layer],
                    )
                    latent_join.record()
                latent_join.wait()
                step.wait_for_fetch(layer)
                obs_write_slots[idx].copy_(step.write_slots + cache.offsets[layer])
                obs_slots[idx].copy_(slots[:, :4])
                flash_mla_sparse_decode(
                    queries[layer],
                    cache.arena,
                    slots,
                    step.sched,
                    128**-0.5,
                    obs_attn[idx],
                    topk_length=topk_len,
                    s_q=1,
                )

        # Verify stream placement during capture: indexed leaders run prepare_sparse_write_indices
        # on fetch_stream iff use_async_write=True; non-indexed leader 29 stays on main stream.
        main_sid = capture_stream.cuda_stream
        fetch_sid = cache.fetch_stream.cuda_stream
        assert dict(batch.write_streams)[29] == main_sid
        for leader in indexed_leaders:
            expected_sid = fetch_sid if use_async_write else main_sid
            assert dict(batch.write_streams)[leader] == expected_sid

        # Replay with cleared arena and verify deterministic output.
        cache.arena.zero_()
        obs_write_slots.zero_()
        obs_slots.zero_()
        obs_attn.zero_()
        graph.replay()
        torch.cuda.synchronize()
        out = (
            obs_write_slots.clone(),
            obs_slots.clone(),
            cache.arena.clone(),
            obs_attn.clone(),
        )

        if use_async_write:
            # Verify error-handling cleanup when prepare_sparse_write_indices raises on fetch_stream:
            # fetch_stream is joined onto main before unwinding so capture aborts cleanly without
            # cudaErrorStreamCaptureUnjoined and leaves step flags clean.
            batch.fail_write_on_layer = 31
            err_stream = torch.cuda.Stream()
            err_graph = torch.cuda.CUDAGraph()
            try:
                with pytest.raises(RuntimeError, match="injected write failure on layer 31"):
                    with torch.cuda.graph(err_graph, stream=err_stream):
                        err_step = SparseDecodeStep(cache, state, positions, lengths, topk)
                        err_step.prepare(29, async_on_fetch=False)
                        err_step.select(29)
                        err_step.wait_for_fetch(29)
                        err_step.prepare(30, async_on_fetch=False)
                        err_step.select(30)
                        err_step.wait_for_fetch(30)
                        err_step.prepare(31, async_on_fetch=True)
            finally:
                batch.fail_write_on_layer = None
                state.expected_follower = None
                state.resolve_stream = None
                torch.cuda.synchronize()
        return out

    sync_write, sync_slots, sync_arena, sync_attn = _run_mode(use_async_write=False)
    async_write, async_slots, async_arena, async_attn = _run_mode(use_async_write=True)

    assert torch.equal(async_write, sync_write)
    assert torch.equal(async_slots, sync_slots)
    assert torch.equal(async_arena, sync_arena)
    assert torch.equal(async_attn.view(torch.int16), sync_attn.view(torch.int16))


@_SM103
@_LIFECYCLE
@pytest.mark.parametrize("depth", [24, 33, 39])
@pytest.mark.parametrize("with_coverage", [False, True])
def test_fused_leader_remap_follower_shift_and_write_out_false(
    depth: int, with_coverage: bool
) -> None:
    """Verify write_out=False skips follower out-index mutation while copying identical pages,
    and verify fused leader remap + fused write_slots + lightweight follower offset-shift match
    unfused reference bit-for-bit across depth=24/33/39 ((29,30), (31,), 3-layer groups) and capture+replay."""
    from unittest.mock import patch

    sources = [35 if i > 35 and i % 4 == 3 else i for i in range(72)]
    indexers = [i <= 16 or i % 4 in (0, 3) for i in range(72)]
    layout = plan_sparse_layout(sources, indexers, depth=depth)
    order = layout.offloaded
    count = len(order)
    sel_owners = layout.selection_owners()
    member_rows = 64
    lease_rows = count * member_rows
    max_batch_size = 4
    origins = {layer: (count - 1 - idx) * member_rows for idx, layer in enumerate(order)}
    layer_by_buf = {BufferId(LayerId(layer), Role.KEY): layer for layer in order}
    followers_set = {f for g in layout.groups if len(g) > 1 for f in g[1:]}

    i32 = dict(device="cuda", dtype=torch.int32)
    step_tag = torch.tensor([707], **i32)

    class _WriteOutTrackingBatch:
        def __init__(self, arena: torch.Tensor) -> None:
            self.max_batch_size = max_batch_size
            self.arena = arena
            self.write_out_flags: list[tuple[int, bool]] = []
            self.miss_selection = torch.empty((max_batch_size, 8192), **i32)
            self._write_base = torch.arange(10, **i32).view(1, 1, 10)
            self._write_leases = torch.arange(max_batch_size, **i32).view(-1, 1, 1) * lease_rows

        def sparse_out_slots(self, buffers: list[BufferId]) -> list[int]:
            return [0] * len(buffers)

        def prepare_sparse_write_indices(self, buffers, out, stream) -> None:
            layer = layer_by_buf[buffers[0]]
            origin = origins[layer]
            out.copy_(self._write_leases + origin + 32 + self._write_base)

        def resolve_sparse_selection(self, buffers, selected, stream, **kwargs) -> None:
            del kwargs
            self.miss_selection.copy_(selected)

        def fetch_resolved_pages(
            self, buffers, selected, out, stream, write_out_indices: bool = True
        ) -> None:
            layer = layer_by_buf[buffers[0]]
            self.write_out_flags.append((layer, write_out_indices))
            origin = origins[layer]
            # Always perform the layer's history cell copies into its own arena slice.
            for row in (3, 1, 0):
                cell3 = lease_rows * row + origin + 6
                cell9 = lease_rows * row + origin + 11
                has3 = (self.miss_selection[row] == 3).any().to(torch.int32)
                has9 = (self.miss_selection[row] == 9).any().to(torch.int32)
                self.arena[cell3, 0, 0, :4].view(torch.int32).copy_(
                    has3 * (step_tag * 1000 + layer * 10 + row)
                )
                self.arena[cell9, 0, 0, :4].view(torch.int32).copy_(
                    has9 * (step_tag * 1000 + layer * 10 + row + 500)
                )
                if write_out_indices:
                    out[row, 0].fill_(-1)
                    out[row, 0].masked_fill_(selected[row] == 3, cell3)
                    out[row, 0].masked_fill_(selected[row] == 9, cell9)
            if write_out_indices:
                out[2, 0].fill_(-1)

        def fetch_sparse_pages(self, buffers, selected, out, stream, **kwargs) -> None:
            self.resolve_sparse_selection(buffers, selected, stream, **kwargs)
            self.fetch_resolved_pages(buffers, selected, out, stream, write_out_indices=True)

    class _MixinMgr(SparseOffloadCacheMixin):
        _sparse_offload_topk = 2048

        def __init__(self) -> None:
            self._init_sparse_offload(enabled=True, topk=2048, verify_tokens=4, max_input_tokens=10)
            self.max_batch_size = max_batch_size
            self.sparse_layout = layout
            self._prefetch_sparse_followers = True
            self._arena = torch.zeros(
                (max_batch_size * lease_rows, 1, 1, 656), device="cuda", dtype=torch.uint8
            )
            self._sparse_offload_descriptors = {
                layer: SparseOffloadLayerDescriptor(
                    buffer_ids=(BufferId(LayerId(layer), Role.KEY),),
                    arena_base_addresses=(int(self._arena.data_ptr()),),
                    arena_row_counts=(int(self._arena.shape[0]),),
                    data_buffer_index=0,
                    scale_buffer_index=None,
                    group_id=LayerGroupId(0),
                    unit_tokens=1,
                    selection_owner=sel_owners[layer],
                    selection_id=None if sel_owners[layer] is None else -(sel_owners[layer] + 1),
                )
                for layer in order
            }

        def sparse_arena(self) -> tuple[torch.Tensor, dict[int, int]]:
            return self._arena, dict(origins)

    # Mix of active (rows 3, 1, 0), padded (req 3), history hits (3, 9), in-flight (pos),
    # causal-masked (ordinal > pos), OOB (>= length), and -1 sentinels.
    positions = torch.tensor([14, 15, 16, 17, 41, 42, 43, 44, 20, 21, 22, 23, 0, 1, 2, 3], **i32)
    lengths = torch.tensor([18, 45, 24, 4], **i32)
    topk = torch.full((16, 2048), -1, **i32)
    topk[:, 0] = 3
    topk[:4, 1] = 9
    topk[:, 2] = positions
    topk[:4, 3] = 17  # causal-invalid for q=0,1,2 (17 > pos), valid for q=3
    topk[4:8, 3] = 45  # OOB (>= length)
    topk[8:12, 1] = 9

    def _run_pipeline(use_fused: bool):
        mgr = _MixinMgr()
        cache = SparseDecode(mgr)
        batch = _WriteOutTrackingBatch(cache.arena)
        state = SparseOffloadState(
            layers=mgr._sparse_offload_descriptors,
            active_request_count=torch.tensor([3], **i32),
            batch_rows=torch.tensor([3, 1, 0, -1], **i32),
            selected_history_units=torch.full((max_batch_size, 8192), -1, **i32),
            fetched_indices={1: torch.full((max_batch_size, 1, 8192), -1, **i32)},
            write_indices={1: torch.full((max_batch_size, 1, 10), -1, **i32)},
            scatter_start_positions=torch.zeros((max_batch_size,), **i32),
            coverage=torch.ones(1, **i32) if with_coverage else None,
            batch=batch,
            history_lengths=torch.tensor([20, 41, 0, 10], **i32),
            prepared=True,
            next_follower=_verify_followers(mgr._sparse_offload_descriptors),
        )

        # Reference unfused overrides for exact bit-for-bit comparison.
        def _ref_prepare_write(self_step, layer: int) -> None:
            writes = self_step.cache.manager.prepare_sparse_write_indices(self_step.state, layer)
            col = self_step.state.out_slots[layer][self_step.state.layers[layer].data_buffer_index]
            self_step._writes = writes[:, col, :]
            offload_kernels.gather_sparse_write_slots(
                self_step._writes,
                self_step.state.batch_rows[: self_step.topk.shape[0]],
                self_step.write_slots,
                q_len=self_step.topk.shape[1],
                positions=self_step.positions,
                history_lengths=self_step.state.history_lengths,
                unit_tokens=1,
            )
            self_step._member_slots(self_step.write_slots, layer, layer)

        def _ref_leader_remap(self_step, fetched_col: torch.Tensor, layer: int) -> None:
            offload_kernels.remap_verify_slots(
                fetched_col,
                self_step._writes,
                self_step.state.batch_rows[: self_step.topk.shape[0]],
                self_step.state.history_lengths,
                self_step.topk,
                self_step.remap,
                self_step.slots,
                unit_tokens=1,
            )
            self_step._member_slots(self_step.slots, layer, layer)

        def _ref_shift(self_step, source: int, member: int) -> None:
            self_step._member_slots(self_step.slots, source, member)

        from contextlib import ExitStack

        patches = []
        if not use_fused:
            patches.extend(
                [
                    patch.object(
                        offload_kernels,
                        "_can_use_native_merge_and_select_verify",
                        return_value=False,
                    ),
                    patch.object(SparseDecodeStep, "_prepare_write_slots", _ref_prepare_write),
                    patch.object(SparseDecodeStep, "_leader_remap_and_validate", _ref_leader_remap),
                    patch.object(SparseDecodeStep, "_shift_follower_slots", _ref_shift),
                ]
            )

        with ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            # Eager pass
            eager = SparseDecodeStep(cache, state, positions, lengths, topk)
            eager_slots = []
            eager_writes = []
            for layer in order:
                eager.prepare(layer)
                s = eager.select(layer)
                eager.wait_for_fetch(layer)
                eager_slots.append(s[:, :6].clone())
                eager_writes.append(eager.write_slots.clone())

            # Verify follower write_out=False skipped out mutation while preserving leader out.
            if use_fused:
                for layer, flag in batch.write_out_flags:
                    assert flag is (layer not in followers_set)
                # Check that the last group's leader fetched_indices survived follower fetches untouched.
                last_leader = layout.groups[-1][0]
                if last_leader in cache.followers:
                    col = state.out_slots[last_leader][0]
                    expected_cell = lease_rows * 3 + origins[last_leader] + 6
                    assert (state.fetched_indices[1][3, col] == expected_cell).any()

            # CUDA-graph capture + replay across all groups
            batch.write_out_flags.clear()
            obs_slots = torch.empty((count, 16, 6), **i32)
            obs_writes = torch.empty((count, 16), **i32)
            obs_payload = torch.empty((count, 3), **i32)
            arena_i32 = cache.arena.view(torch.int32)[:, 0, 0, 0]
            torch.cuda.synchronize()
            capture_stream = torch.cuda.Stream()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                cap = SparseDecodeStep(cache, state, positions, lengths, topk)
                for idx, layer in enumerate(order):
                    is_leader = layer == cache.leaders[layer]
                    cap.prepare(layer, async_on_fetch=is_leader and indexers[layer])
                    s = cap.select(layer)
                    cap.wait_for_fetch(layer)
                    obs_slots[idx].copy_(s[:, :6])
                    obs_writes[idx].copy_(cap.write_slots + cache.offsets[layer])
                    obs_payload[idx, 0].copy_(arena_i32.index_select(0, s[0:1, 0]).squeeze(0))
                    obs_payload[idx, 1].copy_(arena_i32.index_select(0, s[4:5, 0]).squeeze(0))
                    obs_payload[idx, 2].copy_(arena_i32.index_select(0, s[8:9, 0]).squeeze(0))

            if use_fused:
                for layer, flag in batch.write_out_flags:
                    assert flag is (layer not in followers_set)

            cache.arena.zero_()
            obs_slots.zero_()
            obs_writes.zero_()
            obs_payload.zero_()
            step_tag.fill_(808)
            graph.replay()
            torch.cuda.synchronize()
            return (
                torch.stack(eager_slots),
                torch.stack(eager_writes),
                obs_slots.clone(),
                obs_writes.clone(),
                obs_payload.clone(),
                cache.arena.clone(),
            )

    ref_es, ref_ew, ref_gs, ref_gw, ref_gp, ref_arena = _run_pipeline(use_fused=False)
    fus_es, fus_ew, fus_gs, fus_gw, fus_gp, fus_arena = _run_pipeline(use_fused=True)

    assert torch.equal(fus_es, ref_es)
    assert torch.equal(fus_ew, ref_ew)
    assert torch.equal(fus_gs, ref_gs)
    assert torch.equal(fus_gw, ref_gw)
    assert torch.equal(fus_gp, ref_gp)
    assert torch.equal(fus_arena, ref_arena)


@_SM103
@_LIFECYCLE
def test_native_batch_fetch_resolved_pages_write_out_false() -> None:
    """Verify real C++ Batch.fetch_resolved_pages(write_out_indices=False) copies identical
    KV cells into the arena while leaving `out` untouched (skipping dead sparseOutIndexKernel)."""
    import ctypes

    from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        AttentionLayerConfig,
        Batch,
        BatchDesc,
        BufferConfig,
        CudaStream,
        GpuCacheTierConfig,
        HostCacheTierConfig,
        KVCacheDesc,
        KVCacheManager,
        KVCacheManagerConfig,
        SparseCacheConfig,
    )

    tokens_per_block = 32
    token_bytes = 656
    page_bytes = tokens_per_block * token_bytes
    topk_w = 16
    layers = [
        AttentionLayerConfig(
            layer_id=LayerId(lid),
            buffers=[
                BufferConfig(role=Role.KEY, size=page_bytes, is_sparse=True),
                # StorageManager requires at least one non-sparse pool per pool group to size
                # device slots (mirrors ML4's dense Role.INDEX_KEY buffer on sparse layers).
                BufferConfig(role=Role.INDEX_KEY, size=tokens_per_block * 132, is_sparse=False),
            ],
            sparse_cache=SparseCacheConfig(
                num_selected_blocks=topk_w,
                max_cached_units=topk_w + 10,
                unit_tokens=1,
                selection_id=0,
                max_input_tokens=10,
            ),
        )
        for lid in (0, 1)
    ]
    cfg = KVCacheManagerConfig(
        tokens_per_block=tokens_per_block,
        cache_tiers=[
            GpuCacheTierConfig(quota=64 * 1024 * 1024),
            HostCacheTierConfig(quota=64 * 1024 * 1024),
        ],
        constraints=[BatchDesc(kv_caches=[KVCacheDesc(capacity=1024, history_length=0)] * 2)],
        layers=layers,
    )
    mgr = KVCacheManager(cfg)
    cache = None
    batch = None
    try:
        stream = CudaStream(torch.cuda.current_stream().cuda_stream)
        cache = mgr.create_kv_cache()
        assert cache.resume(stream)
        prompt_len = 64
        assert cache.resize(prompt_len + 4, prompt_len)

        # Populate distinct deterministic bytes in host pages for layer 0 and layer 1.
        group = mgr.get_layer_group_id(LayerId(0))
        pages = [int(p) for p in cache.get_base_page_indices(group)]
        for lid in (0, 1):
            base = int(mgr.get_mem_pool_base_address(LayerId(lid), Role.KEY))
            stride = int(mgr.get_page_stride(LayerId(lid), Role.KEY))
            scale = int(mgr.get_page_index_scale(LayerId(lid), Role.KEY))
            for p_idx, page in enumerate(pages[:2]):
                page_buf = bytearray(page_bytes)
                for tok in range(tokens_per_block):
                    val = (lid * 97 + p_idx * 31 + tok + 7) & 0xFF
                    start = tok * token_bytes
                    page_buf[start : start + token_bytes] = bytes([val]) * token_bytes
                raw = (ctypes.c_ubyte * page_bytes).from_buffer(page_buf)
                ctypes.memmove(base + page * scale * stride, raw, page_bytes)

        batch = Batch(
            mgr,
            stream,
            max_batch_size=2,
            max_blocks_per_seq=8,
            index_tables=mgr.sparse_index_table_specs(),
        )
        row = int(batch.add_kv_cache(cache))
        batch.publish()

        buf0 = [BufferId(LayerId(0), Role.KEY)]
        buf1 = [BufferId(LayerId(1), Role.KEY)]
        selected = torch.full((2, topk_w), -1, dtype=torch.int32, device="cuda")
        picked = (0, 3, 7, 15, 31, 32, 45, 63)
        selected[row, : len(picked)] = torch.tensor(picked, dtype=torch.int32, device="cuda")
        out0 = torch.full((2, 1, topk_w), -99, dtype=torch.int32, device="cuda")
        out1_skip = torch.full((2, 1, topk_w), -77, dtype=torch.int32, device="cuda")
        out1_full = torch.full((2, 1, topk_w), -88, dtype=torch.int32, device="cuda")

        # Resolve once on layer 0, fetch layer 0 (write_out=True), then fetch layer 1 (write_out=False).
        batch.resolve_sparse_selection(buf0, selected, stream=stream)
        batch.fetch_resolved_pages(buf0, selected, out0, stream=stream, write_out_indices=True)
        batch.fetch_resolved_pages(
            buf1, selected, out1_skip, stream=stream, write_out_indices=False
        )
        torch.cuda.synchronize()

        # out1_skip must remain completely untouched (-77 sentinel) while out0 has valid arena slots.
        assert (out1_skip == -77).all()
        assert (out0[row, 0, : len(picked)] >= 0).all()
        assert (out0[row, 0, len(picked) :] == -1).all()

        # Resolve exact layer-1 arena indices via write_out_indices=True.
        arena_base = int(batch.get_sparse_cache_base_address(LayerId(1), Role.KEY))
        batch.fetch_resolved_pages(buf1, selected, out1_full, stream=stream, write_out_indices=True)
        torch.cuda.synchronize()
        assert (out1_full[row, 0, : len(picked)] >= 0).all()
        max_slot = int(out1_full[row, 0, : len(picked)].max().item()) + 1
        arena_rows = convert_to_torch_tensor(
            TensorWrapper(arena_base, torch.uint8, (max_slot, token_bytes))
        )

        # Zero every layer-1 target cell, invoke write_out_indices=False alone (no write_out_indices=True),
        # and prove all 8 cells refill byte-for-byte from layer-1 host pages while out1_skip stays -77.
        for k_idx in range(len(picked)):
            arena_rows[int(out1_full[row, 0, k_idx].item())].zero_()
        out1_skip.fill_(-77)
        batch.fetch_resolved_pages(
            buf1, selected, out1_skip, stream=stream, write_out_indices=False
        )
        torch.cuda.synchronize()
        assert (out1_skip == -77).all()
        for k_idx, tok_ord in enumerate(picked):
            slot = int(out1_full[row, 0, k_idx].item())
            p_idx, tok = divmod(tok_ord, tokens_per_block)
            expected_val = (1 * 97 + p_idx * 31 + tok + 7) & 0xFF
            assert (arena_rows[slot] == expected_val).all()
    finally:
        if cache is not None:
            if batch is not None and batch.row_of(cache) is not None:
                batch.remove_kv_cache(cache)
            cache.close()
        del batch
        mgr.shutdown()


@_SM103
@_LIFECYCLE
@pytest.mark.post_merge
def test_sm103_sparse_decode_metadata_latency_microbench(record_property) -> None:
    """Microbenchmark: fused vs baseline sparse-decode metadata path at B=16, 24, 32."""
    q_len, topk_w = 4, 2048
    width = q_len * topk_w
    if not offload_kernels._can_use_native_merge_and_select_verify(width, torch.device("cuda")):
        pytest.skip("Native fused merge+select kernel not built")

    i32 = dict(device="cuda", dtype=torch.int32)
    num_groups = 8  # depth=24 (8 leaders + 16 followers)
    member_rows = 12320
    lease_rows = 24 * member_rows
    summary_lines = [
        "[SM103 Sparse-Decode Metadata Microbenchmark (depth=24, 8 groups, us/step)]",
        f"{'B':>4} | {'baseline_us':>11} {'fused_us':>10} {'saved_us':>10} {'speedup':>8}",
    ]
    print(f"\n{summary_lines[0]}")
    print(summary_lines[1])

    for batch in (16, 24, 32):
        gen = torch.Generator().manual_seed(900 + batch)
        rows = batch * q_len
        topk = torch.randint(
            0, 65536, (batch, q_len, topk_w), generator=gen, dtype=torch.int32
        ).cuda()
        shared = torch.randint(0, 4096, (1, 1, 1024), generator=gen, dtype=torch.int32).cuda()
        topk[:, :, :1024] = shared
        lengths = torch.full((batch,), 65540, **i32)
        history = torch.full((batch,), 65536, **i32)
        positions = (
            torch.arange(q_len, **i32).unsqueeze(0).expand(batch, q_len).reshape(-1) + 65536
        ).contiguous()
        batch_rows = torch.randperm(batch, generator=gen, dtype=torch.int32).cuda()
        active = torch.tensor([batch], **i32)
        req_idx = torch.arange(batch, **i32)

        sel_hist = torch.full((batch, width), -1, **i32)
        scratch_sel = torch.full((batch, width), -1, **i32)
        units = torch.empty((batch,), **i32)
        remap = torch.empty((batch, q_len, topk_w), **i32)
        fetched = (
            torch.arange(batch, **i32).view(-1, 1) * lease_rows
            + torch.randint(0, member_rows, (batch, width), generator=gen, dtype=torch.int32).cuda()
        )
        writes = torch.arange(batch, **i32).view(-1, 1) * lease_rows + torch.arange(10, **i32).view(
            1, -1
        )
        slots = torch.empty((rows, topk_w), **i32)
        write_slots = torch.empty((rows,), **i32)

        class _BenchMgr:
            max_batch_size = batch
            _prefetch_sparse_followers = False
            _sparse_offload_topk = topk_w
            sparse_layout = SimpleNamespace(
                groups=tuple((36 + 4 * g, 37 + 4 * g, 38 + 4 * g) for g in range(num_groups))
            )
            _sparse_offload_descriptors = {
                layer: SimpleNamespace(data_buffer_index=0)
                for g in range(num_groups)
                for layer in (36 + 4 * g, 37 + 4 * g, 38 + 4 * g)
            }

            def sparse_arena(self):
                # Minimal 1-byte-per-row logical shape is not needed; use viewless empty geometry via origins.
                arena = torch.empty((batch * lease_rows, 1, 1, 1), device="cuda", dtype=torch.uint8)
                origins = {
                    layer: idx * member_rows
                    for idx, layer in enumerate(
                        layer_id for grp in self.sparse_layout.groups for layer_id in grp
                    )
                }
                return arena, origins

            def prepare_sparse_write_indices(self, state, layer):
                return state.write_indices[1]

            def fetch_sparse_indices(
                self, state, layer, selected, request_indices, lengths_in, **kw
            ):
                return state.fetched_indices[1]

        mgr = _BenchMgr()
        cache = SparseDecode(mgr)
        state = SimpleNamespace(
            prepared=True,
            batch=object(),
            layers=mgr._sparse_offload_descriptors,
            active_request_count=active,
            batch_rows=batch_rows,
            history_lengths=history,
            selected_history_units=sel_hist,
            write_indices={1: writes.unsqueeze(1).contiguous()},
            fetched_indices={1: fetched.unsqueeze(1).contiguous()},
            out_slots={layer_id: (0,) for layer_id in mgr._sparse_offload_descriptors},
            coverage=None,
        )
        step = SparseDecodeStep(cache, state, positions, lengths, topk.view(rows, topk_w))
        step._writes = writes
        leader = cache.order[0]
        f1, f2 = cache.order[1], cache.order[2]

        def _run_fused_group() -> None:
            offload_kernels.merge_and_select_verify_history(
                step.topk,
                lengths,
                batch_rows,
                active,
                history,
                sel_hist,
                units,
                remap,
                unit_tokens=1,
            )
            step._prepare_write_slots(leader)
            step._leader_remap_and_validate(fetched, leader)
            step._shift_follower_slots(leader, f1)
            step._shift_follower_slots(f1, f2)

        def _run_baseline_group() -> None:
            offload_kernels.merge_verify_selections(
                step.topk, lengths, scratch_sel, units, remap, unit_tokens=1
            )
            offload_kernels.select_sparse_history_units(
                scratch_sel, req_idx, batch_rows, active, units, history, sel_hist, unit_tokens=1
            )
            offload_kernels.gather_sparse_write_slots(
                writes,
                batch_rows,
                write_slots,
                q_len=q_len,
                positions=positions,
                history_lengths=history,
            )
            step._member_slots(write_slots, leader, leader)
            offload_kernels.remap_verify_slots(
                fetched, writes, batch_rows, history, step.topk, remap, slots, unit_tokens=1
            )
            step._member_slots(slots, leader, leader)
            step._member_slots(slots, leader, f1)
            step._member_slots(slots, f1, f2)

        iters = 30
        for _ in range(5):
            _run_fused_group()
            _run_baseline_group()
        torch.cuda.synchronize()

        s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s0.record()
        for _ in range(iters):
            for _g in range(num_groups):
                _run_fused_group()
        e0.record()

        s1, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s1.record()
        for _ in range(iters):
            for _g in range(num_groups):
                _run_baseline_group()
        e1.record()
        torch.cuda.synchronize()

        fused_us = (s0.elapsed_time(e0) * 1000.0) / iters
        base_us = (s1.elapsed_time(e1) * 1000.0) / iters
        row_str = (
            f"{batch:>4} | {base_us:>9.1f}us {fused_us:>8.1f}us "
            f"{base_us - fused_us:>+8.1f}us {base_us / max(fused_us, 1e-3):>7.2f}x"
        )
        summary_lines.append(row_str)
        print(row_str)
        del cache, mgr, state
        torch.cuda.empty_cache()

    summary_str = "\n".join(summary_lines)
    record_property("sm103_sparse_decode_metadata_microbench", summary_str)
    warnings.warn(summary_str, UserWarning)
