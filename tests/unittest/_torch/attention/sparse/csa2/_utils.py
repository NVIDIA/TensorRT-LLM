# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent CSA2 test fixtures and mathematical references."""

import gc
import os
import subprocess
from collections.abc import Callable, Sequence
from collections.abc import Mapping as TypingMapping
from copy import copy
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import CSA2Indexer
from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
from tensorrt_llm._torch.attention.backends.sparse.csa2.params import (
    CSA2ForwardState,
    CSA2Layout,
    CSA2Mode,
    SwaCacheFormat,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import (
    INDEX_PAGE_BYTES,
    INDEX_PAGE_ROWS,
    gather_rows,
    pack_index_queries_split,
    pack_rows,
    row_bytes,
    store_index_rows,
    store_rows,
    write_packed_index_rows,
)
from tensorrt_llm.mapping import Mapping


def _assert_allocation_free(run: Callable[[], object]) -> None:
    """Assert that ``run`` makes no CUDA allocation, not even one it frees again.

    The allocator's cumulative allocation counts only grow, so another tensor's release cannot
    move them, while a temporary allocation does. The cyclic collector, whose finalizers could
    run inside ``run``, runs first and stays off while it is measured.
    """
    counters = ("allocation.all.allocated", "allocated_bytes.all.allocated")
    gc.collect()
    collecting = gc.isenabled()
    gc.disable()
    try:
        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()
        run()
        torch.cuda.synchronize()
        after = torch.cuda.memory_stats()
    finally:
        if collecting:
            gc.enable()
    assert {key: after[key] for key in counters} == {key: before[key] for key in counters}


def _index_pages(rows: int, device="cpu") -> torch.Tensor:
    """Zeroed native page-footer index pages holding at least ``rows`` slots."""
    pages = (max(rows, 1) + INDEX_PAGE_ROWS - 1) // INDEX_PAGE_ROWS
    return torch.zeros(pages * INDEX_PAGE_BYTES, dtype=torch.uint8, device=device).view(
        pages, INDEX_PAGE_ROWS, 1, INDEX_PAGE_BYTES // INDEX_PAGE_ROWS
    )


def _test_pools(swa, main, index, *, swa_cache_format: SwaCacheFormat = "swa"):
    """Synthetic byte pools for pure prediction tests; lifecycle has real-manager tests."""

    def write_global(owner, slots, values, keys, main_transform=None, index_transform=None):
        store_rows(main[owner], slots, values, "main", main_transform)
        store_index_rows(index[owner], slots, keys, index_transform)

    def write_layer_rows(
        layer,
        slots,
        values,
        transform=None,
        *,
        global_rows=None,
        index_q=None,
        release_after_wait=False,
    ):
        store_rows(swa[layer], slots, values, swa_cache_format, transform)
        if global_rows is not None:
            write_global(*global_rows)
        return None if index_q is None else pack_index_queries_split(index_q)

    return SimpleNamespace(
        swa_cache_format=swa_cache_format,
        write_layer_rows=write_layer_rows,
        get_swa_buffer=lambda layer: swa[layer],
        get_main_buffer=lambda owner: main[owner],
        get_index_pages=lambda owner: index[owner],
        write_swa=lambda layer, slots, values, transform=None: store_rows(
            swa[layer], slots, values, swa_cache_format, transform
        ),
        write_global=write_global,
        indexers={},
    )


def _assert_fp8_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Bound per-query FP8 pointwise error at the reference scale and relative L2 error."""
    assert actual.shape == expected.shape, f"Shape mismatch: {actual.shape} != {expected.shape}"
    assert actual.dtype == expected.dtype, f"Dtype mismatch: {actual.dtype} != {expected.dtype}"
    assert actual.device == expected.device, (
        f"Device mismatch: {actual.device} != {expected.device}"
    )
    actual_fp32, expected_fp32 = actual.float(), expected.float()
    assert torch.isfinite(actual_fp32).all(), "FP8 output must be finite"
    assert torch.isfinite(expected_fp32).all(), "FP8 reference must be finite"
    actual_rows, expected_rows = actual_fp32.flatten(1), expected_fp32.flatten(1)
    reference_scale = expected_rows.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
    error = actual_rows - expected_rows
    error_norm = error.norm(dim=1)
    reference_norm = expected_rows.norm(dim=1)
    relative_l2 = torch.where(
        reference_norm == 0,
        torch.where(error_norm == 0, 0.0, torch.inf),
        error_norm / reference_norm,
    )
    diagnostic = (
        f"max_abs={error.abs().max().item()}, "
        f"per_query_reference_scale={reference_scale.flatten().tolist()}, "
        f"per_query_relative_l2={relative_l2.tolist()}; "
        "normalized_atol=0.12, rtol=0.04, relative_l2_limit=0.05"
    )
    torch.testing.assert_close(
        actual_rows / reference_scale,
        expected_rows / reference_scale,
        atol=0.12,
        rtol=0.04,
        msg=lambda message: f"FP8 pointwise error: {message}\n{diagnostic}",
    )
    zero_reference = (expected_rows == 0).all(dim=1)
    assert (~zero_reference | (actual_rows == 0).all(dim=1)).all(), (
        f"FP8 zero-reference queries must remain exactly zero: {diagnostic}"
    )
    assert (error_norm <= 0.05 * reference_norm).all(), (
        f"FP8 per-query L2 error exceeds 0.05: {diagnostic}"
    )


def _attention_reference(q, kv, valid, sink):
    scores = torch.einsum("qhd,qkd->qhk", q.float(), kv.float()) * q.shape[-1] ** -0.5
    scores.masked_fill_(~valid[:, None, :], -torch.inf)
    scores = torch.cat((scores, sink[None, :, None].expand(q.shape[0], -1, -1)), -1)
    return torch.einsum("qhk,qkd->qhd", scores.softmax(-1)[..., :-1], kv.float()).to(q.dtype)


def _plan_indexer(metadata):
    """Build the indexer plans prepare uploads, for metadata assembled field by field."""
    metadata._prepare_indexer_plans(lambda key, value: torch.from_numpy(value).to("cuda"))


def _page_metadata(table, requests, page_size, max_positions):
    # Exercise device-independent metadata transforms without allocating native
    # compute buffers. Constructor/lifecycle coverage uses real V2 managers.
    meta = object.__new__(CSA2TrtllmMetadata)
    meta.csa2_global_page_tables = {0: table}
    meta.csa2_token_requests = requests
    meta.csa2_global_page_sizes = {0: page_size}
    meta.csa2_global_max_positions = {0: max_positions}
    meta.csa2_kv_sources = {0: 0}
    meta.reset_routing()
    return meta


def _model_metadata(
    layout,
    manager,
    swa_reads,
    swa_writes,
    table,
    requests,
    page_size,
    max_positions,
    visible,
    main_writes,
):
    meta = _page_metadata(table, requests, page_size, max_positions)
    manager.layout = layout
    meta.kv_cache_manager = manager
    meta.csa2_swa_indices = {i: swa_reads for i in range(len(layout.compress_ratios))}
    meta.csa2_swa_write_slots = {i: swa_writes for i in range(len(layout.compress_ratios))}
    meta.csa2_visible_lengths = {i: visible for i in range(len(layout.compress_ratios))}
    meta.csa2_kv_sources = {
        i: layout.layer(i).kv_source for i in range(len(layout.compress_ratios))
    }
    meta.csa2_main_write_slots = {0: main_writes}
    # These prediction fixtures allow arbitrary visibility per query. Treat
    # each row as a context chunk; real packed request phases are tested with
    # the manager-backed runtime metadata.
    meta.csa2_request_query_ranges = tuple((i, i + 1) for i in range(len(requests)))
    meta.csa2_request_start_positions = tuple(
        max_positions * layout.compress_ratios[0] - 1 for _ in requests
    )
    meta.csa2_num_context_requests = len(requests)
    meta.mapping = None
    meta.is_cuda_graph = False
    return meta


def _run_indexer(layout, layer_idx, state):
    meta = state.metadata
    manager = meta.kv_cache_manager
    layer = layout.layer(layer_idx)
    meta.enter_layer(layer)
    manager.write_swa(
        layer_idx, meta.csa2_swa_write_slots[layer_idx], state.swa_kv, state.swa_transform
    )
    if layer.mode == CSA2Mode.FULL:
        manager.write_global(
            layer.kv_source,
            meta.csa2_main_write_slots[layer.kv_source],
            state.main_kv,
            state.index_k,
            state.main_transform,
            state.index_transform,
        )
    if layer.mode == CSA2Mode.REUSE:
        if layer.index_source not in meta.csa2_indices:
            raise ValueError("CSA2 index source did not run")
        return meta.csa2_indices[layer.index_source]
    if not torch.cuda.is_current_stream_capturing():
        _plan_indexer(meta)
    if layer_idx not in manager.indexers:
        manager.indexers[layer_idx] = CSA2Indexer(
            layout, layer_idx, state.index_q.shape[1], state.index_q.shape[-1]
        )
    return manager.indexers[layer_idx](state, 0, state.swa_kv.shape[0])


def _prediction_reference(layout, layer, q, swa, sink, meta, **kwargs):
    state = CSA2ForwardState(metadata=meta, swa_kv=swa, **kwargs)
    logical = _run_indexer(layout, layer, state)
    manager = meta.kv_cache_manager
    swa_slots = meta.csa2_swa_indices[layer]
    kv = gather_rows(
        manager.get_swa_buffer(layer), swa_slots, q.shape[-1], manager.swa_cache_format
    )
    valid = swa_slots >= 0
    slots = meta.global_slot_tile(layer, 0, q.shape[0], logical)
    kv = torch.cat(
        (
            kv,
            gather_rows(
                manager.get_main_buffer(layout.layer(layer).kv_source), slots, q.shape[-1], "main"
            ),
        ),
        dim=1,
    )
    valid = torch.cat((valid, slots >= 0), dim=1)
    return _attention_reference(q, kv, valid, sink)


def _selection_state(queries, keys, visible, topk=3):
    width = keys.shape[0]
    device = "cuda"
    layout = CSA2Layout(
        (1, 1),
        (0,),
        (0, 1),
        0,
        candidate_topk_blocks=1,
        candidate_block_size=8,
        index_topk=topk,
        window_size=1,
    )
    manager = _test_pools(
        {
            i: torch.zeros(max(queries, 1), row_bytes(128, "swa"), dtype=torch.uint8, device=device)
            for i in range(2)
        },
        {0: torch.zeros(max(width, 1), row_bytes(128, "main"), dtype=torch.uint8, device=device)},
        {0: _index_pages(width, device)},
    )
    meta = _model_metadata(
        layout,
        manager,
        torch.arange(queries, device=device)[:, None],
        torch.arange(queries, device=device),
        torch.arange(width, device=device)[None, :],
        torch.zeros(queries, dtype=torch.int64, device=device),
        1,
        width,
        visible.to(device),
        torch.arange(width, device=device),
    )
    state = CSA2ForwardState(
        metadata=meta,
        swa_kv=torch.zeros(queries, 128, dtype=torch.bfloat16, device=device),
        index_q=torch.ones(queries, 32, 128, dtype=torch.bfloat16, device=device),
        index_weights=torch.full((queries, 32), 1 / 32, device=device),
        main_kv=torch.zeros(width, 128, dtype=torch.bfloat16, device=device),
        index_k=keys.to(device),
    )
    return layout, state


def _run_modes(device, graph_replay=False):
    layout = CSA2Layout(
        (1, 1, 1),
        (0,),
        (0, 2),
        0,
        candidate_topk_blocks=2,
        candidate_block_size=8,
        index_topk=1,
        window_size=1,
    )
    dim = 128
    cache = _test_pools(
        {
            i: torch.zeros(1, row_bytes(dim, "swa"), dtype=torch.uint8, device=device)
            for i in range(3)
        },
        {0: torch.zeros(2, row_bytes(dim, "main"), dtype=torch.uint8, device=device)},
        {0: _index_pages(2, device)},
    )
    base = _model_metadata(
        layout,
        cache,
        torch.tensor([[0]], device=device),
        torch.tensor([0], device=device),
        torch.tensor([[0, 1]], device=device),
        torch.tensor([0], device=device),
        1,
        2,
        torch.tensor([2], device=device),
        torch.tensor([0, 1], device=device),
    )
    q = torch.zeros(1, 1, dim, dtype=torch.bfloat16, device=device)
    swa = torch.full((1, dim), 3.0, dtype=torch.bfloat16, device=device)
    main = torch.stack(
        (torch.full((dim,), 3.0, device=device), torch.full((dim,), 6.0, device=device))
    ).bfloat16()
    key = torch.stack((torch.ones(dim, device=device), -torch.ones(dim, device=device))).bfloat16()
    iq = torch.ones(1, 32, dim, dtype=torch.bfloat16, device=device)
    weights = torch.full((1, 32), 1 / 32, dtype=torch.bfloat16, device=device)
    sink = torch.zeros(1, device=device)

    def run(captured=False):
        meta = copy(base)
        # As in model graph warmup, warm and capture calls mark the graph.
        meta.is_cuda_graph = captured
        meta.reset_routing()
        outputs = []
        for i in range(3):
            kwargs = dict(index_q=iq if i == 0 else -iq, index_weights=weights) if i != 1 else {}
            if i == 0:
                kwargs.update(main_kv=main, index_k=key)
            outputs.append(_prediction_reference(layout, i, q, swa * (i + 1), sink, meta, **kwargs))
        return outputs, meta

    if not graph_replay:
        outputs, routing = run()
        return outputs, routing, cache, base
    # Captured layers read the plans prepare uploaded before capture.
    base.is_cuda_graph = True
    _plan_indexer(base)
    base.is_cuda_graph = False
    for _ in range(3):
        run(captured=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs, routing = run(captured=True)
    for sign, visible, reverse in (
        (1.0, 2, False),
        (-1.0, 2, True),
        (1.0, 1, False),
    ):
        iq.fill_(sign)
        base.csa2_visible_lengths[0].fill_(visible)
        page_slots = base.csa2_global_page_tables[0]
        page_slots.copy_(torch.tensor([[1, 0] if reverse else [0, 1]], device=device))
        graph.replay()
        actual = [o.clone() for o in outputs]
        actual_indices = routing.csa2_indices[0].clone()
        expected, expected_routing = run()
        for a, e in zip(actual, expected):
            torch.testing.assert_close(a, e, atol=0, rtol=0)
        torch.testing.assert_close(actual_indices, expected_routing.csa2_indices[0], atol=0, rtol=0)
    if graph_replay:
        for request_id in (-1, 1, 0):
            base.csa2_token_requests.fill_(request_id)
            base.csa2_global_page_tables[0][0, 1] = -1
            graph.replay()
            actual = [o.clone() for o in outputs]
            expected, _ = run()
            for a, e in zip(actual, expected):
                torch.testing.assert_close(a, e, atol=0, rtol=0)
    return outputs, routing, cache, base


WINDOW = 128


class _FakeManager:
    enable_swa_scratch_reuse: bool
    has_private_swa_suffix: Mock
    indexer_peer_offload = False

    def __init__(self, enable_block_reuse: bool):
        self.enable_block_reuse = enable_block_reuse
        self.layout = SimpleNamespace(window_size=WINDOW)


class _FakeMapping:
    def __init__(self, enable_attention_dp: bool):
        self.enable_attention_dp = enable_attention_dp


class _FakeKvParams:
    def __init__(self, num_cached):
        self.num_cached_tokens_per_seq = list(num_cached)


class _FakeMetadata:
    """The attributes ``plan_decoder_replay`` reads, plus the SWA floors and slot resolution.

    A real ``CSA2TrtllmMetadata`` needs a KV cache manager, pools
    and a device; the planner is pure host arithmetic over these fields, so
    standing them up here keeps this a CPU test and keeps the refusals -- which
    are the part worth pinning -- independent of cache-manager plumbing.

    ``prepare()`` is modelled too, because the boundary's correctness depends on
    what it clears; see the method.
    """

    reset_routing = CSA2TrtllmMetadata.reset_routing

    def __init__(
        self,
        seq_lens,
        num_contexts,
        num_cached=None,
        *,
        captured=False,
        attention_dp=False,
        swa_reuse=False,
    ):
        self.seq_lens = torch.tensor(seq_lens, dtype=torch.int32)
        self.seq_lens_cuda = self.seq_lens
        self.num_contexts = num_contexts
        self.num_seqs = len(seq_lens)
        self.num_tokens = int(sum(seq_lens))
        self.is_cuda_graph = captured
        self.mapping = _FakeMapping(attention_dp)
        self.kv_cache_manager = _FakeManager(swa_reuse)
        self.kv_cache_params = _FakeKvParams(num_cached or [0] * len(seq_lens))
        self.csa2_candidates = {}
        self.csa2_candidate_blocks = {}
        self.csa2_candidate_counts = {}
        self.csa2_indices = {}
        self._csa2_last_layer = None
        self.prepare_calls = 0
        self.prompt_lens = list(seq_lens)
        self.kv_lens_cuda = self.seq_lens + torch.tensor(
            self.kv_cache_params.num_cached_tokens_per_seq
        )
        self.csa2_token_requests = torch.repeat_interleave(
            torch.arange(self.num_seqs), self.seq_lens
        )
        self.csa2_replay_start_positions = torch.zeros(self.num_seqs, dtype=torch.int64)
        self._csa2_swa_resolved = False

    def prepare(self):
        """Only the part of ``prepare()`` the boundary has to survive.

        The real one rebuilds every device index buffer; what matters to
        ``enter_decoder_replay`` is the tail of it (``metadata.py:753-755``), which
        drops all three cross-layer handoffs. Modelling just that keeps the
        boundary testable on CPU and keeps the test honest about *why* the
        reinstatement exists.
        """
        self.prepare_calls += 1
        self.csa2_indices.clear()
        self.csa2_candidates.clear()
        self.csa2_candidate_blocks.clear()
        self.csa2_candidate_counts.clear()
        self.csa2_token_requests = torch.repeat_interleave(
            torch.arange(self.num_seqs), self.seq_lens
        )
        self.csa2_positions = torch.cat(
            [
                torch.arange(start, start + length)
                for start, length in zip(
                    self.kv_cache_params.num_cached_tokens_per_seq, self.seq_lens.tolist()
                )
            ]
        )
        self.csa2_replay_start_positions = torch.zeros(self.num_seqs, dtype=torch.int64)
        self._csa2_swa_read_floors = None
        self._csa2_swa_resolved = False

    def _ensure_swa_slots(self):
        """Identity-page model of the forward-time SWA resolution, honouring replay floors."""
        if self._csa2_swa_resolved:
            return
        self._csa2_swa_resolved = True
        floor = self.csa2_replay_start_positions[self.csa2_token_requests]
        read_floors = getattr(self, "_csa2_swa_read_floors", None)
        read_floor = floor if read_floors is None else read_floors[self.csa2_token_requests]
        logical = self.csa2_positions[:, None] - WINDOW + 1 + torch.arange(WINDOW)
        slots = torch.where((logical >= floor[:, None]) & (logical >= 0), logical, -1)
        self.csa2_swa_indices = {0: slots.masked_fill(logical < read_floor[:, None], -1)}
        self.csa2_swa_write_slots = {0: slots[:, -1]}
        self.csa2_visible_lengths = {0: self.csa2_positions + 1}

    def on_update_kv_lens(self):
        self._csa2_swa_resolved = False
        lengths = self.seq_lens.tolist()
        starts = self.kv_lens_cuda[: self.num_seqs] - self.seq_lens
        self.csa2_positions = torch.cat(
            [torch.arange(s, s + n) for s, n in zip(starts.tolist(), lengths)]
        )


# Paged decode batches of a candidate source and its consumer: requests, 128-position pages each.
_DECODE_REQUESTS = 20
_DECODE_PAGES = 192


class _PagedIndexOwner:
    """The source's GLOBAL index rows in native 64-row pages, one 128-position page per entry."""

    tokens_per_block = 128

    def __init__(self, layout, rows, draft):
        self.layout = layout
        self.max_total_draft_tokens = draft
        pages = -(-rows.shape[0] // 64)
        storage = torch.zeros(pages * 64 * 68, dtype=torch.uint8, device=rows.device)
        write_packed_index_rows(storage, torch.arange(rows.shape[0], device=rows.device), rows)
        self.pages = storage.view(pages, 64, 1, 68)

    def get_index_pages(self, layer):
        return self.pages

    def batch_page_table_key(self, spec):
        return spec

    def index_pages_per_global_page(self, layer):
        return self.tokens_per_block // 64


def _paged_decode_batch(next_n, starts, width=_DECODE_PAGES * _PagedIndexOwner.tokens_per_block):
    """Decode rows of ``next_n`` queries per request over a candidate source's paged index rows, at most
    ``width`` positions: the first request reaches ``width``, the next ones start at ``starts``, the rest
    at random."""
    page = _PagedIndexOwner.tokens_per_block
    rows = _DECODE_REQUESTS * next_n
    layout = CSA2Layout(
        (1, 1), (0,), (0, 1), 0, candidate_topk_blocks=2048, candidate_block_size=8, index_topk=512
    )
    keys = pack_rows(
        torch.randn(
            _DECODE_REQUESTS * _DECODE_PAGES * page, 128, device="cuda", dtype=torch.bfloat16
        ),
        "index",
    )
    owner = _PagedIndexOwner(layout, keys, next_n - 1)
    lengths = torch.randint(700, width - next_n, (_DECODE_REQUESTS,)).tolist()
    lengths[: 1 + len(starts)] = [width - next_n, *starts]
    table = (
        torch.randperm(_DECODE_REQUESTS * _DECODE_PAGES, device="cuda")
        .view(_DECODE_REQUESTS, _DECODE_PAGES)
        .int()
    )
    visible = torch.tensor(
        [start + t + 1 for start in lengths for t in range(next_n)],
        device="cuda",
        dtype=torch.int32,
    )
    metadata = CSA2TrtllmMetadata(max_num_requests=_DECODE_REQUESTS, max_num_tokens=rows)
    metadata.kv_cache_manager = owner
    metadata.mapping = Mapping()
    metadata.is_cuda_graph = True
    metadata.csa2_kv_sources = {0: 0, 1: 0}
    metadata.csa2_num_context_requests = 0
    metadata.csa2_request_query_ranges = [
        (r * next_n, (r + 1) * next_n) for r in range(_DECODE_REQUESTS)
    ]
    metadata.csa2_request_start_positions = lengths
    metadata.csa2_request_lengths = [next_n] * _DECODE_REQUESTS
    metadata.csa2_global_max_positions = {0: width}
    metadata.csa2_global_page_sizes = {0: page}
    metadata.csa2_global_page_tables = {0: table}
    metadata.csa2_visible_lengths = {0: visible, 1: visible}
    requests = torch.arange(_DECODE_REQUESTS, device="cuda").repeat_interleave(next_n)
    metadata.csa2_token_requests = requests
    metadata.csa2_decode_row_requests = requests.int()
    metadata.csa2_indices = {}
    metadata.csa2_candidates = {}
    metadata.csa2_candidate_blocks = {}
    metadata.csa2_candidate_counts = {}
    metadata.indexer_max_chunk_size = 16
    metadata.indexer_q_split_threshold = -1
    _plan_indexer(metadata)
    q = torch.randn(rows, 32, 128, device="cuda", dtype=torch.bfloat16)
    state = CSA2ForwardState(
        metadata=metadata,
        swa_kv=torch.zeros(rows, 512, device="cuda", dtype=torch.bfloat16),
        index_q=q,
        index_weights=torch.rand(rows, 32, device="cuda") / 32,
    )
    return SimpleNamespace(
        next_n=next_n,
        rows=rows,
        width=width,
        layout=layout,
        metadata=metadata,
        state=state,
        q=q,
        visible=visible,
        table=table,
    )


def _replay_paged_decode(batch, graph, check):
    """Replay ``graph`` three times over shrinking visibilities, new page holes and negated
    queries of ``batch``, calling ``check()`` after each replay."""
    for step in range(3):
        # A request's rows keep consecutive visibilities.
        shrink = torch.randint(0, 600, (_DECODE_REQUESTS,), device="cuda", dtype=torch.int32)
        batch.visible.sub_(shrink.repeat_interleave(batch.next_n)).clamp_(min=1)
        holes = torch.rand(batch.table.shape, device="cuda") < 0.05 * step
        holes[:, -1] = False
        batch.table.masked_fill_(holes, -1)
        batch.q.neg_()
        graph.replay()
        torch.cuda.synchronize()
        check()


def _selected_module_params(request: pytest.FixtureRequest) -> dict[str, list[dict[str, Any]]]:
    """Map selected test function names in ``request.module`` to their parameter dicts."""
    selected: dict[str, list[dict[str, Any]]] = {}
    for item in request.session.items:
        if not isinstance(item, pytest.Function) or item.module is not request.module:
            continue
        callspec = getattr(item, "callspec", None)
        params = dict(callspec.params) if callspec is not None else {}
        selected.setdefault(item.originalname, []).append(params)
    return selected


def _prims_ts_precompile_worker_budget() -> int:
    """Worker count for parallel PrimTS test precompilation, or 0 when disabled."""
    if (
        os.environ.get("PYTEST_XDIST_WORKER")
        or os.environ.get("FLASHINFER_CUTE_DSL_DISABLE_CACHE", "0") == "1"
        or os.environ.get("FLASHINFER_DISABLE_JIT")
    ):
        return 0
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
        (10, 7),
    ):
        return 0
    raw = os.environ.get("TLLM_PRIMTS_WARM_WORKERS")
    if raw is not None:
        try:
            workers = int(raw)
        except ValueError:
            workers = 0
        return workers if workers >= 2 else 0
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 1
    workers = min(16, cpus // 2)
    return workers if workers >= 2 else 0


def _precompile_csa2_plans(
    plans: Sequence[tuple[int, int, dict[str, object], bool]],
    *,
    device: torch.device | None = None,
) -> None:
    """Compile uncached CSA2 PrimTS kernels for ``plans`` in parallel workers.

    Each entry is ``(rows, heads, options, exact)``: ``exact=False`` precompiles every
    kernel ``precompile_packed_sparse_mla(device, rows, heads, **options)`` selects
    across ``1..rows``; ``exact=True`` precompiles only the kernel selected by ``rows``.
    """
    budget = _prims_ts_precompile_worker_budget()
    if budget < 2 or not plans:
        return
    from tensorrt_llm._torch.attention.backends.fmha import prims_ts_precompile
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed as packed

    resolved = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    sm_count = torch.cuda.get_device_properties(resolved).multi_processor_count
    seen: set[object] = set()
    payloads: list[dict[str, object]] = []
    for rows, heads, raw_options, exact in plans:
        options = dict(raw_options)
        full_options = packed._precompile_options(options)
        if exact:
            launch = packed._resolve_launch(
                resolved,
                rows,
                heads,
                full_options["max_topk"],
                full_options["max_extra_topk"],
                full_options["swa_cache_format"],
                main_cache_format=full_options["main_cache_format"],
                valid_prefix=full_options["valid_prefix"],
                output_groups=full_options["output_groups"],
                raw_selections=full_options["raw_selections"],
            )
            native = launch.nvfp4 or launch.gather
            target = (
                native.spec
                if native is not None
                else packed._compile_spec(
                    launch,
                    heads,
                    full_options["max_topk"],
                    full_options["max_extra_topk"],
                    full_options["has_sinks"],
                    full_options["swa_cache_format"],
                    full_options["main_cache_format"],
                    full_options["raw_selections"],
                )
            )
            if target in seen or packed._kernel_cached(target):
                seen.add(target)
                continue
            scan_limit = min(rows, sm_count * 2 + 16)
            specs, native_specs = packed._precompile_specs(
                resolved, scan_limit, heads, **full_options
            )
            first_row = specs.get(target) or native_specs.get(target)
            if first_row is None and scan_limit < rows:
                specs, native_specs = packed._precompile_specs(
                    resolved, rows, heads, **full_options
                )
                first_row = specs.get(target) or native_specs.get(target)
            if first_row is not None:
                seen.add(target)
                payloads.append(
                    prims_ts_precompile.encode_payload(
                        resolved.index, first_row, heads, options, kind="csa2_packed"
                    )
                )
            continue
        specs, native_specs = packed._precompile_specs(resolved, rows, heads, **full_options)
        for kernels in (specs, native_specs):
            for spec, first_row in kernels.items():
                if spec in seen or packed._kernel_cached(spec):
                    seen.add(spec)
                    continue
                seen.add(spec)
                payloads.append(
                    prims_ts_precompile.encode_payload(
                        resolved.index, first_row, heads, options, kind="csa2_packed"
                    )
                )
    if len(payloads) < 2:
        return
    try:
        prims_ts_precompile.run_precompile_workers(payloads, min(budget, len(payloads)))
    except (OSError, TypeError, ValueError, RuntimeError, subprocess.TimeoutExpired):
        # Tests fall back to local compilation if worker precompile fails.
        pass


def _precompile_csa2_plans_by_swa_exponent(
    groups: TypingMapping[int | None, Sequence[tuple[int, int, dict[str, object], bool]]],
    *,
    device: torch.device | None = None,
) -> None:
    """Precompile CSA2 PrimTS plans grouped by ``TRTLLM_CSA2_SWA_FP8_AMAX`` exponent."""
    if _prims_ts_precompile_worker_budget() < 2 or not groups:
        return
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import (
        SWA_FP8_AMAX_ENV,
        swa_fp8_scale_exponent,
    )

    saved = os.environ.get(SWA_FP8_AMAX_ENV)
    try:
        for exponent, plans in groups.items():
            if not plans:
                continue
            if exponent is None:
                if saved is None:
                    os.environ.pop(SWA_FP8_AMAX_ENV, None)
                else:
                    os.environ[SWA_FP8_AMAX_ENV] = saved
            else:
                os.environ[SWA_FP8_AMAX_ENV] = repr(448.0 * 2.0**exponent)
            swa_fp8_scale_exponent.cache_clear()
            _precompile_csa2_plans(plans, device=device)
    finally:
        if saved is None:
            os.environ.pop(SWA_FP8_AMAX_ENV, None)
        else:
            os.environ[SWA_FP8_AMAX_ENV] = saved
        swa_fp8_scale_exponent.cache_clear()
