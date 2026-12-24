# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16-query attention for global target layers; K/V alone use unit-scale E4M3 storage."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from itertools import accumulate
from typing import TYPE_CHECKING, NamedTuple
from weakref import WeakKeyDictionary

import torch

from tensorrt_llm._torch.distributed.ops import (
    MNNVLAllReduce,
    _get_mnnvl_workspace_comm,
    _make_mnnvl_mcast_buffer,
    _mnnvl_workspace_all_succeeded,
    use_mnnvl_fabric_handle,
)
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheLayerOwner,
    KVCacheManagerV2,
)
from tensorrt_llm._utils import mpi_disabled, prefer_pinned
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal import thop
from tensorrt_llm.quantization import QuantMode

from .context_plan import (
    MIN_SHARED_QUERY_ROWS,
    SHARED_QUERY_ROWS,
    Limits,
    ceildiv,
    plan_context,
    shared_head_chunks,
    shared_head_owners,
)
from .kernels.paged_verify import CONTEXT_TILE_ROWS, PagedVerifyPlan
from .kernels.paged_verify_launch import MAX_UNITS, QUERY_ROWS
from .ops.attention.ergo_cudnn_prefill import ergo_cudnn_prefill
from .ops.attention.ergo_paged_kv import ergo_append_kv, ergo_stage_kv
from .ops.attention.ergo_paged_prefill import ergo_paged_prefill
from .ops.attention.ergo_paged_verify import MAX_CONTEXT_TILES, ergo_paged_verify
from .ops.attention.ergo_ragged_prefill import RaggedOffsets, RaggedWorkspace, ergo_ragged_prefill
from .ops.attention.ergo_split_context import (
    ContextWorkspace,
    SplitContextBatch,
    ergo_split_context,
)

if TYPE_CHECKING:
    from mpi4py import MPI

    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.mapping import Mapping


class _CopySite(device_copy.CopySiteEnum):
    CONTEXT_PLAN = ("ergo.global_context_plan", device_copy.Direction.H2D)
    SHARE_QUERY = ("ergo.share_query", device_copy.Direction.D2D)
    READ_QUERY = ("ergo.read_query_head", device_copy.Direction.D2D)
    READ_KEY = ("ergo.read_key_head", device_copy.Direction.D2D)
    READ_VALUE = ("ergo.read_value_head", device_copy.Direction.D2D)
    RETURN_HEAD = ("ergo.return_head", device_copy.Direction.D2D)
    JOIN_HEADS = ("ergo.join_heads", device_copy.Direction.D2D)


class ContextCall(NamedTuple):
    rows: slice
    table: torch.Tensor
    lengths: torch.Tensor
    cu_q: torch.Tensor
    cu_kv: torch.Tensor
    max_q: int
    max_kv: int


class RaggedContext(NamedTuple):
    rows: slice
    keys: slice
    offsets: RaggedOffsets


class TokenRun(NamedTuple):
    rows: slice
    keys: slice
    cu_q: torch.Tensor
    cu_kv: torch.Tensor
    max_q: int
    max_kv: int


class PageGroup(NamedTuple):
    requests: torch.Tensor
    pages: torch.Tensor
    first: torch.Tensor
    max_pages: int
    calls: tuple[ContextCall, ...]
    split: tuple[SplitContextBatch, ...]
    ragged: tuple[RaggedContext, ...]
    compact: tuple[torch.Tensor, torch.Tensor] | None
    tokens: tuple[TokenRun, ...] = ()


class Context(NamedTuple):
    cu_q: torch.Tensor
    q: torch.Tensor
    kv: torch.Tensor
    rows: int
    max_q: int
    groups: tuple[PageGroup, ...]


def _prepare_context(
    limits: Limits,
    q: list[int],
    kv: list[int],
    device: torch.device,
    ordinals: torch.Tensor,
    *,
    shared: frozenset[int] = frozenset(),
    token_major: bool = False,
) -> Context:
    """Upload disjoint operands once per live batch, before any layer or graph break reads them."""
    plan = plan_context(limits, q, kv, shared=shared, token_major=token_major)
    words = plan.table_words
    counts = []

    def vector(values: Sequence[int]) -> slice:
        nonlocal words
        t = slice(words, words + len(values))
        words = t.stop
        counts.append((t, values))
        return t

    cu_q = vector(tuple(accumulate(q, initial=0)))
    query_lens, kv_lens = vector(q), vector(kv)
    groups = []
    for stage in plan.stages:
        group = vector(stage.requests), vector(stage.pages), vector(stage.first_pages)
        calls = []
        for call in stage.calls:
            ps = call.pieces
            start = ps[0].step_row
            lens = [p.visible_keys for p in ps]
            cu = call.query_offsets
            calls.append(
                (
                    slice(start, start + cu[-1]),
                    vector(lens),
                    vector(cu),
                    vector(call.kv_offsets),
                    max(p.rows for p in ps),
                    max(lens),
                )
            )
        split = [
            (vector(b.tiles), vector(b.rows), b.splits, b.query_tile) for b in stage.split_calls
        ]
        ragged = []
        for c in stage.ragged_calls:
            p = c.pieces[0]
            offsets = RaggedOffsets(c.query_offsets, c.kv_offsets)
            k0 = p.first_page * 32
            ragged.append(
                RaggedContext(
                    slice(p.step_row, p.step_row + offsets.query[-1]),
                    slice(k0, k0 + offsets.kv[-1]),
                    offsets,
                )
            )
        spans = stage.compact_spans()
        compact = None if spans is None else (vector(spans[0]), vector(spans[1]))
        tokens = tuple(
            (
                slice(t.first_row, t.first_row + t.query_offsets[-1]),
                slice(t.first_key, t.first_key + t.kv_offsets[-1]),
                vector(t.query_offsets),
                vector(t.kv_offsets),
                t.max_q,
                t.max_kv,
            )
            for t in stage.token_calls
        )
        groups.append((group, max(stage.pages), calls, split, tuple(ragged), compact, tokens))
    host = torch.empty(words, dtype=torch.int32, device="cpu", pin_memory=prefer_pinned())
    arr = host.numpy()
    for t, values in counts:
        arr[t] = values
    tables = plan.pack_tables(host[: plan.table_words], ordinals)
    gpu = torch.empty((words,), dtype=torch.int32, device=device)
    device_copy.copy(_CopySite.CONTEXT_PLAN, gpu, host)
    tab = (gpu[t.storage_offset() : t.storage_offset() + t.numel()].view(t.shape) for t in tables)
    stages = tuple(
        PageGroup(
            gpu[requests],
            gpu[pages],
            gpu[first],
            maxp,
            tuple(
                ContextCall(rows, next(tab), gpu[lengths], gpu[cq], gpu[ck], mq, mk)
                for rows, lengths, cq, ck, mq, mk in calls
            ),
            tuple(SplitContextBatch(gpu[t].view(-1, 6), gpu[r], ns, nq) for t, r, ns, nq in split),
            ragged,
            None if compact is None else (gpu[compact[0]], gpu[compact[1]]),
            tuple(TokenRun(r, k, gpu[cq], gpu[ck], mq, mk) for r, k, cq, ck, mq, mk in tokens),
        )
        for (requests, pages, first), maxp, calls, split, ragged, compact, tokens in groups
    )
    return Context(gpu[cu_q], gpu[query_lens], gpu[kv_lens], sum(q), max(q), stages)


class _Pool(NamedTuple):
    pages: torch.Tensor
    table_index: int


def _attend_paged(
    calls: tuple[ContextCall, ...],
    q: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    o: torch.Tensor,
    workspace: torch.Tensor,
    counter: torch.Tensor,
) -> None:
    for c in calls:
        ergo_paged_prefill(
            q[c.rows],
            key,
            value,
            c.table,
            c.lengths,
            c.cu_q,
            c.cu_kv,
            o[c.rows],
            workspace,
            counter,
            max_q=c.max_q,
            max_kv=c.max_kv,
            enable_pdl=False,
        )


def _attend_tokens(
    runs: tuple[TokenRun, ...],
    q: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    o: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    # Token-major view of the staged pages: [tokens, KV heads, 128].
    keys, values = (x.view(-1, x.size(1), x.size(3)) for x in (key, value))
    for r in runs:
        ergo_cudnn_prefill(
            q[r.rows],
            keys[r.keys],
            values[r.keys],
            r.cu_q,
            r.cu_kv,
            o[r.rows],
            workspace,
            max_q=r.max_q,
            max_kv=r.max_kv,
        )


class _HeadWork(NamedTuple):
    rank: int
    requests: slice
    start: int
    rows: int
    pages: slice
    group: PageGroup
    tile_lengths: torch.Tensor | None


class _Peer(NamedTuple):
    key: torch.Tensor
    value: torch.Tensor
    query: torch.Tensor
    output: torch.Tensor
    packed: torch.Tensor


class _HeadExchange:
    """Share staged global pages across the eight attention ranks of a prefill worker."""

    @classmethod
    def build(
        cls,
        mapping: Mapping,
        limits: Limits,
        device: torch.device,
        token_workspace: torch.Tensor,
    ) -> _HeadExchange | None:
        if mpi_disabled():
            return None
        comm = _get_mnnvl_workspace_comm(mapping)
        # The peers must agree on the buffer offsets and on every collective.
        supported = False
        try:
            supported = (
                comm.Get_size() == mapping.tp_size == 8
                and mapping.local_rank == torch.cuda.current_device()
                and limits.query_heads == 64
                and limits.max_query_tokens <= 8192
                and MNNVLAllReduce.is_mnnvl(mapping, torch.bfloat16)
            )
        finally:
            agreed = _mnnvl_workspace_all_succeeded(comm, supported)
        if not agreed:
            return None
        if len(set(comm.allgather(limits))) != 1:
            raise ValueError("Prefill ranks disagree on their attention limits")
        exchange = None
        try:
            exchange = cls(comm, mapping, limits, device, token_workspace)
        finally:
            # A binding or compiler failure must still participate in the peers' final vote.
            ready = _mnnvl_workspace_all_succeeded(comm, exchange is not None)
        if not ready:
            raise RuntimeError("Could not prepare shared global attention on all ranks")
        return exchange

    def __init__(
        self,
        comm: MPI.Comm,
        mapping: Mapping,
        limits: Limits,
        device: torch.device,
        token_workspace: torch.Tensor,
    ) -> None:
        self.comm = comm
        self.token_workspace = token_workspace
        self.rank = mapping.tp_rank
        self.group = list(range(8))
        self.limits = replace(limits, query_heads=8, paged_only=True)
        pages, rows = limits.scratch_pages, limits.max_query_tokens
        # Allocate for local BF16 staging. These buffers are reinterpreted only after
        # every local attention call has finished reading them.
        history = pages * 8 * 32 * 128
        features = rows * 64 * 128
        words = 2 * (history + features)
        self.buffer = _make_mnnvl_mcast_buffer(
            comm, words * 2, mapping, use_mnnvl_fabric_handle(mapping)
        )

        # The two BF16 planes per head hold 32 single-head FP8 planes in total.
        # Reserve the final two for one incoming K/V pair on the current stream.
        send_pages = 15 * pages // 8

        def peer(rank: int) -> _Peer:
            get = self.buffer.get_uc_buffer
            kv_shape = (pages, 8, 32, 128)
            q_shape = (8, rows, 8, 128)
            return _Peer(
                get(rank, kv_shape, torch.bfloat16, 0),
                get(rank, kv_shape, torch.bfloat16, history),
                get(rank, q_shape, torch.bfloat16, 2 * history),
                get(rank, q_shape, torch.bfloat16, 2 * history + features),
                get(rank, (8, 2, send_pages, 32, 128), torch.uint8, 0).view(torch.float8_e4m3fn),
            )

        self.peers = tuple(peer(i) for i in self.group)
        self.local = self.peers[self.rank]
        self.key = torch.empty((pages, 1, 32, 128), device=device, dtype=torch.bfloat16)
        self.value = torch.empty_like(self.key)
        self.query = torch.empty((rows, 8, 128), device=device, dtype=torch.bfloat16)
        self.output = torch.empty_like(self.query)
        self.sync = torch.zeros(1, device=device, dtype=torch.int32)

        self.received = self.local.value.view(torch.float8_e4m3fn).view(16, pages, 32, 128)[-2:]
        self.chunk_plan = None
        # The tile scheduler uses int32 products of CTA count and total page load.
        if limits.sms == 152 and rows >= SHARED_QUERY_ROWS and pages <= 32768:
            self.chunk_plan = PagedVerifyPlan.for_context_tiles(self.value)
        if self.chunk_plan is not None:
            width = self.chunk_plan.rows
            self.ordinals = torch.arange(2 * pages, device=device, dtype=torch.int32)
            self.table = self.ordinals.view(1, 2, pages).expand(MAX_CONTEXT_TILES, 2, pages)
            self.ends = torch.arange(
                width, MAX_CONTEXT_TILES * width + 1, width, device=device, dtype=torch.int32
            )

    def plan(self, q: list[int], kv: list[int], ordinals: torch.Tensor) -> tuple[_HeadWork, ...]:
        batches = self.comm.allgather((q, kv))
        capacity = self.limits.scratch_pages
        chunks = (
            shared_head_chunks(batches, self.local.packed.size(2))
            if self.chunk_plan is not None
            else ()
        )
        if chunks:
            selected = tuple((r, slice(i, i + 1)) for r, i in chunks)
        else:
            selected = shared_head_owners(batches, capacity)
        work = []
        first = [0] * len(batches)
        for rank, requests in selected:
            queries, lengths = batches[rank]
            start = sum(queries[: requests.start])
            q_rows, kv_rows = queries[requests], lengths[requests]
            rows = sum(q_rows)
            pages = sum((length + 31) // 32 for length in kv_rows)
            if pages > capacity:
                raise ValueError("A shared context must fit in the single-head receive buffer")
            span = slice(first[rank], first[rank] + pages)
            first[rank] = span.stop
            tile_lengths = None
            tiles = ceildiv(rows, CONTEXT_TILE_ROWS)
            padded = tiles * CONTEXT_TILE_ROWS
            if (
                chunks
                and tiles <= MAX_CONTEXT_TILES
                and padded <= min(self.query.size(0), kv_rows[0])
            ):
                # Left padding keeps the final query aligned to the final KV token.
                # Each tile sees the same page table up to its own causal end.
                zero = self.ordinals[:1]
                group = PageGroup(
                    zero, self.ordinals[pages : pages + 1], zero, pages, (), (), (), None
                )
                tile_lengths = self.ends[:tiles] + (kv_rows[0] - padded)
            else:
                ctx = _prepare_context(
                    self.limits,
                    q_rows,
                    kv_rows,
                    self.key.device,
                    ordinals,
                    token_major=True,
                )
                group = ctx.groups[0]
            work.append(_HeadWork(rank, requests, start, rows, span, group, tile_lengths))
        return tuple(work)

    def run(
        self,
        work: tuple[_HeadWork, ...],
        pages: torch.Tensor,
        table: torch.Tensor,
        q: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        owned = [item for item in work if item.rank == self.rank]
        for item in owned:
            group = item.group
            rows = slice(item.start, item.start + item.rows)
            key, value = self.local.packed[:, :, item.pages].permute(1, 2, 0, 3, 4).unbind()
            ergo_stage_kv(
                pages,
                table[item.requests],
                group.requests,
                group.pages,
                group.first,
                key,
                value,
                max_pages=group.max_pages,
            )
            device_copy.copy(
                _CopySite.SHARE_QUERY,
                self.local.query[:, rows],
                q[rows].view(-1, 8, 8, 128).transpose(0, 1),
            )
        # Peer reads follow the owner's staging. All writes to the owner's
        # output must in turn precede its projection and reuse of the pages.
        allgather(self.sync, None, self.group)
        for item in work:
            peer = self.peers[item.rank]
            rows = slice(item.start, item.start + item.rows)
            padded = (
                item.rows
                if item.tile_lengths is None
                else item.tile_lengths.numel() * CONTEXT_TILE_ROWS
            )
            pad = padded - item.rows
            if pad:
                self.query[:pad].zero_()
            device_copy.copy(
                _CopySite.READ_QUERY, self.query[pad:padded], peer.query[self.rank, rows]
            )
            src = peer.packed[self.rank, :, item.pages]
            # The send span belongs to the owner. Each receiver consumes one
            # request or stage at a time and reuses its local pages from zero.
            dst = self.received[:, : src.size(1)]
            device_copy.copy(_CopySite.READ_KEY, dst[0], src[0])
            device_copy.copy(_CopySite.READ_VALUE, dst[1], src[1])
            if item.tile_lengths is not None:
                ergo_paged_verify(
                    self.query[:padded],
                    self.received.view(-1, 1, 32, 128),
                    self.table[: item.tile_lengths.numel(), :, : src.size(1)],
                    item.tile_lengths,
                    self.output[:padded],
                    self.chunk_plan,
                )
            else:
                key, value = dst.unbind()
                device_copy.copy(_CopySite.READ_KEY, self.key[: len(key), 0], key)
                device_copy.copy(_CopySite.READ_VALUE, self.value[: len(value), 0], value)
                _attend_tokens(
                    item.group.tokens,
                    self.query,
                    self.key,
                    self.value,
                    self.output,
                    self.token_workspace,
                )
            device_copy.copy(
                _CopySite.RETURN_HEAD, peer.output[self.rank, rows], self.output[pad:padded]
            )
        allgather(self.sync, None, self.group)
        for item in owned:
            rows = slice(item.start, item.start + item.rows)
            device_copy.copy(
                _CopySite.JOIN_HEADS,
                out[rows].view(-1, 8, 8, 128),
                self.local.output[:, rows].transpose(0, 1),
            )


@dataclass(frozen=True)
class PageStep:
    # The native pool view does not own its storage. Keep its exact manager alive for the step.
    manager: KVCacheManagerV2
    pools: dict[int, _Pool]
    tables: torch.Tensor
    lengths: torch.Tensor
    context: Context
    shared: tuple[_HeadWork, ...] = ()


class PagedGlobalAttention:
    exchange: _HeadExchange | None = None

    @staticmethod
    def staging_limits(
        config: ModelConfig, device: torch.device, kv_heads: int, *, generation_only: bool
    ) -> Limits:
        """Validate the local geometry before any rank starts the head exchange."""
        if config.pretrained_config is None:
            raise ValueError("Global FP8 attention requires the model configuration")
        query_heads = config.pretrained_config.num_attention_heads // (
            1 if config.mapping.enable_attention_dp else config.mapping.attn_tp_size
        )
        if (kv_heads, query_heads) not in ((1, 4), (1, 8), (2, 16), (8, 64)):
            raise ValueError("Unsupported rank-local query and KV head counts")
        max_seq = config.max_seq_len
        if not max_seq or not config.max_batch_size:
            raise ValueError("global FP8 KV requires resolved sequence and batch limits")
        # A short prefill chunk can attend to a full cached prefix. Reserve its
        # staging before the executor sizes the KV cache.
        if generation_only and config.extra_attrs.get("ergo_chunked_prefill") is False:
            max_seq = min(max_seq, config.max_num_tokens)
        pages = (max_seq + 31) // 32
        return Limits(
            query_heads,
            torch.cuda.get_device_properties(device).multi_processor_count,
            pages,
            max_seq,
            config.max_batch_size,
            config.max_num_tokens,
        )

    def __init__(
        self,
        mapping: Mapping,
        limits: Limits,
        layers: Iterable[int],
        device: torch.device,
        kv_heads: int,
        *,
        share_heads: bool = False,
        generation_only: bool = False,
    ) -> None:
        self.limits = limits
        self.kv_heads = kv_heads
        self.query_heads = limits.query_heads
        self.layers = tuple(layers)
        pages = limits.scratch_pages
        # Context workers attend whole requests with cuDNN over token-major BF16 staging.
        self.token_major = kv_heads == 8 and not generation_only
        # Holds the shape-class graphs' TMA descriptors without falling back to exact shapes.
        self.token_workspace = (
            torch.zeros(64 << 20, dtype=torch.uint8, device=device) if self.token_major else None
        )
        if share_heads and kv_heads == 8:
            if self.token_workspace is None:
                raise ValueError("Shared global attention runs on context workers only")
            self.exchange = _HeadExchange.build(mapping, self.limits, device, self.token_workspace)
        self.ordinals = torch.arange(pages, dtype=torch.int32, device="cpu")
        if self.exchange is None:
            self.key = torch.zeros((pages, kv_heads, 32, 128), dtype=torch.bfloat16, device=device)
            self.value = torch.zeros_like(self.key)
        else:
            self.key, self.value = self.exchange.local.key, self.exchange.local.value
        self.split_workspace = (
            ContextWorkspace.build(self.key, self.value, self.limits.split_capacity)
            if self.limits.split_capacity
            else None
        )
        self.ragged_workspace = (
            RaggedWorkspace(device, limits.max_requests)
            if self.limits.split_capacity and limits.max_sequence >= 16384
            else None
        )
        self.workspace = self.counter = None
        if not self.token_major:
            self.workspace = torch.zeros(128 << 20, dtype=torch.uint8, device=device)
            self.counter = torch.zeros(1 << 20, dtype=torch.uint8, device=device)
        enable_pdl = get_env_enable_pdl()
        single_tep16 = self.query_heads == 4 and limits.max_requests == 1 and enable_pdl
        # The transposed kernel schedules one unit per request and KV head.
        use_transposed = (
            generation_only and kv_heads == 8 and limits.max_requests * kv_heads <= MAX_UNITS
        )
        self.verify_plans = {
            r: PagedVerifyPlan.for_dp_generation(device, enable_pdl=enable_pdl)
            if use_transposed and r == QUERY_ROWS
            else PagedVerifyPlan.build(
                device,
                r,
                kv_heads,
                self.query_heads // kv_heads,
                single_tep16=single_tep16 and r == QUERY_ROWS,
            )
            for r in (1, QUERY_ROWS)
        }
        empty = torch.zeros(1, dtype=torch.int32, device=device)
        self.decode_context = Context(empty, empty[:0], empty[:0], 0, 0, ())
        self._bindings: WeakKeyDictionary = WeakKeyDictionary()

    def bind(self, manager: KVCacheManagerV2, tables: torch.Tensor) -> dict[int, _Pool]:
        """Bind the native view for this manager, not a former sizing allocation or a captured table."""
        if not isinstance(manager, KVCacheManagerV2):
            raise TypeError("global FP8 KV needs a native unified V2 manager")
        if manager in self._bindings:
            return self._bindings[manager]
        specs = manager.layer_specs
        if not specs or not any(s.owner is KVCacheLayerOwner.DRAFT for s in specs):
            raise ValueError(
                "global FP8 KV requires separate BF16 draft layers in the unified cache"
            )
        compressed = {s.global_layer_id for s in specs if s.dtype == DataType.FP8}
        if compressed != set(self.layers) or any(
            s.dtype != DataType.BF16 for s in specs if s.global_layer_id not in compressed
        ):
            raise ValueError("only the declared global target layers may use FP8 KV")
        pools = {}
        for layer in self.layers:
            spec = manager.get_layer_cache_spec(layer)
            if not (
                spec.dtype == DataType.FP8
                and spec.owner is KVCacheLayerOwner.TARGET
                and spec.sliding_window_size is None
                and spec.num_kv_heads == self.kv_heads
                and spec.head_dim == 128
                and manager.tokens_per_block == 32
                and manager.get_layer_kv_factor(layer) == 2
            ):
                raise ValueError("unexpected global KV layer geometry")
            local = manager.layer_offsets[layer]
            i = int(manager.kv_cache_pool_mapping[local, 0])
            bound = manager.get_attention_page_extent(local)
            pool, _, _ = thop.build_trtllm_gen_kv_cache_metadata(
                manager.kv_cache_pool_pointers,
                manager.kv_cache_pool_mapping,
                tables,
                local,
                self.kv_heads,
                32,
                128,
                2,
                bound,
                int(QuantMode.FP8_KV_CACHE),
                0,
                1,
                torch.bfloat16,
            )
            pools[layer] = _Pool(pool, i)
        self._bindings[manager] = pools
        return pools

    def prepare(self, md: TrtllmAttentionMetadata) -> PageStep:
        tables = md.kv_cache_block_offsets
        manager = md.kv_cache_manager
        pools = self.bind(manager, tables)
        ctx = self.decode_context
        q, kv = [], []
        if md.num_contexts:
            n = md.num_contexts
            q = md.seq_lens[:n].tolist()
            kv = md.kv_lens_runtime[:n].tolist()
            if sum(q) != md.num_ctx_tokens:
                raise ValueError("live context lengths do not cover the packed query rows")
        shared = ()
        owned = frozenset()
        # Use the same group-wide bound even on ranks with no context rows.
        # The causal work per key cannot exceed the number of local queries.
        if (
            self.exchange is not None
            and not md.is_cuda_graph
            and max(md.all_rank_num_tokens) >= MIN_SHARED_QUERY_ROWS
        ):
            shared = self.exchange.plan(q, kv, self.ordinals)
            owned = frozenset(
                i
                for item in shared
                if item.rank == self.exchange.rank
                for i in range(item.requests.start, item.requests.stop)
            )
        if q:
            ctx = _prepare_context(
                self.limits,
                q,
                kv,
                self.key.device,
                self.ordinals,
                shared=owned,
                token_major=self.token_major,
            )
        return PageStep(
            manager,
            pools,
            tables,
            md.kv_lens_cuda_runtime[: md.num_seqs],
            ctx,
            shared,
        )

    def attend(
        self,
        step: PageStep,
        qkv: torch.Tensor,
        out: torch.Tensor,
        layer: int,
        gen_rows: int,
        *,
        skip_append: bool = False,
    ) -> None:
        pages, index = step.pools[layer]
        lengths = step.lengths
        table = step.tables[index, : lengths.numel()]
        ctx = step.context
        n = ctx.q.numel()
        if n < lengths.numel() and gen_rows not in (1, 9):
            raise ValueError(
                "global FP8 KV generation needs a single token or an eight-token verification block"
            )
        if skip_append:
            if n or self.query_heads != 4 or lengths.numel() != 1 or gen_rows != 9:
                raise ValueError(
                    "Only the TP16 projection for one verify block can append global KV"
                )
        else:
            max_q = max(ctx.max_q, gen_rows if n < lengths.numel() else 0)
            ergo_append_kv(
                qkv,
                pages,
                table,
                lengths,
                ctx.cu_q,
                ctx.q,
                ctx.kv,
                context_rows=ctx.rows,
                gen_q=gen_rows,
                max_q=max_q,
            )
        q = qkv[:, : self.query_heads * 128].unflatten(1, (self.query_heads, 128))
        o = out.view(-1, self.query_heads, 128)
        exchange = self.exchange
        key, value = self.key, self.value
        for group in ctx.groups:
            ergo_stage_kv(
                pages,
                table,
                group.requests,
                group.pages,
                group.first,
                key,
                value,
                max_pages=group.max_pages,
                compact=group.compact,
            )
            if self.token_major:
                _attend_tokens(group.tokens, q, key, value, o, self.token_workspace)
                continue
            if self.split_workspace is not None:
                for batch in group.split:
                    ergo_split_context(q[: ctx.rows], self.split_workspace, batch, o[: ctx.rows])
            if self.ragged_workspace is not None:
                for run in group.ragged:
                    ergo_ragged_prefill(
                        q[run.rows],
                        key.view(-1, 1, 128)[run.keys],
                        value.view(-1, 1, 128)[run.keys],
                        run.offsets,
                        self.ragged_workspace,
                        o[run.rows],
                    )
            _attend_paged(group.calls, q, key, value, o, self.workspace, self.counter)
        if exchange is not None and step.shared:
            exchange.run(step.shared, pages, table, q, o)
        if n < lengths.numel():
            ergo_paged_verify(
                q[ctx.rows :],
                pages,
                table[n:],
                lengths[n:],
                o[ctx.rows :],
                self.verify_plans[gen_rows],
            )
