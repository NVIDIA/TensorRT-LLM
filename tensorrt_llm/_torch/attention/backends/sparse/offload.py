# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sparse KV cache offload shared by sparse attention models.

With offload, the history a sparse attention layer selects from lives in host
memory, and each decode step fetches the selected units into per-request rows
of a GPU arena. This module holds what every offloading model shares:

- the per-layer descriptors and the attention metadata's persistent state;
- ``SparseOffloadCacheMixin``, the KV cache manager side of a decode step:
  publishing the native Batch, preparing write rows, fetching selections and
  advancing history after the forward.

A model's cache manager mixes ``SparseOffloadCacheMixin`` in before
``KVCacheManagerV2``, marks its offloaded buffers sparse, and describes each
offloaded layer with ``_build_sparse_offload_descriptor``.
"""

from __future__ import annotations

import inspect
import os
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Collection, Iterable, Mapping

import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    is_cuda_graph_dummy_request_id,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.sparse_offload_memory import (
    sparse_cache_config,
    sparse_max_in_flight_units,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._utils import (
    TensorWrapper,
    convert_to_torch_tensor,
    nvtx_range_debug,
    prefer_pinned,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    BAD_PAGE_INDEX,
    AttentionLayerConfig,
    Batch,
    BatchRow,
    BufferId,
    CudaStream,
    DataRole,
    LayerGroupId,
    LayerId,
    _KVCache,
    sparse_resolve_max_cache_entries,
)

from .offload_kernels import select_sparse_history_units

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor import llm_request
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
        KVCacheManagerV2 as _OffloadBase,
    )
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
    from tensorrt_llm.runtime.kv_cache_manager_v2 import KVCacheManagerConfig, SparseCacheConfig
else:
    _OffloadBase = object

# With TLLM_SPARSE_OFFLOAD_DEBUG_ASSERT=1, every merge of fetched arena rows asserts on
# the device that each live selection of a history or in-flight unit got a row. Read
# at import, before any graph capture. A failed assertion makes the CUDA context
# unusable, so it is opt-in.
SPARSE_OFFLOAD_DEBUG_ASSERT = os.environ.get("TLLM_SPARSE_OFFLOAD_DEBUG_ASSERT", "0") == "1"

# The sparse MLA FMHA reads the NVFP4 scratch as its aux KV pool and can read up to
# one KV tile (128 rows) past the last row its indices name (https://nvbugs/6796296),
# so the scratch carries a zeroed tail of that many rows.
NVFP4_SCRATCH_TAIL_ROWS = 128


def validate_sparse_offload_batch(
    num_contexts: int,
    seq_lens: torch.Tensor,
    seq_lens_kv: torch.Tensor,
    *,
    queries_per_request: int = 1,
    verify_tokens: int = 1,
) -> None:
    """Reject unsupported rows on the host before any model or cache writes.

    Each request feeds one to ``queries_per_request`` query tokens: its sampled token
    and, with speculative decoding, its drafts.
    """
    if num_contexts:
        raise NotImplementedError(
            "Sparse KV cache offload runs decode batches only; context requests reach "
            "an offloading worker through disaggregated KV transfer"
        )
    if seq_lens.device.type != "cpu" or seq_lens_kv.device.type != "cpu":
        raise ValueError("Sparse offload batch validation requires host sequence lengths")
    if verify_tokens > 1:
        if (
            not torch.equal(seq_lens, seq_lens_kv)
            or not torch.all((seq_lens >= 1) & (seq_lens <= verify_tokens))
            or (seq_lens.numel() and not torch.all(seq_lens == seq_lens[0]))
        ):
            raise NotImplementedError("Sparse verification requires a uniform decode width")
        return
    if not torch.equal(seq_lens, seq_lens_kv) or not torch.all(
        (seq_lens >= 1) & (seq_lens <= queries_per_request)
    ):
        if queries_per_request == 1:
            raise NotImplementedError("Sparse offload decode requires one query per request")
        raise NotImplementedError(
            f"Sparse offload decode requires one to {queries_per_request} query tokens per request"
        )


@dataclass(frozen=True, slots=True)
class SparseOffloadPaddingRegion:
    """Unused buffer bytes across arena leases, initialized during manager construction."""

    base_address: int
    bytes_per_lease: int
    lease_stride: int


@dataclass(frozen=True, slots=True)
class SparseOffloadLayerDescriptor:
    """All sparse buffers of one model layer, in KVCM's required fetch order.

    ``unit_tokens`` original tokens make one selection unit. Fetch returns a
    separate physical index for each buffer, relative to that buffer's
    ``get_sparse_cache_base_address()``. These indices already include the
    request and buffer placement; no page scaling or layer offset is needed.
    Descriptor construction validates matching data/scale pool counts and
    buffer positions, including padding. Their index columns are equal, so a
    writer and a gather consume the data column for both pools while retaining
    their respective base addresses and byte strides.
    ``arena_row_counts`` covers each complete pool region across all leases
    and buffers, including padding; it is independent of host-page capacity.

    ``selection_owner`` is the model layer that resolves this layer's
    selection, where a model runs one indexer across several layers. ``None``
    means the layer selects for itself, which is the ordinary case. A layer
    naming another is relying on being handed that layer's selection verbatim;
    nothing checks that, and a different selection would silently resolve
    against the owner's residency.
    """

    buffer_ids: tuple[BufferId, ...]
    arena_base_addresses: tuple[int, ...]
    arena_row_counts: tuple[int, ...]
    data_buffer_index: int
    scale_buffer_index: int | None
    group_id: LayerGroupId
    unit_tokens: int
    padding_regions: tuple[SparseOffloadPaddingRegion, ...] = ()
    selection_owner: int | None = None
    selection_id: int | None = None


@dataclass(kw_only=True)
class SparseOffloadState:
    """Fixed-capacity storage owned by one serial attention metadata instance.

    Index and count tensors are int32. Selections are [B, Q*K], fetch outputs are
    [B, F, Q*K], write destinations are [B, F, U], the active count is [1] and the
    Batch row map is [B]. B is the native Batch capacity, including when an
    attention graph uses fewer query rows, Q is the query tokens a request may
    feed a step, each selecting K units into its own segment of the row, and U is
    the units a request can have in flight. Storage is shared by layers with the same buffer count F. Reuse
    must follow the previous layer's attention on the consuming stream.

    NVFP4 additionally uses persistent FP8 scratch [B*Q, K, head_dim] for the
    dequantized rows consumed by attention, one row of K per query token. Arena allocations remain owned by
    KVCM; the cache manager retains non-owning tensor views sized by arena
    geometry. ``scatter_start_positions`` is initialized to zero once and
    supplies the one-row-page view a writer can address the arena through.

    ``history_lengths`` is a zero-copy view of Batch's published token counts,
    bound outside capture. Batch owns the page tables and watermarks; metadata
    does not maintain another copy. A request keeps its Batch row while it stays
    scheduled, so rows need not follow the input order or be contiguous.
    ``batch_rows`` maps each request's input position to its row, and positions
    past the live requests to -1; it is refreshed outside capture each step.
    Selections, fetch output, write destinations and watermarks are indexed by
    Batch row; per-request inputs and attention outputs by input position.

    ``prepared`` means preparation was enqueued successfully; stream ordering
    establishes device readiness. Host batch validation clears it first, and
    rejects any batch that is not pure decode. ``write_layer`` tracks which
    layer enqueued the shared write mapping during eager execution or capture.
    Graph replay uses the captured GPU operations; this host marker does not
    determine device readiness.

    An in-flight selection is masked out of the history fetch. Its physical
    index must come from the separately prepared write mapping when assembling
    attention inputs.

    ``coverage`` is an int32 [1] diagnostic flag the merges of fetched rows
    assert on (``offload_kernels.merge_sparse_arena_indices``), allocated only
    with ``SPARSE_OFFLOAD_DEBUG_ASSERT``.
    """

    layers: dict[int, SparseOffloadLayerDescriptor]
    active_request_count: torch.Tensor
    batch_rows: torch.Tensor
    selected_history_units: torch.Tensor
    fetched_indices: dict[int, torch.Tensor]
    write_indices: dict[int, torch.Tensor]
    scatter_start_positions: torch.Tensor
    #: Which slice of ``fetched_indices`` and ``write_indices`` each of a layer's buffers
    #: reads. Buffers whose arena indices coincide share one, and the slices no buffer
    #: maps to are never written, so a buffer must be read at its slot rather than at its
    #: own position. Filled on first use, the earliest the native Batch exists to ask.
    out_slots: dict[int, tuple[int, ...]] = field(default_factory=dict)
    nvfp4_scratch: torch.Tensor | None = None
    coverage: torch.Tensor | None = None
    #: int32 [B, Q*K], filled with ``selected_history_units``: the chunks (KV heads) that read
    #: each selected unit, one bit per chunk. None for a layout with one chunk per unit, which
    #: reads every unit whole.
    selected_unit_masks: torch.Tensor | None = None
    batch: Batch | None = None
    history_lengths: torch.Tensor | None = None
    prepared: bool = False
    write_layer: int | None = None
    #: Query tokens a request may feed a step, Q.
    queries_per_request: int = 1
    next_follower: dict[int, int] = field(default_factory=dict)
    expected_follower: int | None = None
    resolve_stream: int | None = None
    _batch_supports_write_out_indices: bool | None = field(default=None, repr=False)
    _batch_write_out_checked_obj: object = field(default=None, repr=False)

    @staticmethod
    def device_bytes(
        *,
        max_batch_size: int,
        topk: int,
        max_in_flight_units: int = 1,
        buffer_counts: Collection[int],
        nvfp4_head_dim: int | None,
        queries_per_request: int = 1,
        unit_masks: bool = False,
    ) -> int:
        """Return the device bytes one instance allocates.

        Mirrors the allocations of ``allocate_sparse_offload_state``.

        Args:
            max_batch_size: Rows B, the native Batch capacity.
            topk: Units selected by one query token, K.
            max_in_flight_units: Units a request can have in flight, U.
            buffer_counts: The distinct sparse buffer counts F of the layers.
            nvfp4_head_dim: Head dim of the dequantized rows with NVFP4, else None.
            queries_per_request: Query tokens a request may feed a step, Q.
            unit_masks: Whether the state carries per-unit chunk masks.
        """
        width = queries_per_request * topk
        # The active count, the selections, the scatter start positions, the
        # Batch row map and any coverage flag, then the fetch outputs and write
        # destinations of each buffer count.
        index_entries = 1 + max_batch_size * width + 2 * max_batch_size
        index_entries += int(SPARSE_OFFLOAD_DEBUG_ASSERT)
        if unit_masks:
            index_entries += max_batch_size * width
        index_entries += sum(
            max_batch_size * count * (width + max_in_flight_units) for count in buffer_counts
        )
        nvfp4_bytes = 0
        if nvfp4_head_dim is not None:
            nvfp4_rows = max_batch_size * width + NVFP4_SCRATCH_TAIL_ROWS
            nvfp4_bytes = nvfp4_rows * nvfp4_head_dim * torch.float8_e4m3fn.itemsize
        return index_entries * torch.int32.itemsize + nvfp4_bytes


def _verify_followers(layers: dict[int, SparseOffloadLayerDescriptor]) -> dict[int, int]:
    """Order fetches sharing a native miss list by the first offloaded layer."""
    followers: dict[int, int] = {}
    owners: dict[tuple[LayerGroupId, int], int] = {}
    previous: int | None = None
    for layer, desc in sorted(layers.items()):
        owner = desc.selection_owner
        if owner is not None:
            if desc.selection_id is None:
                raise ValueError("Sparse selection must start at its first offloaded owner")
            key = (desc.group_id, desc.selection_id)
            if owners.setdefault(key, layer) != owner:
                raise ValueError("Sparse selection must start at its first offloaded owner")
            if owner != layer:
                if previous is None or layers[previous].selection_owner != owner:
                    raise ValueError("Sparse selection members must be fetched together")
                followers[previous] = layer
        previous = layer
    return followers


def allocate_sparse_offload_state(
    allocate: Callable[[str, tuple[int, ...], torch.dtype], torch.Tensor],
    layers: dict[int, SparseOffloadLayerDescriptor],
    *,
    max_batch_size: int,
    topk: int,
    max_in_flight_units: int = 1,
    nvfp4_head_dim: int | None = None,
    queries_per_request: int = 1,
    unit_masks: bool = False,
    verify_followers: bool = False,
) -> SparseOffloadState:
    """Allocate an attention metadata's persistent offload state.

    Args:
        allocate: Returns an uninitialized tensor of a name, shape and dtype;
            the metadata's graph-buffer allocator.
        layers: The manager's descriptor of each offloaded local layer.
        max_batch_size: Rows B, the native Batch capacity.
        topk: Units selected by one query token.
        max_in_flight_units: Units a request can have in flight; the last extent of
            the write destinations.
        nvfp4_head_dim: Head dim of the NVFP4 gather's dequantized rows, else None.
        queries_per_request: Query tokens a request may feed a step. Each selects
            ``topk`` units into its own segment of the request's selection row.
        unit_masks: Allocate the per-unit chunk masks a head-major layout fetches by.
        verify_followers: Validate and track shared-selection follower fetch order.
    """
    if queries_per_request <= 0:
        raise ValueError(f"queries_per_request must be positive, got {queries_per_request}")
    if unit_masks and queries_per_request != 1:
        # The resolve copies a unit once per row, through one position's chunks, so a row
        # carrying masks must name each unit once; several queries' selections may overlap.
        raise ValueError("Per-unit chunk masks require one query per request")
    width = queries_per_request * topk
    query_rows = max_batch_size * queries_per_request

    def index_tensor(name: str, shape: tuple[int, ...], value: int) -> torch.Tensor:
        tensor = allocate(name, shape, torch.int32)
        tensor.fill_(value)
        return tensor

    def nvfp4_scratch(head_dim: int) -> torch.Tensor:
        rows = query_rows * topk
        flat = allocate(
            "nvfp4_scratch", (rows + NVFP4_SCRATCH_TAIL_ROWS, head_dim), torch.float8_e4m3fn
        )
        flat[rows:].zero_()
        return flat[:rows].view(query_rows, topk, head_dim)

    buffer_counts = sorted({len(descriptor.buffer_ids) for descriptor in layers.values()})
    track_followers = verify_followers or any(
        getattr(descriptor, "selection_id", None) is not None for descriptor in layers.values()
    )
    return SparseOffloadState(
        layers=layers,
        next_follower=_verify_followers(layers) if track_followers else {},
        active_request_count=index_tensor("active_request_count", (1,), 0),
        batch_rows=index_tensor("batch_rows", (max_batch_size,), -1),
        selected_history_units=index_tensor(
            "selected_history_units", (max_batch_size, width), BAD_PAGE_INDEX
        ),
        fetched_indices={
            count: index_tensor(
                f"fetched_indices_{count}", (max_batch_size, count, width), BAD_PAGE_INDEX
            )
            for count in buffer_counts
        },
        write_indices={
            count: index_tensor(
                f"write_indices_{count}",
                (max_batch_size, count, max_in_flight_units),
                BAD_PAGE_INDEX,
            )
            for count in buffer_counts
        },
        scatter_start_positions=index_tensor("scatter_start_positions", (max_batch_size,), 0),
        nvfp4_scratch=nvfp4_scratch(nvfp4_head_dim) if nvfp4_head_dim is not None else None,
        coverage=index_tensor("coverage", (1,), 1) if SPARSE_OFFLOAD_DEBUG_ASSERT else None,
        selected_unit_masks=(
            index_tensor("selected_unit_masks", (max_batch_size, width), 0) if unit_masks else None
        ),
        queries_per_request=queries_per_request,
    )


def get_sparse_offload_metadata_layers(
    metadata, *, topk: int | None = None
) -> dict[int, SparseOffloadLayerDescriptor]:
    """Validate an attention metadata's fixed offload configuration and return its layers.

    Offload runs single-beam, so per-batch beam values start at defaults. On a
    backend with multi-query offload support, speculative decoding is
    supported when its drafter keeps its KV in this manager (one-model MTP) and the
    manager was sized for every query token a request feeds a step, drafts included,
    or when an opted-in DSpark verify manager runs with a separate dense draft.
    The manager's configured limits are checked before any offload buffer is
    allocated. History policies are bound after manager construction, before
    metadata initialization, so they are checked once here rather than on each
    batch. An empty result means this pipeline stage has no offloaded layer.
    """
    manager = metadata.kv_cache_manager
    if manager._sparse_verify_tokens > 1:
        draft = metadata.draft_kv_cache_manager
        if (
            not manager._supports_dspark_sparse_offload
            or metadata.beam_width != 1
            or manager.max_beam_width != 1
            or manager.max_draft_len != 3
            or manager.max_total_draft_tokens != 3
            or draft is None
            or draft is manager
            or not draft.is_draft
            or draft._sparse_kv_offload is not None
        ):
            raise NotImplementedError("Sparse verification requires a separate dense DSpark draft")
    else:
        # Either count may be unset (None) on a metadata built without speculative decoding.
        draft_tokens = max(
            getattr(metadata, "max_draft_tokens", 0) or 0, metadata.max_total_draft_tokens or 0
        )
        speculative = bool(draft_tokens or manager.max_draft_len or manager.max_total_draft_tokens)
        if (
            metadata.beam_width != 1
            or manager.max_beam_width != 1
            or metadata.draft_kv_cache_manager is not None
            or (speculative and not manager._sparse_offload_allows_speculation)
        ):
            raise NotImplementedError(
                "Sparse offload requires single-beam, non-speculative execution"
            )
        if speculative:
            queries = manager.impl.init_config.sparse_queries_per_request
            if max(draft_tokens, manager.max_total_draft_tokens) + 1 > queries:
                raise NotImplementedError(
                    f"Sparse offload was sized for {queries} query tokens per request, fewer "
                    "than the sampled token and drafts this speculative decoding feeds a step"
                )
    manager._validate_sparse_history_policy()
    layers = manager.get_sparse_offload_descriptors()
    if topk is None:
        topk = metadata.sparse_mla_topk
    if layers and (topk <= 0 or topk != manager._sparse_offload_topk):
        raise ValueError("Sparse offload metadata must match the configured positive top-k")
    return layers


@dataclass(frozen=True, slots=True)
class _SparseArenaLayout:
    """Where every sparse buffer sits in its pool's arena region."""

    # Coalesced-buffer position of each buffer, which is its pool index in its group.
    pool_indices: dict[BufferId, int]
    layer_configs: dict[LayerId, AttentionLayerConfig]
    # (buffers in the pool region, this buffer's position among them).
    positions: dict[BufferId, tuple[int, int]]
    max_units_by_group: dict[LayerGroupId, int]
    max_leases: int


@dataclass(slots=True)
class _SparseBatchMember:
    """A request seated in the native Batch."""

    cache: _KVCache
    # The row add_kv_cache returned. The runtime never moves a seated member, so the
    # row holds while the request stays scheduled, and with it the GPU cache lease.
    row: BatchRow
    # Page-table columns the row may have written since it joined. A cache
    # writes page indices only below its block count, so the host snapshot
    # copies no further than this.
    blocks: int


@dataclass(slots=True)
class _SparseSettlement:
    """What the host has yet to take up where a step keeps a prefix of the tokens it writes.

    The device advances a request's history right after the step, by the count the
    step kept. The host reads that count with the step's sampling results, which may be
    after the next step is enqueued, and raises the cache's own history then.
    """

    # Steps a request has run whose count the host has not taken up, by request id.
    unsettled_steps: dict[int, int] = field(default_factory=dict)
    # The history a suspended request's last step reached and the capacity that step did
    # not use, by request id. A suspended cache cannot be resized, so both are applied
    # when it resumes.
    suspended: dict[int, tuple[int, int]] = field(default_factory=dict)
    # With SPARSE_OFFLOAD_DEBUG_ASSERT, the device history a request's unsettled step
    # reached, by request id, for the host's count to be compared with.
    expected_history: dict[int, int] = field(default_factory=dict)


class SparseOffloadCacheMixin(_OffloadBase):
    """KV cache manager side of sparse KV cache offload, model-agnostic.

    Mix in before ``KVCacheManagerV2``. Call ``_init_sparse_offload`` before the
    base constructor; it reads the selection width while building the config.

    A request's sparse history advances right after each forward, except for
    separate-draft verification, which waits for host acceptance. Between
    ``prepare_resources`` and the post-forward update, the scheduled requests
    are members of a native Batch, which owns their host page-index rows; every
    path that mutates a request's cache releases the Batch first.

    How far the history advances depends on the step:

    - One query token per request writes one unit and keeps it. The host knows
      the new history, so it asks for the write-back and raises the cache's
      history itself.
    - A step that keeps a prefix of the tokens it writes produces the count on
      the device (``_sparse_history_follows_acceptance``). The write-back and
      the history the next forward reads are then advanced on the device from
      that count, and the cache's own history follows in ``update_resources``,
      once the host has read the step's results.
    - Separate-draft verification (``_sparse_verify_tokens > 1``) retains the
      seated row across forwards and flushes each step's accepted prefix in FIFO
      order in ``update_resources``.

    Either way the write-back is queued on the cache stream behind the forward,
    and the next forward waits for that stream, so a step starts with the units
    the previous one kept in their host pages.

    Batch rows are slots. A request keeps its row, and with it the GPU cache
    lease, for as long as it stays scheduled; a departing request frees its row
    and an arriving one takes the lowest free row. Attention finds each request's
    row through ``SparseOffloadState.batch_rows`` rather than by input position.
    """

    _enable_kv_cache_offload: bool = False
    _sparse_offload_topk: int | None = None
    _sparse_verify_tokens: int = 1
    _sparse_max_input_tokens: int = 1
    #: Whether this model fetches by chunk (KV head): its metadata then carries per-unit chunk
    #: masks and passes them to ``fetch_sparse_indices``. Layouts with one chunk per unit leave
    #: this off and fetch every unit whole.
    _sparse_offload_unit_masks: bool = False
    _sparse_batch: Batch | None = None
    _sparse_batch_prepared: bool = False
    _sparse_history_follows_acceptance: bool = False
    _sparse_settlement: _SparseSettlement | None = None

    def _init_sparse_offload(
        self,
        *,
        enabled: bool,
        topk: int | None,
        verify_tokens: int = 1,
        max_input_tokens: int = 1,
    ) -> None:
        self._enable_kv_cache_offload = enabled
        self._sparse_offload_topk = topk
        self._sparse_verify_tokens = verify_tokens if enabled else 1
        self._sparse_max_input_tokens = max_input_tokens if enabled else 1
        self._sparse_batch = None
        self._sparse_batch_members: dict[int, _SparseBatchMember] = {}
        self._sparse_batch_prepared = False
        self._sparse_forward_ids: frozenset[int] = frozenset()
        # Only the newest admission can still be reverted. Older allocations
        # have executed and must be reconciled in FIFO order after sampling.
        self._sparse_pre_capacity: dict[int, int] = {}
        self._sparse_pending: dict[int, llm_request.LlmRequest] = {}
        self._sparse_dirty_group_leases: set[int] = set()
        self._sparse_settlement = _SparseSettlement() if enabled else None

    def allocate_sparse_offload_state(
        self,
        allocate: Callable[[str, tuple[int, ...], torch.dtype], torch.Tensor],
        layers: dict[int, SparseOffloadLayerDescriptor],
        topk: int,
    ) -> SparseOffloadState:
        """Allocate attention's persistent state from this manager's native dimensions."""
        config = self.impl.init_config
        return allocate_sparse_offload_state(
            allocate,
            layers,
            max_batch_size=self.max_batch_size,
            topk=topk,
            max_in_flight_units=self._sparse_offload_max_in_flight_units(config),
            nvfp4_head_dim=self._sparse_offload_nvfp4_head_dim(),
            queries_per_request=config.sparse_queries_per_request,
            unit_masks=self._sparse_offload_unit_masks,
            verify_followers=self._sparse_verify_tokens > 1,
        )

    def _sparse_offload_nvfp4_head_dim(self) -> int | None:
        """Head dim of the dequantized rows an NVFP4 gather keeps per selection.

        None when no layer dequantizes into offload scratch.
        """
        return None

    def _sparse_offload_max_in_flight_units(self, config: KVCacheManagerConfig) -> int:
        """Return the units a request can have in flight in each offloaded layer of ``config``.

        Derived from the config alone, so the config offload is sized from, which is
        built before the native manager exists, and that manager's ``init_config``
        give the same value. Zero when no layer offloads.

        Raises:
            ValueError: The offloaded layers differ. Offload state shares its
                write-destination storage between layers.
        """
        units = {
            sparse_max_in_flight_units(
                config.sparse_max_in_flight_tokens, layer.sparse_cache.unit_tokens
            )
            for layer in config.layers
            if isinstance(layer, AttentionLayerConfig)
            and layer.sparse_cache is not None
            and any(buffer.is_sparse for buffer in layer.buffers)
        }
        if len(units) > 1:
            raise ValueError(
                "Offloaded layers share their write-destination storage and must have the "
                f"same number of units in flight; got {sorted(units)}"
            )
        return max(units, default=0)

    def _sparse_offload_cache_config(
        self,
        config: KVCacheManagerConfig,
        *,
        unit_tokens: int,
        selection_id: int | None = None,
    ) -> SparseCacheConfig:
        """Return an offloaded layer's sparse fetch path in the manager config ``config``.

        Its GPU cache holds each query token's configured number of selections of the
        configured top-k beside the units in flight, as many as the resolve can name and
        hold in this device's shared memory when a request feeds a step several queries.
        """
        assert self._sparse_kv_offload is not None
        return sparse_cache_config(
            num_selected_units=self._sparse_offload_topk,
            unit_tokens=unit_tokens,
            tokens_per_block=self.tokens_per_block,
            max_seq_len=self.max_seq_len,
            gpu_cache_factor=self._sparse_kv_offload.gpu_cache_factor,
            max_in_flight_tokens=config.sparse_max_in_flight_tokens,
            selection_id=selection_id,
            queries_per_request=config.sparse_queries_per_request,
            max_resolvable_entries=sparse_resolve_max_cache_entries,
        )

    def _sparse_offload_state_copies(self) -> int:
        """Return how many attention metadata hold a SparseOffloadState.

        The eager metadata holds one. With decode CUDA graphs, the graph metadata
        holds one more, which every graph shares through the graph buffer pool.
        """
        return 2 if self.enable_cuda_graph else 1

    def get_sparse_offload_scratch_bytes(self, config: KVCacheManagerConfig) -> int:
        """Return the device bytes of the attention metadata's sparse offload state.

        Counts one copy for each metadata that holds the state; see
        ``_sparse_offload_state_copies``.
        """
        buffer_counts = {
            sum(buffer.is_sparse for buffer in layer.buffers)
            for layer in config.layers
            if getattr(layer, "sparse_cache", None) is not None
        }
        if not buffer_counts:
            return 0
        assert self._sparse_offload_topk is not None
        return self._sparse_offload_state_copies() * SparseOffloadState.device_bytes(
            max_batch_size=self.max_batch_size,
            topk=self._sparse_offload_topk,
            max_in_flight_units=self._sparse_offload_max_in_flight_units(config),
            buffer_counts=buffer_counts,
            nvfp4_head_dim=self._sparse_offload_nvfp4_head_dim(),
            queries_per_request=config.sparse_queries_per_request,
            unit_masks=self._sparse_offload_unit_masks,
        )

    def _has_sparse_offload_layers(self) -> bool:
        """Whether a local layer fetches through a sparse cache."""
        return self._enable_kv_cache_offload and any(
            getattr(layer, "sparse_cache", None) is not None
            and any(buffer.is_sparse for buffer in layer.buffers)
            for layer in self.impl.init_config.layers
        )

    # ------------------------------------------------------------------
    # Batch lifecycle
    # ------------------------------------------------------------------

    def prepare_resources(self, scheduled_batch: ScheduledRequests) -> None:
        self._sparse_batch_prepared = False
        if self._sparse_batch is not None:
            self._sparse_batch.wait_published()
        if self._enable_kv_cache_offload and any(
            not request.is_disagg_generation_init_state
            for request in scheduled_batch.context_requests
        ):
            # An offloading worker serves the decode phase. Disaggregated gen-init requests are
            # the exception only because they run no forward: they are resized and their KV
            # transferred before they join the Batch. Rejected here rather than in the
            # compressor, which sees this as a bare context count once the model is already
            # writing.
            raise NotImplementedError(
                "Sparse offload does not support prefill; it serves generation only"
            )
        super().prepare_resources(scheduled_batch)
        if not self._enable_kv_cache_offload:
            return
        requests = scheduled_batch.context_requests + scheduled_batch.generation_requests
        # Disaggregated gen-init requests are prepared before their KV transfer
        # starts and run no forward this step, so they never join the Batch. A
        # batch holding only those publishes nothing.
        forward_request_ids = [
            request.py_request_id
            for request in requests
            if not request.is_disagg_generation_init_state
        ]
        if forward_request_ids or not requests:
            self.prepare_sparse_batch(forward_request_ids)

    def _ensure_sparse_batch(self) -> Batch:
        """The Batch the sparse caches are seated in, created on first use.

        It owns the cell arenas, so its rows are what they are sized for and its
        base addresses are what a fetch's indices are relative to. Both are fixed
        once it exists, which is why a single Batch serves the manager's lifetime.
        """
        if self._sparse_batch is None:
            self._sparse_batch = Batch(
                self.impl,
                CudaStream(self._stream.cuda_stream),
                # The fetch and the write-back read converted indices, so every sparse
                # buffer needs a table. Their shape follows from the pool layout.
                index_tables=self.impl.sparse_index_table_specs(),
                max_batch_size=self.max_batch_size,
                max_blocks_per_seq=self.max_blocks_per_seq,
            )
        return self._sparse_batch

    def _sparse_arena_base(self, layer_id: int, role: DataRole) -> int:
        """Where this buffer's arena region starts, for a consumer of fetched units.

        The arenas belong to the Batch that seats the caches, so the address is
        asked of it.
        """
        return self._ensure_sparse_batch().get_sparse_cache_base_address(layer_id, role)

    def prepare_sparse_batch(self, request_ids: list[int]) -> None:
        """Publish scheduler or warmup requests, or join an already published batch.

        Attention metadata calls this outside capture with its final request order.
        Graph padding may append dummy requests; the live requests must be the
        scheduled ones, in any order. Warmup requests can reach this without
        prepare_resources().
        """
        if self._sparse_batch_prepared:
            self.get_sparse_batch(request_ids)
            torch.cuda.current_stream(self._stream.device).wait_stream(self._stream)
        else:
            self._prepare_sparse_batch(request_ids)

    def has_pending_sparse_flush(self, request_id: int) -> bool:
        """Only an executed verify with a live cache and row can block eviction."""
        if self._sparse_verify_tokens == 1 or request_id not in self._sparse_pending:
            return False
        member = self._sparse_batch_members.get(request_id)
        return (
            member is not None
            and member.cache is self.kv_cache_map.get(request_id)
            and member.cache.is_active
            and bool(self._inflight_draft_lens.get(request_id))
        )

    def seated_pending_sparse_flush_ids(self) -> frozenset[int]:
        """Return IDs that occupy a physical row even when omitted from forward."""
        if self._sparse_verify_tokens == 1:
            return frozenset()
        return frozenset(rid for rid in self._sparse_pending if self.has_pending_sparse_flush(rid))

    def _prepare_sparse_batch(self, request_ids: list[int]) -> None:
        """Publish the scheduled caches before a forward.

        Continuing requests keep their Batch row, membership and sparse GPU residency
        across steps, whatever their input order; departing requests free their rows
        and arriving ones take the lowest free rows. Members write their page indices
        into Batch staging; the runtime's host tables, which dense consumers read,
        receive a snapshot after scheduling.
        """
        if not self._has_sparse_offload_layers():
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Sparse Batch publication must run outside CUDA graph capture")
        if len(request_ids) > self.max_batch_size:
            raise ValueError("Scheduled requests exceed sparse Batch capacity")
        caches = {}
        padding = False
        for request_id in request_ids:
            if is_cuda_graph_dummy_request_id(request_id):
                padding = True
                continue
            if padding:
                raise ValueError("CUDA-graph dummy requests must form a trailing suffix")
            if request_id in caches:
                raise ValueError("Sparse Batch requires unique request IDs")
            cache = self.kv_cache_map.get(request_id)
            if cache is None or not cache.is_active:
                raise ValueError("Sparse Batch requires active scheduled request caches")
            if cache.beam_width != 1:
                raise ValueError("Sparse Batch supports one beam per request")
            if cache.cuda_stream != self._stream.cuda_stream:
                raise RuntimeError("Sparse Batch requires the manager's cache stream")
            if not 0 <= cache.history_length <= cache.capacity:
                raise ValueError("Invalid KVCM history frontier")
            if cache.num_blocks > self.max_blocks_per_seq:
                raise ValueError("Request allocation exceeds sparse Batch page-table capacity")
            if request_id not in self._sparse_batch_members:
                self._check_sparse_history_settled(request_id)
            caches[request_id] = cache

        pending = self.seated_pending_sparse_flush_ids()
        if pending and len(pending.union(caches)) > self.max_batch_size:
            raise ValueError("Scheduled and pending sparse requests exceed Batch capacity")
        dirty = (
            self._sparse_dirty_group_leases.intersection(self._sparse_batch_members)
            if self._sparse_dirty_group_leases
            else frozenset()
        )
        if dirty and dirty & pending & caches.keys():
            raise RuntimeError("Interrupted sparse group left dirty leases with pending flushes")
        batch = self._ensure_sparse_batch()
        try:
            batch.wait_published()
            stream = torch.cuda.current_stream(self._stream.device)
            # Releasing rows and reusing the device mirror both follow the
            # previous forward on ``stream``. Order ``self._stream`` after it
            # before detaching departing rows or publishing the next batch.
            self._stream.wait_stream(stream)
            self._release_sparse_batch(
                rid
                for rid in self._sparse_batch_members
                if rid not in pending and (rid in dirty or rid not in caches)
            )
            for request_id, cache in caches.items():
                member = self._sparse_batch_members.get(request_id)
                if member is None:
                    self._sparse_batch_members[request_id] = _SparseBatchMember(
                        cache=cache, row=batch.add_kv_cache(cache), blocks=cache.num_blocks
                    )
                else:
                    if member.cache is not cache:
                        raise RuntimeError("Sparse Batch row still belongs to another cache")
                    member.blocks = max(member.blocks, cache.num_blocks)
            self._refresh_sparse_page_index_bufs()
            batch.publish()
            stream.wait_stream(self._stream)
            if self._sparse_verify_tokens > 1:
                self._sparse_forward_ids = frozenset(caches)
            self._sparse_batch_prepared = True
        finally:
            if not self._sparse_batch_prepared:
                self._release_sparse_batch(
                    rid for rid in self._sparse_batch_members if rid not in pending
                )

    def get_sparse_batch(self, request_ids: list[int]) -> Batch:
        """Return the published Batch after checking the attention metadata's requests.

        Live requests must match the published forward, excluding pending-only rows. Each
        keeps its own row, which ``prepare_sparse_offload`` maps from the input
        position. CUDA graph padding is a trailing suffix of dummy requests, which map
        to no row. Fetch inputs must use Batch.max_batch_size rows, even when a smaller
        attention profile is executing.
        """
        if self._sparse_batch is None or not self._sparse_batch_prepared:
            raise RuntimeError("Sparse Batch must be prepared before model execution")
        forward = (
            self._sparse_forward_ids
            if self._sparse_verify_tokens > 1
            else self._sparse_batch_members.keys()
        )
        live_ids = request_ids[: len(forward)]
        if (
            len(request_ids) > self._sparse_batch.max_batch_size
            or len(live_ids) != len(forward)
            or set(live_ids) != forward
            or not all(is_cuda_graph_dummy_request_id(req) for req in request_ids[len(forward) :])
        ):
            raise ValueError("Attention requests do not match the published sparse Batch")
        return self._sparse_batch

    def _refresh_sparse_page_index_bufs(self) -> None:
        """Snapshot Batch-owned page indices into the runtime's host tables for dense consumers.

        Copies each member's row up to the widest block count any member has had since
        joining. Past that, both tables hold BAD_PAGE_INDEX for every member: a cache
        writes only below its block count, and its binding filled the rest.
        """
        if not self._sparse_batch_members:
            return
        assert self._sparse_batch is not None
        members = sorted(self._sparse_batch_members.items(), key=lambda item: item[1].row)
        width = max(member.blocks for _, member in members)
        if width == 0:
            return
        slots = torch.tensor(
            [
                self.index_mapper.get_index(request_id) * self.max_beam_width
                for request_id, _ in members
            ],
            dtype=torch.long,
            device="cpu",
        )
        first, last = members[0][1].row, members[-1][1].row
        # Members without free rows between them are one slice; otherwise gather them.
        rows = (
            None
            if last - first + 1 == len(members)
            else torch.tensor([member.row for _, member in members], dtype=torch.long)
        )
        for pool_id in range(self.num_pools):
            table = torch.from_dlpack(self._sparse_batch.coalesced_page_table(pool_id))[:, :width]
            self.host_kv_cache_block_offsets[pool_id, :, 0, :width].index_copy_(
                0, slots, table[first : last + 1] if rows is None else table.index_select(0, rows)
            )

    def _release_sparse_batch(self, request_ids: Iterable[int] | None = None) -> None:
        """Detach departing requests while retaining other members' GPU cache leases."""
        if self._sparse_batch is None:
            return
        self._sparse_batch.wait_published()
        request_ids = list(self._sparse_batch_members if request_ids is None else request_ids)
        for request_id in request_ids:
            member = self._sparse_batch_members.get(request_id)
            if member is None:
                continue
            self._sparse_batch_prepared = False
            self._sparse_batch.remove_kv_cache(member.cache)
            del self._sparse_batch_members[request_id]
            self._sparse_dirty_group_leases.discard(request_id)
            # Removal restores the cache's internal indices. Rebind the runtime's
            # host table so subsequent resizes also reach the dense consumers.
            self._set_page_index_bufs(request_id, member.cache)

    def suspend_request(self, req: llm_request.LlmRequest) -> None:
        if self.has_pending_sparse_flush(req.py_request_id):
            raise RuntimeError("Cannot suspend a sparse cache awaiting verification")
        self._order_sparse_history_update([req])
        self._release_sparse_batch([req.py_request_id])
        super().suspend_request(req)

    def free_resources(self, request: llm_request.LlmRequest, pin_on_release: bool = False) -> None:
        # Cancellation or completion may race a younger forward. Order row
        # release after its writes and discard its speculative suffix.
        self._order_sparse_history_update([request])
        self._release_sparse_batch([request.py_request_id])
        if self._sparse_verify_tokens > 1:
            self._sparse_pending.pop(request.py_request_id, None)
            self._sparse_pre_capacity.pop(request.py_request_id, None)
        if self._sparse_settlement is not None:
            # The cache goes with whatever the host had yet to take up for it.
            self._sparse_settlement.unsettled_steps.pop(request.py_request_id, None)
            self._sparse_settlement.suspended.pop(request.py_request_id, None)
            self._sparse_settlement.expected_history.pop(request.py_request_id, None)
        super().free_resources(request, pin_on_release)

    def release_index_slot(self, request_id: int) -> None:
        if self.has_pending_sparse_flush(request_id):
            raise RuntimeError("Cannot release an index slot awaiting sparse verification")
        self._release_sparse_batch([request_id])
        super().release_index_slot(request_id)

    def shutdown(self) -> None:
        if self._sparse_verify_tokens > 1:
            self._order_sparse_history_update(self._sparse_pending.values())
            self._sparse_pending.clear()
            self._sparse_pre_capacity.clear()
        self._release_sparse_batch()
        self._sparse_dirty_group_leases.clear()
        self._sparse_batch = None
        super().shutdown()

    def keep_growth_blocks(self) -> None:
        # Retaining rejected draft slots could push the next reservation beyond
        # the sparse arena's fixed in-flight span.
        if not self._enable_kv_cache_offload:
            super().keep_growth_blocks()

    def _validate_sparse_history_policy(self) -> None:
        """Check fixed history policies during attention metadata initialization."""
        if self.kv_compression_manages_history or self._has_cp_helix or self.is_draft:
            raise NotImplementedError(
                "Sparse offload requires KV compression, CP Helix, and draft caches disabled"
            )

    def try_commit_blocks(self, request: llm_request.LlmRequest) -> None:
        # Committing can rebase a cache onto pages the reuse tree already holds, which a
        # published Batch row would still name, so a request commits before it is seated.
        if (
            self._enable_kv_cache_offload
            and self.enable_block_reuse
            and request.py_request_id in self._sparse_batch_members
        ):
            raise RuntimeError(
                f"Request {request.py_request_id} commits KV blocks while seated in the "
                "sparse Batch"
            )
        super().try_commit_blocks(request)

    def _can_commit_generation_blocks(self, request: llm_request.LlmRequest) -> bool:
        # A cache stops committing once its received prompt is committed.
        if self._enable_kv_cache_offload:
            return False
        return super()._can_commit_generation_blocks(request)

    def _order_sparse_history_update(self, requests: Iterable[llm_request.LlmRequest]) -> None:
        """Order writeback after all model producers and attention readers.

        The executor orders its calling stream after model forward.
        Join it onto the cache stream before flushing completed units or resizing
        request caches. prepare_sparse_batch() supplies the reverse dependency
        for the next forward.
        """
        if not self._enable_kv_cache_offload:
            return
        active = False
        for request in requests:
            cache = self.kv_cache_map.get(request.py_request_id)
            if cache is None or not cache.is_active:
                continue
            if cache.cuda_stream != self._stream.cuda_stream:
                raise RuntimeError("Sparse history updates require the manager's cache stream")
            active = True
        if active:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Sparse history updates must run outside CUDA graph capture")
            self._stream.wait_stream(torch.cuda.current_stream(self._stream.device))

    def update_context_resources(self, scheduled_batch: ScheduledRequests) -> None:
        self._release_sparse_batch(
            request.py_request_id for request in scheduled_batch.context_requests
        )
        self._order_sparse_history_update(scheduled_batch.context_requests)
        super().update_context_resources(scheduled_batch)

    def defers_generation_resume(self, req: llm_request.LlmRequest) -> bool:
        # A detached row would be reseeded from host history. Until the last
        # forward is taken up, only its old device row had the accepted count.
        return (
            self._enable_kv_cache_offload
            and self._sparse_settlement is not None
            and req.py_request_id in self._sparse_settlement.unsettled_steps
            and req.py_request_id not in self._sparse_batch_members
        )

    def try_allocate_generation(self, req: llm_request.LlmRequest) -> bool:
        """Reserve a decode request's next input tokens unless they are already reserved.

        Where the host raises history right after each forward, a cache holding
        capacity beyond its history at scheduling time has already reserved this
        step. Attention-DP padding dummies are created that way. Growing such a
        cache again would exceed the manager config's ``sparse_max_in_flight_tokens``,
        the bound on the tokens between capacity and history. No growth is recorded,
        so a skipped step reverts nothing.

        Where history follows what a step keeps, a step the scheduler reserves stays
        in flight until ``update_resources`` takes up what it kept, and the cache's
        own history is behind until then, so a step reserves its tokens the ordinary
        way. With no step in flight the history is settled, and a cache whose
        capacity already covers a step's input tokens and extra KV positions has
        reserved this step: the attention-DP padding dummy again, which reserved
        twice would pass the bound without the overlap scheduler. A request that was
        suspended with a step the host had not taken up is brought up to date first.

        A step a KV-moving connector kept (`keep_generation_allocation`) also
        leaves capacity beyond history, but goes to the base manager, which
        reuses the retained allocation when retrying the step. Separate-draft
        verification excludes KV-moving connectors at construction.
        """
        if self._enable_kv_cache_offload:
            if self._sparse_batch is not None:
                self._sparse_batch.wait_published()
            cache = self.kv_cache_map.get(req.py_request_id)
            if self._sparse_verify_tokens > 1:
                if cache is None:
                    self._last_gen_alloc_was_active = False
                    return False
                if req.py_request_id in self._retained_generation_allocations:
                    raise RuntimeError("Cannot verify a connector-owned sparse reservation")
                return self._reserve_sparse_verify(req, cache)
            if self._sparse_history_follows_acceptance:
                if cache is not None and not self._resume_and_restore(req.py_request_id, cache):
                    return False
                already_reserved = (
                    cache is not None
                    and req.is_attention_dp_dummy
                    and not self._inflight_draft_lens.get(req.py_request_id)
                    and cache.capacity - cache.history_length
                    >= self._generation_kv_capacity_headroom
                )
            else:
                already_reserved = (
                    cache is not None and cache.is_active and cache.capacity > cache.history_length
                )
            if already_reserved and req.py_request_id not in self._retained_generation_allocations:
                return True
        return super().try_allocate_generation(req)

    def _rollback_sparse_resume(self, req: llm_request.LlmRequest, was_active: bool) -> None:
        if was_active:
            return
        # A pending load still owns its destination pages.
        connector = self.kv_connector_manager
        if connector is None or not connector.has_pending_load(req):
            self.suspend_request(req)

    def _reserve_sparse_verify(self, req: llm_request.LlmRequest, cache: _KVCache) -> bool:
        if (
            req.is_dummy
            and cache.is_active
            and cache.capacity >= cache.history_length + self._sparse_verify_tokens
        ):
            # Pre-sized dummy requests (e.g. ADP/graph warmup) are skipped in
            # update_forward_resources and must not insert verify bookkeeping.
            return True
        rid = req.py_request_id
        widths = self._inflight_draft_lens.get(rid, [])
        if rid in self._sparse_pending and self._sparse_pending[rid] is not req:
            raise RuntimeError("Cannot reassign a request ID awaiting sparse verification")
        if rid in self._sparse_pre_capacity or len(widths) >= 2:
            raise RuntimeError("Sparse verification supports two outstanding forwards")
        # DSpark may restore the full graph width after admission without a
        # second resize callback. Reserve that width before publishing any row.
        draft = self._sparse_verify_tokens - 1
        if not 0 <= self._generation_draft_slots(req) <= draft:
            raise ValueError("Draft width exceeds the sparse verification limit")
        was_active = cache.is_active
        if not self._resume_and_restore(rid, cache):
            self._last_gen_alloc_was_active = False
            return False
        if not self._ensure_generation_beam_width(req, cache):
            self._last_gen_alloc_was_active = was_active
            self._rollback_sparse_resume(req, was_active)
            return False
        before = cache.capacity
        required = cache.history_length + sum(1 + width for width in widths) + 1 + draft
        if before < required:
            if not cache.resize(required):
                self._last_gen_alloc_was_active = was_active
                self._rollback_sparse_resume(req, was_active)
                return False
            self._fill_fresh_kv_pages(rid)
            self._log_window_crossing(req, cache, before, required, "generation")
        self._sparse_pre_capacity[rid] = before
        if not req.is_dummy:
            self._allocated_draft_lens[rid] = draft
            self._inflight_draft_lens.setdefault(rid, []).append(draft)
        return True

    def _resume_and_restore(
        self, req_id: int, kv_cache, optional_reuse_groups=None, *, optional_reuse_endpoints=None
    ) -> bool:
        if not super()._resume_and_restore(
            req_id,
            kv_cache,
            optional_reuse_groups,
            optional_reuse_endpoints=optional_reuse_endpoints,
        ):
            return False
        self._settle_suspended_sparse_history(req_id, kv_cache)
        return True

    def _settle_suspended_sparse_history(self, request_id: int, cache: _KVCache) -> None:
        """Take up the step a request was suspended before the host had read.

        ``update_resources`` recorded where that step left the request's history and
        the capacity it did not use, since a suspended cache cannot be resized. The
        units below that history were written back before the request left the Batch,
        so raising the cache's history here is all that is left.
        """
        settlement = self._sparse_settlement
        if settlement is None or request_id not in settlement.suspended:
            return
        history_length, unused_capacity = settlement.suspended[request_id]
        if not cache.resize(cache.capacity - unused_capacity, history_length):
            raise ValueError(
                f"Failed to bring sparse KV history for resumed request {request_id} up to "
                f"{history_length} tokens"
            )
        del settlement.suspended[request_id]

    def _check_sparse_history_settled(self, request_id: int) -> None:
        """Refuse to seat a request whose own history is behind the device's.

        A Batch row is seeded from the cache's history. Seated with a step the host has
        not taken up, the request would start below units that are already in its host
        pages, and the fetch would treat them as still in flight.
        """
        settlement = self._sparse_settlement
        if settlement is None or not self._sparse_history_follows_acceptance:
            return
        if settlement.unsettled_steps.get(request_id) or request_id in settlement.suspended:
            raise RuntimeError(
                f"Request {request_id} joins the sparse Batch before the host has taken up "
                "the tokens its last step kept"
            )

    def revert_allocate_generation(self, req: llm_request.LlmRequest) -> None:
        # Only the revert shrinks the cache and must wait for the published
        # batch; keeping a skipped step's allocation frees no page.
        if self._sparse_batch is not None:
            self._sparse_batch.wait_published()
        rid = req.py_request_id
        if self._sparse_verify_tokens > 1 and rid in self._sparse_pre_capacity:
            before = self._sparse_pre_capacity.pop(rid)
            self._undo_generation_step(req)
            widths = self._inflight_draft_lens.get(rid)
            if widths:
                widths.pop()
                if widths:
                    self._allocated_draft_lens[rid] = widths[-1]
                else:
                    del self._inflight_draft_lens[rid]
                    self._allocated_draft_lens.pop(rid, None)
            else:
                self._inflight_draft_lens.pop(rid, None)
                self._allocated_draft_lens.pop(rid, None)
            cache = self.kv_cache_map.get(rid)
            if cache is not None and cache.is_active and cache.capacity > before:
                if not cache.resize(before):
                    raise RuntimeError(f"Cannot undo sparse reservation for request {rid}")
                self._after_shrink(rid, cache)
            return
        if self.has_pending_sparse_flush(rid):
            # An already executed forward is never a rollback candidate.
            return
        super().revert_allocate_generation(req)

    def update_forward_resources(
        self,
        scheduled_batch: ScheduledRequests,
        *,
        wait_for_input_copy: Callable[[], None],
        forward_outputs: Mapping[str, object] | None = None,
    ) -> None:
        """Advance sparse decode history from executed inputs before the next schedule.

        The KV of a step's input tokens is produced by this forward; the sampled
        output has no KV yet. Queue writeback after the forward on the cache
        stream, independently of when the executor consumes sampling results.

        With one input token per request the history advances by one and the host
        raises it here. Where a step keeps a prefix of its input tokens, the count is
        ``forward_outputs["new_tokens_lens"]`` and the device advances by it; see
        ``_advance_sparse_history_on_device``. Separate-draft verification waits
        for host acceptance while retaining the seated row and its published page
        indices.
        """
        if not self._enable_kv_cache_offload or not scheduled_batch.generation_requests:
            return
        if self._sparse_verify_tokens > 1:
            # No page mutation here. The executor joins the input copy before
            # processing the previous batch and before the next schedule.
            for request in scheduled_batch.generation_requests:
                rid = request.py_request_id
                if request.is_dummy:
                    self._sparse_pre_capacity.pop(rid, None)
                    continue
                if request.is_disagg_generation_init_state:
                    continue
                if rid not in self._sparse_forward_ids or rid not in self._sparse_pre_capacity:
                    raise RuntimeError(f"Missing sparse verify reservation for request {rid}")
                del self._sparse_pre_capacity[rid]
                self._sparse_pending[rid] = request
            self._sparse_batch_prepared = False
            return
        if self._sparse_history_follows_acceptance:
            self._advance_sparse_history_on_device(scheduled_batch, forward_outputs)
            return
        wait_for_input_copy()
        self._order_sparse_history_update(scheduled_batch.generation_requests)
        # Before any history moves: the write-back reads
        # the converted indices the Batch published, so it has to run while the members are
        # still seated. A row that is not advancing repeats its own history, which asks for
        # nothing.
        batch = self._sparse_batch
        if batch is not None:
            batch.wait_published()
            histories = [0] * batch.max_batch_size
            for member in self._sparse_batch_members.values():
                histories[member.row] = member.cache.history_length
            for request in scheduled_batch.generation_requests:
                member = self._sparse_batch_members.get(request.py_request_id)
                if member is not None and member.cache.is_active:
                    histories[member.row] = member.cache.history_length + 1
            batch.flush_sparse_units(histories)

        # The flush watermark belongs to the attached Batch row. Keep membership
        # until resize has checked it and advanced the request's history.
        for request in scheduled_batch.generation_requests:
            request_id = request.py_request_id
            cache = self.kv_cache_map.get(request_id)
            if cache is None or not cache.is_active:
                continue
            history_length = cache.history_length + 1
            if history_length > cache.capacity:
                raise ValueError(f"Sparse decode request {request_id} has no reserved input token")
            if not cache.resize(None, history_length):
                raise ValueError(
                    f"Failed to advance sparse KV history for request {request_id} "
                    f"to {history_length} tokens after model forward"
                )
            self._allocated_draft_lens.pop(request_id, None)
            # This step's allocation is settled here rather than in update_resources.
            inflight = self._inflight_draft_lens.get(request_id)
            if inflight:
                inflight.pop(0)
                if not inflight:
                    del self._inflight_draft_lens[request_id]
        self._sparse_batch_prepared = False

    def _flush_sparse_verification(self, requests: Iterable[llm_request.LlmRequest]) -> None:
        """Flush only the oldest step's committed input prefix before shrinking it."""
        # A completion may outlive cancellation or request ID reuse. Never settle
        # a different request's row, even if its numeric ID is identical.
        ready = [req for req in requests if self._sparse_pending.get(req.py_request_id) is req]
        if not ready:
            return
        self._order_sparse_history_update(ready)
        batch = self._sparse_batch
        if batch is None:
            raise RuntimeError("A pending sparse verify lost its Batch")
        batch.wait_published()
        histories = [0] * batch.max_batch_size
        for member in self._sparse_batch_members.values():
            histories[member.row] = member.cache.history_length
        updates: dict[int, tuple[int, int]] = {}
        for request in ready:
            rid = request.py_request_id
            if not self.has_pending_sparse_flush(rid) or rid in updates:
                raise RuntimeError(f"Missing or duplicate pending sparse row for request {rid}")
            member = self._sparse_batch_members[rid]
            widths = self._inflight_draft_lens[rid]
            # The newest sampled token has no KV. The same absolute frontier
            # as dense generation also handles truncation at EOS or max_tokens.
            history = self._generation_history_length(request)
            old = member.cache.history_length
            accepted = request.py_num_accepted_draft_tokens
            if (
                history is None
                or not 0 <= accepted <= widths[0]
                or not old <= history <= old + 1 + accepted
            ):
                raise ValueError(f"Invalid sparse acceptance frontier for request {rid}")
            capacity = history + sum(1 + d for d in widths[1:])
            if capacity > member.cache.capacity:
                raise RuntimeError(f"Sparse verification exceeds capacity for request {rid}")
            histories[member.row] = history
            updates[rid] = (capacity, history)
        batch.flush_sparse_units(histories)
        for rid, (capacity, history) in updates.items():
            cache = self.kv_cache_map[rid]
            if not cache.resize(capacity, history):
                raise RuntimeError(f"Cannot advance verified sparse history for request {rid}")
            self._after_shrink(rid, cache)
            widths = self._inflight_draft_lens[rid]
            widths.pop(0)
            if not widths:
                del self._inflight_draft_lens[rid]
                del self._allocated_draft_lens[rid]
                del self._sparse_pending[rid]
            elif rid in self._sparse_pre_capacity:
                # The older step settled before the newer admission executed.
                self._sparse_pre_capacity[rid] = history
                del self._sparse_pending[rid]
            if rid not in self._sparse_pending and rid in self._sparse_dirty_group_leases:
                self._release_sparse_batch([rid])
        self._sparse_batch_prepared = False

    def _advance_sparse_history_on_device(
        self, scheduled_batch: ScheduledRequests, forward_outputs: Mapping[str, object] | None
    ) -> None:
        """Queue the write-back of what each request kept of this step, by the forward's count.

        The forward writes every input token of a request and keeps a prefix of them:
        ``new_tokens_lens`` holds, per forward output row, the input tokens whose KV
        stays. The host reads it with the step's sampling results, which may be after
        the next forward is enqueued, so the native Batch takes the count from the
        device: it writes back the units each row keeps and advances the history the
        next forward reads. The caches' own histories follow in ``update_resources``.

        Nothing here writes a host page table, so this does not wait for the model's
        input copy.
        """
        batch = self._sparse_batch
        if batch is None or not self._sparse_batch_members:
            return
        outputs = forward_outputs or {}
        kept = outputs.get("new_tokens_lens")
        if not isinstance(kept, torch.Tensor):
            raise RuntimeError(
                "Sparse offload advances history by the tokens a step keeps, which the "
                "forward reports as new_tokens_lens; this forward reported none"
            )
        settlement = self._sparse_settlement
        assert settlement is not None
        batch_rows = outputs.get("sparse_batch_rows")
        if not isinstance(batch_rows, torch.Tensor):
            raise RuntimeError(
                "Sparse history advancement requires the forward's sparse Batch row map"
            )
        # prepare_resources refuses every context request that runs a forward here, so the
        # forward's first rows are the live members', in the order of the row map, and
        # graph padding follows them.
        if any(
            not request.is_disagg_generation_init_state
            for request in scheduled_batch.context_requests
        ):
            raise RuntimeError(
                "Sparse history advancement takes the forward's rows for generation requests "
                "only; this forward also ran context requests"
            )
        live = len(self._sparse_batch_members)
        if kept.shape[0] < live:
            raise ValueError(
                f"The forward reported kept tokens for {kept.shape[0]} rows, fewer than the "
                f"{live} its scheduled requests take"
            )
        self._order_sparse_history_update(scheduled_batch.generation_requests)
        if SPARSE_OFFLOAD_DEBUG_ASSERT:
            self._record_sparse_device_history(batch)
        with torch.cuda.stream(self._stream):
            kept.record_stream(self._stream)
            batch_rows.record_stream(self._stream)
            counts = kept[:live].to(torch.int32).contiguous()
            batch.advance_sparse_history(counts, batch_rows[:live])
        for request_id in self._sparse_batch_members:
            settlement.unsettled_steps[request_id] = (
                settlement.unsettled_steps.get(request_id, 0) + 1
            )
        self._sparse_batch_prepared = False

    def _record_sparse_device_history(self, batch: Batch) -> None:
        """Read the device's histories before a step advances them, for the debug comparison.

        Waits for the cache stream, so it is opt-in. A member with no step left to take up
        must already agree with the device. One with a step outstanding is compared when
        ``update_resources`` takes that step up.
        """
        settlement = self._sparse_settlement
        assert settlement is not None
        self._stream.synchronize()
        device_history = torch.from_dlpack(batch.history_lengths()).tolist()
        for request_id, member in self._sparse_batch_members.items():
            on_device = device_history[member.row]
            if settlement.unsettled_steps.get(request_id):
                settlement.expected_history[request_id] = on_device
            elif member.cache.history_length != on_device:
                raise RuntimeError(
                    f"Sparse KV history for request {request_id} is {member.cache.history_length} "
                    f"tokens on the host and {on_device} on the device"
                )

    def update_resources(
        self,
        scheduled_batch: ScheduledRequests,
        attn_metadata=None,
        kv_cache_dtype_byte_size: float | None = None,
    ) -> None:
        if self._enable_kv_cache_offload:
            if self._sparse_verify_tokens > 1:
                self._flush_sparse_verification(scheduled_batch.generation_requests)
                return
            if not self._sparse_history_follows_acceptance:
                # A step of one token per request has no speculative slots to rewind.
                # History follows forward completion; delayed sampling updates must
                # neither rewind it nor detach the Batch prepared for a later forward.
                return
            self._note_sparse_steps_taken_up(scheduled_batch)
            if self._sparse_batch is not None:
                # The resizes below write the members' staged page-index rows, and the
                # Batch prepared for a later forward may still be uploading them.
                self._sparse_batch.wait_published()
        super().update_resources(scheduled_batch, attn_metadata, kv_cache_dtype_byte_size)
        if self._enable_kv_cache_offload and SPARSE_OFFLOAD_DEBUG_ASSERT:
            self._check_sparse_history_taken_up(scheduled_batch)

    def _note_sparse_steps_taken_up(self, scheduled_batch: ScheduledRequests) -> None:
        """Release the scheduler deferral for each step the host has consumed."""
        settlement = self._sparse_settlement
        assert settlement is not None
        for request in scheduled_batch.generation_requests:
            request_id = request.py_request_id
            steps = settlement.unsettled_steps.get(request_id, 0)
            if steps > 1:
                settlement.unsettled_steps[request_id] = steps - 1
            else:
                settlement.unsettled_steps.pop(request_id, None)

    def _update_suspended_generation(
        self, request: llm_request.LlmRequest, step_draft_slots: int | None
    ) -> None:
        settlement = self._sparse_settlement
        if settlement is None:
            return super()._update_suspended_generation(request, step_draft_slots)
        request_id = request.py_request_id
        _, rewind = self._generation_step_rewind(request, step_draft_slots)
        _, unused = settlement.suspended.get(request_id, (0, 0))
        settlement.suspended[request_id] = (request.max_beam_num_tokens - 1, unused + rewind)

    def _check_sparse_history_taken_up(self, scheduled_batch: ScheduledRequests) -> None:
        """Compare each cache's history with what the device advanced it to.

        A request that finished inside the tokens its last step kept stops counting at
        the token it finished on, so its history is behind the device's and stays there.
        So does the history of a request whose step had non-finite logits: the host takes
        none of the step's tokens, and the executor fails the request next.
        """
        settlement = self._sparse_settlement
        if settlement is None:
            return
        for request in scheduled_batch.generation_requests:
            expected = settlement.expected_history.pop(request.py_request_id, None)
            cache = self.kv_cache_map.get(request.py_request_id)
            if expected is None or cache is None or not cache.is_active:
                continue
            if request.state == LlmRequestState.GENERATION_COMPLETE:
                continue
            if getattr(request, "py_nonfinite_logits", False):
                continue
            if cache.history_length != expected:
                raise RuntimeError(
                    f"Sparse KV history for request {request.py_request_id} is "
                    f"{cache.history_length} tokens on the host and {expected} on the device"
                )

    # ------------------------------------------------------------------
    # Arena descriptors
    # ------------------------------------------------------------------

    def _sparse_arena_layout(self) -> _SparseArenaLayout:
        """Re-derive KVCM's arena walk: configuration layer order, then declaration
        order within each pool. Host coalesced-buffer order is not used here."""
        pool_indices = {
            buffer_id: pool_index
            for group in self.impl.pool_group_descs
            for variant in group.slot_desc.variants
            for pool_index, coalesced in enumerate(variant.coalesced_buffers)
            for buffer_id in coalesced.buffer_ids
        }
        layer_configs = {
            layer.layer_id: layer
            for layer in self.impl.init_config.layers
            if isinstance(layer, AttentionLayerConfig)
        }
        sparse_pool_buffers: dict[tuple[LayerGroupId, int], list[BufferId]] = defaultdict(list)
        max_units_by_group: dict[LayerGroupId, int] = defaultdict(int)
        for layer_config in layer_configs.values():
            cache = layer_config.sparse_cache
            if cache is None:
                continue
            group_id = self.impl.get_layer_group_id(layer_config.layer_id)
            for buffer in layer_config.buffers:
                if buffer.is_sparse:
                    buffer_id = BufferId(layer_config.layer_id, buffer.role)
                    sparse_pool_buffers[group_id, pool_indices[buffer_id]].append(buffer_id)
                    max_units_by_group[group_id] = max(
                        max_units_by_group[group_id], cache.max_cached_units
                    )
        positions = {
            buffer_id: (len(buffers), position)
            for buffers in sparse_pool_buffers.values()
            for position, buffer_id in enumerate(buffers)
        }
        # The Batch owns the arenas and sizes them for its rows, so the lease count is
        # its capacity. A constraint describes a batch the manager must be able to hold,
        # not the arena's extent.
        max_leases = self.max_batch_size
        return _SparseArenaLayout(
            pool_indices=pool_indices,
            layer_configs=layer_configs,
            positions=positions,
            max_units_by_group=dict(max_units_by_group),
            max_leases=max_leases,
        )

    def _build_sparse_offload_descriptor(
        self,
        layout: _SparseArenaLayout,
        layer_id: LayerId,
        data_role: DataRole,
        *,
        unit_tokens: int,
        scale_role: DataRole | None = None,
        selection_owner: int | None = None,
        name: str,
    ) -> SparseOffloadLayerDescriptor:
        """Describe one layer's complete sparse fetch buffer set.

        KVCM orders buffers by pool index, retaining declaration order within
        each pool. Pool addresses and page-index scales describe host storage;
        they do not transform the physical arena indices returned by fetch.

        Args:
            layout: The manager's arena layout.
            layer_id: The KVCM layer holding the data buffer.
            data_role: The buffer attention reads, by arena row.
            unit_tokens: Original tokens one selection unit covers.
            scale_role: A block-scale buffer that must share the data's arena rows.
            selection_owner: The model layer that resolves this layer's selection,
                or None where the layer selects for itself. Must agree with the
                layer's configured ``selection_id``, since that is what decides
                whether the manager gives the layers one resident set.
            name: The model layer, for messages.
        """
        if not self.impl.is_sparse(layer_id, data_role):
            raise ValueError(f"{name}'s {data_role} buffer must be sparse")
        units_per_page = self.impl.get_sparse_cache_units_per_page(layer_id)
        if units_per_page <= 0 or self.tokens_per_block != units_per_page * unit_tokens:
            raise ValueError(
                f"{name}: a page of {self.tokens_per_block} tokens must hold whole "
                f"selection units of {unit_tokens} tokens"
            )
        # A layer may hold a dense buffer beside the one it fetches through, so take
        # only the sparse buffers: the dense ones are not fetched through the cache.
        layer_config = layout.layer_configs[layer_id]
        cache = layer_config.sparse_cache
        init_config = self.impl.init_config
        if (
            cache is None
            or self._sparse_offload_topk is None
            or cache.max_cached_units <= 0
            or cache.num_selected_blocks != self._sparse_offload_topk
            or (
                self._sparse_verify_tokens > 1
                and (
                    unit_tokens != 1
                    or init_config.sparse_queries_per_request != self._sparse_verify_tokens
                    or init_config.sparse_max_in_flight_tokens != self._sparse_max_input_tokens
                )
            )
        ):
            raise ValueError(
                "A sparse layer must configure the runtime's selection width and cache capacity"
            )
        if (cache.selection_id is None) != (selection_owner is None):
            raise ValueError(
                f"{name}: a layer shares a selection exactly when it names a selection_id; "
                f"got selection_id={cache.selection_id} and owner={selection_owner}"
            )
        buffers = [
            BufferId(layer_id, buffer.role) for buffer in layer_config.buffers if buffer.is_sparse
        ]
        data_id = BufferId(layer_id, data_role)
        if data_id not in buffers:
            raise ValueError(f"{name}'s sparse buffers must include {data_role}")
        buffers.sort(key=layout.pool_indices.__getitem__)
        scale_id = BufferId(layer_id, scale_role) if scale_role is not None else None
        if scale_id is not None:
            if scale_id not in buffers:
                raise ValueError(f"{name} requires a sparse block-scale buffer")
            data_layout = layout.positions[data_id]
            scale_layout = layout.positions[scale_id]
            if data_layout != scale_layout:
                raise ValueError(
                    f"{name}: the sparse data and scale arenas must have matching buffer "
                    "counts and positions, including padding, to share physical indices; "
                    f"got {data_layout} and {scale_layout}."
                )
        # A sparse buffer's size is a whole page; its arena region holds units.
        unit_bytes = {buffer.role: buffer.size // units_per_page for buffer in layer_config.buffers}
        group_id = self.impl.get_layer_group_id(layer_id)
        max_units = layout.max_units_by_group[group_id]
        reserved_units = (max_units + units_per_page - 1) // units_per_page * units_per_page
        arena_bases = tuple(
            self._sparse_arena_base(buffer.layer_id, buffer.role) for buffer in buffers
        )
        padding_regions = []
        for buffer, base in zip(buffers, arena_bases):
            if buffer == data_id or (scale_id is not None and buffer == scale_id):
                continue
            pool_count, position = layout.positions[buffer]
            buffer_bytes = reserved_units * unit_bytes[buffer.role]
            padding_regions.append(
                SparseOffloadPaddingRegion(
                    base_address=base + position * buffer_bytes,
                    bytes_per_lease=buffer_bytes,
                    lease_stride=pool_count * buffer_bytes,
                )
            )
        return SparseOffloadLayerDescriptor(
            buffer_ids=tuple(buffers),
            arena_base_addresses=arena_bases,
            arena_row_counts=tuple(
                layout.max_leases * layout.positions[buffer][0] * reserved_units
                for buffer in buffers
            ),
            data_buffer_index=buffers.index(data_id),
            scale_buffer_index=buffers.index(scale_id) if scale_id is not None else None,
            group_id=group_id,
            unit_tokens=unit_tokens,
            padding_regions=tuple(padding_regions),
            selection_owner=selection_owner,
            selection_id=cache.selection_id if self._sparse_verify_tokens > 1 else None,
        )

    def _initialize_sparse_arena_padding(
        self, layers: dict[int, SparseOffloadLayerDescriptor]
    ) -> None:
        """Initialize unused roles once, before requests can acquire arena leases.

        The arena's per-pool lease strides follow its configuration, independently
        of host page capacities. Views cover only padding buffers; real KV and
        scale buffers are initialized by their producers. KVCM owns these allocations.
        """
        regions = [region for layer in layers.values() for region in layer.padding_regions]
        if not regions:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Sparse arena padding must be initialized before graph capture")
        max_leases = self.max_batch_size
        with torch.cuda.device(self._stream.device), torch.cuda.stream(self._stream):
            for region in regions:
                convert_to_torch_tensor(
                    TensorWrapper(
                        region.base_address,
                        torch.uint8,
                        (max_leases, region.bytes_per_lease),
                        strides=(region.lease_stride, 1),
                    )
                ).zero_()
        # Construction completes before any producer or captured graph can use the arena.
        self._stream.synchronize()

    # ------------------------------------------------------------------
    # Per-step offload operations
    # ------------------------------------------------------------------

    @nvtx_range_debug("prepare_sparse_offload")
    def prepare_sparse_offload(
        self,
        state: SparseOffloadState,
        request_ids: list[int],
        *,
        beam_width: int,
    ) -> None:
        """Bind the published Batch and refresh the per-step mapping outside capture.

        Scheduling publishes the page tables and watermarks by Batch row. This maps
        each request in ``request_ids``, the attention metadata's input order, to its
        row, and sets the active count. The native Batch and its device views persist
        across steps and graph profiles; only trailing dummy requests may extend the
        scheduled requests, and they map to no row. This prepares fetch metadata, not
        write destinations.
        """
        state.prepared = False
        state.write_layer = None
        if not self._enable_kv_cache_offload or beam_width != 1:
            raise ValueError("Sparse offload preparation requires offload enabled and beam width 1")
        with torch.cuda.device(state.selected_history_units.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Sparse offload metadata must be prepared outside graph capture")
            batch = self.get_sparse_batch(request_ids)
            if batch.max_batch_size != state.selected_history_units.shape[0]:
                raise ValueError("Sparse fetch buffers must use the native Batch capacity")
            if state.batch is not None and state.batch is not batch:
                raise RuntimeError(
                    "Sparse Batch allocation must remain stable across graph replays"
                )
            torch.cuda.current_stream().wait_stream(self._stream)
            if state.batch is None:
                state.history_lengths = torch.from_dlpack(batch.history_lengths())
                state.batch = batch
            live = (
                len(self._sparse_forward_ids)
                if self._sparse_verify_tokens > 1
                else len(self._sparse_batch_members)
            )
            if self._sparse_dirty_group_leases and self._sparse_dirty_group_leases.intersection(
                self._sparse_forward_ids if self._sparse_verify_tokens > 1 else request_ids[:live]
            ):
                raise RuntimeError(
                    "Interrupted sparse selection group requires releasing affected Batch leases"
                )
            state.expected_follower = state.resolve_stream = None
            rows = [self._sparse_batch_members[request_id].row for request_id in request_ids[:live]]
            rows += [-1] * (batch.max_batch_size - live)
            host_rows = torch.tensor(
                rows,
                dtype=torch.int32,
                device="cpu",
                pin_memory=prefer_pinned() and state.batch_rows.is_cuda,
            )
            state.batch_rows.copy_(host_rows, non_blocking=True)
            state.active_request_count.fill_(live)
            if self._sparse_verify_tokens <= 1:
                state.selected_history_units.fill_(BAD_PAGE_INDEX)
                if state.selected_unit_masks is not None:
                    state.selected_unit_masks.fill_(0)
                for out in state.fetched_indices.values():
                    out.fill_(BAD_PAGE_INDEX)
                for out in state.write_indices.values():
                    out.fill_(BAD_PAGE_INDEX)
        state.prepared = True

    def prepare_sparse_write_indices(
        self, state: SparseOffloadState, layer_idx: int
    ) -> torch.Tensor:
        """Reserve this layer's in-flight arena rows on the current stream.

        Return int32[B, F, U] in Batch row order, with columns assigned by
        ``Batch.sparse_out_slots`` and cached in ``state.out_slots[layer_idx]``.
        Buffers with matching arena indices share a column; unused columns are
        untouched. Entry ``i`` of a used column is the arena row of unit
        ``history_units + i``, and -1 where that unit is not in flight.
        A writer addressing requests by input position
        reads request i's entries at Batch row ``state.batch_rows[i]``, for example
        through ``gather_sparse_batch_rows``. The caller must join Batch publication
        before this call. Reservation must finish before either the writer or
        the history fetch; they may run concurrently because fetch excludes the
        protected in-flight rows. Both must finish before attention or a history
        update. Layers with ``include_partial_units`` restore a growing block's
        host prefix here when the block is not already resident.

        Data and scale buffers use the same column when their arena indices coincide;
        the output-slot mapping follows the arena geometry and requires no device read.
        """
        if not self._enable_kv_cache_offload or not state.prepared or state.batch is None:
            raise RuntimeError("Sparse writes require prepared decode metadata")
        descriptor = state.layers[layer_idx]
        out = state.write_indices[len(descriptor.buffer_ids)]
        if self._sparse_verify_tokens > 1 and (
            out.shape
            != (
                state.batch.max_batch_size,
                len(descriptor.buffer_ids),
                self._sparse_max_input_tokens,
            )
            or not out.is_contiguous()
            or out.dtype != torch.int32
            or not out.is_cuda
        ):
            raise ValueError("Sparse verification requires full contiguous CUDA int32 write slots")
        state.write_layer = None
        with torch.cuda.device(out.device):
            if layer_idx not in state.out_slots:
                state.out_slots[layer_idx] = tuple(
                    state.batch.sparse_out_slots(list(descriptor.buffer_ids))
                )
            state.batch.prepare_sparse_write_indices(
                buffers=descriptor.buffer_ids,
                out=out,
                stream=CudaStream(torch.cuda.current_stream().cuda_stream),
            )
        state.write_layer = layer_idx
        return out

    @nvtx_range_debug("fetch_sparse_indices")
    def fetch_sparse_indices(
        self,
        state: SparseOffloadState,
        layer_idx: int,
        topk_indices: torch.Tensor,
        request_indices: torch.Tensor,
        unit_lengths: torch.Tensor,
        unit_masks: torch.Tensor | None = None,
        *,
        preselected: bool = False,
        write_out: bool = True,
    ) -> torch.Tensor:
        """Fetch one layer's history into compact per-buffer arena indices.

        Inputs are CUDA int32: top-k unit ordinals [N, K], each query's request
        by input position [N], and selectable unit counts [R] by input position.
        A request's queries are consecutive, at most ``state.queries_per_request``
        (Q) of them; the prepared ``state.batch_rows`` maps each request to its
        Batch row. N and R may be smaller than the Batch allows.

        ``unit_masks`` is int32 [N, K], aligned with ``topk_indices``: the chunks (KV heads) that
        read each selected unit, one bit per chunk. A layout that holds one chunk per unit passes
        None. Every reader of a unit must be named, because a resident cell is complete only for
        the chunks fetched into it; the fetch copies just the named chunks the cell lacks.

        When ``preselected=True`` (for a single-chunk verify leader whose caller already
        populated ``state.selected_history_units`` via fused deduplication and scatter), skips the
        redundant ``select_sparse_history_units`` launch and chains directly into native resolve.
        When ``write_out=False`` (for shared-selection followers that advance attention slots by
        constant arena displacement), skips ``sparseOutIndexKernel`` inside
        ``fetch_resolved_pages`` while still executing the layer's history cell copies.

        Return int32[B, F, Q*K] in Batch row order and descriptor.buffer_ids order,
        the i-th query of a request in columns [i*K, (i+1)*K). All of a request's
        selections are resolved together, so a unit several of them name is
        fetched once and each names the same arena row.
        Each index is relative to that buffer's sparse arena base. Top-k slots
        keep their order; padding and in-flight selections produce -1. Attention
        must supply the in-flight write index separately, without treating this
        output as an ordinal-indexed page table or rescaling its indices.

        The caller joins selection producers and write reservation before this
        call, and joins the fetch before consuming its output on another stream.
        Output storage is reused by subsequent layers after attention consumes it.
        """
        if (
            not self._enable_kv_cache_offload
            or not state.prepared
            or state.batch is None
            or state.history_lengths is None
        ):
            raise RuntimeError("Sparse fetch requires prepared decode metadata")
        descriptor = state.layers[layer_idx]
        with torch.cuda.device(state.selected_history_units.device):
            stream_id = torch.cuda.current_stream().cuda_stream
            owner = descriptor.selection_owner
            follower = self._sparse_verify_tokens > 1 and owner is not None and owner != layer_idx
            if self._sparse_verify_tokens > 1:
                expected = state.expected_follower
                if expected != (layer_idx if follower else None) or (
                    follower and stream_id != state.resolve_stream
                ):
                    raise RuntimeError("Finish sparse group fetches in order on the resolve stream")
            # Followers must use the exact same union as the owner. Their payload
            # is copied independently before another resolve replaces the miss list.
            if (owner is None or owner == layer_idx) and not (
                preselected and unit_masks is None and state.selected_unit_masks is None
            ):
                select_sparse_history_units(
                    topk_indices,
                    request_indices,
                    state.batch_rows,
                    state.active_request_count,
                    unit_lengths,
                    state.history_lengths,
                    state.selected_history_units,
                    unit_tokens=descriptor.unit_tokens,
                    queries_per_request=state.queries_per_request,
                    masks=unit_masks,
                    masks_out=state.selected_unit_masks,
                )
            out = state.fetched_indices[len(descriptor.buffer_ids)]
            if layer_idx not in state.out_slots:
                state.out_slots[layer_idx] = tuple(
                    state.batch.sparse_out_slots(list(descriptor.buffer_ids))
                )
            # Fetch even for an empty selection so every output slot is refreshed
            # on graph replay. Native Batch supplies page tables and watermarks.
            stream = CudaStream(stream_id)
            # Layouts with one chunk per unit carry no masks and keep the unmasked call.
            mask_kwargs = (
                {}
                if state.selected_unit_masks is None
                else {"unit_masks": state.selected_unit_masks}
            )
            if owner is None:
                state.batch.fetch_sparse_pages(
                    buffers=descriptor.buffer_ids,
                    selected=state.selected_history_units,
                    out=out,
                    stream=stream,
                    **mask_kwargs,
                )
            else:
                # The layers an indexer selects for share one resident set, so the
                # selection is resolved once -- by the layer that owns the indexer --
                # and each layer then copies those units into its own cells. Resolving
                # per layer instead would have the later resolves read the first's
                # admissions as hits and leave their cells unfilled.
                if owner == layer_idx:
                    state.batch.resolve_sparse_selection(
                        buffers=descriptor.buffer_ids,
                        selected=state.selected_history_units,
                        stream=stream,
                        **mask_kwargs,
                    )
                    if (
                        self._sparse_verify_tokens > 1
                        and state.next_follower.get(layer_idx) is not None
                    ):
                        self._sparse_dirty_group_leases.update(self._sparse_forward_ids)
                if write_out:
                    state.batch.fetch_resolved_pages(
                        buffers=descriptor.buffer_ids,
                        selected=state.selected_history_units,
                        out=out,
                        stream=stream,
                    )
                else:
                    if (
                        state._batch_supports_write_out_indices is None
                        or state._batch_write_out_checked_obj is not state.batch
                    ):
                        state._batch_write_out_checked_obj = state.batch
                        try:
                            sig = inspect.signature(state.batch.fetch_resolved_pages)
                            state._batch_supports_write_out_indices = (
                                "write_out_indices" in sig.parameters
                                or any(
                                    p.kind == inspect.Parameter.VAR_KEYWORD
                                    for p in sig.parameters.values()
                                )
                            )
                        except (TypeError, ValueError):
                            # Nanobind C++ method without Python inspect signature: probe by call.
                            state._batch_supports_write_out_indices = True
                    if state._batch_supports_write_out_indices:
                        try:
                            state.batch.fetch_resolved_pages(
                                buffers=descriptor.buffer_ids,
                                selected=state.selected_history_units,
                                out=out,
                                stream=stream,
                                write_out_indices=False,
                            )
                        except TypeError:
                            state._batch_supports_write_out_indices = False
                            state.batch.fetch_resolved_pages(
                                buffers=descriptor.buffer_ids,
                                selected=state.selected_history_units,
                                out=out,
                                stream=stream,
                            )
                    else:
                        state.batch.fetch_resolved_pages(
                            buffers=descriptor.buffer_ids,
                            selected=state.selected_history_units,
                            out=out,
                            stream=stream,
                        )
            if self._sparse_verify_tokens > 1:
                state.expected_follower = state.next_follower.get(layer_idx)
                state.resolve_stream = stream_id if state.expected_follower is not None else None
                if state.expected_follower is None:
                    self._sparse_dirty_group_leases.difference_update(self._sparse_forward_ids)
        return out
