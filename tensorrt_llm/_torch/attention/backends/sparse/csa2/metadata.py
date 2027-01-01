# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 request metadata and bounded staging for TRTLLM sparse MLA."""

from __future__ import annotations

import functools
import itertools
import math
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from itertools import accumulate, chain
from typing import TYPE_CHECKING, ClassVar, Literal, cast

import numpy as np
import torch

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.modules.multi_stream_utils import private_stream
from tensorrt_llm._utils import (
    get_sm_version,
    is_blackwell_datacenter,
    is_sm_100f,
    maybe_pin_memory,
)
from tensorrt_llm.math_utils import ceil_div

from ..params import mqa_logits_tile_rows
from . import host_prep
from .block_select import PUBLISH_BLOCK, block_select_backend
from .page_table_bounds import PageTableBounds
from .params import (
    CSA2BackendForwardArgs,
    CSA2Layer,
    CSA2MetadataParams,
    CSA2Mode,
    select_csa2_backend,
)

if TYPE_CHECKING:
    from typing import TypedDict

    from typing_extensions import NotRequired

    from tensorrt_llm._torch.memory_buffer_utils import Buffers

    from .....pyexecutor.llm_request import LlmRequest
    from .cache_manager import CSA2CacheManager
    from .decoder_replay import DecoderReplayPlan

    class _IndexerWorkspace(TypedDict):
        page_capacity: int
        block_table: torch.Tensor
        masked_block_table: torch.Tensor
        context_lengths: torch.Tensor
        visible_lengths: torch.Tensor
        request_context: torch.Tensor
        valid_pages: torch.Tensor
        radix_indices: torch.Tensor
        radix_logits: torch.Tensor
        schedules: dict[tuple[int, bool], torch.Tensor]
        schedule_serials: dict[tuple[int, bool], tuple[int, int, int, int, bool, bool]]
        holder: NotRequired[tuple[tuple, tuple]]

    class _IndexerPrior(TypedDict):
        prior: torch.Tensor
        published: torch.Tensor
        published_valid: torch.Tensor
        keys: tuple[tuple[int, int, int, int] | None, ...]
        serial: int
        count: NotRequired[int]
        decode_identities: NotRequired[tuple[tuple[int, int, int], ...]]


# Compressed prefix size and query count that amortize fused selection on SM103.
FULL_PREFILL_MIN_KEYS = 32768
FULL_PREFILL_MIN_ROWS = 4096
_FULL_PREFILL_MIN_SCORES = 1 << 29

_SWA_TILE = 128
_HEAD_DIM = 512
_TMA_MIN_BACKING_BYTES = 128 << 10
# Decode tokens per request that DeepGEMM paged MQA logits score per request.
_BATCHED_DECODE_NEXT_N = range(2, 9)


# Below this many decode requests DeepGEMM's two 3-row passes cost less than one split-row pass.
_SPLIT_ROW_MIN_REQUESTS = 4
# CuTe block selection pays off above this many source rows, or from the FULL floor without publication.
BLOCK_SELECT_SOURCE_MIN_ROWS = 64
BLOCK_SELECT_FULL_MIN_ROWS = 256
# SM107's FULL layers block-select from this many rows: there selection beats mask + Top-K + finalize below 256 too.
BLOCK_SELECT_FULL_MIN_ROWS_SM107 = 180


def _sm100_family_forms() -> bool:
    """Whether this device bounds its decode table copies by row (SM100 / SM103 / SM107)."""
    return is_blackwell_datacenter() or get_sm_version() == 107


def _indexer_sm_version(device: torch.device | None) -> int:
    if device is None:
        return get_sm_version()
    if device.type != "cuda":
        return -1
    major, minor = torch.cuda.get_device_capability(device)
    return 10 * major + minor


def block_select_batch(
    rows: int, width: int, top_k: int, publish_k: int, device: torch.device | None = None
) -> bool:
    """Whether to select from block maxima for this shape on the logit tensor's CUDA ``device``.

    ``publish_k`` is a candidate source's published block count, or 0 for a non-publishing layer.
    """
    backend = block_select_backend(rows, width, top_k, publish_k, device)
    if backend == "sm103":
        return True
    sm = _indexer_sm_version(device)
    full_min_rows = BLOCK_SELECT_FULL_MIN_ROWS_SM107 if sm == 107 else BLOCK_SELECT_FULL_MIN_ROWS
    if (
        backend is None
        or rows <= BLOCK_SELECT_SOURCE_MIN_ROWS
        or (publish_k == 0 and rows < full_min_rows)
    ):
        return False
    return is_blackwell_datacenter(sm) or sm == 107


# DeepGEMM SM100-family paged MQA logits schedule granularity: 64-row index pages
# scheduled in 256-key (4-page / two 128-key MMA block) work units.
_DEEPGEMM_SCHEDULE_BLOCK_KV = 64
_DEEPGEMM_SCHEDULE_SPLIT_KV = 4 * _DEEPGEMM_SCHEDULE_BLOCK_KV


def split_row_logits_heads(
    next_n: int,
    heads: int,
    requests: int,
    width: int,
    top_k: int,
    publish_k: int,
    device: torch.device | None = None,
    *,
    native_rows: bool = False,
) -> int:
    """Heads per query row for split-row logits on the input tensor's CUDA ``device``, else 0.

    A 6-query x 32-head request, passed as 3 rows of 64 heads, runs the CuTe DSL kernel in one
    pass over its KV (DeepGEMM takes two 3-row passes), with DeepGEMM's bits. Four-query requests
    run it as two rows for block selection. SM103 also scores two queries as one packed
    row and three queries as three native rows, using the same request-level schedule.
    Only the native CSA2 indexer enables two and three queries. Both need a full
    batch of split rows. A publishing source also needs a pair of queries and a
    table wide enough to cover the publication.
    """
    if (
        heads != 32
        or requests < _SPLIT_ROW_MIN_REQUESTS
        or not is_sm_100f(_indexer_sm_version(device))
    ):
        return 0
    from .sm103_support import is_sm103_device

    rows = requests * next_n
    if next_n in (2, 3):
        # Small publishing batches lose more in selection than they save in scoring.
        # Three-query publication also regresses at 384 rows with short live prefixes.
        if not native_rows or not is_sm103_device(device) or rows < BLOCK_SELECT_FULL_MIN_ROWS:
            return 0
        if publish_k and (next_n == 3 or width < publish_k * PUBLISH_BLOCK):
            return 0
    elif next_n not in (4, 6):
        return 0
    if next_n != 6 and not block_select_batch(rows, width, top_k, publish_k, device):
        return 0
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

    return heads if IS_CUTLASS_DSL_AVAILABLE else 0


# Forward serials are unique across metadata objects: graph copies of one metadata share its
# paged-indexer scratch and per-forward caches, and a per-object count would repeat between them.
_FORWARD_SERIALS = itertools.count(1)
# Buffer-bank entry: serial of the prepare that last wrote the bank's tables.
_BANK_WRITER = "prepare_serial"
# Bank entry: live-column bounds of page tables owned by the shared buffer bank.
_BANK_TABLE_LIVE = "table_live"
# Limit both optimizations to the validated decode and verification token budget.
_MAX_SHARED_TOKENS = 4096
_GRAPH_TILE_ARENA = "graph_tiles"
_GRAPH_STAGE_ARENA = "graph_staging"
_GRAPH_BUF_ARENA = "graph_buffers"
# Only exact names and integer owner IDs qualify. Plans, descriptors and
# request history keep their own allocations.
_GRAPH_PAGE_TABLES = ("global_pages", "kv_state_pages", "score_state_pages")
_GRAPH_OWNER_VECTORS = (
    "writes",
    "compressed_positions",
    "source_ends",
    "source_starts",
    "compressed_cu",
)
_GRAPH_VECTORS = (
    "positions",
    "token_requests",
    "source_base",
    "source_lengths",
    "source_cu",
    "query_base",
    "replay_starts",
)


def decode_capacity(requests: int, width: int, max_tokens: int) -> int:
    """Bound requests with verification width (including the root) by max_tokens."""
    return min(max_tokens, requests * width)


def _arena_view(
    arena: dict, key: tuple, shape: tuple, capacity: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Keep the first backing fixed even if an exceptional shape exceeds its capacity."""
    size = math.prod(shape)
    key = (key, dtype, device)
    backing = arena.get(key)
    if backing is None:
        backing = arena[key] = torch.empty(capacity, dtype=dtype, device=device)
    if size > backing.numel():
        return torch.empty(shape, dtype=dtype, device=device)
    return backing[:size].view(shape)


def csa2_side_stream(device, index: int = 0) -> torch.cuda.ExternalStream:
    """Side stream ``index`` of a device for CSA2 work that only joins the model stream later."""
    return private_stream(torch.device(device).index, f"csa2_side_{index}")


# ``csa2_side_stream`` indices by role (0 and 1 carry the indexer's side work):
# the O-A / O-B weight prefetch, a captured decode forward's SWA slot refresh and the row
# publication beside the index chain.
PREFETCH_STREAM = 2
SWA_REFRESH_STREAM = 3
ROW_PUBLISH_STREAM = 4


@functools.cache
def _layout_layers(layout) -> tuple:
    """``layout.layer`` of every layer of the (immutable) ``layout``."""
    return tuple(layout.layer(i) for i in range(len(layout.compress_ratios)))


def selection_forward_key(source) -> tuple:
    """The forward whose selections the layers of a staging group share: the request metadata
    ``source``, its KV cache manager, its published index selections (``csa2_indices``, fresh
    for every forward and prepare) and its staging epoch.

    Native staging, its shared context bank and PrimTS's MAIN compaction reuse a group's
    first-layer work within the forward this key names.
    """
    return (
        id(source),
        id(getattr(source, "kv_cache_manager", None)),
        id(getattr(source, "csa2_indices", None)),
        getattr(source, "_csa2_stage_epoch", 0),
    )


def _tma_min_elements(dtype: torch.dtype) -> int:
    return -(-_TMA_MIN_BACKING_BYTES // dtype.itemsize)


def _tma_backed_empty(shape, dtype, device):
    numel = math.prod(shape)
    backing_numel = max(numel, _tma_min_elements(dtype))
    # Blackwell's 128 KiB TMA OOB mode requires at least 128 KiB of
    # mapped backing from the descriptor base, even for smaller tensors.
    return torch.empty(backing_numel, dtype=dtype, device=device)[:numel].view(shape)


@dataclass
class CSA2SharedKVPlan:
    query_requests: torch.Tensor
    query_positions: torch.Tensor
    # First SWA position per request, written by the shared compact launch
    # from ``query_positions[swa_first]``, ``window`` and ``swa_floors``.
    swa_starts: torch.Tensor
    swa_offsets: torch.Tensor
    main_offsets: torch.Tensor
    swa_pages: torch.Tensor
    main_pages: torch.Tensor | None
    swa_page_size: int
    main_page_size: int
    num_requests: int
    swa_rows: int
    main_rows: int
    swa_first: torch.Tensor
    swa_floors: torch.Tensor
    window: int


@dataclass
class CSA2PrimsTSMainBank:
    """MAIN rows of an eager PrimTS context phase, decoded once per layer into E4M3.

    Context request ``r`` owns bank rows ``[offsets[r] - base, offsets[r + 1] - base)``,
    which hold its logical MAIN rows ``0, 1, ...`` resolved through ``pages[r]``. The
    offsets are the native shared tables' main offsets; ``base`` is their first value.
    With ``selected_only``, only the bank rows the phase's selections keep are decoded.
    """

    offsets: torch.Tensor  # int64 [num_requests + 1]
    base: int
    rows: int
    pages: torch.Tensor  # int [num_requests, columns] owner GLOBAL page table
    page_size: int
    num_requests: int
    selected_only: bool = False


def full_prefill_worthwhile(rows: int, keys: int) -> bool:
    """Require enough local work to amortize the eager device status check."""
    return (
        rows >= FULL_PREFILL_MIN_ROWS
        and keys >= FULL_PREFILL_MIN_KEYS
        and rows * keys > _FULL_PREFILL_MIN_SCORES
    )


# Ship rows only for a net predicted gain of 300 us per ratio-2 owner layer: a margin of twice the fixed exchange cost.
PEER_OFFLOAD_MIN_GAIN_US = 300.0
# Fused prefill selection time per scored (query row, key) pair of a ratio-2 owner layer (GB300 fit).
_PEER_OFFLOAD_US_PER_ROW_KEY = 2.7e-6
# One exchange: launches, plus the shipped bytes over NVLink at ~500 GB/s.
_PEER_OFFLOAD_FIXED_US = 150.0
_PEER_OFFLOAD_US_PER_BYTE = 2e-6
# Shipped query rows come in multiples of this.
PEER_OFFLOAD_ROW_QUANTUM = 1024
# Offer columns: eligible, cost (us), group, rows, first row's prefix, keys, the fused runner's key capacity.
PEER_OFFLOAD_FIELDS = 7
# Bytes of one shipped query row per head (MXFP4 query, its scale word, FP32 weight) and of one key (+ scale).
_PEER_OFFLOAD_ROW_HEAD_BYTES = 72
_PEER_OFFLOAD_KEY_BYTES = 68


@dataclass(frozen=True)
class CSA2PeerOffload:
    """The DEP2 indexer offload of fused group ``group`` (``keys`` keys) on each owner layer of this pass. The sender
    scores rows ``[0, split)``, and the receiver scores rows ``[split, rows)`` after ``prefix + split`` tokens."""

    sender: int
    receiver: int
    owners: tuple[int, ...]
    group: int
    split: int
    rows: int
    prefix: int
    keys: int


def _row_keys(rows: int, prefix: int, keys: int) -> float:
    """Keys a ratio-2 owner's fused selection scores for ``rows`` query rows after ``prefix`` tokens, capped at
    ``keys``."""
    return rows * min(keys, (prefix + (rows + 1) / 2) / 2)


def plan_peer_offload(
    columns: list[list[int]], heads: int, top_k: int, owners: tuple[int, ...]
) -> CSA2PeerOffload | None:
    """The offload that both ranks derive from the exchanged offers, or None. It ships the tail of the costlier rank's
    fused group that most lowers the slower rank, net of the exchange, if that gain reaches PEER_OFFLOAD_MIN_GAIN_US."""
    eligible, cost, group, rows, prefix, keys, capacity = columns[:PEER_OFFLOAD_FIELDS]
    if len(cost) != 2 or not all(eligible):
        return None
    sender = int(cost[1] > cost[0])
    receiver = 1 - sender
    if group[sender] < 0 or keys[sender] > capacity[receiver]:
        return None
    heavy, light = float(cost[sender]), float(cost[receiver])
    total, first, width = rows[sender], prefix[sender], keys[sender]
    best_us, best_split = heavy, None
    for split in range(total - PEER_OFFLOAD_ROW_QUANTUM, -1, -PEER_OFFLOAD_ROW_QUANTUM):
        shipped = total - split
        moved = _PEER_OFFLOAD_US_PER_ROW_KEY * _row_keys(shipped, first + split, width)
        payload = shipped * (heads * _PEER_OFFLOAD_ROW_HEAD_BYTES + top_k * 4)
        exchange = _PEER_OFFLOAD_FIXED_US + _PEER_OFFLOAD_US_PER_BYTE * (
            payload + width * _PEER_OFFLOAD_KEY_BYTES
        )
        slower = max(heavy - moved, light + moved) + exchange
        if slower < best_us:
            best_us, best_split = slower, split
    if best_split is None or heavy - best_us < PEER_OFFLOAD_MIN_GAIN_US:
        return None
    return CSA2PeerOffload(sender, receiver, owners, group[sender], best_split, total, first, width)


@dataclass
class CSA2IndexerGroup:
    """One packed indexer group over query rows ``[first, last)``.

    This rank scores rows ``[lo, hi)`` (TP-split prefill groups allgather with
    ``sizes``); ``descriptors`` are its int32 ``[pieces, 5]`` prefix-gather
    rows (request, key width, key offset, first query row, row in group) for
    ``keys`` gathered keys, ``width`` the widest piece. A group whose width is
    zero has no visible keys.
    """

    is_prefill: bool
    first: int
    last: int
    lo: int
    hi: int
    sizes: list[int] | None
    width: int
    keys: int
    descriptors: torch.Tensor | None
    # The fused selector needs a dense prefix in original token units.
    throwaway_prefix_len: int | None = None
    fallback_rows: int | None = None


class _CoalescedUploads:
    """Batches the metadata H2D copies of one prepare into a single upload.

    ``copy`` returns the usual graph-stable device buffer and defers its fill;
    ``flush`` uploads all recorded host values at once and scatters them, and
    copies the recorded device page tables in one launch. The buffers must not
    be read before ``flush``.
    """

    _ALIGN = 16

    def __init__(self, metadata: CSA2TrtllmMetadata):
        self._metadata = metadata
        self._pending = []
        self._tables = []
        self._bytes = 0

    def copy(self, key: str, value, live: np.ndarray | None = None) -> torch.Tensor:
        """``live`` (device page tables only): per row, the columns past which ``value``
        holds BAD_PAGE_INDEX."""
        metadata = self._metadata
        if isinstance(value, torch.Tensor):
            if value.device.type != "cpu":
                result = metadata._get_csa2_buffer(key, value.shape, value.dtype, like=value)
                self._tables.append((result, value, live))
                return result
            value = value.numpy()
        if not value.flags.c_contiguous:
            value = np.ascontiguousarray(value)
        host = torch.from_numpy(value)
        result = metadata._get_csa2_buffer(key, host.shape, host.dtype)
        if not result.is_cuda:
            result.copy_(host)
        elif value.size:
            offset = -(-self._bytes // self._ALIGN) * self._ALIGN
            self._pending.append((result, value, offset))
            self._bytes = offset + value.nbytes
        return result

    def flush(self) -> None:
        tables, self._tables = self._tables, []
        if not tables:
            self._upload_pending()
            return
        manager = cast("CSA2CacheManager", self._metadata.kv_cache_manager)
        with manager.page_table_read():
            self._flush_tables(tables)

    def _flush_tables(self, tables: list) -> None:
        from . import kernel

        targets, values, lives = zip(*tables)
        descriptors = None
        if targets[0].is_cuda and kernel.dsl_available():
            descriptors = [kernel.table_copy_descriptor(t, v) for t, v, _ in tables]
        self._metadata._copy_page_tables(
            "prepared_page_tables",
            targets,
            values,
            lives,
            descriptors,
            max(target.shape[0] for target in targets),
            max(target.shape[1] for target in targets),
            uploads=self,
        )

    def _upload_pending(self) -> None:
        metadata = self._metadata
        if not self._pending:
            return
        packed = np.empty(self._bytes, dtype=np.uint8)
        for _, value, offset in self._pending:
            packed[offset : offset + value.nbytes] = value.reshape(-1).view(np.uint8)
        device = self._pending[0][0].device
        slab = getattr(metadata, "_csa2_upload_slab", None)
        if slab is None or slab.device != device or slab.numel() < self._bytes:
            # Only the scatter below reads the slab, so graphs never see it.
            size = max(self._bytes, 2 * slab.numel() if slab is not None else 0)
            slab = metadata._csa2_upload_slab = torch.empty(size, dtype=torch.uint8, device=device)
        metadata._copy_host("coalesced_upload", slab[: self._bytes], torch.from_numpy(packed))
        groups = {}
        for result, value, offset in self._pending:
            source = slab[offset : offset + value.nbytes].view(result.dtype).view(result.shape)
            destinations, sources = groups.setdefault(result.dtype, ([], []))
            destinations.append(result)
            sources.append(source)
        for destinations, sources in groups.values():
            torch._foreach_copy_(destinations, sources)
        self._pending.clear()
        self._bytes = 0


class CSA2TrtllmMetadata(TrtllmAttentionMetadata):
    """Manager-backed request metadata with optional native query staging.

    Normal prepare resolves manager pages for the packed model forward.
    for_query_tile creates a separate compute-only metadata object. PrimTS
    packed tiles retain query geometry without allocating decoded KV banks; an
    eager PrimTS context phase may plan a decoded MAIN bank its helper stores.
    Native eager context retains real groups with virtual staged KV lengths;
    generation and captured context use independent one-query generation rows.
    Source causality, request isolation and windows are encoded in selections.
    """

    kv_cache_manager: CSA2CacheManager | None
    _native_host_lengths: ClassVar[bool] = True
    graph_temporary_attrs: ClassVar[frozenset[str]] = frozenset({"_csa2_upload_slab"})
    indexer_max_chunk_size: int = 32768
    indexer_q_split_threshold: int = 8192
    # Compute-tile metadata only: the shared converted-KV plan of an eager
    # context phase, or None for independent-query staging.
    shared_plan: CSA2SharedKVPlan | None = None
    csa2_full_swa_window: bool = False
    # Compute-tile metadata only: the decoded MAIN bank of an eager PrimTS
    # context phase, or None to decode each selected row inside the kernel.
    prims_ts_main_bank: CSA2PrimsTSMainBank | None = None
    kv_input_mode: Literal["staged", "packed"] = "staged"
    _csa2_shared_format: str | None = None
    _csa2_shared_owner_serial: tuple | None = None
    _csa2_wl_rows: torch.Tensor | None = None
    _csa2_wl_slots: torch.Tensor | None = None
    _csa2_wl_meta: torch.Tensor | None = None
    _csa2_defer_decode_outputs: bool = False
    _csa2_deferred_decode_outputs: bool = False
    _csa2_pending_owner_tables: tuple | None = None
    _csa2_main_domain_matrix: np.ndarray | None = None
    _csa2_pending_prepare: tuple | None = None
    _csa2_model_driven: bool = False
    _csa2_graph_reserved: bool = False
    # (done event, model stream) of this forward's SWA slot refresh on its side stream.
    _csa2_swa_fork: tuple | None = None
    # A decode forward's SWA slot refresh launches at its first CSA2 layer's start.
    _csa2_swa_fork_armed: bool = False
    # The stream a captured step's next live-endpoint refresh runs on (``fork_live_endpoint_refresh``).
    _csa2_live_fork_stream: torch.cuda.Stream | None = None
    # That refresh's done event, until the model takes it (``take_live_endpoint_fork``).
    _csa2_live_fork: torch.cuda.Event | None = None
    # Set by ``_allocate``: (the allocation, the extra pool's first 512-element row) when both staging
    # pools are one bank for the ``gen_fmha`` core.
    gen_fmha_bank: tuple[torch.Tensor, int] | None = None
    # "encoder" / "decoder" while a forward replays a source's SWA rows, else None.
    csa2_replay_mode: str | None = None

    # Request metadata is held directly on this object. Main/index physical
    # tables and write slots are owner-keyed; SWA and visibility are layer-keyed.
    csa2_indices: dict[int, torch.Tensor]
    csa2_candidates: dict[int, torch.Tensor]
    # DeepGEMM sparse-logits form of the candidates: sorted sparse block ids and
    # the number of valid leading candidate columns per query
    csa2_candidate_blocks: dict[int, torch.Tensor]
    csa2_candidate_counts: dict[int, torch.Tensor]
    _csa2_last_layer: int
    # Filled by a launch that can still run on a side stream (the captured SWA refresh): read these
    # three only after ``_ensure_swa_slots`` on the reading stream.
    csa2_swa_indices: dict[int, torch.Tensor]
    csa2_swa_write_slots: dict[int, torch.Tensor]
    csa2_visible_lengths: dict[int, torch.Tensor]
    csa2_main_write_slots: dict[int, torch.Tensor]
    csa2_global_page_tables: dict[int, torch.Tensor]
    csa2_token_requests: torch.Tensor
    csa2_global_page_sizes: dict[int, int]
    csa2_global_max_positions: dict[int, int]
    csa2_kv_sources: dict[int, int | None]
    decoder_replay_plan: DecoderReplayPlan | None = None
    csa2_indexer_offload: CSA2PeerOffload | None = None
    # Whole-prompt endpoints, frozen before overlap scheduling advances requests.
    # Unlike prompt_lens, these are not the current context chunk lengths.
    decoder_context_ends: tuple[int, ...] | None = None
    csa2_decoder_capture_lens: tuple[int, ...] | None = None

    def prepare_context_mla_with_cached_kv(
        self, cached_token_lens: torch.Tensor, kv_lens: torch.Tensor
    ) -> None:
        """Context statistics and indptrs without the dense-MLA chunked-context loop plan.

        CSA2 attends over its own staged sparse selections, so the per-loop KV
        chunk tensors that ``MLA`` reads for chunked dense context are never
        consumed.
        """
        features = self.runtime_features
        if features is None or not features.chunked_prefill:
            super().prepare_context_mla_with_cached_kv(cached_token_lens, kv_lens)
            return
        self.runtime_features = replace(features, chunked_prefill=False)
        try:
            super().prepare_context_mla_with_cached_kv(cached_token_lens, kv_lens)
        finally:
            self.runtime_features = features

    def get_adp_token_counts(self) -> list[int]:
        """Input rows, decoder rows, and whether this rank's replay plan must run; then, when the
        cache arms the peer offload, this rank's offer.

        The third count is 1 when the local plan rewrites metadata (row compaction,
        SWA floors or a private decoder cache), so this rank enters the decoder
        replay whatever its peers' counts are.
        """
        plan = self.decoder_replay_plan
        input_tokens = self.padded_num_tokens or self.num_tokens
        decoder_tokens = (
            plan.num_replay_tokens if plan and plan.replays_local_tokens else input_tokens
        )
        required = int(plan is not None and plan.updates_local_metadata)
        counts = [input_tokens, decoder_tokens, required]
        if self.kv_cache_manager.indexer_peer_offload:
            counts += self._peer_offload_offer()
        return counts

    def _peer_offload_owners(self) -> tuple[int, ...]:
        """Ratio-2 FULL owners whose prefill selection may use the fused runner."""
        layout = self.kv_cache_manager.layout
        return tuple(
            sorted(
                {
                    layer.kv_source
                    for layer in (layout.layer(index) for index in layout.index_source_layer_ids)
                    if layer.mode == CSA2Mode.FULL
                    and layout.compress_ratios[layer.kv_source] == 2
                    and layer.kv_source != layout.candidate_source_layer_id
                }
            )
        )

    def _peer_offload_offer(self) -> list[int]:
        """This rank's ``PEER_OFFLOAD_FIELDS`` offer columns; a context prepare deferred to the first CSA2 layer
        runs first, so they describe this pass's groups."""
        none = [0, 0, -1, 0, 0, 0, 0]
        owners = self._peer_offload_owners()
        if not owners or self.is_cuda_graph or torch.cuda.is_current_stream_capturing():
            return none
        if self._csa2_pending_prepare is not None:
            self._prepare_deferred()
        if self._csa2_pending_owner_tables is not None:
            self._prepare_pending_owner_tables()
        if any(owner not in self.csa2_indexer_groups for owner in owners):
            return none
        capacity = int(self.kv_cache_manager.throwaway_topk.num_keys)
        contexts = self.csa2_num_context_requests
        width = self.csa2_global_max_positions[owners[0]]
        cost = _PEER_OFFLOAD_US_PER_ROW_KEY * sum(
            _row_keys(end - begin, prefix, width)
            for (begin, end), prefix in zip(
                self.csa2_request_query_ranges[:contexts],
                self.csa2_request_start_positions[:contexts],
            )
        )
        groups = [self.csa2_indexer_groups[owner] for owner in owners]

        def shape(group):
            return (group.lo, group.hi, group.keys, group.throwaway_prefix_len)

        best, best_keys = -1, 0.0
        for index, group in enumerate(groups[0]):
            if (
                not group.is_prefill
                or group.sizes is not None
                or group.throwaway_prefix_len is None
                or any(
                    len(other) <= index or shape(other[index]) != shape(group)
                    for other in groups[1:]
                )
            ):
                continue
            row_keys = _row_keys(group.hi - group.lo, group.throwaway_prefix_len, group.keys)
            if row_keys > best_keys:
                best, best_keys = index, row_keys
        if best < 0:
            return [1, int(cost), -1, 0, 0, 0, capacity]
        group = groups[0][best]
        return [
            1,
            int(cost),
            best,
            group.hi - group.lo,
            group.throwaway_prefix_len,
            group.keys,
            capacity,
        ]

    def set_adp_token_counts(self, counts: list[list[int]]) -> list[int]:
        """Keep or drop the replay plan by one decision that every attention-DP rank shares.

        A replaying rank runs the decoder half's MoE collectives from the decoder-pass
        graph at its bucket's static shapes, so every peer -- an idle rank running a
        dummy step included -- must replay alongside it. An identity plan is dropped
        only when no rank requires its plan and no rank compacts rows. With the peer
        offload on, the trailing offer columns give this pass's ``csa2_indexer_offload``.
        """
        self.csa2_indexer_offload = None
        if self.kv_cache_manager.indexer_peer_offload:
            offers, counts = counts[3:], counts[:3]
            if all(offers[0]):
                layout = self.kv_cache_manager.layout
                self.csa2_indexer_offload = plan_peer_offload(
                    offers, layout.index_heads, layout.index_topk, self._peer_offload_owners()
                )
        input_counts, decoder_counts, required = counts
        plan = self.decoder_replay_plan
        if plan is None:
            if any(required):
                raise ValueError(
                    "An attention-DP peer enters the decoder replay but this rank has no "
                    "replay plan; the decoder-half collectives would diverge"
                )
            return input_counts
        plan.saved_all_rank_num_tokens = input_counts
        plan.replay_all_rank_num_tokens = decoder_counts
        if not any(required) and input_counts == decoder_counts:
            self.decoder_replay_plan = None
        return input_counts

    def __post_init__(self) -> None:
        # Graph clones rerun post-init: eligibility belongs to their own next
        # successful preparation, not the metadata object they were copied from.
        # Likewise the steady snapshot, whose in-place refresh would write the source's buffers.
        self._csa2_deferred_decode_outputs = False
        self._csa2_steady_snapshot = None
        self.decoder_replay_plan = None
        self.csa2_indexer_offload = None
        self.decoder_context_ends = None
        params = self.sparse_metadata_params
        if isinstance(params, CSA2MetadataParams):
            self.indexer_max_chunk_size = params.indexer_max_chunk_size
            self.indexer_q_split_threshold = params.q_split_threshold
        # CSA2 never reads the generic MLA chunked-context tables.
        self.enable_context_mla_with_cached_kv = False
        super().__post_init__()
        # Shallow graph clones share fixed-address query tiles, the native scratch of
        # tiles whose owner released its bank, and provider arenas.
        if not hasattr(self, "_csa2_query_tiles"):
            self._csa2_query_tiles = {}
        if not hasattr(self, "_csa2_family_workspaces"):
            self._csa2_family_workspaces = {}
        if not hasattr(self, "_csa2_prims_ts_arenas"):
            self._csa2_prims_ts_arenas = {}

        manager = self.kv_cache_manager
        self._csa2_alias = self.kv_cache_block_offsets is not None and (
            self.kv_cache_block_offsets is getattr(manager, "_shared_kv_block_offsets", None)
        )
        if not self._csa2_alias:
            return
        # Create the bank before the first shallow clone, even if eager has never
        # prepared. Each captured binding needs a unique immutable descriptor.
        if not hasattr(self, "_csa2_graph_bank"):
            # Tuple keys hold tensors. String keys hold bounds, descriptors and shared arenas.
            self._csa2_graph_bank: dict = {_BANK_TABLE_LIVE: PageTableBounds(shared_prefixes=True)}
        if self.is_cuda_graph:
            self._csa2_share_graph = True
            self._csa2_upload_slab = None
            self._csa2_buffers = self._csa2_graph_bank
            names, filled = self._csa2_buffers.setdefault("descriptor_index", ({}, {}))
            self._csa2_swa_table_cache = (self._csa2_buffers, names, filled)

    _csa2_alias: bool = False
    _csa2_share_graph: bool = False

    def _allocate_kv_cache_block_offsets(self, buffers: Buffers | None) -> torch.Tensor:
        """Borrow the manager's fixed-address SWA plane when eligible."""
        from .cache_manager import CSA2CacheManager

        manager = self.kv_cache_manager
        if isinstance(manager, CSA2CacheManager) and self.max_num_tokens <= _MAX_SHARED_TOKENS:
            assert self.max_num_sequences is not None
            offsets = manager._csa2_block_offsets_view(self.max_num_sequences)
            if offsets is not None:
                return offsets
        return super()._allocate_kv_cache_block_offsets(buffers)

    def _graph_requests(self) -> int:
        """Limit shared arenas to the largest configured decode graph."""
        limit = getattr(self.kv_cache_manager, "max_cuda_graph_batch_size", None)
        if limit is None or limit <= 0:
            return self.max_num_requests
        return min(self.max_num_requests, limit)

    def _decode_capacity(self, *, graph_arena: bool = False) -> int:
        manager = getattr(self, "kv_cache_manager", None)
        width = 1 + (getattr(manager, "max_total_draft_tokens", 0) or 0)
        requests = self._graph_requests() if graph_arena else self.max_num_requests
        return decode_capacity(requests, width, self.max_num_tokens)

    def _graph_arena(self, name: str) -> dict | None:
        if self._csa2_share_graph and not self.num_contexts:
            return self._csa2_buffers.setdefault(name, {})
        return None

    def _validate_swa_scratch_reuse(self) -> None:
        """CSA2 resolves scratch pages before its hardware-selected attention helper."""
        select_csa2_backend(get_sm_version())

    @property
    def tokens_per_block(self) -> int:
        return (
            self.kv_cache_manager.tokens_per_block
            if self.kv_cache_manager is not None
            else _SWA_TILE
        )

    @property
    def host_kv_cache_pool_pointers(self) -> torch.Tensor:
        return (
            self.pool_pointers
            if hasattr(self, "pool_pointers")
            else super().host_kv_cache_pool_pointers
        )

    @property
    def host_kv_cache_pool_mapping(self) -> torch.Tensor:
        return (
            self.pool_mapping
            if hasattr(self, "pool_mapping")
            else super().host_kv_cache_pool_mapping
        )

    @property
    def stage_kv_scales(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The staging KV ``(orig_quant, quant_orig)`` pair this metadata derives.

        Both tensors are allocated once and rewritten in place by
        ``derive_stage_kv_scales``, so a caller may keep either handle across
        forwards and across CUDA Graph replay.
        """
        return self._csa2_stage_kv_quant, self._csa2_stage_kv_dequant

    def _allocate(
        self,
        capacity: int,
        heads: int,
        extra_capacity: int,
        device: torch.device,
        staging_dtype: torch.dtype = torch.bfloat16,
        shared_rows: int | None = None,
        one_bank: bool = False,
        *,
        kv_input_mode: Literal["staged", "packed"] = "staged",
        arena: dict | None = None,
        max_rows: int = 0,
    ) -> None:
        if kv_input_mode not in ("staged", "packed"):
            raise ValueError("CSA2 KV input mode must be staged or packed")
        if staging_dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise ValueError("CSA2 native staging requires BF16 or E4M3")
        self.kv_input_mode = kv_input_mode
        self.staging_dtype = staging_dtype
        self._csa2_device = device
        self.num_sparse_topk = _SWA_TILE + extra_capacity
        self.max_seq_len = self.num_sparse_topk
        self._csa2_context_geometry = None
        if kv_input_mode == "packed":
            if shared_rows is not None or staging_dtype != torch.bfloat16:
                raise ValueError("CSA2 packed KV inputs cannot request native KV staging")
            return

        def pool(name: str, width: int) -> torch.Tensor:
            shape = (capacity, width, _HEAD_DIM)
            if arena is None:
                return _tma_backed_empty(shape, staging_dtype, device)
            elements = max(max_rows * width * _HEAD_DIM, _tma_min_elements(staging_dtype))
            return _arena_view(arena, (name, width), shape, elements, staging_dtype, device)

        if staging_dtype == torch.float8_e4m3fn:
            self.mla_bmm1_scale = torch.empty(2, dtype=torch.float32, device=device)
            self.mla_bmm2_scale = torch.empty(1, dtype=torch.float32, device=device)
            self.native_unit_scale = torch.ones(1, dtype=torch.float32, device=device)
            # Range-aware staging KV scale, rederived every forward from the
            # persistent pools' group-scale bytes. Written in place so CUDA Graph
            # replay observes the live value; the unit default keeps a metadata
            # that never derives a scale numerically identical to before.
            self._csa2_stage_kv_dequant = torch.ones(1, dtype=torch.float32, device=device)
            self._csa2_stage_kv_quant = torch.ones(1, dtype=torch.float32, device=device)
            # The KV quant scale the staged rows carry, alternating between two
            # slots so a launch never reads the slot it writes (``StageDequantKernel``).
            self._csa2_staged_scales = torch.ones(2, dtype=torch.float32, device=device)
            # Presence bitmap of the group-scale bytes each format's selected rows
            # carry, one 256-bit word group per format, then Q's amax bits.
            self._csa2_stage_scale_bitmap = torch.zeros(17, dtype=torch.int32, device=device)
            self.latent_placeholder = torch.empty(
                capacity, _HEAD_DIM, dtype=torch.bfloat16, device=device
            )
        self.gen_fmha_bank = None
        if one_bank:
            # Both pools in one allocation, the extra pool after the primary one: the ``gen_fmha``
            # generation core reads them as one bank (``gen_fmha.staging_bank``). Each pool keeps
            # the TMA backing ``_tma_backed_empty`` guarantees from its base.
            primary = capacity * _SWA_TILE * _HEAD_DIM
            extra = capacity * max(extra_capacity, 1) * _HEAD_DIM
            minimum = _tma_min_elements(staging_dtype)
            size = primary + max(extra, minimum)
            if arena is None:
                backing = torch.empty(size, dtype=staging_dtype, device=device)
            else:
                rows = max_rows * _HEAD_DIM
                limit = rows * _SWA_TILE + max(rows * max(extra_capacity, 1), minimum)
                backing = _arena_view(arena, ("bank",), (size,), limit, staging_dtype, device)
            self.swa_pool = backing[:primary].view(capacity, _SWA_TILE, _HEAD_DIM)
            self.extra_pool = backing[primary : primary + extra].view(
                capacity, max(extra_capacity, 1), _HEAD_DIM
            )
            self.gen_fmha_bank = (backing, primary // _HEAD_DIM)
        elif shared_rows is None:
            self.swa_pool = pool("swa", _SWA_TILE)
            self.extra_pool = pool("extra", max(extra_capacity, 1))
        else:
            self.shared_pool = _tma_backed_empty((shared_rows, _HEAD_DIM), staging_dtype, device)
            self._csa2_shared_selected = torch.zeros(shared_rows, dtype=torch.int32, device=device)
            self._csa2_shared_main_scales = torch.zeros(2, dtype=torch.int32, device=device)
            self.swa_pool = self.extra_pool = self.shared_pool
        self.pool_pointers = torch.tensor(
            [[self.swa_pool.data_ptr(), 0]], dtype=torch.int64, device="cpu"
        )
        self.pool_mapping = torch.zeros((1, 2), dtype=torch.int32, device="cpu")
        self.kv_cache_params = KVCacheParams(use_cache=True)
        self.kv_cache_block_offsets = torch.zeros(
            (1, capacity, 2, (self.num_sparse_topk + _SWA_TILE - 1) // _SWA_TILE),
            dtype=torch.int32,
            device=device,
        )
        self.prepared_indices = torch.full(
            (capacity, self.num_sparse_topk), -1, dtype=torch.int32, device=device
        )
        self.prepared_lens = torch.empty(capacity, dtype=torch.int32, device=device)
        # Bank staging clears this counter before each dynamic gen_fmha launch, including graph replay.
        self.prepared_counter = torch.zeros(1, dtype=torch.uint32, device=device)
        self.prepared_cu_q = torch.arange(capacity + 1, dtype=torch.int32, device=device) * heads
        self.prepared_cu_kv = (
            torch.arange(capacity + 1, dtype=torch.int32, device=device) * self.num_sparse_topk
        )
        self.query_lens_host = torch.ones(capacity, dtype=torch.int32, device="cpu")
        self.query_lens_device = torch.ones(capacity, dtype=torch.int32, device=device)
        self.kv_lens.fill_(self.num_sparse_topk)
        self.kv_lens_cuda.fill_(self.num_sparse_topk)
        self.prompt_lens_cpu.fill_(1)
        self.prompt_lens_cuda.fill_(1)
        self.host_request_types.fill_(1)
        self.host_total_kv_lens.zero_()
        # Each query count has independent native workspace storage.
        # Eager initialization and capture must use that same tensor.
        self.cuda_graph_workspace = self.workspace

    @classmethod
    def for_query_tile(
        cls,
        q: torch.Tensor,
        extra_width: int,
        *,
        staging_dtype: torch.dtype = torch.bfloat16,
        context_lengths: list[int] | None = None,
        shared_rows: int | None = None,
        kv_input_mode: Literal["staged", "packed"] = "staged",
        arena: dict | None = None,
        max_rows: int = 0,
    ) -> CSA2TrtllmMetadata:
        """Prepare a fixed query geometry and optional native KV staging.

        q is BF16 [queries, heads, 512]. Extra capacity is a selected-main-row
        bound, not the persistent cache size. Packed consumers retain only the
        query geometry; their plans own compact source metadata and reduction
        scratch. Callers must warm each geometry before CUDA Graph capture.
        """
        count, heads, dim = q.shape
        if context_lengths and (
            any(length <= 0 for length in context_lengths) or sum(context_lengths) != count
        ):
            raise ValueError("CSA2 context groups must cover every query exactly")
        if shared_rows is not None and (not context_lengths or not 0 < shared_rows < 1 << 31):
            raise ValueError("CSA2 shared staging requires context groups and int32 row capacity")
        if count <= 0 or dim != _HEAD_DIM or extra_width < 0:
            raise ValueError(
                "CSA2 metadata requires a nonempty 512D query tile and nonnegative extra width"
            )
        extra_capacity = (extra_width + 127) // 128 * 128
        with torch.cuda.device(q.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Prepare and warm CSA2 metadata before CUDA Graph capture")
            metadata = cls(
                max_num_requests=len(context_lengths) if context_lengths else count,
                max_num_tokens=count,
            )
            metadata._allocate(
                count,
                heads,
                extra_capacity,
                q.device,
                staging_dtype,
                shared_rows,
                one_bank=kv_input_mode == "staged"
                and cls.gen_fmha_tile(heads, _SWA_TILE + extra_capacity, staging_dtype, q.device)
                and shared_rows is None
                and not context_lengths,
                kv_input_mode=kv_input_mode,
                arena=arena,
                max_rows=max_rows,
            )
        metadata.num_query_heads = heads
        if kv_input_mode == "packed":
            metadata._num_tokens = count
            metadata._num_contexts = len(context_lengths) if context_lengths else 0
            metadata._num_ctx_tokens = count if context_lengths else 0
            metadata._num_generations = 0 if context_lengths else count
            return metadata
        metadata._seq_lens = metadata.query_lens_host
        metadata._seq_lens_cuda = metadata.query_lens_device
        metadata._num_contexts = metadata._num_ctx_tokens = 0
        metadata._num_generations = metadata._num_tokens = count
        metadata._bind_runtime_views(
            kv_lens_cuda=metadata.kv_lens_cuda,
            kv_lens=metadata.kv_lens,
            prompt_lens_cuda=metadata.prompt_lens_cuda,
            prompt_lens_cpu=metadata.prompt_lens_cpu,
            host_request_types=metadata.host_request_types,
        )
        metadata.host_total_kv_lens[1] = count * metadata.num_sparse_topk
        metadata.cu_q_seqlens = metadata.prepared_cu_q
        metadata.cu_kv_seqlens = metadata.prepared_cu_kv
        if context_lengths:
            metadata._bind_context_tile(context_lengths)
        return metadata

    @property
    def indexer_sm(self) -> int:
        return _indexer_sm_version(self.csa2_token_requests.device)

    def _prefix_pages_mapped(self, owner: int, request: int, width: int) -> bool:
        """Check the host page map before selection. Zero-filled holes can outrank negative scores."""
        from .cache_manager import CSA2CacheRole

        manager = cast("CSA2CacheManager", self.kv_cache_manager)
        pages = ceil_div(width, self.csa2_global_page_sizes[owner])
        return manager.batch_intervals_mapped(
            [(owner, CSA2CacheRole.GLOBAL)],
            np.zeros(1, dtype=np.int64),
            np.asarray([pages], dtype=np.int64),
            self.csa2_global_page_tables[owner].shape[1],
            rows=np.asarray([request], dtype=np.int64),
        )

    def _prepare_indexer_plans(self, copy) -> None:
        """Packed indexer groups and prefix-gather descriptors, uploaded with the metadata.

        Pack adjacent requests within the query and logits limits. Keep eligible
        full-layer prefixes whole across query tiles. Only single-request groups
        can use the fused runner. Decode joins these groups only when the native
        paged indexer cannot serve it. Decode and captured rows span the admitted
        width so replays see newly published keys. Reindex layers gather each
        context prefix. All descriptors share one upload.
        """
        from ..dsa.indexer import _INDEXER_MQA_LOGITS_ELEM_BUDGET, _split_prefill_queries

        layout = self.kv_cache_manager.layout
        ranges = self.csa2_request_query_ranges
        contexts = self.csa2_num_context_requests
        starts = self.csa2_request_start_positions
        sm = self.indexer_sm
        decoded = layout.index_head_dim != 128 or sm < 100
        native_decode = 100 <= sm < 110 and 1 <= layout.index_heads <= 64 and not decoded
        requests = contexts if native_decode else len(ranges)
        chunk_size = self.indexer_max_chunk_size
        # The decoded fallback materializes per-head dot products over all keys.
        budget = getattr(
            self.kv_cache_manager, "indexer_logits_budget", _INDEXER_MQA_LOGITS_ELEM_BUDGET
        )
        if decoded:
            budget = max(1, budget // layout.index_heads)

        alignment = (
            1 if decoded else max(1, 128 // max(8, 1 << (layout.index_heads - 1).bit_length()))
        )

        def tile_rows(width: int) -> int:
            return mqa_logits_tile_rows(ceil_div(width, 256) * 256, budget, alignment)

        rows, slices = [], []
        modes = [layout.layer(index) for index in layout.index_source_layer_ids]
        runner = getattr(self.kv_cache_manager, "throwaway_topk", None)
        self.csa2_indexer_groups = {}
        for owner in sorted({layer.kv_source for layer in modes if layer.mode == CSA2Mode.FULL}):
            ratio = layout.compress_ratios[owner]
            max_positions = self.csa2_global_max_positions[owner]
            fuse = (
                runner is not None
                and sm == 103
                and ratio == 2
                and owner != layout.candidate_source_layer_id
                and not self.is_cuda_graph
                and not torch.cuda.is_current_stream_capturing()
            )
            raw = []
            for request in range(requests):
                begin, end = ranges[request]
                is_prefill = request < contexts
                fixed = self.is_cuda_graph or not is_prefill
                prefix = starts[request]
                widest = (
                    max_positions if fixed else min(max_positions, (prefix + end - begin) // ratio)
                )
                step = min(chunk_size, tile_rows(widest))
                # Keep eligible requests whole. Preserve packing when several requests fit one tile.
                whole = None
                if (
                    fuse
                    and is_prefill
                    and end - begin >= FULL_PREFILL_MIN_ROWS
                    and widest == (prefix + end - begin) // ratio
                ):
                    # Base the decision on the smallest shard so every TP rank agrees.
                    _, _, sizes = _split_prefill_queries(
                        end - begin, self.mapping, self.indexer_q_split_threshold
                    )
                    if full_prefill_worthwhile(min(sizes) if sizes else end - begin, widest):
                        whole = (prefix, step)
                        step = end - begin
                for start in range(begin, end, step):
                    stop = min(start + step, end)
                    width = (
                        max_positions
                        if fixed
                        else min(max_positions, (prefix + stop - begin) // ratio)
                    )
                    piece = (start, stop, width, request)
                    phase, group, _ = raw[-1] if raw else (None, None, None)
                    if not decoded and phase == is_prefill and width > 0 and group[-1][2] > 0:
                        merged = max(width, *(block[2] for block in group))
                        if stop - group[0][0] <= min(chunk_size, tile_rows(merged)):
                            group.append(piece)
                            continue
                    raw.append((is_prefill, [piece], whole))
            groups = self.csa2_indexer_groups[owner] = []
            for is_prefill, pieces, whole in raw:
                first, last = pieces[0][0], pieces[-1][1]
                if pieces[0][2] <= 0:
                    groups.append(
                        CSA2IndexerGroup(is_prefill, first, last, first, last, None, 0, 0, None)
                    )
                    continue
                local_start, local_end, sizes = _split_prefill_queries(
                    last - first, self.mapping, self.indexer_q_split_threshold if is_prefill else -1
                )
                lo, hi = first + local_start, first + local_end
                offset, keys, width = len(rows), 0, 0
                for start, stop, piece_width, request in pieces:
                    start, stop = max(start, lo), min(stop, hi)
                    if start < stop:
                        rows.append((request, piece_width, keys, start, start - lo))
                        keys += piece_width
                        width = max(width, piece_width)
                group = CSA2IndexerGroup(is_prefill, first, last, lo, hi, sizes, width, keys, None)
                # Only a single request can own the runner's K storage.
                if whole is not None and len(pieces) == 1:
                    prefix, step = whole
                    # Only local execution can depend on page residency or workspace capacity.
                    # All TP ranks must use the same group boundaries for the allgather.
                    group.fallback_rows = step
                    if runner.can_run(width) and self._prefix_pages_mapped(
                        owner, pieces[0][3], width
                    ):
                        group.throwaway_prefix_len = prefix + local_start
                groups.append(group)
                slices.append((group, offset, len(rows)))
        self.csa2_indexer_decode_planned = not native_decode
        self.csa2_indexer_prefixes = {}
        for owner in sorted({layer.kv_source for layer in modes if layer.mode == CSA2Mode.REINDEX}):
            max_positions = self.csa2_global_max_positions[owner]
            for request in range(contexts):
                begin, end = ranges[request]
                width = (
                    max_positions
                    if self.is_cuda_graph
                    else min(max_positions, starts[request] + end - begin)
                )
                slices.append(((owner, request), len(rows), len(rows) + 1))
                rows.append((request, width, 0, begin, 0))
        if not rows:
            return
        packed = copy("indexer_descriptors", np.asarray(rows, dtype=np.int32))
        for target, begin, end in slices:
            if isinstance(target, CSA2IndexerGroup):
                target.descriptors = packed[begin:end]
            else:
                self.csa2_indexer_prefixes[target] = (packed[begin:end], int(rows[begin][1]))

    def _prepare_shared_tables(self, copy) -> None:
        """Each owner's shared prefill staging tables, uploaded with the other prepare metadata.

        Per request: its first query row, its SWA bank row offset and its main
        bank row offset (``requests``, ``requests + 1`` and ``requests + 1``
        int64 values in one buffer), plus the owner's SWA and main row totals.
        """
        self._csa2_tile_memo = {}
        self._csa2_shared_tables = {}
        requests = self.csa2_num_context_requests
        lengths = self.csa2_request_lengths[:requests]
        window = self.kv_cache_manager.layout.window_size
        # SWA-only plans and a single request with one owner are cheap to build directly.
        counts_by_owner = self._csa2_main_domain_counts
        if requests and counts_by_owner and (requests > 1 or len(counts_by_owner) > 1):
            matrix = self._csa2_main_domain_matrix
            counts = tuple(counts_by_owner.values()) if matrix is None else matrix
            native = host_prep.shared_tables(lengths, counts, window)
            if native is not None:
                packed_rows, swa_rows, main_rows = native
                for owner, packed_row, main_total in zip(
                    (None, *counts_by_owner), packed_rows, main_rows
                ):
                    packed = copy(f"shared_plan:{owner}", packed_row)
                    self._csa2_shared_tables[owner] = (
                        *packed.split((requests, requests + 1, requests + 1)),
                        swa_rows,
                        main_total,
                    )
                return
        ends = accumulate(lengths)
        first = [end - length if length else 0 for end, length in zip(ends, lengths)]
        swa_offsets = list(
            accumulate((length + window - 1 if length else 0 for length in lengths), initial=1)
        )
        for owner in (None, *counts_by_owner):
            counts = [0] * requests if owner is None else counts_by_owner[owner]
            main_offsets = list(
                accumulate(
                    (int(end) if length else 0 for end, length in zip(counts, lengths)),
                    initial=swa_offsets[-1],
                )
            )
            packed = copy(
                f"shared_plan:{owner}",
                np.fromiter(chain(first, swa_offsets, main_offsets), dtype=np.int64),
            )
            self._csa2_shared_tables[owner] = (
                *packed.split((requests, requests + 1, requests + 1)),
                swa_offsets[-1] - 1,
                main_offsets[-1] - swa_offsets[-1],
            )

    def _shared_context_plan(self, q, extra_width, layer_idx):
        # Graph frames are filtered by the caller. Without logical provenance,
        # keep the existing selected-row path.
        if (
            layer_idx is None
            or _SWA_TILE + (extra_width + 127) // 128 * 128 > 4096
            or not hasattr(self, "_csa2_main_domain_counts")
            or q.shape[0] != self.num_ctx_tokens
        ):
            return None
        manager = self.kv_cache_manager
        requests = self.csa2_num_context_requests
        lengths = self.csa2_request_lengths[:requests]
        if not lengths or sum(lengths) != q.shape[0]:
            return None
        layer = manager.layout.layer(layer_idx)
        owner = layer.kv_source
        window = manager.layout.window_size
        ratio = 1 if owner is None else manager.layout.compress_ratios[owner]
        first, swa_offsets, main_offsets, swa_rows, main_rows = self._csa2_shared_tables[owner]
        if swa_rows + main_rows > q.shape[0] * (window + extra_width):
            return None
        if 1 + swa_rows + main_rows >= 1 << 31:
            raise ValueError("CSA2 shared KV row indices exceed int32 capacity")
        return CSA2SharedKVPlan(
            self.csa2_token_requests[: q.shape[0]],
            self.csa2_positions[: q.shape[0]],
            self._get_csa2_buffer(f"shared_starts:{owner}", (requests,), torch.int64),
            swa_offsets,
            main_offsets,
            self._csa2_swa_page_tables[layer_idx][:requests],
            None if owner is None else self.csa2_global_page_tables[owner][:requests],
            manager.tokens_per_block,
            manager.tokens_per_block // ratio,
            requests,
            swa_rows,
            main_rows,
            first,
            self.csa2_replay_start_positions[:requests],
            window,
        )

    @staticmethod
    def gen_fmha_tile(heads: int, width: int, staging_dtype, device: torch.device) -> bool:
        """Whether an independent-query FP8 tile of this geometry runs the ``gen_fmha`` generation core
        (``gen_fmha``), whose staging pools must then be one bank."""
        from .gen_fmha import gen_fmha_device_supported, gen_fmha_fits

        return (
            staging_dtype == torch.float8_e4m3fn
            and gen_fmha_fits(heads, width)
            and gen_fmha_device_supported(device.index)
        )

    def _prims_ts_main_bank(
        self, q: torch.Tensor, extra_width: int, layer_idx: int | None
    ) -> CSA2PrimsTSMainBank | None:
        """The MAIN bank of a whole eager context phase.

        In-kernel decoding converts every query's selected MAIN rows; the bank
        converts each row once. A phase that selects at least as many rows as its
        requests own decodes all of them; one that selects fewer, such as a
        bounded-replay tile of a long context, decodes only the rows its
        selections keep. Without logical provenance, or beyond the bank's row
        limit, keep in-kernel decoding.
        """
        from ._prims_ts_bank import main_bank_rows_limit

        if (
            layer_idx is None
            or extra_width <= 0
            or not hasattr(self, "_csa2_shared_tables")
            or q.shape[0] != self.num_ctx_tokens
        ):
            return None
        requests = self.csa2_num_context_requests
        lengths = self.csa2_request_lengths[:requests]
        if not lengths or sum(lengths) != q.shape[0]:
            return None
        owner = self.kv_cache_manager.layout.layer(layer_idx).kv_source
        if owner is None or owner not in self._csa2_shared_tables:
            return None
        _, _, main_offsets, swa_rows, main_rows = self._csa2_shared_tables[owner]
        if not 0 < main_rows <= main_bank_rows_limit():
            return None
        return CSA2PrimsTSMainBank(
            offsets=main_offsets,
            # The native tables place main rows after row zero and the SWA rows.
            base=1 + swa_rows,
            rows=main_rows,
            pages=self.csa2_global_page_tables[owner][:requests],
            page_size=self.csa2_global_page_sizes[owner],
            num_requests=requests,
            selected_only=q.shape[0] * extra_width < main_rows,
        )

    def get_query_tile_metadata(
        self,
        q: torch.Tensor,
        extra_width: int,
        query_start: int | None = None,
        *,
        staging_dtype: torch.dtype = torch.bfloat16,
        layer_idx: int | None = None,
        kv_input_mode: Literal["staged", "packed"] = "staged",
        stage_shared_context: bool = False,
    ) -> CSA2TrtllmMetadata:
        """Retain query geometry, staging mode and graph-stable provider plans.

        ``stage_shared_context``: a packed tile of an eager context phase that can share one
        converted-KV bank (``shared_plan``) is staged instead, its bank in E4M3 for the fused
        context kernel; the returned tile's ``kv_input_mode`` says which.
        """
        # An eager forward asks for a layer's tile more than once. Until the next prepare, a
        # repeat reuses the first call's key, plan and groups while that key's cached tile is
        # unreserved: the full path would return that tile without evicting anything.
        memo = (
            self.__dict__.get("_csa2_tile_memo")
            if not self.is_cuda_graph and q.device.index == torch.cuda.current_device()
            else None
        )
        if memo is not None and torch.cuda.is_current_stream_capturing():
            memo = None
        memo_key = (
            q.device,
            q.shape,
            extra_width,
            query_start,
            staging_dtype,
            layer_idx,
            kv_input_mode,
            stage_shared_context,
        )
        memo_key += (self.num_ctx_tokens,)
        resolved = None if memo is None else memo.get(memo_key)
        if resolved is not None:
            key, shared_plan, main_bank, context_lengths = resolved
            metadata = self._csa2_query_tiles.get(key)
            if metadata is not None and not metadata._csa2_graph_reserved:
                # Layers of different KV owners can share one tile; each restores its own plan
                # and MAIN bank, as the full path below assigns them.
                metadata.shared_plan = shared_plan
                metadata.prims_ts_main_bank = main_bank
                metadata.is_cuda_graph = False
                if context_lengths and metadata.kv_input_mode == "staged":
                    metadata._bind_context_tile(context_lengths)
                return metadata
        context_lengths = []
        if query_start is not None and query_start < self.num_ctx_tokens:
            end = query_start + q.shape[0]
            if end > self.num_ctx_tokens:
                raise ValueError("CSA2 query tiles must not cross the context/generation boundary")
            for begin, stop in self.csa2_request_query_ranges:
                lo, hi = max(begin, query_start), min(stop, end)
                if lo < hi:
                    context_lengths.append(hi - lo)
            if sum(context_lengths) != q.shape[0]:
                raise ValueError("CSA2 context tile must be covered by its packed request ranges")
        # Native context grouping currently has host-bound launch metadata.
        # Captured contexts retain the existing independent-query generation
        # path; choose it during graph warmup too, so its workspace is ready.
        with torch.cuda.device(q.device):
            capturing = torch.cuda.is_current_stream_capturing()
        if context_lengths and (self.is_cuda_graph or capturing):
            context_lengths = []
        # Short chunks after a long prefix use the per-query native path. Exercise it during
        # warmup to compile the staging kernels and make the first context FMHA call at startup.
        shared_plan = (
            self._shared_context_plan(q, extra_width, layer_idx)
            if (kv_input_mode == "staged" or stage_shared_context)
            and context_lengths
            and query_start == 0
            and not self.trtllm_gen_jit_warmup
            else None
        )
        if kv_input_mode == "packed" and shared_plan is not None:
            kv_input_mode, staging_dtype = "staged", torch.float8_e4m3fn
        shared_rows = (
            None if shared_plan is None else 1 + shared_plan.swa_rows + shared_plan.main_rows
        )
        # Captured contexts cleared context_lengths above and decode in the kernel.
        main_bank = (
            self._prims_ts_main_bank(q, extra_width, layer_idx)
            if kv_input_mode == "packed" and context_lengths and query_start == 0
            else None
        )
        if not hasattr(self, "_csa2_query_tiles"):
            self._csa2_query_tiles = {}
        if not hasattr(self, "_csa2_family_workspaces"):
            # The native scratch of tiles whose owner released its bank (below).
            self._csa2_family_workspaces = {}
        if not hasattr(self, "_csa2_prims_ts_arenas"):
            self._csa2_prims_ts_arenas = {}
        owner = None if shared_plan is None else self.csa2_kv_sources.get(layer_idx)
        # Split tiles can each retain MAIN rows for a later layer in this forward.
        arena = None
        if kv_input_mode == "staged" and self._csa2_share_graph and q.shape[0] == self.num_tokens:
            arena = self._graph_arena(_GRAPH_TILE_ARENA)
        key = (
            q.device,
            q.shape[1],
            q.shape[0],
            (extra_width + 127) // 128 * 128,
            bool(context_lengths),
            staging_dtype,
            shared_rows,
            len(context_lengths),
            owner,
            kv_input_mode,
            arena is not None,
        )
        workspace = None
        # Retain only the latest eager shape per phase, family and owner.
        # Graph warmup reserves storage permanently: shallow metadata clones
        # share this cache, and an eager use can clear a tile's is_cuda_graph.
        # An unreserved cached tile for this key is already its family's only unreserved tile.
        cached = self._csa2_query_tiles.get(key)
        for previous, tile in tuple(
            self._csa2_query_tiles.items() if cached is None or cached._csa2_graph_reserved else ()
        ):
            if previous == key or tile._csa2_graph_reserved:
                continue
            if previous[:2] == key[:2] and previous[3:6] == key[3:6] and previous[8:] == key[8:]:
                # Eager tiles run sequentially on the model stream. Keep their
                # native scratch high-water mark without retaining old pools;
                # graph-owned workspaces must never be borrowed or resized.
                workspace = self._csa2_query_tiles.pop(previous).workspace
            elif shared_rows is not None and previous[6] is not None and previous[8] != owner:
                # A forward stages one KV owner at a time: another owner's bank goes before
                # this one is allocated, and its scratch waits for that owner's next tile.
                family = (*previous[:2], *previous[3:6], *previous[8:])
                self._csa2_family_workspaces[family] = self._csa2_query_tiles.pop(
                    previous
                ).workspace
        with torch.cuda.device(q.device):
            capturing = torch.cuda.is_current_stream_capturing()
            metadata = self._csa2_query_tiles.get(key)
            if metadata is None:
                metadata = self.for_query_tile(
                    q,
                    extra_width,
                    staging_dtype=staging_dtype,
                    context_lengths=context_lengths,
                    shared_rows=shared_rows,
                    kv_input_mode=kv_input_mode,
                    arena=None if arena is None else arena.setdefault((key[1], key[3]), {}),
                    max_rows=self._decode_capacity(graph_arena=True) if arena is not None else 0,
                )
                if workspace is None:
                    workspace = self._csa2_family_workspaces.pop(
                        (*key[:2], *key[3:6], *key[8:]), None
                    )
                if workspace is not None:
                    metadata.workspace = metadata.cuda_graph_workspace = workspace
                self._csa2_query_tiles[key] = metadata
                metadata.fmha_plan_caches["csa2_prims_ts_arenas"] = self._csa2_prims_ts_arenas
                metadata._csa2_prims_ts_max_queries = max(self.max_num_tokens, q.shape[0])
                # Tiles of up to one generation step's queries take a PrimTS selection bank;
                # the workspace reservation covers that many rows.
                metadata._csa2_prims_ts_selection_rows = self._decode_capacity()
            metadata.shared_plan = shared_plan
            metadata.prims_ts_main_bank = main_bank
            metadata._csa2_graph_reserved |= self.is_cuda_graph or capturing
            metadata.is_cuda_graph = capturing
            if capturing:
                self._csa2_replay_capture_signature = getattr(self, "csa2_replay_signature", None)
            if context_lengths and kv_input_mode == "staged":
                metadata._bind_context_tile(context_lengths)
        if memo is not None:
            memo[memo_key] = (key, shared_plan, main_bank, context_lengths)
        return metadata

    @staticmethod
    def _csa2_stage_owner(metadata):
        """Resolve the CSA2 request-state object that owns ``_csa2_stage_groups``."""
        get_metadata = getattr(metadata, "get_metadata", None)
        if get_metadata is not None:
            from tensorrt_llm._torch.attention.metadata.csa2 import CSA2Metadata

            owner = get_metadata(CSA2Metadata)
            if owner is not None:
                return owner
        return metadata

    def _release_context_tiles(self) -> None:
        """Free the previous prepare's eager context tiles and their staging scratch, which this prepare
        replaces; each tile's native scratch waits for its family's next tile."""
        tiles = getattr(self, "_csa2_query_tiles", None)
        if not tiles:
            return
        families = self.__dict__.setdefault("_csa2_family_workspaces", {})
        owner = self._csa2_stage_owner(self)
        groups = owner.__dict__.get("_csa2_stage_groups", {})
        for key in [k for k, t in tiles.items() if k[4] and not t._csa2_graph_reserved]:
            tile = tiles.pop(key)
            families[(*key[:2], *key[3:6], *key[8:])] = tile.workspace
            for group, scratch in tuple(groups.items()):
                if group[1:] == (key[2], tile.num_sparse_topk) and not scratch["graph_reserved"]:
                    del groups[group]

    def _bind_runtime_views(self, **kwargs) -> None:
        # Generic prepare/rebinding can replace the geometry-only child views.
        self._csa2_context_geometry = None
        super()._bind_runtime_views(**kwargs)

    def _bind_context_tile(self, query_lengths: list[int]) -> None:
        geometry = (self.num_sparse_topk, tuple(query_lengths))
        if getattr(self, "_csa2_context_geometry", None) == geometry:
            return
        # A failed partial update must not retain the previous successful key.
        self._csa2_context_geometry = None
        # Physical source causality is already encoded in selected rows. The
        # context kernel still applies a causal upper bound in staged-column
        # coordinates: give even the first query the full sparse capacity,
        # otherwise short source prefixes would clip valid compressed keys.
        kv_lengths = [self.num_sparse_topk + length - 1 for length in query_lengths]
        requests = len(query_lengths)
        query = torch.tensor(query_lengths, dtype=torch.int32, device="cpu")
        kv = torch.tensor(kv_lengths, dtype=torch.int32, device="cpu")
        self.query_lens_host[:requests].copy_(query)
        self._copy_host("context_query_lens", self.query_lens_device[:requests], query)
        self._seq_lens = self.query_lens_host[:requests]
        self._seq_lens_cuda = self.query_lens_device[:requests]
        self._num_contexts = requests
        self._num_ctx_tokens = self._num_tokens = sum(query_lengths)
        self._num_generations = 0
        self.kv_lens[:requests].copy_(kv)
        self._copy_host("context_kv_lens", self.kv_lens_cuda[:requests], kv)
        # THOP interprets context_lengths as Q lengths, independently of
        # past/current KV lengths. Keep them consistent with unfolded cuQ.
        self.prompt_lens_cpu[:requests].copy_(query)
        self._copy_host("context_prompt_lens", self.prompt_lens_cuda[:requests], query)
        self.host_request_types[:requests].zero_()
        self.host_total_kv_lens.zero_()
        self.host_total_kv_lens[0] = sum(kv_lengths)
        self.max_seq_len = max(self.num_sparse_topk, max(kv_lengths))
        self._copy_host(
            "context_cu_q",
            self.prepared_cu_q[: requests + 1],
            torch.cat((query.new_zeros(1), query.cumsum(0).int())),
        )
        self._copy_host(
            "context_cu_kv",
            self.prepared_cu_kv[: requests + 1],
            torch.cat((kv.new_zeros(1), kv.cumsum(0).int())),
        )
        self.cu_q_seqlens = self.prepared_cu_q[: requests + 1]
        self.cu_kv_seqlens = self.prepared_cu_kv[: requests + 1]
        self._bind_runtime_views(
            kv_lens_cuda=self.kv_lens_cuda[:requests],
            kv_lens=self.kv_lens[:requests],
            prompt_lens_cuda=self.prompt_lens_cuda[:requests],
            prompt_lens_cpu=self.prompt_lens_cpu[:requests],
            host_request_types=self.host_request_types[:requests],
        )
        self._csa2_context_geometry = geometry

    def _stage_scratch(self, source, group, count: int, field: str = "serial"):
        """Compaction scratch for a staging group and whether this forward must refill it.

        Layers sharing a KV owner and an index source select the same rows,
        so the first layer of the group in a forward compacts and the others
        only decode. The source tracks the epoch. Complete decode tiles
        can share scratch across serial graph replays. Groups without a
        key always compact. A capture records its own compaction so replays follow the
        live selections. ``field`` names the per-forward record checked and
        updated: ``"serial"`` for the compaction, ``"scale_serial"`` for the
        group's recorded main-row scale bits (``main_bits``).
        """
        owner = self._csa2_stage_owner(source)
        arena = (
            source._graph_arena(_GRAPH_STAGE_ARENA)
            if isinstance(source, CSA2TrtllmMetadata)
            and source._csa2_share_graph
            and count == source.num_tokens
            else None
        )
        groups = (
            owner.__dict__.setdefault("_csa2_stage_groups", {})
            if arena is None
            else arena.setdefault("groups", {})
        )
        key = (group, self.prepared_lens.shape[0], self.num_sparse_topk)
        capturing = torch.cuda.is_current_stream_capturing()
        frame = selection_forward_key(owner)
        entry = groups.get(key)
        if entry is None:
            if capturing:
                raise RuntimeError("Warm up CSA2 staging groups before graph capture")
            # A new geometry or phase offset retires obsolete eager scratch.
            # Keep this forward's groups for layers that reuse their selections,
            # plus every graph reservation shared by shallow metadata clones.
            for previous, scratch in tuple(groups.items()):
                serials = (scratch["serial"], scratch["scale_serial"])
                used = any(
                    serial is not None and serial[: len(frame)] == frame for serial in serials
                )
                if not scratch["graph_reserved"] and not used:
                    del groups[previous]
            capacity, device = self.prepared_lens.shape[0], self.prepared_lens.device
            width = self.num_sparse_topk

            def allocate(name: str, *dims: int, dtype: torch.dtype = torch.int32) -> torch.Tensor:
                shape = (capacity, *dims)
                if arena is None:
                    return torch.empty(shape, dtype=dtype, device=device)
                size = source._decode_capacity(graph_arena=True) * math.prod(dims)
                return _arena_view(arena, (group, width, name), shape, size, dtype, device)

            entry = groups[key] = {
                "tags": allocate("tags", width),
                "counts": allocate("counts"),
                "refs": allocate("refs", width),
                "own_blocks": allocate("own_blocks"),
                "row_slots": allocate("row_slots", width),
                "main_slots": allocate("main_slots", max(width - _SWA_TILE, 1), dtype=torch.int64),
                "main_bits": torch.zeros(8, dtype=torch.int32, device=device),
                "serial": None,
                "scale_serial": None,
                "graph_reserved": False,
            }
        entry["graph_reserved"] |= self.is_cuda_graph or source.is_cuda_graph or capturing
        serial = (*frame, count, capturing)
        compact = group is None or entry[field] != serial
        entry[field] = serial
        return entry, compact

    def derive_stage_kv_scales(
        self,
        inputs: CSA2BackendForwardArgs,
        *,
        q: torch.Tensor | None = None,
        q_shared: bool = False,
        minimum: int = 0,
        maximum: int = 126,
        q_word: torch.Tensor | None = None,
        q_ready: torch.cuda.Event | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Derive this forward's range-aware staging KV scale from the packed pools.

        Packed group scales bound decoded magnitudes, while ordinary FP8 SWA
        has one fixed power-of-two persistent scale and needs no footer scan. Together with MAIN,
        the selected sources determine a ceiling on the staging magnitude. The
        smallest power of two mapping that ceiling onto 448 avoids saturation
        without reading full payloads. These forward-local scales do not change
        the encoding or persistent scale of any previously written cache row.

        Returns ``(kv_scale_orig_quant, kv_scale_quant_orig)`` as metadata-owned
        device buffers. ``minimum`` and ``maximum`` bound the exponent, and the
        defaults only ever widen the range: shrinking it is an optimization, while
        saturation is a correctness problem, and an exponent of zero reproduces the
        historical unit scale byte for byte. ``q`` is the query tensor whose amax
        caps the exponent, because Q is scaled alongside KV and must not trade KV
        saturation for its own loss; ``q_shared`` selects which way it is scaled.
        Generation gives Q the reciprocal scale so BMM1's dequant product stays one,
        and the cap keeps Q inside the E4M3 range. The native context path cannot --
        the C++ op points ``dequant_scale_q`` and ``dequant_scale_kv`` at one tensor
        (``attentionOp.cpp:1917-1919``) -- so it passes ``q_shared``: Q is divided by
        this scale, which cannot saturate it and only costs resolution underneath, so
        the cap holds Q's amax at unit magnitude instead. See ``CSA2TrtllmAttention``
        for why the two phases can afford different exponents. ``q_word`` (int32)
        stands in for ``q`` when Q's producer already raised it to the FP32 bits of Q's
        amax; the derivation consumes and clears it, waiting for ``q_ready`` only
        before its finalize.
        """
        from .kernel import derive_stage_kv_scales as _derive_stage_kv_scales
        from .quantization import row_bytes

        if self.swa_pool.dtype != torch.float8_e4m3fn:
            raise ValueError("CSA2 staging KV scales require an E4M3 staging pool")
        if inputs.swa_pool is None or inputs.swa_indices is None:
            raise ValueError("CSA2 requires selected SWA pool inputs")
        swa_cache_format = inputs.swa_cache_format or "swa"
        sources = [(inputs.swa_pool, inputs.swa_indices, swa_cache_format)]
        if inputs.topk_indices is not None:
            if inputs.main_pool is None:
                raise ValueError("CSA2 selected main indices require a main pool")
            sources.append((inputs.main_pool, inputs.topk_indices, "main"))
        for pool, slots, cache_format in sources:
            if (
                pool.ndim != 2
                or pool.dtype != torch.uint8
                or pool.shape[1] != row_bytes(_HEAD_DIM, cache_format)
                or pool.device != self.swa_pool.device
                or not pool.is_cuda
                or pool.stride(1) != 1
            ):
                raise ValueError(
                    "CSA2 derived staging scales need CUDA packed rows with unit column stride"
                )
            if slots.dtype not in (torch.int32, torch.int64) or slots.device != pool.device:
                raise ValueError("CSA2 gather slots must be integer tensors on the pool device")
        if q is not None and q.device != self.swa_pool.device:
            raise ValueError("CSA2 staging scales need Q on the pool device")
        if self.shared_plan is not None:
            if q_word is not None:
                raise ValueError("CSA2 shared staging derives Q's amax from Q itself")
            # Shared staging reduces each marked bank row once, after compaction
            # marks them and before they are decoded (``stage_shared_rows``).
            self._csa2_deferred_scale = (q, q_shared, minimum, maximum)
            return self.stage_kv_scales
        main_bits, reuse_main = None, False
        if inputs.stage_group is not None and len(sources) > 1:
            # The layers of a staging group select the same main rows, so the
            # group's first layer in a forward records their scale bits and the
            # others reuse them.
            source = inputs.state.metadata if inputs.state is not None else None
            scratch, record = self._stage_scratch(
                source or self, inputs.stage_group, self.num_tokens, "scale_serial"
            )
            main_bits, reuse_main = scratch["main_bits"], not record
        _derive_stage_kv_scales(
            sources,
            self._csa2_stage_scale_bitmap,
            self._csa2_stage_kv_dequant,
            self._csa2_stage_kv_quant,
            main_mapping=inputs.main_mapping,
            q=q,
            q_shared=q_shared,
            minimum=minimum,
            maximum=maximum,
            main_bits=main_bits,
            reuse_main=reuse_main,
            q_word=q_word,
            q_ready=q_ready,
        )
        return self.stage_kv_scales

    def stage_selected(
        self,
        inputs: CSA2BackendForwardArgs,
        *,
        kv_scale_orig_quant=None,
        kv_scale_quant_orig=None,
        q_scale_quant_orig=None,
        softmax_scale=512**-0.5,
        main_logical=None,
        dedup=False,
        bank=False,
        q_fixup=None,
    ) -> None:
        """Refresh bounded native staging pools and indices for one selected query tile.

        This prepares compute buffers only; the backend publishes native ABI
        arguments and performs attention after staging completes. ``dedup`` lets a
        query reference rows its request's anchor query stages; only consumers that
        read rows through the published indices may ask for it. ``bank`` publishes
        the indices as rows of the tile's one-allocation bank (``gen_fmha.staging_bank``)
        for the ``gen_fmha`` generation core instead of the native cubin's per-pool rows.
        ``q_fixup = (unit-scale E4M3 Q, scale)``: ``rescale_fp8_query`` of that Q runs inside
        the native staging launch.
        """
        from .quantization import _fused_gather_supported, gather_rows, row_bytes

        if self.kv_input_mode != "staged":
            raise ValueError("CSA2 packed KV inputs cannot materialize selected KV staging")
        count = self.num_tokens
        fp8 = self.swa_pool.dtype == torch.float8_e4m3fn
        if fp8:
            kv_scale_orig_quant = (
                self.native_unit_scale if kv_scale_orig_quant is None else kv_scale_orig_quant
            )
            kv_scale_quant_orig = (
                self.native_unit_scale if kv_scale_quant_orig is None else kv_scale_quant_orig
            )
            # Q keeps its own dequant scale: BMM1 folds dq_q * dq_kv, so a KV
            # scale chosen for the KV range must not move Q's own range.
            q_scale_quant_orig = (
                self.native_unit_scale if q_scale_quant_orig is None else q_scale_quant_orig
            )
            for scale in (kv_scale_orig_quant, kv_scale_quant_orig, q_scale_quant_orig):
                if (
                    scale.dtype != torch.float32
                    or scale.device != self.swa_pool.device
                    or scale.numel() != 1
                    or not scale.is_contiguous()
                ):
                    raise ValueError("CSA2 FP8 scales must be contiguous device FP32 scalars")
        if inputs.swa_pool is None or inputs.swa_indices is None:
            raise ValueError("CSA2 requires selected SWA pool inputs")
        if inputs.swa_pool.device != self.swa_pool.device:
            raise ValueError("CSA2 Q, packed pools and metadata must be on the same CUDA device")
        if (
            inputs.swa_indices.ndim != 2
            or inputs.swa_indices.shape[0] != count
            or inputs.swa_indices.shape[1] > _SWA_TILE
        ):
            raise ValueError("CSA2 SWA indices must match the query count and window <=128")
        if inputs.topk_indices is not None:
            if inputs.main_pool is None or inputs.main_pool.device != self.swa_pool.device:
                raise ValueError(
                    "CSA2 selected main indices require a main pool on the query device"
                )
            if (
                inputs.topk_indices.ndim != 2
                or inputs.topk_indices.shape[0] != count
                or inputs.topk_indices.shape[1] > self.num_sparse_topk - _SWA_TILE
            ):
                raise ValueError("CSA2 selected main indices exceed metadata geometry")
        # Preserve gather_rows validation even for zero-width selections; an
        # absent main selection continues to ignore an unused main pool.
        swa_cache_format = inputs.swa_cache_format or "swa"
        sources = [(inputs.swa_pool, inputs.swa_indices, swa_cache_format)]
        if inputs.topk_indices is not None:
            sources.append((inputs.main_pool, inputs.topk_indices, "main"))
        for pool, slots, cache_format in sources:
            if (
                pool.ndim != 2
                or pool.dtype != torch.uint8
                or pool.shape[1] != row_bytes(_HEAD_DIM, cache_format)
            ):
                raise ValueError("CSA2 gathered cache has the wrong row shape or dtype")
            if slots.dtype not in (torch.int32, torch.int64) or slots.device != pool.device:
                raise ValueError("CSA2 gather slots must be integer tensors on the pool device")
        mapping = inputs.main_mapping
        native = (
            count > 0
            and all(pool.is_cuda and pool.stride(1) == 1 for pool, _, _ in sources)
            and _fused_gather_supported(inputs.swa_pool.device.index)
        )
        if q_fixup is not None and (
            self.shared_plan is not None or not native or self.num_sparse_topk > 4096
        ):
            raise ValueError("CSA2 FP8 Q is rescaled only by the native staging launch")
        if self.shared_plan is not None:
            if any(not pool.is_cuda or pool.stride(1) != 1 for pool, _, _ in sources):
                raise ValueError(
                    "CSA2 shared staging requires CUDA packed rows with unit column stride"
                )
            if inputs.topk_indices is not None and (
                not isinstance(main_logical, torch.Tensor)
                or main_logical.shape != inputs.topk_indices.shape
                or main_logical.dtype not in (torch.int32, torch.int64)
                or main_logical.device != inputs.topk_indices.device
            ):
                raise ValueError("CSA2 shared MAIN logical indices must match selected indices")
            from .kernel import _SM103_SHARED_FORMAT, can_use_sm103_shared_stage, stage_shared_rows

            # Layers sharing a KV owner and an index source select the same bank
            # rows, so only the group's first layer of a forward compacts. Every
            # forward and prepare publishes a fresh ``csa2_indices``.
            source = inputs.state.metadata if inputs.state is not None else None
            serial = owner_serial = None
            if source is not None and inputs.stage_group is not None:
                sg, fwd_key = inputs.stage_group, selection_forward_key(source)
                mp = inputs.main_pool
                serial = (sg, swa_cache_format, *fwd_key, count)
                has_kv_owner = isinstance(sg, tuple) and len(sg) >= 3 and sg[0] is not None
                if has_kv_owner and self.shared_plan.main_rows > 0 and mp is not None:
                    mr = self.shared_plan.main_rows
                    owner_serial = (
                        sg[0],
                        sg[2],
                        swa_cache_format,
                        *fwd_key,
                        count,
                        mp.data_ptr(),
                        mr,
                    )
            compact = serial is None or serial != getattr(self, "_csa2_shared_serial", None)
            plan, sp = self.shared_plan, self.shared_pool
            use_sm103 = can_use_sm103_shared_stage(
                sp, inputs.swa_pool, inputs.main_pool, plan, self, count, swa_cache_format
            )
            prev_fmt = self._csa2_shared_format
            prev_own = self._csa2_shared_owner_serial
            reuse_main = (
                compact
                and use_sm103
                and prev_fmt == _SM103_SHARED_FORMAT
                and owner_serial == prev_own
                and owner_serial is not None
            )
            prev_p = getattr(self, "_csa2_shared_parity", 0)
            next_p = 0 if (compact and not reuse_main) else 1 - prev_p
            self._csa2_shared_serial = self._csa2_shared_owner_serial = None
            stage_shared_rows(
                inputs.swa_pool,
                inputs.swa_indices,
                inputs.main_pool,
                None if mapping is not None else inputs.topk_indices,
                main_logical,
                self,
                self.shared_plan,
                swa_cache_format=swa_cache_format,
                main_mapping=mapping,
                kv_scale_orig_quant=kv_scale_orig_quant,
                kv_scale_quant_orig=kv_scale_quant_orig,
                q_scale_quant_orig=q_scale_quant_orig,
                softmax_scale=softmax_scale,
                scale=self.__dict__.pop("_csa2_deferred_scale", None),
                compact=compact,
                parity=next_p,
                reuse_main=reuse_main,
                use_sm103_worklist=use_sm103,
            )
            self._csa2_shared_serial, self._csa2_shared_owner_serial = serial, owner_serial
            self._csa2_shared_parity = next_p
            return
        bank_extra = 0
        if bank:
            from .gen_fmha import staging_bank

            bank_extra = staging_bank(self)[1]
        if native and self.num_sparse_topk <= 4096:
            from .kernel import stage_selected_rows

            source = inputs.state.metadata if inputs.state is not None else None
            scratch, compact = self._stage_scratch(source or self, inputs.stage_group, count)
            self._csa2_selected_counts = scratch["counts"][:count]
            main_slots = inputs.topk_indices
            if mapping is not None and main_slots is not None:
                main_slots = scratch["main_slots"][:count, : main_slots.shape[1]]
            stage_selected_rows(
                inputs.swa_pool,
                inputs.swa_indices,
                inputs.main_pool,
                main_slots,
                self,
                scratch,
                swa_cache_format=swa_cache_format,
                compact=compact,
                main_logical=inputs.topk_indices if mapping is not None else None,
                main_mapping=mapping,
                kv_scale_orig_quant=kv_scale_orig_quant,
                kv_scale_quant_orig=kv_scale_quant_orig,
                q_scale_quant_orig=q_scale_quant_orig,
                softmax_scale=softmax_scale,
                dedup=dedup,
                bank_extra=bank_extra,
                q_fixup=q_fixup,
            )
            return
        topk_indices = inputs.topk_indices
        if mapping is not None and topk_indices is not None:
            table, page_size, max_positions, requests, visible = mapping
            topk_indices = self._map_global_slots(
                topk_indices, requests.long(), table, visible, page_size, max_positions
            )
        swa = gather_rows(inputs.swa_pool, inputs.swa_indices, _HEAD_DIM, swa_cache_format)
        swa_valid = (inputs.swa_indices >= 0) & (inputs.swa_indices < inputs.swa_pool.shape[0])
        extra = extra_valid = None
        if topk_indices is not None:
            extra = gather_rows(inputs.main_pool, topk_indices, _HEAD_DIM, "main")
            extra_valid = (topk_indices >= 0) & (topk_indices < inputs.main_pool.shape[0])
        self.prepared_counter.zero_()
        if fp8:
            bmm1 = q_scale_quant_orig * kv_scale_quant_orig * softmax_scale
            self.mla_bmm1_scale[:1].copy_(bmm1)
            self.mla_bmm1_scale[1:].copy_(bmm1 * 1.4426950408889634)
            self.mla_bmm2_scale.copy_(kv_scale_quant_orig)
        if extra is not None:
            if extra_valid is None:
                raise ValueError("Extra KV rows require a validity mask")
            rows = torch.cat((swa, extra), dim=1)
            valid = torch.cat((swa_valid, extra_valid), dim=1)
        else:
            rows, valid = swa, swa_valid
        # TG uses a dense valid prefix, split at slot 128 between its pools.
        # Compact the selected union before staging: -1 slots inside the
        # supplied extent can contribute zero logits in BF16 generation.
        # Physical source ownership no longer matters after dequantization.
        width = rows.shape[1]
        positions = torch.arange(width, device=swa.device).expand(count, -1)
        order = torch.where(valid, positions, width).argsort(dim=1, stable=True)
        packed = rows.gather(1, order[..., None].expand(-1, -1, _HEAD_DIM))
        lengths = valid.sum(1, dtype=torch.int32)
        self._csa2_selected_counts = lengths
        packed = torch.where((positions < lengths[:, None])[..., None], packed, 0)
        # Zero selected rows reduce to the sink's zero value. Give TG one
        # zero KV row so it always launches a defined (nonempty) reduction.
        lengths = lengths.clamp_min(1)
        self.prepared_lens[:count].copy_(lengths)
        if fp8 and packed.numel():
            with torch.cuda.device(packed.device):
                packed, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
                    packed.contiguous(), kv_scale_quant_orig
                )
        self.swa_pool[:count].zero_()
        self.extra_pool[:count].zero_()
        swa_count = min(width, _SWA_TILE)
        self.swa_pool[:count, :swa_count].copy_(packed[:, :swa_count])
        if width > _SWA_TILE:
            self.extra_pool[:count, : width - _SWA_TILE].copy_(packed[:, _SWA_TILE:])
        indices = self.prepared_indices[:count]
        offsets = torch.arange(count, device=swa.device)[:, None]
        swa_positions = torch.arange(_SWA_TILE, device=swa.device)[None, :]
        indices[:, :_SWA_TILE].copy_(
            torch.where(swa_positions < lengths[:, None], offsets * _SWA_TILE + swa_positions, -1)
        )
        extra_capacity = self.num_sparse_topk - _SWA_TILE
        if extra_capacity:
            extra_positions = torch.arange(extra_capacity, device=swa.device)[None, :]
            indices[:, _SWA_TILE:].copy_(
                torch.where(
                    extra_positions + _SWA_TILE < lengths[:, None],
                    bank_extra + offsets * extra_capacity + extra_positions,
                    -1,
                )
            )

    def set_source_batch(self, seq_lengths: list[int], start_positions: list[int]) -> None:
        """Set encoder source rows independently of decoder query rows.

        This host-side input is consumed by the next prepare call. The caller
        must provision the manager for these source lengths before preparing.
        """
        if len(seq_lengths) != len(start_positions) or any(
            x < 0 for x in seq_lengths + start_positions
        ):
            raise ValueError("CSA2 source lengths and positions must be nonnegative and paired")
        self._csa2_source_batch = (list(seq_lengths), list(start_positions))

    def set_swa_bounded_replay(
        self,
        cached_prefix_lengths: list[int | None],
        *,
        decoder: bool = False,
        query_starts: list[int | None] | None = None,
    ) -> None:
        """Prepare approximate reconstruction after an authoritative GLOBAL hit.

        The caller must allocate the manager's reported replay intervals and
        supply per-layer inputs for those absolute query positions. This does
        not perform prefix matching or change native V2 persistence policy.
        Encoder replay may include a new suffix; decoder replay assumes all
        prompt GLOBAL entries are ready and only reconstructs the last window.
        """
        if any(length is not None and length < 0 for length in cached_prefix_lengths):
            raise ValueError("CSA2 cached GLOBAL prefix lengths must be nonnegative")
        if decoder and any(length is None for length in cached_prefix_lengths):
            raise ValueError("Decoder replay requires a GLOBAL prefix for every request")
        if hasattr(self, "_csa2_source_batch"):
            raise ValueError(
                "Bounded replay source selection cannot be combined with set_source_batch"
            )
        self._csa2_pending_replay = (tuple(cached_prefix_lengths), decoder)
        self._csa2_pending_replay_query_starts = query_starts

    def prepare_context_replay(
        self, requests: list[LlmRequest], *, allow_final_window: bool = True
    ) -> None:
        """Resolve recovery sources and read floors before preparing model inputs."""
        from .....pyexecutor.ced_replay import EncoderCheckpoint, EncoderReplay

        # Graph selection may vary between chunks. Keep every chunk's Decoder
        # history when a later chunk can enter a graph that expects full inputs.
        self.decoder_context_ends = (
            tuple(request.prompt_len for request in requests) if allow_final_window else ()
        )
        prefixes = [None] * self.num_seqs
        query_starts = [None] * self.num_seqs
        floors = [0] * self.num_seqs
        starts = self.kv_cache_params.num_cached_tokens_per_seq
        lengths = self.seq_lens.tolist()
        for row, request in enumerate(requests):
            plan = request.py_ced_replay
            if isinstance(plan, (EncoderReplay, EncoderCheckpoint)):
                cache = self.kv_cache_manager.kv_cache_map.get(request.py_request_id)
                if cache is None or plan.cache_identity != id(cache) or not cache.is_active:
                    raise ValueError("Encoder recovery has lost its active Global claim")
            if isinstance(plan, EncoderReplay):
                floors[row] = plan.swa_read_floor if plan.restores_checkpoint else plan.start
                if not plan.consumed:
                    if (
                        plan.request_id != request.py_request_id
                        or starts[row] != plan.start
                        or plan.global_end != request.context_current_position
                        or lengths[row] != plan.num_tokens + request.context_chunk_size
                    ):
                        raise ValueError("Encoder recovery input does not match its Global claim")
                    prefixes[row] = plan.global_end
                    query_starts[row] = plan.start
        if any(prefix is not None for prefix in prefixes):
            self.set_swa_bounded_replay(prefixes, query_starts=query_starts)
        self._csa2_pending_swa_floors = floors

    def set_decoder_query_boundary(self, first_layer: int) -> None:
        """Prepare only decoder working pages after full GLOBAL publication.

        Encoder pages before the current chunk may already be reclaimed. They
        are not dependencies of this query-only pass and must not be reserved
        again merely to build metadata for the longer decoder interval.
        """
        layout = self.kv_cache_manager.layout
        if (
            first_layer not in self.csa2_precomputed_kv_layers
            or first_layer != max(layout.kv_source_layer_ids)
            or layout.compress_ratios[first_layer] != 1
        ):
            raise ValueError(
                "Decoder query preparation requires the final precomputed GLOBAL owner"
            )
        if hasattr(self, "_csa2_pending_replay") or hasattr(self, "_csa2_source_batch"):
            raise ValueError("Decoder query preparation cannot override pending source selection")
        ends = [
            start + length
            for start, length in zip(
                self.kv_cache_params.num_cached_tokens_per_seq, self.seq_lens.tolist()
            )
        ]
        self.set_source_batch([0] * len(ends), ends)
        self._csa2_pending_query_layer_start = first_layer

    def global_source_gather_indices(
        self,
        owner: int,
        x: torch.Tensor,
        g: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Return replay gather indices when ``select_global_source`` would index-select ``x``."""
        if self.csa2_replay_mode is None or g is not None:
            return None
        idx = self.csa2_global_source_indices[owner]
        return idx if idx.numel() > 0 and x.shape[0] == self.csa2_positions.numel() else None

    def select_global_source(
        self,
        owner: int,
        hidden_states: torch.Tensor,
        global_hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Select a declared source base; never infer it from tensor lengths."""
        mode = self.csa2_replay_mode
        if mode is None:
            return hidden_states if global_hidden_states is None else global_hidden_states
        if global_hidden_states is not None:
            raise ValueError(
                "CSA2 bounded replay uses query inputs or already prepared GLOBAL cache, not an external source batch"
            )
        indices = self.csa2_global_source_indices[owner]
        if indices.numel() == 0:
            return hidden_states[:0]
        if hidden_states.shape[0] != self.csa2_positions.numel():
            raise ValueError("CSA2 replay source selectors address the full packed query input")
        return hidden_states.index_select(0, indices)

    def _swa_replay_geometry(self, prefixes, decoder, starts, lengths) -> tuple:
        owner_shapes = []
        for owner in self.kv_cache_manager.layout.kv_source_layer_ids:
            ratio = self.kv_cache_manager.layout.compress_ratios[owner]
            source_lengths = tuple(
                length
                if prefix is None
                else (
                    0 if decoder else max(0, start + length - max(start, prefix - prefix % ratio))
                )
                for prefix, start, length in zip(prefixes, starts, lengths)
            )
            owner_shapes.append((owner, source_lengths, sum(source_lengths)))
        return ("decoder" if decoder else "encoder", tuple(lengths), tuple(owner_shapes))

    @contextmanager
    def defer_cuda_graph_decode_outputs(self):
        """Engine-only scope for a selected decode graph's preparation.

        The engine must run ``on_update_kv_lens`` before any model consumer,
        including warmup and capture, and after any acceptance correction of
        ``kv_lens_cuda``. Direct ``prepare`` callers retain fully initialized
        outputs; graph ownership alone is not sufficient proof.
        """
        previous = self._csa2_defer_decode_outputs
        self._csa2_defer_decode_outputs = True
        try:
            yield
        finally:
            self._csa2_defer_decode_outputs = previous

    def prepare(self) -> None:
        from .cache_manager import CSA2CacheManager

        self._csa2_deferred_decode_outputs = False
        self._csa2_context_geometry = None
        self.csa2_indexer_offload = None
        if self.is_cuda_graph and hasattr(self, "_csa2_replay_capture_signature"):
            pending = getattr(self, "_csa2_pending_replay", None)
            signature = (
                None
                if pending is None
                else self._swa_replay_geometry(
                    pending[0],
                    pending[1],
                    self.kv_cache_params.num_cached_tokens_per_seq,
                    self.seq_lens.tolist(),
                )
            )
            if signature != self._csa2_replay_capture_signature:
                raise ValueError(
                    "CSA2 replay mode/source geometry changed; use fresh graph metadata and recapture"
                )
        with torch.cuda.device(self.kv_lens_cuda.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Prepare CSA2 request metadata before CUDA Graph capture")
        self._csa2_ready_for_kv_update = False
        manager = self.kv_cache_manager
        scope = (
            manager._swa_publication_scope()
            if isinstance(manager, CSA2CacheManager)
            else nullcontext(None)
        )
        # Model-driven metadata leaves an eager context batch's CSA2 prepare, block-offset
        # copy included, to its first CSA2 layer (_prepare_deferred).
        defer = (
            self._csa2_model_driven
            and isinstance(manager, CSA2CacheManager)
            and 0 < self.num_contexts == len(self.seq_lens)
            and not self.is_cuda_graph
            and not hasattr(self, "_csa2_pending_replay")
            and not hasattr(self, "_csa2_source_batch")
            and getattr(self, "csa2_remote_tail_mode", None) is None
        )
        self._csa2_pending_prepare = None
        if defer:
            # The batch's block offsets are copied with the deferred prepare.
            manager._deferred_block_offsets = []
            try:
                super().prepare()
            finally:
                block_offsets, manager._deferred_block_offsets = (
                    manager._deferred_block_offsets,
                    None,
                )
            # (block-offset copies, whether on_update_kv_lens ran meanwhile)
            self._csa2_pending_prepare = (block_offsets, False)
            return
        with scope as publication:
            super().prepare()
            self.prepare_csa2(swa_publication=publication)

    @property
    def supports_steady_decode_step(self) -> bool:
        """Whether prepare_steady_decode_step may stand in for prepare(): the previous prepare()
        was a plain CSA2 generation prepare that seeded prepare_csa2's steady branch (plain KV)."""
        from .cache_manager import CSA2CacheManager

        return (
            isinstance(self.kv_cache_manager, CSA2CacheManager)
            and getattr(self, "_csa2_steady_snapshot", None) is not None
            # prepare() checks a replay signature against this; a steady step has none.
            and getattr(self, "_csa2_replay_capture_signature", None) is None
            and self.draft_kv_cache_manager is None
            and self._steady_decode_config_supported()
        )

    def prepare_steady_decode_step(
        self, kv_lens: list[int], prompt_lens: list[int] | None = None
    ) -> None:
        """prepare() of a generation step on the rows of the previous prepare() (one step later, or
        new requests with ``prompt_lens``), as in TrtllmAttentionMetadata, then prepare_csa2."""
        from .cache_manager import CSA2CacheManager

        self._csa2_deferred_decode_outputs = False
        self._csa2_context_geometry = None
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare CSA2 request metadata before CUDA Graph capture")
        self._csa2_ready_for_kv_update = False
        self._csa2_pending_prepare = None
        manager = self.kv_cache_manager
        assert isinstance(manager, CSA2CacheManager)
        # The row replay of a joining request's conversion may also do its table copy and starts.
        tail = self._join_tail() if manager.lean_joins and prompt_lens is not None else None
        with manager._swa_publication_scope() as publication:
            if tail is None:
                super().prepare_steady_decode_step(kv_lens, prompt_lens)
            else:
                # The step's block-offset copy, the last work of the base prepare, runs here with the tail.
                manager._deferred_block_offsets = []
                try:
                    super().prepare_steady_decode_step(kv_lens, prompt_lens)
                finally:
                    block_offsets, manager._deferred_block_offsets = (
                        manager._deferred_block_offsets,
                        None,
                    )
                for args in block_offsets:
                    manager.copy_batch_block_offsets(*args, join_tail=tail)
            self.prepare_csa2(swa_publication=publication, join_tail=tail)

    def _join_tail(self):
        """The JoinTail of a one-row graph step whose request replaces the previous one, or None.

        Its starts and copy are those of the steady remap; a full prepare writes the same starts."""
        from .single_row_replay import JoinTail

        manager = self.kv_cache_manager
        plan = self._csa2_steady_refresh
        snapshot = self._csa2_steady_snapshot
        if (
            manager.row_replay is None
            or not self.is_cuda_graph
            or self.num_contexts
            or len(self.request_ids) != 1
            or plan is None
            or snapshot is None
            or snapshot[0] == tuple(self.request_ids)
            or hasattr(self, "_csa2_pending_replay")
            or hasattr(self, "_csa2_pending_swa_floors")
            or hasattr(self, "_csa2_source_batch")
        ):
            return None
        _, targets, _, descriptors, max_rows, _, swa_targets, _ = plan
        if not targets or swa_targets or descriptors is None or max_rows != 1:
            return None
        block = manager.tokens_per_block
        columns = (manager.max_seq_len + block - 1) // block
        table = self._device_descriptors("page_table_refresh", descriptors)
        query_base = self._get_csa2_buffer("query_base", (1,), torch.int32)
        source_base = self._get_csa2_buffer("source_base", (1,), torch.int32)
        replay_starts = self._get_csa2_buffer("replay_starts", (1,), torch.int64)
        key = (
            table.data_ptr(),
            table.shape,
            columns,
            query_base.data_ptr(),
            source_base.data_ptr(),
            replay_starts.data_ptr(),
        )
        start = int(self.kv_cache_params.num_cached_tokens_per_seq[0])
        return JoinTail(key, table, columns, query_base, source_base, replay_starts, start, 0)

    def _graph_buffer(self, key: str, shape: tuple, dtype: torch.dtype) -> torch.Tensor | None:
        arena = self._graph_arena(_GRAPH_BUF_ARENA)
        if arena is None:
            return None
        name, _, owner = key.partition("/")
        if name in _GRAPH_PAGE_TABLES and owner.isdecimal():
            capacity = self._graph_requests() * shape[1]
        elif key in ("swa_reads", "swa_writes", "visible"):
            capacity = shape[0] * self._decode_capacity(graph_arena=True) * math.prod(shape[2:])
        elif key in _GRAPH_VECTORS or (name in _GRAPH_OWNER_VECTORS and owner.isdecimal()):
            capacity = self._decode_capacity(graph_arena=True) + 1
        else:
            return None
        return _arena_view(arena, (key,), shape, capacity, dtype, self.kv_lens_cuda.device)

    def _get_csa2_buffer(self, key, shape, dtype, *, like=None) -> torch.Tensor:
        # Preserve manager-local, shape-keyed addresses across graph replays.
        if not hasattr(self, "_csa2_buffers"):
            self._csa2_buffers = {}
        cache_key = (key, tuple(shape), dtype, self.is_cuda_graph)
        if not self.is_cuda_graph:
            # Eager buffers retain only the latest shape per name. Track that
            # shape per name so a prepare with many keys does not rescan the
            # whole bank for every lookup.
            latest = getattr(self, "_csa2_eager_latest", None)
            if latest is None or latest[0] is not self._csa2_buffers:
                # Shallow graph-metadata copies share the bank and its index.
                latest = self._csa2_eager_latest = (self._csa2_buffers, {})
            latest = latest[1]
            previous = latest.get(key)
            if previous is not None and previous != cache_key:
                self._csa2_buffers.pop(previous, None)
            latest[key] = cache_key
        result = self._csa2_buffers.get(cache_key)
        if result is None and getattr(self, "_csa2_share_graph", False):
            result = self._graph_buffer(key, tuple(shape), dtype)
            if result is not None:
                self._csa2_buffers[cache_key] = result
        if result is None:
            result = (
                torch.empty_like(like, device=self.kv_lens_cuda.device)
                if like is not None
                else torch.empty(shape, dtype=dtype, device=self.kv_lens_cuda.device)
            )
            self._csa2_buffers[cache_key] = result
        return result

    def _copy_host(self, key: str, destination: torch.Tensor, value: torch.Tensor) -> None:
        """Async host-to-device copy through this metadata's pinned staging ring."""
        from tensorrt_llm._torch.host_staging import copy_host_to_device

        staging = getattr(self, "_csa2_host_staging", None)
        if staging is None:
            staging = self._csa2_host_staging = {}
        copy_host_to_device(staging, key, destination, value)

    def _upload_joined_starts(self, start: int, replay_start: int, tail=None) -> None:
        """The query, source and replay starts of a one-row steady step that a request joined, as the
        coalesced upload writes them: by the conversion's replay of the step's JoinTail ``tail``, or by fills."""
        query_base = self._get_csa2_buffer("query_base", (1,), torch.int32)
        source_base = self._get_csa2_buffer("source_base", (1,), torch.int32)
        replay = self._get_csa2_buffer("replay_starts", (1,), torch.int64)
        self._csa2_query_base = query_base
        self.csa2_replay_start_positions = replay
        if (
            tail is not None
            and tail.done
            and tail.query_base is query_base
            and tail.source_base is source_base
            and tail.replay_starts is replay
            and (tail.start, tail.replay_start) == (start, replay_start)
        ):
            # The conversion's replay wrote these values.
            return
        # Fills take the value as a kernel argument: no staging, no copy.
        query_base.fill_(start)
        source_base.fill_(start)
        replay.fill_(replay_start)

    def _copy_csa2_tensor(self, key: str, value) -> torch.Tensor:
        if isinstance(value, np.ndarray):
            value = torch.from_numpy(np.ascontiguousarray(value))
        result = self._get_csa2_buffer(key, value.shape, value.dtype, like=value)
        if value.device.type == "cpu":
            self._copy_host(key, result, value)
        else:
            result.copy_(value, non_blocking=True)
        return result

    @staticmethod
    def _swa_write_pages(starts, lengths, floors, allocated, block, table_shape):
        """Flat ``(requests, columns)`` of every SWA page the query intervals write.

        Raises when an interval is negative, starts below its replay floor or
        leaves the ``[requests, pages]`` table; the caller checks that the
        pages are mapped.
        """
        return CSA2TrtllmMetadata._flat_page_ranges(
            *CSA2TrtllmMetadata._swa_write_intervals(
                starts, lengths, floors, allocated, block, table_shape
            )
        )

    @staticmethod
    def _swa_write_intervals(
        starts, lengths, floors, allocated, block: int, table_shape: tuple[int, int]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per-request SWA page column intervals ``(begin, counts)`` written by the queries.

        Keep interval/clipping/floor rules in lockstep with ``csa2HostPrep.cpp:pageCheck``
        (invoked via ``CSA2CacheManager.batch_step_pages_mapped``).
        """
        starts = np.asarray(starts, dtype=np.int64)
        lengths = np.asarray(lengths, dtype=np.int64)
        if np.any(lengths < 0):
            raise ValueError("CSA2 query/replay interval lengths must be nonnegative")
        # Positions beyond the allocated capacity are the overlap scheduler's
        # reservation and stay unmapped.
        lengths = np.minimum(lengths, np.maximum(0, np.asarray(allocated, dtype=np.int64) - starts))
        active = lengths > 0
        begin = starts // block
        end = (starts + lengths - 1) // block + 1
        if np.any(
            active
            & (
                (starts < np.maximum(0, np.asarray(floors, dtype=np.int64)))
                | (np.arange(starts.size) >= table_shape[0])
                | (end > table_shape[1])
            )
        ):
            raise ValueError(
                "CSA2 query/replay interval requires writable SWA pages; "
                "reserve the complete replay range before prepare"
            )
        return begin, np.where(active, end - begin, 0)

    def _check_swa_write_pages(
        self, starts, lengths, floors, allocated_until, page_count, rows=None
    ):
        """Raise unless every SWA page the query intervals write is mapped.

        ``rows`` (int array) names the batch request of each interval when they
        are not the whole batch in order.
        """
        manager = cast("CSA2CacheManager", self.kv_cache_manager)
        begin, counts = self._swa_write_intervals(
            starts,
            lengths,
            floors,
            allocated_until,
            manager.tokens_per_block,
            (len(lengths), page_count),
        )
        if not manager.batch_intervals_mapped(
            self._csa2_swa_specs, begin, counts, page_count, rows
        ):
            self._check_written_pages(False)

    def _check_owner_pages(
        self, owners, owner_starts, owner_ends, allocated_until, page_count, rows=None
    ):
        """Raise unless the GLOBAL output groups and compressor state rows inside
        the allocated capacity are mapped for ``owners``, which all read the same
        source rows. ``rows`` is as in ``_check_swa_write_pages``.

        Keep ratio/group/compressor-state interval rules in lockstep with
        ``csa2HostPrep.cpp:pageCheck`` and ``CSA2CacheManager.batch_step_pages_mapped``.
        """
        from .cache_manager import CSA2CacheRole

        manager = cast("CSA2CacheManager", self.kv_cache_manager)
        block = manager.tokens_per_block
        starts = np.asarray(owner_starts, dtype=np.int64)
        ends = np.asarray(owner_ends, dtype=np.int64)
        allocated_until = np.asarray(allocated_until, dtype=np.int64)
        by_ratio = {}
        for owner in owners:
            by_ratio.setdefault(manager.layout.compress_ratios[owner], []).append(owner)
        for ratio, ratio_owners in by_ratio.items():
            page_size = block // ratio
            group_starts = starts // ratio
            # Only groups inside the allocated capacity must be mapped.
            group_ends = np.minimum(ends // ratio, -(-allocated_until // ratio))
            group_first = group_starts // page_size
            group_counts = np.where(
                group_ends > group_starts, (group_ends - 1) // page_size + 1 - group_first, 0
            )
            specs = [(owner, CSA2CacheRole.GLOBAL) for owner in ratio_owners]
            if not manager.batch_intervals_mapped(
                specs, group_first, group_counts, page_count, rows
            ):
                raise ValueError("CSA2 source output has no allocated GLOBAL page")
            if ratio != 2:
                continue
            state_first = (starts - starts % ratio) // block
            state_last = np.minimum(
                (np.minimum(ends, allocated_until) - 1) // block + 1, page_count
            )
            state_counts = np.where(ends > starts, np.maximum(state_last - state_first, 0), 0)
            specs = [
                (owner, role)
                for owner in ratio_owners
                for role in (CSA2CacheRole.COMPRESSOR_KV, CSA2CacheRole.COMPRESSOR_SCORE)
            ]
            if not manager.batch_intervals_mapped(
                specs, state_first, state_counts, page_count, rows
            ):
                raise ValueError("CSA2 source rows have no allocated compressor state pages")

    @staticmethod
    def _flat_page_ranges(begin, counts):
        """Flat ``(rows, columns)`` covering columns ``[begin[r], begin[r] + counts[r])`` of each row."""
        rows = np.repeat(np.arange(counts.size), counts)
        columns = np.arange(rows.size) - np.repeat(np.cumsum(counts) - counts - begin, counts)
        return rows, columns

    @staticmethod
    def _check_written_pages(written) -> None:
        if not np.all(written):
            raise ValueError(
                "CSA2 query/replay interval requires writable SWA pages; "
                "reserve the complete replay range before prepare"
            )

    def _swa_table_descriptors(self, layers: int) -> torch.Tensor:
        """Device ``[layers, 4]`` int64 table of (pointer, row stride, rows, columns) per layer.

        Layers without a bound table (before a decoder-only query boundary)
        get an empty row, which resolves to invalid slots.
        """
        rows = []
        for layer in range(layers):
            table = self._csa2_swa_page_tables.get(layer)
            if table is None:
                rows.append((0, 0, 0, 0))
                continue
            if (
                table.dtype != torch.int32
                or table.ndim != 2
                or (table.shape[1] > 1 and table.stride(1) != 1)
            ):
                raise ValueError(
                    "CSA2 SWA page tables must be int32 [requests, pages] with unit column stride"
                )
            rows.append((table.data_ptr(), table.stride(0), table.shape[0], table.shape[1]))
        return self._device_descriptors("swa_table_desc", rows)

    @staticmethod
    def _table_copy_bounds(
        tracked: PageTableBounds, targets, lives, rows: int
    ) -> np.ndarray | None:
        """Per row, the columns a copy of ``lives``-bounded sources into ``targets`` must cover (both
        sides hold BAD_PAGE_INDEX past them); None when a side is unknown or off SM100/SM103/SM107."""
        if not _sm100_family_forms():
            return None
        bound = np.zeros(rows, dtype=np.int64)
        for target, live in zip(targets, lives):
            previous = tracked.get(target)
            if live is None or len(live) != rows or previous is None or len(previous) != rows:
                return None
            np.maximum(bound, live, out=bound)
            np.maximum(bound, previous, out=bound)
        return bound.astype(np.int32)

    def _copy_page_tables(
        self,
        key,
        targets,
        sources,
        lives,
        descriptors,
        max_rows: int,
        max_columns: int,
        *,
        fallback_columns: int | None = None,
        uploads: _CoalescedUploads | None = None,
        use_row_bounds: bool = True,
    ) -> None:
        """Copy into bank-owned tables and record their bounds after the copy."""
        from .....pyexecutor import device_copy
        from . import kernel

        manager = cast("CSA2CacheManager", self.kv_cache_manager)
        writes = None
        if use_row_bounds and descriptors is not None:
            if all(live is lives[0] for live in lives):
                writes = manager.batch_table_writes()
        tracked = self._csa2_buffers.get(_BANK_TABLE_LIVE)
        if tracked is None:
            tracked = self._csa2_buffers[_BANK_TABLE_LIVE] = PageTableBounds()
        try:
            if (
                key == "page_table_refresh"
                and max_rows == 1
                and use_row_bounds
                and descriptors is not None
                and uploads is None
                and writes is not None
                and self.is_cuda_graph
                and not self.num_contexts
                and (replay := manager.row_replay) is not None
                and replay.can_publish(manager)
            ):
                # The bank owns these targets. A full copy also clears stale columns after a shrink.
                # Forget the old bounds so a subsequent fallback cannot reuse their write serials.
                tracked.forget_all(targets)
                kernel.copy_tables_(self._device_descriptors(key, descriptors), 1, max_columns)
                replay.after_publication(manager)
                return
            if descriptors is None:
                torch._foreach_copy_(targets, sources)
                if uploads is not None:
                    uploads._upload_pending()
            else:
                # A common serial snapshot proves all targets received the same bounds.
                dirty = tracked.changed_rows(targets, writes)
                bound_targets = targets if dirty is None else targets[:1]
                bounds = (
                    self._table_copy_bounds(tracked, bound_targets, lives, max_rows)
                    if use_row_bounds
                    else None
                )
                columns = indices = None
                width = max_columns if fallback_columns is None else fallback_columns
                if bounds is None:
                    dirty = None
                if dirty is not None and not len(dirty):
                    if uploads is not None:
                        uploads._upload_pending()
                    return
                limit = max(1, max_rows // 4)
                if dirty is not None and len(dirty) > limit:
                    dirty = None
                if uploads is not None:
                    # Full prepares batch the row bounds with the other host values.
                    if bounds is not None and dirty is None:
                        columns = uploads.copy("table_copy_columns", bounds)
                    uploads._upload_pending()
                if (
                    bounds is not None
                    and uploads is None
                    and max_rows == 1
                    and writes is not None
                    and manager.single_row_page_tables
                ):
                    # A nonempty change set can contain only row zero. The bound covers any stale tail.
                    width = min(max_columns, int(bounds[0]))
                    dirty = None
                elif bounds is not None and columns is None:
                    # A bucket stores either all bounds or the compact indices and bounds.
                    capacity = max(max_rows, 2 * limit)
                    if dirty is not None:
                        bounds = bounds[dirty]
                    width = min(max_columns, int(bounds.max(initial=0)))
                    if dirty is not None:
                        bounds = np.concatenate((dirty.astype(np.int32), bounds))
                    site = device_copy.CopySite.CSA2_STEADY_TABLE_COLUMNS
                    if writes is not None:
                        # Row serials: the incremental page-table forms, whose uploads leave the stream.
                        columns = manager.upload_for_next_launch(torch.from_numpy(bounds), site)
                    else:
                        columns = self._get_csa2_buffer(
                            "steady_table_copy_columns", (capacity,), torch.int32
                        )[: len(bounds)]
                        device_copy.copy(
                            site, columns, torch.from_numpy(bounds), snapshot=maybe_pin_memory
                        )
                        if device_copy.CHECK_MODE:
                            device_copy.expect_landed(site, columns)
                    if dirty is not None:
                        indices, columns = columns[: len(dirty)], columns[len(dirty) :]
                kernel.copy_tables_(
                    self._device_descriptors(key, descriptors),
                    max_rows if dirty is None else len(dirty),
                    width,
                    row_columns=columns,
                    row_indices=indices,
                )
        except Exception:
            for target in targets:
                tracked.forget(target)
            self._csa2_buffers.pop(_BANK_WRITER, None)
            self._csa2_steady_refresh = None
            raise
        tracked.prune()
        for target, live in zip(targets, lives):
            tracked.record(target, live, writes)

    def _replay_refresh(self, manager, targets, descriptors, page_count, tail=None) -> bool:
        """The row-replay branch of ``_copy_page_tables`` for a one-row steady refresh without SWA
        copies, with the same reads, writes and bounds; False when that branch does not apply.
        ``tail``: the step's JoinTail, whose copy the conversion's replay may have done."""
        from . import kernel

        replay = manager.row_replay
        inputs = manager._batch_conversion_inputs
        if (
            replay is None
            or inputs is None
            or inputs[3] is not None
            or not self.is_cuda_graph
            or self.num_contexts
            or not replay.can_publish(manager)
        ):
            return False
        tracked = self._csa2_buffers.get(_BANK_TABLE_LIVE)
        if tracked is None:
            tracked = self._csa2_buffers[_BANK_TABLE_LIVE] = PageTableBounds()
        with manager.page_table_read():
            try:
                tracked.forget_all(targets)
                table = self._device_descriptors("page_table_refresh", descriptors)
                if (
                    tail is None
                    or not tail.done
                    or tail.table is not table
                    or tail.columns != page_count
                ):
                    kernel.copy_tables_(table, 1, page_count)
                    if tail is not None and (tail.table is not table or tail.columns != page_count):
                        tail = None
                replay.after_publication(manager, tail)
            except Exception:
                tracked.forget_all(targets)
                self._csa2_buffers.pop(_BANK_WRITER, None)
                self._csa2_steady_refresh = None
                raise
        return True

    def _device_descriptors(self, kind: str, rows) -> torch.Tensor:
        """Device int64 table of the host descriptor ``rows``, uploaded only when they change."""
        key = (kind, tuple(rows))
        cache = getattr(self, "_csa2_swa_table_cache", None)
        if cache is None or cache[0] is not self._csa2_buffers:
            # Shallow graph-metadata copies share the buffer bank; share the
            # descriptor index with it so every copy sees the same fills.
            cache = self._csa2_swa_table_cache = (self._csa2_buffers, {}, {})
        _, names, filled = cache
        if self.is_cuda_graph:
            # A captured launch reads its descriptor table at replay time, so
            # the content must never change after the fill: every distinct
            # binding (one per captured batch shape) owns its own buffer.
            name = names.setdefault(key, f"{kind}/{len(names)}")
        else:
            name = kind
        device_table = self._get_csa2_buffer(name, (len(rows), len(rows[0])), torch.int64)
        if filled.get(name) != (key, device_table.data_ptr()):
            self._copy_host(name, device_table, torch.tensor(rows, dtype=torch.int64, device="cpu"))
            filled[name] = (key, device_table.data_ptr())
        return device_table

    def _swa_ratio_tensor(self, ratios) -> torch.Tensor:
        key = tuple(int(r) for r in ratios)
        cached = getattr(self, "_csa2_swa_ratio_cache", None)
        device_ratios = self._get_csa2_buffer("swa_ratios", (len(key),), torch.int32)
        if cached is None or cached[0] != key or cached[1] is not device_ratios:
            self._copy_host("swa_ratios", device_ratios, torch.tensor(key, dtype=torch.int32))
            self._csa2_swa_ratio_cache = (key, device_ratios)
        return device_ratios

    def _ensure_swa_slots(self) -> None:
        """Resolve all layers' SWA slots and visible lengths from the bound page tables.

        Runs once per forward (one launch), like DeepSeek-V4's forward-time
        window conversion. ``reset_routing``, prepare and KV-length updates
        re-arm it, so a graph capture always records the launch.
        """
        if self._csa2_pending_prepare is not None:
            self._prepare_deferred()
        fork = self._csa2_swa_fork
        if fork is not None:
            # Every reader's stream waits for the forked refresh; the model stream's wait orders all
            # later readers, so it ends the fork (outside a capture, a fork of an aborted capture).
            if torch.cuda.is_current_stream_capturing():
                current = torch.cuda.current_stream()
                current.wait_event(fork[0])
                if current == fork[1]:
                    self._csa2_swa_fork = None
            else:
                self._csa2_swa_fork = None
        # None: not prepared by prepare_csa2.
        if getattr(self, "_csa2_swa_resolved", None) is not False:
            return
        from . import kernel

        manager = self.kv_cache_manager
        positions, requests = self.csa2_positions, self.csa2_token_requests
        layers, count, window = (
            # SWA layers are a prefix; a decoder-only pass binds its suffix.
            max(self._csa2_swa_page_tables, default=-1) + 1,
            positions.numel(),
            manager.layout.window_size,
        )
        num_layers = len(manager.layout.compress_ratios)
        reads = self._get_csa2_buffer("swa_reads", (layers, count, window), torch.int64)
        writes = self._get_csa2_buffer("swa_writes", (layers, count), torch.int64)
        visible = self._get_csa2_buffer("visible", (num_layers, count), torch.int64)
        self.csa2_swa_indices = dict(enumerate(reads.unbind(0)))
        self.csa2_swa_write_slots = dict(enumerate(writes.unbind(0)))
        self.csa2_visible_lengths = dict(enumerate(visible.unbind(0)))
        missing_slot = getattr(self, "_csa2_missing_swa_slot", None)
        if missing_slot is not None:
            # Context-only caches: layers without SWA pages read no window,
            # while visibility stays model-layer keyed for their GLOBAL KV.
            for layer in range(layers, num_layers):
                self.csa2_swa_indices[layer] = missing_slot.expand(count, window)
                self.csa2_swa_write_slots[layer] = missing_slot.expand(count)
        self._csa2_swa_resolved = True
        if count == 0:
            return
        floors = self.csa2_replay_start_positions
        read_floors = getattr(self, "_csa2_swa_read_floors", None)
        if read_floors is None:
            read_floors = floors
        descriptors = getattr(self, "_csa2_swa_descriptors", None)
        if positions.is_cuda and kernel.dsl_available() and descriptors is not None:
            kernel.refresh_swa_slots(
                positions,
                requests,
                floors,
                read_floors,
                descriptors[:layers],
                self._csa2_swa_ratios,
                reads,
                writes,
                visible,
                manager.tokens_per_block,
            )
            return
        # Layers before a decoder-only boundary bind no pages: they read and
        # write nothing, as the kernel's empty descriptors do.
        first = min(getattr(self, "csa2_query_layer_start", 0), layers)
        reads[:first].fill_(-1)
        writes[:first].fill_(-1)
        self._refresh_swa_tensor_outputs(
            positions,
            requests,
            floors,
            manager.tokens_per_block,
            window,
            tuple(
                (
                    self._csa2_swa_page_tables[layer],
                    reads[layer],
                    writes[layer],
                    visible[layer],
                    manager.layout.compress_ratios[layer],
                )
                for layer in range(first, layers)
            ),
            read_floors,
        )
        for layer in (*range(first), *range(layers, num_layers)):
            ratio = manager.layout.compress_ratios[layer]
            if ratio:
                torch.div(positions.long() + 1, ratio, rounding_mode="floor", out=visible[layer])
            else:
                visible[layer].zero_()

    @staticmethod
    def _refresh_swa_tensor_outputs(
        positions, requests, floors, block, window, layer_inputs, read_floors=None
    ):
        """PyTorch reference of the SWA refresh kernel (host metadata and tests)."""
        if not layer_inputs:
            return
        positions, requests = positions.long(), requests.long()
        logical = positions[:, None] - window + 1 + torch.arange(window, device=positions.device)
        columns = logical.clamp_min(0) // block
        offsets = logical.remainder(block)
        nonnegative = logical >= 0
        for pages, reads, writes, visible, ratio in layer_inputs:
            request_count = min(pages.shape[0], floors.numel())
            if request_count == 0 or pages.shape[1] == 0:
                reads.fill_(-1)
                writes.fill_(-1)
            else:
                safe_requests = requests.clamp(0, request_count - 1)
                physical = pages[safe_requests[:, None], columns.clamp(max=pages.shape[1] - 1)]
                valid = ((requests >= 0) & (requests < request_count))[:, None]
                valid = valid & (logical >= floors[safe_requests, None])
                valid &= nonnegative & (columns < pages.shape[1]) & (physical >= 0)
                slots = torch.where(valid, physical.long() * block + offsets, -1)
                writes.copy_(slots[:, -1])
                if read_floors is not None:
                    slots.masked_fill_(logical < read_floors[safe_requests, None], -1)
                reads.copy_(slots)
            if ratio:
                torch.div(positions + 1, ratio, rounding_mode="floor", out=visible)
            else:
                visible.zero_()

    def _bind_swa_pages(self, layer, pages, published_pages, copies):
        # Select backing once for each existing shape/graph key. A direct or
        # draft fallback must update it, never redirect a captured consumer.
        if published_pages is not None and (
            published_pages.dtype != pages.dtype
            or published_pages.device != self.kv_lens_cuda.device
            or published_pages.shape != pages.shape
        ):
            published_pages = None
        key = (f"swa_pages/{layer}", tuple(pages.shape), pages.dtype, self.is_cuda_graph)
        if not hasattr(self, "_csa2_buffers"):
            self._csa2_buffers = {}
        if published_pages is not None and key not in self._csa2_buffers:
            self._csa2_buffers[key] = published_pages
        result = self._get_csa2_buffer(f"swa_pages/{layer}", pages.shape, pages.dtype, like=pages)
        source = pages if published_pages is None else published_pages
        if result.data_ptr() != source.data_ptr() or result.stride() != source.stride():
            copies.append((result, source))
        return result

    def prepare_csa2(self, *, swa_publication=None, join_tail=None) -> None:
        """Resolve scheduler request IDs through the real manager's converters.

        Query and source metadata have independent packed lengths. All physical
        tables include the manager's sliding scratch mappings; no modulo ring
        addressing is synthesized here. ``join_tail``: the JoinTail of a steady step
        that a request joined, handed to its block-offset conversion.
        """
        from . import kernel
        from .cache_manager import CSA2CacheManager, CSA2CacheRole

        self._csa2_deferred_decode_outputs = False
        self._csa2_ready_for_kv_update = False
        # Query tiles resolve against the tables prepared here (see get_query_tile_metadata).
        self._csa2_tile_memo = {}
        self._release_context_tiles()
        # Every prepared forward starts a new staging epoch: the first layer of
        # each staging group compacts again.
        self._csa2_stage_epoch = getattr(self, "_csa2_stage_epoch", 0) + 1
        manager = self.kv_cache_manager
        if not isinstance(manager, CSA2CacheManager):
            raise TypeError("CSA2 runtime metadata requires CSA2CacheManager")
        self.csa2_query_layer_start = getattr(self, "_csa2_pending_query_layer_start", 0)
        if hasattr(self, "_csa2_pending_query_layer_start"):
            del self._csa2_pending_query_layer_start
        if self.beam_width != 1 or self.is_spec_dec_dynamic_tree:
            raise NotImplementedError(
                "CSA2 supports contiguous-prefix verification, not beams or dynamic trees"
            )
        request_ids = list(self.request_ids)
        lengths = self.seq_lens.tolist()
        if manager.context_swa_layer_limit is not None and self.num_contexts != len(lengths):
            raise ValueError("CSA2 context-only cache cannot prepare generation requests")
        manager.validate_verification(lengths, self.num_contexts, self.is_spec_decoding_enabled)
        starts = list(self.kv_cache_params.num_cached_tokens_per_seq)
        if len(request_ids) != len(lengths) or len(starts) != len(lengths):
            raise ValueError("CSA2 requires one query length and cached length per request")
        replay = getattr(self, "_csa2_pending_replay", None)
        if hasattr(self, "_csa2_pending_replay"):
            del self._csa2_pending_replay
        query_starts = getattr(self, "_csa2_pending_replay_query_starts", None)
        if hasattr(self, "_csa2_pending_replay_query_starts"):
            del self._csa2_pending_replay_query_starts
        self.csa2_replay_mode = None
        self.csa2_replay_cached_lengths = ()
        replay_starts = [0] * len(lengths)
        if replay is not None:
            prefixes, decoder = replay
            if len(prefixes) != len(lengths):
                raise ValueError(
                    "CSA2 bounded replay requires one prefix length per context request"
                )
            if hasattr(self, "_csa2_source_batch"):
                raise ValueError("CSA2 replay cannot use an unrelated external source batch")
            replay_starts = [
                0
                if prefix is None
                else manager.get_swa_replay_ranges([prefix], decoder=decoder)[0][0]
                for prefix in prefixes
            ]
            if query_starts is not None:
                if decoder or len(query_starts) != len(prefixes):
                    raise ValueError("Explicit Encoder query starts must match the context batch")
                replay_starts = [
                    default if start is None else start
                    for default, start in zip(replay_starts, query_starts)
                ]
            for row, (prefix, start, length) in enumerate(zip(prefixes, starts, lengths)):
                if prefix is None:
                    continue
                if row >= self.num_contexts:
                    raise ValueError("CSA2 bounded replay applies only to context requests")
                if start != replay_starts[row]:
                    raise ValueError(
                        "CSA2 replay queries must start at the reconstruction boundary"
                    )
                if start + length < prefix or (decoder and start + length != prefix):
                    raise ValueError("CSA2 replay query interval must cover its cached prefix tail")
            self.csa2_replay_mode = "decoder" if decoder else "encoder"
            self.csa2_replay_cached_lengths = prefixes
        if hasattr(self, "_csa2_pending_swa_floors"):
            replay_starts = [
                floor if query_starts is not None else max(start, floor)
                for start, floor in zip(replay_starts, self._csa2_pending_swa_floors)
            ]
            del self._csa2_pending_swa_floors
        # A cold prefix clusters partial windows on a few CTAs under contiguous scheduling.
        self.csa2_full_swa_window = (
            self.num_contexts == 1 and int(starts[0]) - int(replay_starts[0]) >= _SWA_TILE - 1
        )
        self.csa2_replay_signature = (
            None
            if replay is None
            else self._swa_replay_geometry(
                replay[0],
                replay[1],
                starts,
                lengths,
            )
        )
        external_source = hasattr(self, "_csa2_source_batch")
        # Only the engine's selected decode graph, plain or speculative, may leave derived
        # outputs to its captured preprocessing; source overrides and replay prepare fully.
        defer_outputs = (
            getattr(self, "_csa2_defer_decode_outputs", False)
            and self.is_cuda_graph
            and self.num_contexts == 0
            and bool(lengths)
            and replay is None
            and not external_source
            and getattr(self, "csa2_remote_tail_mode", None) is None
        )
        source_lengths, source_starts = getattr(self, "_csa2_source_batch", (lengths, starts))
        if external_source:
            del self._csa2_source_batch
        if len(source_lengths) != len(lengths):
            raise ValueError("CSA2 source and query batches must name the same requests")
        # Under the overlap scheduler, generation rows reserve the previous
        # step's full verification width; positions beyond the allocated
        # capacity stay unmapped and on_update_kv_lens narrows them later.
        published = manager.published_batch_caches(swa_publication, request_ids)
        caches = (
            [manager.kv_cache_map[request_id] for request_id in request_ids]
            if published is None
            else published[0]
        )
        allocated_until = np.full(len(lengths), manager.max_seq_len, dtype=np.int64)
        allocated_until[self.num_contexts :] = [
            cache.capacity for cache in caches[self.num_contexts :]
        ]
        lengths_np = np.asarray(lengths, dtype=np.int64)
        starts_np = np.asarray(starts, dtype=np.int64)
        # Versions also catch compressor-state pages that change without a page crossing.
        page_versions = (
            np.fromiter(
                (cache.page_storage_version for cache in caches),
                dtype=np.uint64,
                count=len(request_ids),
            )
            if published is None
            else np.asarray(published[1], dtype=np.uint64)
        )
        snapshot = (
            tuple(request_ids),
            manager.request_epochs(request_ids),
            tuple(lengths),
            starts_np,
            allocated_until,
            lengths_np,
            page_versions,
        )
        block = manager.tokens_per_block
        page_count = (manager.max_seq_len + block - 1) // block
        published_swa = manager._get_swa_publication(
            swa_publication, self.kv_cache_block_offsets, request_ids, self.num_contexts, page_count
        )
        # A narrow or redirected publication cannot restore all the SWA rows a graph reads.
        # Other metadata on this manager can still own independent offsets.
        swa_current = not self._csa2_alias or (
            published_swa is not None
            and self.kv_cache_block_offsets is manager._shared_kv_block_offsets
        )
        if replay is None and not external_source and swa_current:
            steady = self._steady_generation_step(snapshot)
            if steady is not None:
                # Same generation requests, each advanced by one committed
                # step: every geometry tensor of the previous prepare is still
                # valid, so only the host positions, the routing state and the
                # live device endpoints are refreshed, plus the page tables
                # when a request crossed a page. When requests left or joined
                # the batch, upload all start bases again. Eligible SM103 owner tables
                # only need rows that changed since their last copy.
                rows, moved = steady
                remapped = not isinstance(rows, slice)
                refresh = remapped or moved.any()
                if refresh:
                    # A failed refresh must not leave the old bank eligible for reuse.
                    self._csa2_buffers.pop(_BANK_WRITER, None)
                    replay_starts_np = np.asarray(replay_starts, dtype=np.int64)
                    if remapped and manager.lean_joins and len(starts_np) == 1:
                        self._upload_joined_starts(
                            int(starts_np[0]), int(replay_starts_np[0]), join_tail
                        )
                    elif remapped:
                        uploads = _CoalescedUploads(self)
                        starts32 = starts_np.astype(np.int32)
                        self._csa2_query_base = uploads.copy("query_base", starts32)
                        uploads.copy("source_base", starts32)
                        self.csa2_replay_start_positions = uploads.copy(
                            "replay_starts", replay_starts_np
                        )
                        uploads.flush()
                    self._refresh_steady_page_tables(
                        swa_publication,
                        request_ids,
                        starts_np,
                        np.where(moved, lengths_np, 0),
                        replay_starts_np,
                        allocated_until,
                        page_count,
                        page_versions,
                        join_tail=join_tail,
                    )
                self.csa2_request_start_positions = tuple(starts)
                self.reset_routing()
                self._finish_prepare_csa2(snapshot, defer_outputs=defer_outputs)
                if not defer_outputs:
                    self._refresh_live_endpoints()
                return
        self._csa2_steady_snapshot = None
        self._csa2_steady_refresh = None
        if self._csa2_share_graph:
            # A failed full prepare can already have overwritten another bucket.
            self._csa2_buffers.pop(_BANK_WRITER, None)
        if external_source:
            source_starts = np.asarray(source_starts, dtype=np.int64)
            source_lengths = np.asarray(source_lengths, dtype=np.int64)
        else:
            source_starts, source_lengths = starts_np, lengths_np
        ends = source_starts + source_lengths
        if np.any(ends > manager.max_seq_len):
            raise ValueError("CSA2 source rows exceed the manager context capacity")
        if np.any(
            (starts_np < 0) | (lengths_np < 0) | (starts_np + lengths_np > manager.max_seq_len)
        ):
            raise ValueError("CSA2 query positions exceed the manager context capacity")
        self.csa2_request_start_positions = tuple(starts)
        self.csa2_request_lengths = tuple(lengths)
        self.csa2_num_context_requests = self.num_contexts
        query_ends = np.cumsum(lengths_np)
        query_begins = query_ends - lengths_np
        packed_start = int(query_ends[-1]) if query_ends.size else 0
        query_ranges = tuple(zip(query_begins.tolist(), query_ends.tolist()))
        self.csa2_request_query_ranges = query_ranges
        uploads = _CoalescedUploads(self)
        copy = uploads.copy
        token_requests_np = np.repeat(np.arange(len(lengths), dtype=np.int64), lengths_np)
        query_offsets_np = np.arange(packed_start, dtype=np.int64) - np.repeat(
            query_begins, lengths_np
        )
        positions_np = starts_np[token_requests_np] + query_offsets_np
        self.csa2_positions = (
            self._get_csa2_buffer("positions", (packed_start,), torch.int32)
            if defer_outputs
            else copy("positions", positions_np.astype(np.int32))
        )
        replay_starts_np = np.asarray(replay_starts, dtype=np.int64)
        self.csa2_replay_start_positions = copy("replay_starts", replay_starts_np)
        self._csa2_swa_read_floors = None
        self.csa2_global_source_indices = {}
        self.reset_routing()
        self.csa2_swa_indices = {}
        self.csa2_swa_write_slots = {}
        self.csa2_visible_lengths = {}
        self.csa2_main_write_slots = {}
        self.csa2_global_page_tables = {}
        self.csa2_global_page_sizes = {}
        self.csa2_global_max_positions = {}
        self.csa2_kv_sources = {}
        self._csa2_source_geometry = {}
        self._csa2_main_domain_counts = {}
        self._csa2_main_domain_matrix = None
        self._csa2_shared_tables = {}
        self._csa2_swa_page_tables = {}
        self._csa2_compression = {}
        self._csa2_compressed_positions = {}
        if published_swa is None:
            manager.compute_batch_page_tables(
                request_ids, self.num_contexts, page_versions=page_versions.tolist()
            )
        # Owner slots are resolved from these host KV ends: a draft prepare
        # runs without the generic prepare, so kv_lens_cuda may hold live
        # lengths that differ from the host positions.
        prepared_ends = copy("prepared_kv_ends", (starts_np + lengths_np).astype(np.int32))
        # An eager context batch prepares the KV owner tables at its first layer with a KV owner.
        defer_owner_tables = (
            0 < self.num_contexts == len(lengths)
            and not self.is_cuda_graph
            and replay is None
            and not external_source
            and getattr(self, "csa2_remote_tail_mode", None) is None
        )
        owner_inputs = (
            starts,
            lengths,
            source_starts,
            source_lengths,
            ends,
            allocated_until,
        )
        if not defer_owner_tables:
            self._prepare_owner_tables(copy, *owner_inputs)
        self.csa2_token_requests = copy("token_requests", token_requests_np)
        # Generation-row -> generation-request map for the sparse paged indexer kernels
        decode_start = (
            query_ranges[self.num_contexts][0]
            if self.num_contexts < len(query_ranges)
            else packed_start
        )
        decode_rows_np = (token_requests_np[decode_start:] - self.num_contexts).astype(np.int32)
        self.csa2_decode_row_requests = (
            copy("decode_row_requests", decode_rows_np) if decode_rows_np.size else None
        )
        self._csa2_query_base = copy("query_base", starts_np.astype(np.int32))
        self._csa2_query_lengths = copy("query_lengths", lengths_np.astype(np.int32))
        self._csa2_query_offsets = copy("query_offsets", query_offsets_np.astype(np.int32))
        # Bind SWA page tables; slots are resolved in _ensure_swa_slots.
        num_layers = len(manager.layout.compress_ratios)
        layers = _layout_layers(manager.layout)
        swa_layers = [i for i in range(num_layers) if manager.has_swa_cache(i)]
        # A decoder-only query pass binds no encoder pages: they may be reclaimed.
        first_layer = self.csa2_query_layer_start
        live_swa_layers = [i for i in swa_layers if i >= first_layer]
        swa_specs = self._csa2_swa_specs = [
            (layer_idx, CSA2CacheRole.SWA) for layer_idx in live_swa_layers
        ]
        self._check_swa_write_pages(
            starts_np, lengths_np, replay_starts_np, allocated_until, page_count
        )
        if published_swa is None:
            layer_pages = [manager.batch_page_table(spec, page_count) for spec in swa_specs]
            device_views = (None,) * len(live_swa_layers)
        else:
            local = published_swa.unbind(0)
            layer_pages = device_views = [local[manager.layer_offsets[i]] for i in live_swa_layers]
        swa_copies = []
        for layer_idx, pages, device_pages in zip(live_swa_layers, layer_pages, device_views):
            self._csa2_swa_page_tables[layer_idx] = self._bind_swa_pages(
                layer_idx, pages, device_pages, swa_copies
            )
        if swa_copies:
            targets, sources = zip(*swa_copies)
            with manager._write_swa_page_tables(targets):
                torch._foreach_copy_(targets, sources, non_blocking=True)
        # Context-only caches: layers without SWA pages share one -1 slot.
        self._csa2_missing_swa_slot = None
        if len(swa_layers) < num_layers:
            self._csa2_missing_swa_slot = self._get_csa2_buffer("missing_swa_slot", (), torch.int64)
            self._csa2_missing_swa_slot.fill_(-1)
        for layer_idx in range(first_layer, num_layers):
            self.csa2_kv_sources[layer_idx] = layers[layer_idx].kv_source
        if self.num_contexts:
            self._prepare_shared_tables(uploads.copy)
        if not defer_owner_tables:
            self._prepare_indexer_plans(uploads.copy)
        uploads.flush()
        self._csa2_pending_owner_tables = None
        if defer_owner_tables:
            self._csa2_owner_descriptors = None
            self._csa2_pending_owner_tables = (*owner_inputs, prepared_ends)
        else:
            self._resolve_owner_tables(prepared_ends, defer_outputs)
        self._csa2_swa_descriptors = self._csa2_swa_ratios = None
        if self.csa2_positions.is_cuda and kernel.dsl_available() and swa_layers:
            # Filled outside graph capture; the forward-time launch reads them.
            self._csa2_swa_descriptors = self._swa_table_descriptors(len(swa_layers))
            self._csa2_swa_ratios = self._swa_ratio_tensor(manager.layout.compress_ratios)
        self._csa2_swa_resolved = False
        if not hasattr(self, "csa2_precomputed_kv_layers"):
            self.csa2_precomputed_kv_layers = set()
            self.csa2_replay_query_rows = None
        # Only a plain generation prepare seeds the steady path: context,
        # replay, source-override and decoder-boundary geometry must be rebuilt.
        steady_seed = (
            not self.num_contexts
            and (not self._csa2_alias or (swa_current and not swa_copies))
            and replay is None
            and not external_source
            and not self.csa2_query_layer_start
            and getattr(self, "csa2_remote_tail_mode", None) is None
        )
        self._finish_prepare_csa2(snapshot if steady_seed else None, defer_outputs=defer_outputs)

    def _prepare_owner_tables(
        self,
        copy,
        starts,
        lengths,
        source_starts,
        source_lengths,
        ends,
        allocated_until,
    ) -> None:
        """Every KV owner's GLOBAL page tables, compressor batches and write buffers."""
        from .cache_manager import CSA2CacheRole
        from .compressor import CSA2CompressionBatch

        manager = cast("CSA2CacheManager", self.kv_cache_manager)
        block = manager.tokens_per_block
        page_count = (manager.max_seq_len + block - 1) // block
        query_ranges = self.csa2_request_query_ranges
        owners = manager.layout.kv_source_layer_ids
        context_requests = self.num_contexts
        shared_geometry = shared_cu = None
        if self.csa2_replay_mode is None:
            # Every owner reads the same source rows.
            shared_geometry = (
                copy("source_base", np.asarray(source_starts, dtype=np.int32)),
                copy("source_lengths", np.asarray(source_lengths, dtype=np.int32)),
            )
            shared_cu = copy(
                "source_cu", np.cumsum(np.concatenate(([0], source_lengths)), dtype=np.int32)
            )
            self._check_owner_pages(owners, source_starts, ends, allocated_until, page_count)
        table_live = manager.batch_table_live()
        self._csa2_main_domain_matrix = None
        numeric_counts = False
        last_pages = None
        if context_requests:
            # Shared prefill staging only uses the leading context rows. Include
            # their published pages so upward live-end corrections fit.
            last_pages = manager.batch_last_pages(
                [(owner, CSA2CacheRole.GLOBAL) for owner in owners], context_requests, page_count
            )
            # Keep larger scans numeric through packing. Small plans cost less
            # to scale in the owner loop than to set up the NumPy operations.
            numeric_counts = last_pages.size >= 32 and page_count * block < 1 << 63
            if numeric_counts:
                ratios = np.asarray([manager.layout.compress_ratios[owner] for owner in owners])
                ratios = ratios[:, None]
                np.multiply(last_pages, block // ratios, out=last_pages)
                np.minimum(last_pages, manager.max_seq_len // ratios, out=last_pages)
                self._csa2_main_domain_matrix = last_pages
                self._csa2_main_domain_counts.update(zip(owners, last_pages))
            else:
                last_pages = last_pages.tolist()
        for index, owner in enumerate(owners):
            ratio = manager.layout.compress_ratios[owner]
            owner_starts, owner_lengths, owner_ends = source_starts, source_lengths, ends
            if self.csa2_replay_mode is not None:
                if self.csa2_replay_mode == "decoder":
                    owner_starts = list(self.csa2_replay_cached_lengths)
                    owner_lengths = [0] * len(lengths)
                    owner_ends = owner_starts
                    source_indices = np.empty(0, dtype=np.int64)
                else:
                    owner_ends = [start + length for start, length in zip(starts, lengths)]
                    owner_starts = [
                        start if prefix is None else min(end, max(start, prefix - prefix % ratio))
                        for prefix, start, end in zip(
                            self.csa2_replay_cached_lengths, starts, owner_ends
                        )
                    ]
                    owner_lengths = [end - start for start, end in zip(owner_starts, owner_ends)]
                    # The packed query row of each source position, request by request.
                    _, source_indices = self._flat_page_ranges(
                        np.fromiter((begin for begin, _ in query_ranges), np.int64, len(lengths))
                        + np.asarray(owner_starts, dtype=np.int64)
                        - np.asarray(starts, dtype=np.int64),
                        np.asarray(owner_lengths, dtype=np.int64),
                    )
                self.csa2_global_source_indices[owner] = copy(
                    f"replay_source/{owner}", source_indices
                )
            self._csa2_source_geometry[owner] = (
                shared_geometry
                if self.csa2_replay_mode is None
                else (
                    copy(f"source_base/{owner}", np.asarray(owner_starts, dtype=np.int32)),
                    copy(f"source_lengths/{owner}", np.asarray(owner_lengths, dtype=np.int32)),
                )
            )
            capacity = int(np.sum(owner_lengths, dtype=np.int64))
            global_spec = (owner, CSA2CacheRole.GLOBAL)
            if context_requests and not numeric_counts:
                self._csa2_main_domain_counts[owner] = tuple(
                    min(page * (block // ratio), manager.max_seq_len // ratio)
                    for page in last_pages[index]
                )
            if self.csa2_replay_mode is not None:
                group_page = block // ratio
                prefix_pages = np.asarray(
                    [
                        0 if prefix is None else (prefix // ratio + group_page - 1) // group_page
                        for prefix in self.csa2_replay_cached_lengths
                    ],
                    dtype=np.int64,
                )
                if (
                    prefix_pages.size
                    and prefix_pages.sum()
                    and not manager.batch_intervals_mapped(
                        [global_spec],
                        np.zeros_like(prefix_pages),
                        prefix_pages,
                        page_count,
                    )
                ):
                    raise ValueError(
                        "CSA2 bounded replay requires the cached GLOBAL prefix pages to be ready"
                    )
            self.csa2_global_page_tables[owner] = copy(
                f"global_pages/{owner}",
                manager.batch_page_table(global_spec, page_count),
                live=table_live,
            )
            self.csa2_global_page_sizes[owner] = block // ratio
            self.csa2_global_max_positions[owner] = manager.max_seq_len // ratio
            if self.csa2_replay_mode is not None:
                self._check_owner_pages(
                    (owner,), owner_starts, owner_ends, allocated_until, page_count
                )
            # Compressed output groups; their write slots and positions are
            # resolved on the device after the uploads (_resolve_owner_slots).
            self.csa2_main_write_slots[owner] = self._get_csa2_buffer(
                f"writes/{owner}", (capacity,), torch.int64
            )
            self._csa2_compressed_positions[owner] = self._get_csa2_buffer(
                f"compressed_positions/{owner}", (capacity,), torch.int32
            )
            if ratio == 2:
                # A chunk of n tokens completes at most ceil(n / ratio) windows, one prefill
                # reduction grid row each; CUDA caps grid rows at 65535.
                windows = max(1, -(-int(np.max(owner_lengths, initial=0)) // ratio))
                if windows > 65535:
                    raise ValueError(
                        "CSA2 compression takes at most 65535 windows per request chunk"
                    )
                kv_spec = (owner, CSA2CacheRole.COMPRESSOR_KV)
                score_spec = (owner, CSA2CacheRole.COMPRESSOR_SCORE)
                kv_pages = copy(
                    f"kv_state_pages/{owner}",
                    manager.batch_page_table(kv_spec, page_count),
                    live=table_live,
                )
                score_pages = copy(
                    f"score_state_pages/{owner}",
                    manager.batch_page_table(score_spec, page_count),
                    live=table_live,
                )
                self._csa2_compression[owner] = CSA2CompressionBatch(
                    manager.get_buffers(owner, CSA2CacheRole.COMPRESSOR_KV),
                    manager.get_buffers(owner, CSA2CacheRole.COMPRESSOR_SCORE),
                    kv_pages,
                    score_pages,
                    # Ends, starts and compressed offsets: _resolve_owner_slots.
                    self._get_csa2_buffer(f"source_ends/{owner}", (len(lengths),), torch.int32),
                    self._get_csa2_buffer(f"source_starts/{owner}", (len(lengths),), torch.int32),
                    shared_cu
                    if self.csa2_replay_mode is None
                    else copy(f"source_cu/{owner}", np.cumsum([0, *owner_lengths], dtype=np.int32)),
                    self._get_csa2_buffer(
                        f"compressed_cu/{owner}", (len(lengths) + 1,), torch.int32
                    ),
                    capacity,
                    block,
                    windows,
                )

    def _resolve_owner_tables(self, prepared_ends, defer_outputs: bool) -> None:
        from . import kernel

        self._csa2_owner_descriptors = (
            self._owner_slot_descriptors()
            if self.csa2_positions.is_cuda and kernel.dsl_available()
            else None
        )
        if not defer_outputs:
            # A deferred decode graph resolves them in on_update_kv_lens.
            self._resolve_owner_slots(prepared_ends)

    def _prepare_pending_owner_tables(self) -> None:
        """Run the owner part of a deferred context prepare, uploaded in its own batch."""
        *owner_inputs, prepared_ends = self._csa2_pending_owner_tables
        self._csa2_pending_owner_tables = None
        uploads = _CoalescedUploads(self)
        self._prepare_owner_tables(uploads.copy, *owner_inputs)
        self._prepare_shared_tables(uploads.copy)
        self._prepare_indexer_plans(uploads.copy)
        uploads.flush()
        self._resolve_owner_tables(prepared_ends, False)

    def _steady_generation_step(
        self, snapshot: tuple
    ) -> tuple[slice | np.ndarray, np.ndarray] | None:
        """Previous rows and their page-change mask for a steady step, or None.

        The same generation requests and cache lifetimes with the same query
        lengths, each start at most one query length after its previous start:
        verification commits up to its whole query, and padding rows do not
        move. The rows are ``slice(None)`` when the order is unchanged too; a
        batch of the same size and query lengths from which requests left (the
        others moved up, padding rows filled the end) maps each row to a previous
        row of its request, and a request that joined it to row -1 (its pages are
        re-read like a moved request's). Positions and slots follow the live device
        lengths.
        """
        previous = getattr(self, "_csa2_steady_snapshot", None)
        if previous is None or self.num_contexts or snapshot[2] != previous[2]:
            return None
        # Graph copies of one metadata share the buffer bank by shape, so another
        # copy's prepare may have rewritten the tables this step would reuse.
        bank = getattr(self, "_csa2_buffers", {})
        if bank.get(_BANK_WRITER) != getattr(self, "_csa2_forward_serial", None):
            return None
        rows = slice(None)
        if snapshot[:2] != previous[:2]:
            # The query lengths are uniform, so a moved request keeps its length.
            # Padding rows repeat one request: any of its previous rows serves.
            if len(set(snapshot[2])) > 1:
                return None
            if len(snapshot[0]) == 1 and self.kv_cache_manager.lean_joins:
                # The only row's request (or its cache lifetime) changed: it joined.
                rows = np.full(1, -1, dtype=np.int64)
                return rows, self._steady_pages_moved(snapshot, rows)
            previous_rows = dict(zip(zip(previous[0], previous[1]), range(len(previous[0]))))
            rows = np.fromiter(
                (previous_rows.get(key, -1) for key in zip(snapshot[0], snapshot[1])),
                dtype=np.int64,
                count=len(snapshot[0]),
            )
        if snapshot[0]:
            manager = cast("CSA2CacheManager", self.kv_cache_manager)
            native = host_prep.decode_page_changes(
                snapshot[3:],
                previous[3:],
                rows,
                manager.tokens_per_block,
                manager.layout.window_size,
                manager.max_seq_len,
            )
            if native is False:
                return None
            if native is not None:
                return rows, native
        kept = slice(None) if isinstance(rows, slice) else rows >= 0
        advance = snapshot[3][kept] - previous[3][rows][kept]
        if not np.all((advance >= 0) & (advance <= snapshot[5][kept])):
            return None
        return rows, self._steady_pages_moved(snapshot, rows)

    def _steady_pages_moved(self, snapshot, rows) -> np.ndarray:
        """Per request, whether a steady step's last position, SWA window start or
        allocated capacity crossed a page boundary since its previous ``rows``, or its
        page-storage version moved, so its page tables may have changed. A request that
        joined the batch (row -1) always has."""
        if (
            not isinstance(rows, slice)
            and rows.size == 1
            and rows[0] < 0
            and self.kv_cache_manager.lean_joins
        ):
            return np.ones(1, dtype=bool)
        # Keep this NumPy fallback in sync with decodePageChanges in csa2HostPrep.cpp.
        previous = self._csa2_steady_snapshot
        block = self.kv_cache_manager.tokens_per_block
        window = self.kv_cache_manager.layout.window_size
        starts, allocated, lengths, page_versions = snapshot[3:]
        last = starts + lengths - 1
        prev_last = last - (starts - previous[3][rows])
        moved = (
            (page_versions != previous[6][rows])
            | (last // block != prev_last // block)
            | ((last - window) // block != (prev_last - window) // block)
            | ((allocated - 1) // block != (previous[4][rows] - 1) // block)
        )
        if not isinstance(rows, slice):
            moved |= rows < 0
        return moved

    def _refresh_steady_page_tables(
        self,
        swa_publication,
        request_ids,
        starts,
        lengths,
        floors,
        allocated_until,
        page_count,
        page_versions,
        *,
        join_tail=None,
    ) -> None:
        """Re-read the page tables of a steady step that crossed a page.

        Check the pages written by changed and joining requests (the rows with
        nonzero ``lengths``), then copy the tables into the buffers the consumers
        already hold. ``starts``, ``lengths`` and ``floors`` are int64 arrays.
        The copy plan holds for every steady step that reads the same converted
        tables.
        """
        from . import kernel
        from .cache_manager import CSA2CacheManager, CSA2CacheRole

        manager = self.kv_cache_manager
        assert isinstance(manager, CSA2CacheManager)
        published_swa = manager._get_swa_publication(
            swa_publication, self.kv_cache_block_offsets, request_ids, self.num_contexts, page_count
        )
        if published_swa is None:
            manager.compute_batch_page_tables(
                request_ids, self.num_contexts, page_versions=page_versions.tolist()
            )
        fast = manager.lean_joins
        if fast and len(lengths) == 1 and lengths[0]:
            # The only row changed: the selection would copy every array as is.
            rows = np.zeros(1, dtype=np.intp)
        else:
            rows = np.flatnonzero(lengths)
            if rows.size:
                starts, lengths, floors, allocated_until = (
                    values[rows] for values in (starts, lengths, floors, allocated_until)
                )
        if rows.size:
            if not manager.batch_step_pages_mapped(
                self._csa2_swa_specs,
                manager.layout.kv_source_layer_ids,
                starts,
                lengths,
                floors,
                allocated_until,
                starts,
                starts + lengths,
                page_count,
                rows,
            ):
                self._check_swa_write_pages(
                    starts, lengths, floors, allocated_until, page_count, rows
                )
                self._check_owner_pages(
                    manager.layout.kv_source_layer_ids,
                    starts,
                    starts + lengths,
                    allocated_until,
                    page_count,
                    rows,
                )
        tables = manager._batch_page_tables
        key = (
            tables.data_ptr(),
            tables.shape,
            None
            if published_swa is None
            else (published_swa.data_ptr(), published_swa.shape, published_swa.stride()),
        )
        plan = self._csa2_steady_refresh
        if plan is None or plan[0] != key:
            new_targets: list[torch.Tensor] = []
            new_sources: list[torch.Tensor] = []
            published_copies: list[bool] = []

            def refresh(target, spec, published=None):
                source = (
                    manager.batch_page_table(spec, page_count) if published is None else published
                )
                if target.data_ptr() != source.data_ptr() or target.stride() != source.stride():
                    new_targets.append(target)
                    new_sources.append(source)
                    published_copies.append(published is not None)

            for owner, table in self.csa2_global_page_tables.items():
                refresh(table, (owner, CSA2CacheRole.GLOBAL))
            for owner, batch in self._csa2_compression.items():
                refresh(batch.kv_page_table, (owner, CSA2CacheRole.COMPRESSOR_KV))
                refresh(batch.score_page_table, (owner, CSA2CacheRole.COMPRESSOR_SCORE))
            owner_count = len(new_targets)
            for layer, table in self._csa2_swa_page_tables.items():
                refresh(
                    table,
                    (layer, CSA2CacheRole.SWA),
                    None if published_swa is None else published_swa[manager.layer_offsets[layer]],
                )
            descriptors = None
            if new_targets and new_targets[0].is_cuda and kernel.dsl_available():
                descriptors = [
                    kernel.table_copy_descriptor(*pair) for pair in zip(new_targets, new_sources)
                ]
            # The last element: columns past which every target holds BAD_PAGE_INDEX, or None
            # while unknown or when a published SWA table (tracked elsewhere) is copied.
            plan = self._csa2_steady_refresh = [
                key,
                new_targets,
                new_sources,
                descriptors,
                max((target.shape[0] for target in new_targets), default=0),
                any(published_copies),
                tuple(new_targets[owner_count:]),
                None,
            ]
        _, targets, sources, descriptors, max_rows, copies_published, swa_targets, copied = plan
        # The manager's per-row bounds cover the owner tables and the SWA tables
        # converted for the same batch, including a published SWA destination.
        if targets and fast and not swa_targets and descriptors is not None and max_rows == 1:
            live = manager.batch_live_columns()
            if self._replay_refresh(manager, targets, descriptors, page_count, join_tail):
                plan[7] = None if copies_published else live
                return
        if targets:
            lives = [manager.batch_table_live()] * len(targets)
            live = manager.batch_live_columns()
            with manager._write_swa_page_tables(swa_targets):
                # Published SWA backing can also be written by the block-offset converter,
                # so a bank-local bound can't limit a copy back into that storage.
                bounded = not swa_targets
                self._copy_page_tables(
                    "page_table_refresh",
                    targets,
                    sources,
                    lives,
                    descriptors,
                    max_rows,
                    page_count,
                    fallback_columns=(
                        min(page_count, max(live, copied))
                        if bounded and copied is not None
                        else None
                    ),
                    use_row_bounds=bounded,
                )
            if descriptors is not None:
                plan[7] = None if copies_published else live

    def _finish_prepare_csa2(self, snapshot, *, defer_outputs: bool) -> None:
        manager = self.kv_cache_manager
        self._csa2_prepared_manager = manager
        self._csa2_forward_serial = next(_FORWARD_SERIALS)
        if not hasattr(self, "_csa2_buffers"):
            self._csa2_buffers = {}
        self._csa2_buffers[_BANK_WRITER] = self._csa2_forward_serial
        for layer_idx in getattr(self, "_csa2_priors", {}):
            self._refresh_indexer_prior(layer_idx)
        self._csa2_steady_snapshot = snapshot
        self._csa2_ready_for_kv_update = True
        self._csa2_deferred_decode_outputs = bool(defer_outputs)

    def _cache_dependent_fields(self) -> dict:
        shared = {
            "_csa2_query_tiles",
            "_csa2_family_workspaces",
            "_csa2_prims_ts_arenas",
            "_csa2_indexer_workspaces",
            "_csa2_manager_states",
        }
        return {
            name: value
            for name, value in vars(self).items()
            if (name.startswith("csa2_") or name.startswith("_csa2_")) and name not in shared
        }

    def _restore_cache_fields(self, fields: dict) -> None:
        for name in self._cache_dependent_fields():
            delattr(self, name)
        for name, value in fields.items():
            setattr(self, name, value)

    def prepare_for_draft_forward(self) -> dict | None:
        """Rebuild draft-owned fields after the existing interface swaps managers.

        Only identical explicit layer layouts are representable here. Virtual
        model-layer mappings and CED draft scheduling belong to model integration.
        This hook runs before capture/replay, never inside a captured forward.
        """
        target = getattr(self, "_csa2_prepared_manager", None)
        draft = self.kv_cache_manager
        if target is None or target is draft:
            return None
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare CSA2 draft cache metadata before graph capture")
        if getattr(draft, "layout", None) != target.layout:
            raise NotImplementedError(
                "CSA2 draft cache requires an identical explicit layer mapping"
            )
        saved = self._cache_dependent_fields()
        if not hasattr(self, "_csa2_manager_states"):
            self._csa2_manager_states = {}
        self._restore_cache_fields(self._csa2_manager_states.get(id(draft), {}))
        try:
            self.prepare_csa2()
            # Even contiguous draft requests may follow target execution in
            # the same TopK module. Manager transitions always invalidate its
            # emission state, independently of the restored request identities.
            callbacks = list(saved.get("_csa2_indexer_resets", {}).values())
            callbacks += list(getattr(self, "_csa2_indexer_resets", {}).values())
            for callback in callbacks:
                callback()
        except (ValueError, TypeError, KeyError, NotImplementedError):
            self._restore_cache_fields(saved)
            raise
        return saved

    def restore_after_draft_forward(self, saved_state: dict | None) -> None:
        if saved_state is None:
            return
        draft = self._csa2_prepared_manager
        self._csa2_manager_states[id(draft)] = self._cache_dependent_fields()
        self._restore_cache_fields(saved_state)
        # Target and draft may use the same module's emission buffers, while
        # their request histories remain independent. Reset before target reuse.
        for callback in getattr(self, "_csa2_indexer_resets", {}).values():
            callback()

    def begin_model_forward(self) -> None:
        """Reset only per-model-forward publications, retaining prepared buffers."""
        self._csa2_model_driven = True
        self.reset_routing()
        self.csa2_precomputed_kv_layers = set()
        self.csa2_replay_query_rows = None
        self.csa2_decoder_capture_lens = None
        self._csa2_swa_fork = None
        self._csa2_swa_fork_armed = self.num_contexts == 0

    def _launch_swa_refresh_fork(self) -> None:
        """Launch a captured attention-TP decode forward's SWA slot refresh on a side stream after
        the model stream's work so far; the model stream's first ``_ensure_swa_slots`` joins it."""
        from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
        from tensorrt_llm._utils import is_blackwell_datacenter

        from . import kernel

        positions = getattr(self, "csa2_positions", None)
        if (
            positions is None
            or not positions.is_cuda
            or (self.mapping is not None and self.mapping.enable_attention_dp)
            or not is_blackwell_datacenter()
        ):
            return
        side = csa2_side_stream(positions.device, SWA_REFRESH_STREAM)
        if (
            not torch.cuda.is_current_stream_capturing()
            or is_in_breakable_cuda_graph()
            or getattr(self, "_csa2_swa_resolved", None) is not False
            or self._csa2_pending_prepare is not None
            or getattr(self, "_csa2_swa_descriptors", None) is None
            or positions.numel() == 0
            or not kernel.dsl_available()
        ):
            return
        manager = self.kv_cache_manager
        layers, count = max(self._csa2_swa_page_tables, default=-1) + 1, positions.numel()
        # The refresh's output slabs come from the model stream's allocations.
        self._get_csa2_buffer("swa_reads", (layers, count, manager.layout.window_size), torch.int64)
        self._get_csa2_buffer("swa_writes", (layers, count), torch.int64)
        self._get_csa2_buffer("visible", (len(manager.layout.compress_ratios), count), torch.int64)
        caller = torch.cuda.current_stream()
        side.wait_stream(caller)
        with torch.cuda.stream(side):
            self._ensure_swa_slots()
            done = torch.cuda.Event()
            done.record()
        self._csa2_swa_fork = (done, caller)

    def join_swa_refresh_fork(self) -> None:
        """End of a model forward: the current stream joins a forked SWA slot refresh no reader
        consumed, so a capture never ends with the side stream unjoined."""
        fork = self._csa2_swa_fork
        if fork is not None:
            if torch.cuda.is_current_stream_capturing():
                torch.cuda.current_stream().wait_event(fork[0])
            self._csa2_swa_fork = None

    def fork_live_endpoint_refresh(self, stream: torch.cuda.Stream) -> None:
        """Run a captured step's next live-endpoint refresh (query positions, owner slots) on ``stream``, after the
        current stream's work so far; every reader of its outputs joins ``take_live_endpoint_fork()`` first."""
        self._csa2_live_fork_stream = stream
        self._csa2_live_fork = None

    def take_live_endpoint_fork(self) -> torch.cuda.Event | None:
        """The done event of the forked live-endpoint refresh, once (None when it ran on the current stream)."""
        done = self._csa2_live_fork
        self._csa2_live_fork_stream = self._csa2_live_fork = None
        return done

    def on_update_kv_lens(self) -> None:
        """Refresh query/cache addresses after device-side acceptance correction.

        Host cached lengths reserve verification capacity; live device endpoints
        may be shorter. All address/ratio computations stay on device and retain
        the prepared tensor shapes for captured replay.
        """
        super().on_update_kv_lens()
        if self._csa2_pending_prepare is not None:
            self._csa2_pending_prepare = (self._csa2_pending_prepare[0], True)
        elif getattr(self, "_csa2_ready_for_kv_update", False):
            self._refresh_live_endpoints()

    def _refresh_live_endpoints(self) -> None:
        """Recompute positions and owner slots; SWA slots follow in the next forward."""
        from . import kernel

        side, self._csa2_live_fork_stream = self._csa2_live_fork_stream, None
        self._csa2_swa_resolved = False
        if self._csa2_pending_owner_tables is not None:
            # Deferred owner slots resolve from the live ends too.
            self._csa2_pending_owner_tables = (
                *self._csa2_pending_owner_tables[:-1],
                self.kv_lens_cuda,
            )
        if (
            self.kv_lens_cuda.is_cuda
            and kernel.dsl_available()
            and self._csa2_owner_descriptors is not None
        ):
            fork = side is not None and torch.cuda.is_current_stream_capturing()
            if fork:
                side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side) if fork else nullcontext():
                kernel.refresh_owner_slots(
                    self.kv_lens_cuda,
                    self._csa2_query_lengths,
                    self._csa2_query_base,
                    *self._csa2_owner_descriptors,
                    positions=(
                        self.csa2_positions,
                        self.csa2_token_requests,
                        self._csa2_query_offsets,
                    ),
                )
            if fork:
                self._csa2_live_fork = torch.cuda.Event()
                self._csa2_live_fork.record(side)
            return
        _, _, positions = self._refresh_query_positions(
            self.kv_lens_cuda,
            self._csa2_query_lengths,
            self._csa2_query_base,
            self.csa2_token_requests.long(),
            self._csa2_query_offsets,
        )
        self.csa2_positions.copy_(positions)
        self._resolve_owner_slots(self.kv_lens_cuda)

    def _resolve_owner_slots(self, kv_lens: torch.Tensor) -> None:
        """Every KV owner's GLOBAL write slots and compressed groups for the KV ends
        ``kv_lens``: one CuTe launch for all owners, or the PyTorch reference."""
        from . import kernel

        if kv_lens.is_cuda and kernel.dsl_available():
            if self._csa2_owner_descriptors is not None:
                kernel.refresh_owner_slots(
                    kv_lens,
                    self._csa2_query_lengths,
                    self._csa2_query_base,
                    *self._csa2_owner_descriptors,
                )
            return
        _, delta, _ = self._refresh_query_positions(
            kv_lens,
            self._csa2_query_lengths,
            self._csa2_query_base,
            self.csa2_token_requests.long(),
            self._csa2_query_offsets,
        )
        for _, args in self._owner_slot_arguments():
            source_base, source_lengths, pages, slots, compressed, ratio, page_size, *batch = args
            self._refresh_owner_slots(
                source_base,
                source_lengths,
                delta,
                ratio,
                page_size,
                pages,
                slots,
                compressed,
                *batch,
            )

    def _owner_slot_arguments(self):
        """``(owner, (source base, source lengths, pages, slots, compressed, ratio,
        page size, batch starts, batch lengths, batch cu))`` of every KV owner."""
        manager = self.kv_cache_manager
        for owner, (source_base, source_lengths) in self._csa2_source_geometry.items():
            ratio = manager.layout.compress_ratios[owner]
            batch = self._csa2_compression.get(owner) if ratio == 2 else None
            yield (
                owner,
                (
                    source_base,
                    source_lengths,
                    self.csa2_global_page_tables[owner],
                    self.csa2_main_write_slots[owner],
                    self._csa2_compressed_positions[owner],
                    ratio,
                    self.csa2_global_page_sizes[owner],
                    *(
                        (None, None, None)
                        if batch is None
                        else (batch.start_positions, batch.kv_lengths, batch.cu_compressed_lengths)
                    ),
                ),
            )

    def _owner_slot_descriptors(self):
        """Device descriptors and launch sizes of ``_resolve_owner_slots``'s kernel."""
        from . import kernel

        arguments = [args for _, args in self._owner_slot_arguments()]
        if not arguments:
            return None
        rows = [kernel.owner_slot_descriptor(*args) for args in arguments]
        return (
            self._device_descriptors("owner_slot_desc", rows),
            int(arguments[0][0].numel()),
            max(int(args[3].numel()) for args in arguments),
        )

    @staticmethod
    def _refresh_query_positions(kv_lens_cuda, lengths, query_base, requests, query_offsets):
        starts = kv_lens_cuda[: lengths.numel()].int() - lengths
        delta = starts - query_base
        positions = starts[requests] + query_offsets
        return starts, delta, positions

    @staticmethod
    def _refresh_owner_slots(
        source_base,
        source_lengths,
        delta,
        ratio,
        page_size,
        pages,
        slots,
        compressed_positions,
        batch_starts,
        batch_lengths,
        batch_cu_compressed,
    ):
        """Owner write slots and compressed groups for corrected live endpoints.

        One fused graph per owner: the previous per-op version launched about
        fifteen tiny kernels for each KV source layer on every decode step.
        """
        source_starts = source_base + delta
        source_ends = source_starts + source_lengths
        counts = source_ends // ratio - source_starts // ratio
        cumulative = counts.cumsum(0).int()
        offsets = torch.arange(slots.numel(), device=slots.device, dtype=torch.int32)
        output_requests = torch.searchsorted(cumulative, offsets, right=True)
        valid = output_requests < counts.numel()
        output_requests = output_requests.clamp(max=counts.numel() - 1).long()
        preceding = torch.cat((torch.zeros_like(cumulative[:1]), cumulative[:-1]))
        groups = source_starts[output_requests] // ratio + offsets - preceding[output_requests]
        columns = groups.clamp_min(0) // page_size
        physical = pages[output_requests, columns.clamp(max=pages.shape[1] - 1)]
        valid &= (groups >= 0) & (columns < pages.shape[1]) & (physical >= 0)
        slots.copy_(torch.where(valid, physical.long() * page_size + groups % page_size, -1))
        compressed_positions.copy_(torch.where(valid, groups * ratio, 0))
        if batch_starts is not None:
            batch_starts.copy_(source_starts)
            batch_lengths.copy_(source_ends)
            batch_cu_compressed[0].zero_()
            batch_cu_compressed[1:].copy_(cumulative)

    def reset_routing(self) -> None:
        """Begin one packed forward; graph replay recomputes captured producers."""
        self.csa2_indices = {}
        # Main slots each index source's direct decode exported this forward, and the latest
        # exporter of decoded main rows as (layer index, rows).
        self.csa2_direct_slots = {}
        self.csa2_direct_rows = None
        self.csa2_candidates = {}
        self.csa2_candidate_blocks = {}
        self.csa2_candidate_counts = {}
        self._csa2_last_layer = -1
        # Staging groups compact and record main scale bits again in every forward.
        self._csa2_stage_epoch = getattr(self, "_csa2_stage_epoch", 0) + 1
        if getattr(self, "_csa2_swa_resolved", None) is not None:
            self._csa2_swa_resolved = False
        # Standalone component callers may initialize routing before prepare.
        # Shape preparation must retain an existing CED prepass publication.
        if not hasattr(self, "csa2_precomputed_kv_layers"):
            self.csa2_precomputed_kv_layers = set()
        if not hasattr(self, "csa2_replay_query_rows"):
            self.csa2_replay_query_rows = None

    def enter_layer(self, layer: CSA2Layer) -> None:
        if layer.layer_idx < getattr(self, "csa2_query_layer_start", 0):
            raise ValueError("CSA2 encoder layer cannot consume decoder-only query metadata")
        if layer.layer_idx <= self._csa2_last_layer:
            raise ValueError("CSA2 routing cannot be reused across forwards or reordered layers")
        self._csa2_last_layer = layer.layer_idx
        self._ensure_swa_slots()

    def resolve_swa_slots(self) -> None:
        """Resolve this forward's SWA slots on the current stream, before a layer forks side
        streams: the cache write reads them on this stream without joining those streams."""
        self._ensure_swa_slots()

    def global_slot_tile(
        self,
        layer_idx: int,
        start: int,
        end: int,
        logical: torch.Tensor | None = None,
        *,
        visible_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Resolve one query tile through its owner's current physical pages.

        Page tables stay request-by-page; no persistent token-by-context mapping
        is allocated. Invalid logical entries, request rows and absent pages
        resolve to -1. A SWA-only layer has no global entries. Attention callers
        may apply their per-query visibility in the same mapping operation.
        """
        requests = self.csa2_token_requests[start:end].long()
        owner = self.csa2_kv_sources[layer_idx]
        if owner is None:
            return torch.empty((requests.shape[0], 0), dtype=torch.int64, device=requests.device)
        table = self.csa2_global_page_tables[owner]
        page_size = self.csa2_global_page_sizes[owner]
        max_positions = self.csa2_global_max_positions[owner]
        if logical is None:
            logical = torch.arange(max_positions, device=table.device)
            logical = logical.expand(requests.shape[0], -1)
        return self._map_global_slots(
            logical, requests, table, visible_lengths, page_size, max_positions
        )

    @staticmethod
    def _map_global_slots(logical, requests, table, visible_lengths, page_size, max_positions):
        logical = logical.long()
        if table.shape[0] == 0 or table.shape[1] == 0:
            slots = torch.full_like(logical, -1)
        else:
            pages = logical.clamp_min(0) // page_size
            valid = (logical >= 0) & (logical < max_positions) & (pages < table.shape[1])
            valid &= ((requests >= 0) & (requests < table.shape[0]))[:, None]
            physical = table[
                requests.clamp(0, table.shape[0] - 1)[:, None],
                pages.clamp(max=table.shape[1] - 1),
            ]
            slots = physical.long() * page_size + logical % page_size
            slots = torch.where(valid & (physical >= 0), slots, -1)
        if visible_lengths is not None:
            slots = torch.where(logical < visible_lengths[:, None], slots, -1)
        return slots

    def prepare_indexer(
        self, layer_idx: int, batch_queries: bool = False
    ) -> CSA2TrtllmMetadata | None:
        """Bind native paged-indexer descriptors for the real generation queries.

        The owner's index rows are read in place: a GLOBAL page is a run of
        consecutive native 64-row index pages, so the block table is derived
        from the owner's page table exactly as the DeepSeek-V4 indexer reads
        its INDEXER_COMPRESS cache. Descriptors are refreshed once per owner
        per forward and shared by every layer of that owner, and by every owner
        whose table converts identically. Eager scratch
        covers the currently visible pages; graph scratch reserves each
        admitted request's maximum context so pointers remain stable while
        request lengths and page mappings change between replays.

        With ``batch_queries``, requests that all decode the same number of
        tokens are scheduled as ``csa2_indexer_next_n`` queries per request, so
        the paged kernel reads each request's index pages once.
        """
        from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

        from .cache_manager import CSA2CacheRole
        from .quantization import INDEX_PAGE_ROWS

        manager = self.kv_cache_manager
        if manager is None:
            raise ValueError("CSA2 paged indexer requires a cache manager")
        if torch.cuda.is_current_stream_capturing() and not self.is_cuda_graph:
            raise RuntimeError("Set is_cuda_graph before warming CSA2 paged indexer metadata")
        owner = self.csa2_kv_sources[layer_idx]
        if owner is None:
            raise ValueError("SWA-only layers have no indexer cache")
        self._ensure_swa_slots()  # Visible lengths bound the descriptors.
        context_requests = self.csa2_num_context_requests
        generation_ranges = self.csa2_request_query_ranges[context_requests:]
        if not generation_ranges:
            return None
        if any(start == end for start, end in generation_ranges):
            raise ValueError("CSA2 paged indexer requires nonempty generation requests")
        decode_start = generation_ranges[0][0]
        decode_end = generation_ranges[-1][1]
        count = decode_end - decode_start
        request_count = len(generation_ranges)
        next_n = count // request_count
        if not (
            batch_queries
            and next_n in _BATCHED_DECODE_NEXT_N
            and all(end - start == next_n for start, end in generation_ranges)
        ):
            next_n = 1
        ratio = manager.layout.compress_ratios[owner]
        if self.is_cuda_graph:
            max_positions = max(1, self.csa2_global_max_positions[owner])
        else:
            max_positions = max(
                1,
                max(
                    (start + length) // ratio
                    for start, length in zip(
                        self.csa2_request_start_positions[context_requests:],
                        self.csa2_request_lengths[context_requests:],
                    )
                ),
            )
        # The DSL TopK reads 8-column vectors; an aligned logits width avoids
        # re-padding the whole logits tensor before every selection.
        max_positions = -(-max_positions // 8) * 8
        native_page_size = INDEX_PAGE_ROWS
        if self.is_cuda_graph:
            # Reserve the largest owner geometry during warmup so another
            # serialized owner cannot replace a buffer captured by this graph.
            required_pages = max(
                1,
                -(-max(self.csa2_global_max_positions.values()) // native_page_size),
            )
        else:
            # Grow geometrically, replacing the old eager arena rather than
            # retaining one allocation for every context length seen so far.
            required_pages = 1 << (-(-max_positions // native_page_size) - 1).bit_length()
        pages_per_source_page = manager.index_pages_per_global_page(owner)
        table = self.csa2_global_page_tables[owner][context_requests:]
        device = table.device
        query_capacity = self._decode_capacity() if self.is_cuda_graph else count
        if self.is_cuda_graph and count > query_capacity:
            raise ValueError("CSA2 graph query count exceeds configured batch and draft width")
        key = (
            (device, manager.layout.index_topk, True)
            if self.is_cuda_graph
            else (device, request_count, count, manager.layout.index_topk, False)
        )
        if not hasattr(self, "_csa2_indexer_workspaces"):
            self._csa2_indexer_workspaces: dict[tuple, _IndexerWorkspace] = {}
        if not self.is_cuda_graph:
            # Runtime metadata survives many batch geometries. Retain just
            # the latest eager arena per device; active descriptors still own
            # their tensors, and serialized stream work preserves their use.
            # Graph clones may share this dictionary, so never evict graph keys.
            for previous_key in tuple(self._csa2_indexer_workspaces):
                if previous_key[0] == device and not previous_key[-1] and previous_key != key:
                    del self._csa2_indexer_workspaces[previous_key]
        scratch: _IndexerWorkspace | None = self._csa2_indexer_workspaces.get(key)
        if scratch is None or scratch["page_capacity"] < required_pages:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up CSA2 paged indexer metadata before graph capture")
            page_capacity = required_pages
            # Attention TP on SM100/SM103 (no mapping counts as TP, as in the workspace estimator):
            # DeepGEMM's paged logits mask the unallocated pages.
            from tensorrt_llm._utils import is_blackwell_datacenter

            mapping = getattr(self, "mapping", None)
            masked_pages = is_blackwell_datacenter() and not (
                mapping is not None and mapping.enable_attention_dp
            )
            scratch = {
                "page_capacity": page_capacity,
                "block_table": torch.empty(
                    (query_capacity, page_capacity), dtype=torch.int32, device=device
                ),
                "masked_block_table": torch.empty(
                    (query_capacity, page_capacity) if masked_pages else (0, 0),
                    dtype=torch.int32,
                    device=device,
                ),
                "context_lengths": torch.empty(
                    (query_capacity, 1), dtype=torch.int32, device=device
                ),
                "visible_lengths": torch.empty(query_capacity, dtype=torch.int32, device=device),
                # Per-request context of split-row logits (one row per request).
                "request_context": torch.empty(query_capacity, dtype=torch.int32, device=device),
                "valid_pages": torch.empty(
                    (query_capacity, page_capacity),
                    dtype=torch.bool,
                    device=device,
                ),
                "radix_indices": torch.empty(
                    (query_capacity, 10, manager.layout.index_topk),
                    dtype=torch.int32,
                    device=device,
                ),
                "radix_logits": torch.empty(
                    (query_capacity, 10, manager.layout.index_topk),
                    dtype=torch.float32,
                    device=device,
                ),
                "schedules": {},
                "schedule_serials": {},
            }
            self._csa2_indexer_workspaces[key] = scratch
        page_capacity = scratch["page_capacity"]
        active_blocks = scratch["block_table"][:count]
        active_masked = (
            scratch["masked_block_table"][:count] if scratch["masked_block_table"].numel() else None
        )
        active_context = scratch["context_lengths"][:count]
        active_visible = scratch["visible_lengths"][:count]
        active_valid = scratch["valid_pages"][:count]
        layout = manager.layout
        # Only a source of 8-position candidate blocks publishes from the block selection.
        publishes = (
            owner == layout.candidate_source_layer_id
            and layout.candidate_block_size == PUBLISH_BLOCK
        )
        split_heads = split_row_logits_heads(
            next_n,
            layout.index_heads,
            count // next_n,
            max_positions,
            layout.index_topk,
            layout.candidate_topk_blocks if publishes else 0,
            device=device,
            native_rows=True,
        )
        request_context = scratch["request_context"][: count // next_n]
        # Owners of one compression ratio see identical decode context lengths,
        # so they share one paged-MQA schedule, refreshed once per forward as
        # the DSA indexer refreshes its own.
        # Split rows and DeepGEMM schedule different query rows.
        schedule_key = (ratio, bool(split_heads))
        schedule = scratch["schedules"].get(schedule_key)
        if schedule is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up CSA2 paged indexer metadata before graph capture")
            schedule = torch.empty_like(
                get_paged_mqa_logits_metadata(
                    torch.ones((1, 1), dtype=torch.int32, device=device),
                    native_page_size,
                    torch.cuda.get_device_properties(device).multi_processor_count,
                )
            )
            scratch["schedules"][schedule_key] = schedule
        serial = (
            id(manager),
            getattr(self, "_csa2_forward_serial", 0),
            count,
            next_n,
            self.is_cuda_graph,
            torch.cuda.is_current_stream_capturing(),
        )
        # Each layer of one owner sees identical requests, pages and visibility within a
        # forward, so the descriptors are derived once per owner and forward. Owners whose
        # GLOBAL page tables convert identically (same pool, scale and offset: the GLOBAL role
        # indexes pages per pool, not per layer) and whose ratios match share one derivation.
        group = (owner, bool(split_heads))
        if self.csa2_replay_mode is None and not getattr(self, "csa2_query_layer_start", 0):
            group = (
                ratio,
                pages_per_source_page,
                manager.batch_page_table_key((owner, CSA2CacheRole.GLOBAL)),
                bool(split_heads),
            )
        owner_pages = ceil_div(max_positions, native_page_size)
        # The arena holds one group's descriptors at a time: every owner, graph copy and
        # manager (target or draft) shares it. Keep them only if the arena provably holds this
        # group's derivation of this very forward (serials are unique per prepare).
        if scratch.get("holder") != (group, serial):
            # A capture always records its own refresh so replays follow the live page
            # tables and visible lengths. On SM103, _fill_indexer_descriptors fuses
            # descriptors, request_context, and DeepGEMM's schedule into one launch.
            num_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
            schedule_serials = scratch["schedule_serials"]
            assert isinstance(schedule_serials, dict)
            emit_sched = schedule_serials.get(schedule_key) != serial
            desc_args = (
                table,
                self.csa2_token_requests[decode_start:decode_end],
                self.csa2_visible_lengths[layer_idx][decode_start:decode_end],
                context_requests,
                pages_per_source_page,
                # The arena fits the largest owner; consumers of this owner
                # read at most max_positions columns.
                active_blocks[:, :owner_pages],
                active_context,
                active_visible,
                active_valid[:, :owner_pages],
                None if active_masked is None else active_masked[:, :owner_pages],
            )
            # Existing tests may monkeypatch _fill_indexer_descriptors on an instance with
            # a positional-only (*args) wrapper; keep the 10-arg call when patched on self,
            # and pass the optional fused-schedule fields as explicit kwargs otherwise.
            if "_fill_indexer_descriptors" in self.__dict__:
                self._fill_indexer_descriptors(*desc_args)
                fused_done = False
            else:
                fused_done = bool(
                    self._fill_indexer_descriptors(
                        *desc_args,
                        request_context=request_context if split_heads else None,
                        schedule=schedule if emit_sched else None,
                        next_n=int(next_n),
                        num_sms=num_sms,
                        split_heads=bool(split_heads),
                        native_page_size=int(native_page_size),
                    )
                )
            if fused_done:
                if emit_sched:
                    schedule_serials[schedule_key] = serial
            else:
                if split_heads:
                    # A request's last row sees its whole context.
                    request_context.copy_(active_context.view(-1, next_n)[:, -1])
                if emit_sched:
                    schedule.copy_(
                        get_paged_mqa_logits_metadata(
                            request_context.view(-1, 1)
                            if split_heads
                            else active_context.view(-1, next_n),
                            native_page_size,
                            num_sms,
                        )
                    )
                    schedule_serials[schedule_key] = serial
            scratch["holder"] = (group, serial)
        self.csa2_indexer_k_cache = manager.get_index_pages(owner)
        self.csa2_indexer_block_table = active_blocks
        self.csa2_indexer_masked_block_table = active_masked
        self.csa2_indexer_context_lengths = active_context
        self.csa2_indexer_scheduler_metadata = schedule
        self.csa2_indexer_next_n = next_n
        self.csa2_indexer_split_heads = split_heads
        self.csa2_indexer_request_context = request_context if split_heads else None
        self.csa2_indexer_max_seq_len = max_positions
        self.csa2_indexer_radix_aux_indices = scratch["radix_indices"][:count]
        self.csa2_indexer_radix_aux_logits = scratch["radix_logits"][:count]
        self.csa2_indexer_visible_lengths = active_visible
        self.csa2_indexer_valid_pages = active_valid
        return self

    def prepare_sparse_indexer(
        self, layer_idx: int, sparse_block: int, build: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Descriptors for DeepGEMM's paged *sparse* MQA logits, or None if unavailable.

        Reuses what the preceding ``prepare_indexer`` call bound for the generation
        rows (native 64-row index pages and per-query block table) plus
        the host-prepared generation-row -> request map, and builds the kernel
        schedule once per owner and forward: every candidate consumer of an owner
        scores the same published blocks over the same pages. ``build=False`` returns no
        schedule (None) and waits for no prebuilt one.
        """
        from tensorrt_llm.deep_gemm import get_paged_sparse_mqa_logits_metadata

        owner = self.csa2_kv_sources[layer_idx]
        inputs = self._sparse_schedule_inputs(owner, sparse_block)
        if inputs is None:
            return None
        pages, table, counts, row_requests, blocks, serial = inputs
        if not build:
            return pages, table, counts, row_requests, None
        schedules = self.__dict__.setdefault("_csa2_sparse_schedules", {})
        cached = schedules.get(owner)
        if cached is None or cached[0] != serial:
            schedule = get_paged_sparse_mqa_logits_metadata(
                counts,
                table,
                row_requests,
                pages.shape[1],
                blocks,
                torch.int8,
                sparse_block,
            )
            schedules[owner] = cached = (serial, schedule, None)
        elif cached[2] is not None:
            # Built on the side stream by ``prebuild_sparse_schedule``.
            torch.cuda.current_stream().wait_event(cached[2])
        return pages, table, counts, row_requests, cached[1]

    def _sparse_schedule_inputs(
        self, owner: int, sparse_block: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple] | None:
        """``(pages, table, counts, row_requests, blocks, serial)`` of ``owner``'s sparse
        logits schedule for this forward, or None when the paged sparse path is unavailable."""
        from tensorrt_llm.deep_gemm import get_num_sms

        row_requests = getattr(self, "csa2_decode_row_requests", None)
        table = getattr(self, "csa2_indexer_block_table", None)
        blocks = self.csa2_candidate_blocks.get(owner)
        counts = self.csa2_candidate_counts.get(owner)
        if table is None:
            return None
        count = table.shape[0]
        if (
            row_requests is None
            or blocks is None
            or counts is None
            or table.shape[1] == 0
            or row_requests.shape[0] != count
        ):
            return None
        pages = self.csa2_indexer_k_cache
        # DeepGEMM derives the active sparse slots from these lengths, not KV visibility.
        counts = counts[counts.shape[0] - count :].reshape(-1)
        blocks = blocks[blocks.shape[0] - count :]
        with torch.cuda.device(blocks.device):
            num_sms = get_num_sms()
        serial = (
            id(self.kv_cache_manager),
            getattr(self, "_csa2_forward_serial", 0),
            count,
            blocks.shape[1],
            sparse_block,
            num_sms,
            self.is_cuda_graph,
            torch.cuda.is_current_stream_capturing(),
        )
        return pages, table, counts, row_requests, blocks, serial

    def publish_candidates_event(self, source: int, event: torch.cuda.Event) -> None:
        """``source`` publishes this forward's candidates on a side stream; ``event`` marks
        them complete for its consumers (``wait_candidates``)."""
        events = self.__dict__.setdefault("_csa2_candidate_events", {})
        events[source] = (self._candidate_serial(), event)

    def wait_candidates(self, source: int) -> None:
        """Order the calling stream after ``source``'s side-stream candidate publication (and
        sparse logits schedule) of this forward, if it published there."""
        entry = self.__dict__.get("_csa2_candidate_events", {}).get(source)
        if entry is not None and entry[0] == self._candidate_serial():
            torch.cuda.current_stream().wait_event(entry[1])

    def _candidate_serial(self) -> tuple:
        return (
            id(self.kv_cache_manager),
            getattr(self, "_csa2_forward_serial", 0),
            self.is_cuda_graph,
            torch.cuda.is_current_stream_capturing(),
        )

    def prebuild_sparse_schedule(self, owner: int, sparse_block: int) -> None:
        """Build the sparse logits schedule ``owner``'s candidate consumers share this forward
        on the CSA2 side stream as soon as ``owner`` has published its candidates (the calling
        stream's work so far), so the first consumer layer only waits for it instead of building
        it on the model stream."""
        from tensorrt_llm.deep_gemm import get_paged_sparse_mqa_logits_metadata

        inputs = self._sparse_schedule_inputs(owner, sparse_block)
        if inputs is None:
            return
        pages, table, counts, row_requests, blocks, serial = inputs
        current = torch.cuda.current_stream()
        side = csa2_side_stream(current.device)
        published = torch.cuda.Event()
        published.record(current)
        with torch.cuda.stream(side):
            side.wait_event(published)
            for tensor in (table, counts, row_requests, blocks):
                tensor.record_stream(side)
            schedule = get_paged_sparse_mqa_logits_metadata(
                counts,
                table,
                row_requests,
                pages.shape[1],
                blocks,
                torch.int8,
                sparse_block,
            )
            done = torch.cuda.Event()
            done.record(side)
        schedule.record_stream(current)
        self.__dict__.setdefault("_csa2_sparse_schedules", {})[owner] = (serial, schedule, done)
        # The schedule follows the publication on the side stream: consumers wait for both.
        self.publish_candidates_event(owner, done)

    @staticmethod
    def _fill_indexer_descriptors(
        table,
        token_requests,
        decode_visible,
        context_requests,
        pages_per_source_page,
        active_blocks,
        active_context,
        active_visible,
        active_valid,
        active_masked=None,
        *,
        request_context=None,
        schedule=None,
        next_n: int = 1,
        num_sms: int = 0,
        split_heads: bool = False,
        native_page_size: int = _DEEPGEMM_SCHEDULE_BLOCK_KV,
    ) -> bool:
        """Derive native block tables and page validity from the owner's page table.

        Every GLOBAL page is ``pages_per_source_page`` consecutive native index
        pages. The paged kernel scores the whole visible prefix, reading page
        zero for unallocated source pages; ``active_valid`` marks the native
        pages backed by an allocated page, and readers bound it by the visible length.
        ``active_masked`` gets the table with admitted rows' unallocated pages flagged for DeepGEMM.

        When optional ``request_context`` / ``schedule`` are supplied on SM103 and all
        native preconditions hold, one fused kernel populates descriptors, request context,
        and the DeepGEMM schedule and this method returns ``True``.
        """
        from .sm103_support import sm103_indexer_supported

        request_count, source_pages = table.shape
        page_capacity = active_blocks.shape[1]
        count = active_blocks.shape[0]
        device = table.device
        active_ctx_flat = active_context.view(-1)
        if (
            table.is_cuda
            and sm103_indexer_supported(device)
            and request_count > 0
            and pages_per_source_page >= 1
            and table.dtype == torch.int32
            and table.dim() == 2
            and table.stride(1) == 1
            and native_page_size == _DEEPGEMM_SCHEDULE_BLOCK_KV
            and count > 0
            and next_n >= 1
            and count % next_n == 0
            and (count // next_n) <= 256
            and token_requests.is_cuda
            and token_requests.device == device
            and token_requests.numel() == count
            and decode_visible.is_cuda
            and decode_visible.device == device
            and decode_visible.numel() == count
            and active_blocks.is_cuda
            and active_blocks.device == device
            and active_blocks.dtype == torch.int32
            and active_blocks.dim() == 2
            and active_blocks.stride(1) == 1
            and (count <= 1 or active_blocks.stride(0) >= page_capacity)
            and active_ctx_flat.is_cuda
            and active_ctx_flat.device == device
            and active_ctx_flat.dtype == torch.int32
            and active_ctx_flat.is_contiguous()
            and active_ctx_flat.numel() == count
            and active_visible.is_cuda
            and active_visible.device == device
            and active_visible.dtype == torch.int32
            and active_visible.is_contiguous()
            and active_visible.numel() == count
            and active_valid.is_cuda
            and active_valid.device == device
            and active_valid.dtype in (torch.bool, torch.uint8)
            and active_valid.dim() == 2
            and active_valid.shape == active_blocks.shape
            and active_valid.stride(1) == 1
            and (count <= 1 or active_valid.stride(0) >= page_capacity)
            and (
                active_masked is None
                or (
                    active_masked.is_cuda
                    and active_masked.device == device
                    and active_masked.dtype == torch.int32
                    and active_masked.dim() == 2
                    and active_masked.shape == active_blocks.shape
                    and active_masked.stride(1) == 1
                    and (count <= 1 or active_masked.stride(0) >= page_capacity)
                )
            )
            and (
                schedule is None
                or (
                    0 < num_sms <= 255
                    and schedule.is_cuda
                    and schedule.device == device
                    and schedule.dtype == torch.int32
                    and schedule.is_contiguous()
                    and schedule.numel() >= (num_sms + 1) * 2
                )
            )
            and (
                not split_heads
                or (
                    request_context is not None
                    and request_context.is_cuda
                    and request_context.device == device
                    and request_context.dtype == torch.int32
                    and request_context.is_contiguous()
                    and request_context.numel() == (count // next_n)
                )
            )
        ):
            from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

            tok_req = (
                token_requests
                if token_requests.dtype == torch.int64
                else token_requests.to(torch.int64)
            )
            if not tok_req.is_contiguous():
                tok_req = tok_req.contiguous()
            dec_vis = (
                decode_visible
                if decode_visible.dtype == torch.int64
                else decode_visible.to(torch.int64)
            )
            if not dec_vis.is_contiguous():
                dec_vis = dec_vis.contiguous()
            torch.ops.trtllm.csa2_pre_mqa_metadata_sm103(
                table,
                tok_req,
                dec_vis,
                int(context_requests),
                int(pages_per_source_page),
                active_blocks,
                active_ctx_flat,
                active_visible,
                active_valid,
                active_masked,
                request_context if split_heads else None,
                schedule,
                int(next_n),
                int(num_sms),
                _DEEPGEMM_SCHEDULE_SPLIT_KV,
                bool(split_heads),
                bool(get_env_enable_pdl()),
            )
            return True
        if table.is_cuda and request_count > 0:
            from . import kernel

            if kernel.dsl_available():
                kernel.fill_indexer_descriptors(
                    table,
                    token_requests,
                    decode_visible,
                    context_requests,
                    pages_per_source_page,
                    active_blocks,
                    active_context,
                    active_visible,
                    active_valid,
                    active_masked,
                )
                return False
        if request_count == 0:
            active_blocks.zero_()
            active_visible.zero_()
            active_valid.fill_(False)
            active_context.fill_(1)
            if active_masked is not None:
                active_masked.zero_()
            return False
        native = table.long()[:, :, None] * pages_per_source_page + torch.arange(
            pages_per_source_page, device=device
        )
        native = native.reshape(request_count, source_pages * pages_per_source_page)
        valid_pages = (table >= 0)[:, :, None].expand(-1, -1, pages_per_source_page)
        valid_pages = valid_pages.reshape(request_count, -1)
        if native.shape[1] < page_capacity:
            pad = page_capacity - native.shape[1]
            native = torch.nn.functional.pad(native, (0, pad))
            valid_pages = torch.nn.functional.pad(valid_pages, (0, pad), value=False)
        native = native[:, :page_capacity]
        valid_pages = valid_pages[:, :page_capacity]
        native = torch.where(valid_pages, native, 0)
        requests = token_requests - context_requests
        valid_requests = (requests >= 0) & (requests < request_count)
        requests = requests.clamp(0, request_count - 1).long()
        active_blocks.copy_(torch.where(valid_requests[:, None], native[requests].int(), 0))
        visible = torch.where(valid_requests, decode_visible.int(), 0)
        active_visible.copy_(visible)
        active_valid.copy_(valid_pages[requests] & valid_requests[:, None])
        # A zero-length row keeps one defined column for the paged kernel.
        active_context.copy_(visible.clamp_min(1)[:, None])
        if active_masked is not None:
            from .kernel import DEEPGEMM_MASKED_PAGE

            unbacked = valid_requests[:, None] & ~valid_pages[requests]
            active_masked.copy_(
                torch.where(unbacked, active_blocks | DEEPGEMM_MASKED_PAGE, active_blocks)
            )
        return False

    @staticmethod
    def context_workspace_bytes_per_token(model_config) -> int:
        """Context bytes per attended raw source token beyond the profiling step: the staged rows,
        selection words (plus SM103 FP8 worklist entries) of one KV owner's shared bank at a time,
        and one indexer group's gathered compressed prefixes (E2M1 data, scale word and validity
        byte per key; 512 bytes per key on the decoded fallback)."""
        from tensorrt_llm._utils import get_sm_version

        from .params import CSA2Layout
        from .quantization import INDEX_DATA_BYTES, INDEX_SCALE_BYTES

        layout = CSA2Layout.from_hf_config(model_config.pretrained_config)
        if not layout.kv_source_layer_ids:
            return 0
        quant = getattr(model_config, "quant_config", None)
        sparse = getattr(model_config, "sparse_attention_config", None)
        extra = getattr(model_config, "extra_attrs", None) or {}
        fp8 = extra.get("kv_cache_dtype", "auto") in ("fp8", "fp8_ds_mla") or (
            str(getattr(quant, "kv_cache_quant_algo", None)) in ("FP8", "QuantAlgo.FP8")
        )
        if getattr(sparse, "use_fp8_staging", None) is False:
            fp8 = False
        # SM103 FP8 worklist allocates at most 8 bytes/row (wl_rows + wl_slots) plus 16-byte meta.
        from .sm103_support import sm103_indexer_disabled

        sm = get_sm_version()
        wl_bytes = 8 if fp8 and sm == 103 and not sm103_indexer_disabled() else 0
        staged = _HEAD_DIM * (1 if fp8 else 2) + 4 + wl_bytes
        key = (
            512
            if layout.index_head_dim != 128 or sm < 100
            else INDEX_DATA_BYTES + INDEX_SCALE_BYTES + 1
        )
        bank = max(-(-staged // layout.compress_ratios[o]) for o in layout.kv_source_layer_ids)
        gather = max(-(-key // layout.compress_ratios[i]) for i in layout.index_source_layer_ids)
        return bank + gather

    @staticmethod
    def workspace_reservation_bytes(
        request_capacity: int,
        query_capacity: int,
        max_positions: int,
        topk: int,
        num_sms: int,
        *,
        num_owners: int = 1,
        attention_dp: bool = False,
    ) -> int:
        """Exact retained bytes for one native index descriptor arena, including schedule.

        Call with admitted generation capacities, not current token lengths.
        Index rows are read from the owner's cache pages in place, so no page
        copies are retained. This intentionally excludes model projections,
        temporal priors, generic metadata, FMHA native/provider workspaces and
        transient logits; report those separately with get_workspace_bytes.
        """
        if min(request_capacity, query_capacity, max_positions, topk, num_sms, num_owners) < 0:
            raise ValueError("CSA2 workspace capacities must be nonnegative")
        pages_per_request = max(1, (max_positions + 63) // 64)
        # Per query: int32 block table (and with attention TP on SM100/SM103 its masked-page copy
        # for DeepGEMM) and one validity byte per page, context and visible lengths, the split-row
        # request context, and the exact radix TopK scratch.
        table_bytes = 8 if is_blackwell_datacenter() and not attention_dp else 4
        per_query = pages_per_request * (table_bytes + 1) + 12 + 80 * topk
        return query_capacity * per_query + num_owners * (num_sms + 1) * 2 * 4

    @staticmethod
    def _workspace_storage_bytes(values) -> int:
        """Count GPU storages once, including aliased descriptor views."""
        seen = set()
        total = 0

        def visit(value):
            nonlocal total
            if isinstance(value, torch.Tensor):
                if value.device.type != "cuda":
                    return
                storage = value.untyped_storage()
                key = (value.device, storage.data_ptr())
                if key not in seen:
                    seen.add(key)
                    total += storage.nbytes()
            elif isinstance(value, (CSA2SharedKVPlan, CSA2PrimsTSMainBank, CSA2IndexerGroup)):
                for item in vars(value).values():
                    visit(item)
            elif isinstance(value, dict):
                for item in value.values():
                    visit(item)
            elif isinstance(value, (tuple, list)):
                for item in value:
                    visit(item)

        for value in values:
            visit(value)
        return total

    def release_graph_arenas(self) -> None:
        """Release retired PrimTS arenas kept alive only for captured CUDA graphs."""
        arenas = getattr(self, "_csa2_prims_ts_arenas", None)
        if not isinstance(arenas, dict) or not arenas:
            return
        from ._prims_ts_bank import clear_retired_main_arenas

        clear_retired_main_arenas(arenas)

    def get_workspace_bytes(self) -> int:
        """Report retained GPU workspace once per storage, excluding KV pools."""
        values = [
            value
            for name, value in vars(self).items()
            if isinstance(value, torch.Tensor) and name != "position_ids"
        ]
        for name in (
            "workspace",
            "cuda_graph_workspace",
            "fmha_plan_caches",
            "_csa2_prims_ts_arenas",
            "_csa2_buffers",
            "_csa2_graph_bank",
            "_csa2_indexer_workspaces",
            "_csa2_family_workspaces",
            "_csa2_priors",
            "_csa2_manager_states",
            "_csa2_shared_tables",
            "csa2_indexer_groups",
            "csa2_indexer_prefixes",
        ):
            values.append(getattr(self, name, None))
        for metadata in getattr(self, "_csa2_query_tiles", {}).values():
            for name, value in vars(metadata).items():
                if name != "kv_cache_manager":
                    values.append(value)
        return self._workspace_storage_bytes(values)

    def register_indexer_reset(self, layer_idx: int, callback) -> None:
        """Register a host-prepare emission reset, before a captured replay."""
        if not hasattr(self, "_csa2_indexer_resets"):
            self._csa2_indexer_resets = {}
        self._csa2_indexer_resets[layer_idx] = callback

    def prepare_indexer_prior(self, layer_idx: int, topk: int) -> torch.Tensor:
        if not hasattr(self, "_csa2_priors"):
            self._csa2_priors: dict[int, _IndexerPrior] = {}
            self.csa2_indexer_prior_capacity = {}
        record: _IndexerPrior | None = self._csa2_priors.get(layer_idx)
        if record is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up CSA2 temporal priors before graph capture")
            capacity = self.max_num_tokens
            device = self.csa2_token_requests.device
            record = {
                "prior": torch.full((capacity, topk), -1, dtype=torch.int32, device=device),
                "published": torch.full((capacity, topk), -1, dtype=torch.int32, device=device),
                "published_valid": torch.zeros(capacity, dtype=torch.bool, device=device),
                "keys": (),
                "serial": -1,
            }
            self._csa2_priors[layer_idx] = record
            self.csa2_indexer_prior_capacity[layer_idx] = record["prior"]
        if record["prior"].shape[1] != topk:
            raise ValueError("CSA2 temporal prior width must remain fixed for a layer")
        if record["serial"] != getattr(self, "_csa2_forward_serial", 0):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Refresh CSA2 request prior identity before graph replay")
            self._refresh_indexer_prior(layer_idx)
        return record["prior"][: record["count"]]

    def _refresh_indexer_prior(self, layer_idx: int) -> None:
        record = self._csa2_priors[layer_idx]
        previous = {key: row for row, key in enumerate(record["keys"]) if key is not None}
        rows, identities = [], []
        publish_keys = [None] * sum(self.csa2_request_lengths)
        reset = self.csa2_num_context_requests > 0
        for request_row, length in enumerate(self.csa2_request_lengths):
            request_id = self.request_ids[request_row]
            start = self.csa2_request_start_positions[request_row]
            identity = (
                id(self.kv_cache_manager),
                self.kv_cache_manager.request_epoch(request_id),
                request_id,
            )
            begin, end = self.csa2_request_query_ranges[request_row]
            if request_row < self.csa2_num_context_requests:
                # Context source tokens are accepted; its last query safely
                # seeds the first decode after this prompt/chunk.
                if length:
                    publish_keys[end - 1] = (*identity, start + length)
                continue
            source = previous.get((*identity, start), -1) if length == 1 else -1
            reset |= source < 0
            rows.extend([source] if length == 1 else [-1] * length)
            identities.extend([identity] * length)
            if length == 1:
                publish_keys[begin] = (*identity, start + 1)
        reset |= tuple(identities) != record.get("decode_identities", ())
        record["decode_identities"] = tuple(identities)
        count = len(rows)
        if max(count, len(publish_keys)) > record["prior"].shape[0]:
            raise ValueError("CSA2 temporal prior query capacity exceeded")
        device = record["prior"].device
        record["prior"].fill_(-1)
        if count:
            source_rows = torch.tensor(rows, dtype=torch.int64, device=device)
            valid = (source_rows >= 0) & record["published_valid"][source_rows.clamp_min(0)]
            record["prior"][:count].copy_(
                torch.where(valid[:, None], record["published"][source_rows.clamp_min(0)], -1)
            )
        record["published_valid"].zero_()
        record["keys"] = tuple(publish_keys)
        record["count"] = count
        record["serial"] = getattr(self, "_csa2_forward_serial", 0)
        callbacks = getattr(self, "_csa2_indexer_resets", {})
        if reset and layer_idx in callbacks:
            callbacks[layer_idx]()

    def publish_indexer_prior(self, layer_idx: int, logical_fullbatch: torch.Tensor) -> None:
        record = self._csa2_priors[layer_idx]
        count = len(record["keys"])
        if logical_fullbatch.shape[0] != count:
            raise ValueError("CSA2 prior publication must contain the full packed batch")
        record["published"][:count].copy_(logical_fullbatch)
        record["published_valid"][:count].fill_(True)

    def _prepare_deferred(self) -> None:
        """Run the context prepare that ``prepare`` left to the first CSA2 layer."""
        block_offsets, kv_lens_updated = self._csa2_pending_prepare
        self._csa2_pending_prepare = None
        manager = self.kv_cache_manager
        with manager._swa_publication_scope() as publication:
            for args in block_offsets:
                manager.copy_batch_block_offsets(*args)
            self.prepare_csa2(swa_publication=publication)
        if kv_lens_updated:
            self._refresh_live_endpoints()

    def get_compression_batch(self, owner: int):
        if self._csa2_swa_fork_armed:
            # The refresh forks here to overlap the first CSA2 layer's projections.
            self._csa2_swa_fork_armed = False
            self._launch_swa_refresh_fork()
        if self._csa2_pending_prepare is not None:
            self._prepare_deferred()
        if (
            self._csa2_pending_owner_tables is not None
            and self.csa2_kv_sources.get(owner) is not None
        ):
            self._prepare_pending_owner_tables()
        return self._csa2_compression.get(owner)

    def get_compressed_positions(self, owner: int) -> torch.Tensor:
        return self._csa2_compressed_positions[owner]
