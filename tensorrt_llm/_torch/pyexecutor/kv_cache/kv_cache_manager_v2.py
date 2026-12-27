# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import array
import functools
import hashlib
import math
import os
import sys
import threading
import weakref
from collections import OrderedDict, defaultdict, deque
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field, replace
from enum import IntEnum
from functools import cached_property
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Literal,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
    cast,
)

import numpy as np
import torch
from strenum import StrEnum

from tensorrt_llm._torch.disaggregation.resource.page import (
    DisaggDraftLayout,
    MapperKind,
    RoleLayout,
)
from tensorrt_llm._torch.distributed.communicator import Distributed, ReduceOp
from tensorrt_llm._torch.locality_domain_utils import is_locality_domain_enabled
from tensorrt_llm._torch.model_config import ModelConfig as ModelConfigPython
from tensorrt_llm._torch.model_config import _get_kv_cache_layer_specs
from tensorrt_llm._torch.utils import helix_local_len, maybe_compile
from tensorrt_llm._torch.virtual_memory import MemoryReleaseAbortedError, RestoreMode
from tensorrt_llm._utils import (
    TensorWrapper,
    binding_to_torch_dtype,
    convert_to_torch_tensor,
    env_switch,
    get_size_in_bytes,
    is_device_integrated,
    mpi_rank,
    nvtx_range,
    prefer_pinned,
    str_dtype_to_binding,
    str_dtype_to_torch,
)
from tensorrt_llm.bindings.executor import KvCacheRetentionConfig
from tensorrt_llm.bindings.internal.batch_manager import KvCacheIterationStats, KvCacheStats
from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
    IndexMapper,
    copy_base_page_rows_to_device,
    copy_batch_block_offsets_to_device,
    copy_per_layer_block_offsets_to_device,
    gather_base_page_rows,
)
from tensorrt_llm.inputs.prompt_embeds import prompt_embeds_block_key
from tensorrt_llm.llmapi.llm_args import (
    KvCacheConfig,
    KVEventsConfig,
    RemoteCacheConfig,
    RemoteNixlTransportConfig,
    SparseKvCacheOffloadConfig,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.math_utils import ceil_div, pad_up
from tensorrt_llm.runtime.kv_cache_hash import get_effective_kv_cache_event_hash_algo
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    _KV_CACHE_ITERATION_STATS_DELTA_FIELDS,
    BAD_PAGE_INDEX,
    CACHE_LEVEL1,
    DEFAULT_BEAM_INDEX,
    DEFAULT_COLD_TIER_OFFLOAD_MIN_PRIORITY,
    GPU_LEVEL,
    AttentionLayerConfig,
    AttnLifeCycle,
    BatchDesc,
    BeamIndex,
    BufferConfig,
    CacheLevel,
    CacheTier,
    CacheTierConfig,
    CorruptedError,
    DataRole,
    DiskCacheTierConfig,
    GpuCacheTierConfig,
    HalfOpenRange,
    HostCacheTierConfig,
    HostMemBackingConfig,
    KVCacheDesc,
    KVCacheEventManager,
    KVCacheIterationStatsDelta,
    LayerId,
    MmItemContext,
    OutOfMemoryError,
    OutOfPagesError,
    PageIndexMode,
    PlannedDropHandle,
    PoolGroupPeakBlockStats,
    PoolRebalanceConfig,
    RemoteCacheTierConfig,
    RemoteMemError,
    RemoteTransferConfig,
    RemoteTransport,
    ResourceBusyError,
    ReusePolicy,
    ReuseScope,
    SsmLayerConfig,
    SwaScratchReuseConfig,
    TokenIdExt,
    _introspection,
    _KVCache,
    exact_div,
    gen_multimodal_cache_key_tokens,
    live_slab_bytes,
    poison_reason,
    typed_range,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import DiskOOMError as KVCacheDiskOOMError
from tensorrt_llm.runtime.kv_cache_manager_v2 import KVCacheManager as KVCacheManagerPy
from tensorrt_llm.runtime.kv_cache_manager_v2 import KVCacheManagerConfig as KVCacheManagerConfigPy
from tensorrt_llm.sampling_params import SamplingParams

from ...host_completion import host_completion_event, host_completion_policy, synchronize_stream
from ..config_utils import (
    get_layer_attention_window,
    kv_cache_head_widths,
    kv_cache_tp_size,
    uses_vswa_kv_cache_layout,
)
from ..connectors.kv_cache_connector import KvCacheConnectorManager
from ..conversation_activity import request_conversation_key
from ..disagg_gen_prefetch import disagg_gen_prefetch_leases
from ..kv_cache_events import StreamingKVCacheEventManager, validate_streaming_support
from ..kv_cache_stats import (
    KVCacheV2IterationStatsReport,
    KVCacheV2LifeCycleIterationStats,
    KVCacheV2PoolGroupIterationStats,
    KVCacheV2SsmLifeCycleIterationStats,
    KVCacheV2SsmSnapshotIterationStats,
)
from ..llm_request import (
    ATTENTION_DP_DUMMY_REQUEST_ID,
    LlmRequest,
    LlmRequestState,
    get_draft_token_length,
    rewind_context_after_cache_drop,
)
from ..resource_manager import (
    BaseResourceManager,
    CacheTypeCpp,
    DataType,
    ModelConfigCpp,
    _clamp_max_attention_window_vec,
    _populate_dummy_mrope_config,
    _project_max_attention_window_vec,
    get_cache_layer_ids,
    get_pp_layers,
    request_context,
    scan_kv_buffer_for_invalid_values,
)
from ..scheduler import ScheduledRequests
from .dkv import Dkv, PeerRegion, make_dkv, map_peer_regions
from .page_table import ByHead, PageTableSpec, Replicated, explicit_layer_specs, kv_dtype_name
from .regions import RegionLayout, RegionProvider, lay_out_regions
from .sparse_offload_memory import (
    HostHistoryReservations,
    plan_host_history_bytes,
    request_page_bytes,
    solve_sparse_offload_capacity,
    sparse_arena_bytes,
    sparse_arena_shapes,
    sparse_batch_shape,
    sparse_history_bytes_per_block,
    sparse_history_floor_bytes,
    validate_sparse_max_seq_len,
)

GEN_COMPLETION_RESERVATION_ENV = "TRTLLM_DISAGG_GEN_COMPLETION_RESERVATION"


def gen_completion_reservation_default(model_opt_in: bool) -> bool:
    """Whether a qualifying disaggregated manager reserves generation-init completion headroom.

    ``TRTLLM_DISAGG_GEN_COMPLETION_RESERVATION=1`` / ``0`` decides either way; unset,
    ``model_opt_in`` (the model's RuntimeHooks.disagg_gen_completion_reservation) decides.
    When GUARANTEED_NO_EVICT's completion ledger is in effect, it supersedes this
    reservation.
    """
    value = env_switch(GEN_COMPLETION_RESERVATION_ENV)
    if value is not None:
        return value
    return model_opt_in


if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
    from tensorrt_llm.inputs.prompt_embeds import PromptEmbeds
    from tensorrt_llm.llmapi.llm_args import DecodingBaseConfig

    from .remote_donor import RemoteMemDonor


KV_CACHE_ITERATION_STATS_DELTA_FIELDS = _KV_CACHE_ITERATION_STATS_DELTA_FIELDS
KV_CACHE_ITERATION_STATS_REUSE_FIELDS = (
    "iter_reused_blocks",
    "iter_full_reused_blocks",
    "iter_partial_reused_blocks",
    "iter_missed_blocks",
)

KV_CACHE_ITERATION_STATS_POOL_GROUP_FIELDS = tuple(
    field_name
    for field_name in KV_CACHE_ITERATION_STATS_DELTA_FIELDS
    if field_name not in KV_CACHE_ITERATION_STATS_REUSE_FIELDS
)

# Shared by capacity estimation and growth, in addition to speculative tokens.
BASE_GENERATION_TOKEN_COUNT = 1


# Readable name per CacheTier, used only to label level-indexed counters. The levels themselves
# come from the configured tier list, so several levels may share a name. Keyed by the enum
# member because the C++ backend binds CacheTier as a plain nanobind enum, not an IntEnum.
_CACHE_TIER_NAMES = {
    CacheTier.GPU_MEM: "gpu",
    CacheTier.HOST_MEM: "host",
    CacheTier.DISK: "disk",
    CacheTier.REMOTE: "remote",
}

# The guard page is a permanent sequence that must never collide with any other
# permanent sequence id. The CUDA-graph machinery reserves a whole window below
# ``CUDA_GRAPH_DUMMY_REQUEST_ID``: spec-decode capture uses
# ``CUDA_GRAPH_DUMMY_REQUEST_ID - runtime_draft_len`` (cuda_graph_runner.py) and
# mamba2 metadata tests the range
# ``[CUDA_GRAPH_DUMMY_REQUEST_ID - max_draft_len, CUDA_GRAPH_DUMMY_REQUEST_ID]``.
# The guard sits a full window below that range, with a margin far larger than
# any supported ``max_draft_len``.
_CUDA_GRAPH_DUMMY_RESERVED_WINDOW = 1 << 20

# CUDA_GRAPH_DUMMY_REQUEST_ID is owned by cuda_graph_runner, but importing that
# module here -- even at module bottom -- is a circular import: cuda_graph_runner
# pulls in attention.backends.trtllm, and attention.backends.interface imports
# KVCacheManagerV2 from this module, so the cycle deadlocks when interface.py is
# the import entry point. Mirror the literal; the unit test guards against drift.
CUDA_GRAPH_DUMMY_REQUEST_ID = (1 << 64) - 1  # keep in sync with cuda_graph_runner.py

_GUARD_PAGE_REQUEST_ID = CUDA_GRAPH_DUMMY_REQUEST_ID - _CUDA_GRAPH_DUMMY_RESERVED_WINDOW
# Caches the manager holds for itself rather than for a request. Anything that
# reasons about "no request is active" has to exclude these.
_RESERVED_REQUEST_IDS = frozenset({_GUARD_PAGE_REQUEST_ID})

# Storage dtypes accepted as the history half of a mixed-precision KV cache.
_MIXED_PRECISION_LOW_DTYPES = {"nvfp4": DataType.NVFP4}


def _max_admissible_sequences(
    max_batch_size: int,
    mapping: Mapping,
    *,
    is_disagg: bool,
    disable_overlap_scheduler: bool,
    gen_preemption_headroom: int = 0,
    prefetch_headroom: int = 0,
) -> int:
    """Return how many sequences can hold KV at once; see _compute_index_mapper_capacity."""
    needs_extra_slots = is_disagg or (not disable_overlap_scheduler and not mapping.has_pp())
    return max_batch_size * mapping.pp_size * (2 if needs_extra_slots else 1) + (
        gen_preemption_headroom + prefetch_headroom
    )


def _compute_index_mapper_capacity(
    max_batch_size: int,
    mapping: Mapping,
    *,
    is_disagg: bool,
    disable_overlap_scheduler: bool,
    num_reserved_index_slots: int,
    has_guard_page: bool,
    gen_preemption_headroom: int = 0,
    prefetch_headroom: int = 0,
) -> tuple[int, int]:
    """Return ``(max_admissible_sequences, IndexMapper capacity)``.

    With pipeline parallelism, multiple microbatches can be in-flight
    simultaneously, so the scheduler needs slots for all concurrent sequences.
    In disaggregated mode, use a coefficient of 2: at any moment up to
    ``max_num_sequences`` requests can be actively generating while another up
    to ``max_num_sequences`` requests are still in KV transfer
    (TRANS_IN_PROGRESS) and continue to hold their index slots. The 2x capacity
    lets the next batch of active requests acquire slots without waiting for
    the previous batch's transfers to finish. With the overlap scheduler on
    (non-PP), a retiring request holds its index slot one extra iteration and needs
    the same coefficient. Persistent request IDs such as CUDA-graph padding
    requests get reserved slots, and the guard page, held by a permanent
    sequence, gets a slot of its own so that it does not change which requests
    the scheduler admits. Requests paused in place by GEN slot preemption stay
    resident, so ``gen_preemption_headroom`` more sequences are admissible.
    Sparse cache leases do not follow this count: only requests seated in the
    attention Batch hold one.
    """
    assert num_reserved_index_slots >= 0, "num_reserved_index_slots must be non-negative"
    max_admissible_sequences = _max_admissible_sequences(
        max_batch_size,
        mapping,
        is_disagg=is_disagg,
        disable_overlap_scheduler=disable_overlap_scheduler,
        gen_preemption_headroom=gen_preemption_headroom,
        prefetch_headroom=prefetch_headroom,
    )
    capacity = max_admissible_sequences + num_reserved_index_slots + int(has_guard_page)
    return max_admissible_sequences, capacity


def _parse_kv_fill_value(setting: str, name: str) -> Optional[float]:
    """``1``/``on``/``true``/``zero`` -> 0.0, ``nan`` -> NaN, a number ->
    itself, empty -> off (the default for every caller).

    The numeric form is what separates "the slot is read and contributes to the
    result" from "the slot is read but masked out", which NaN alone cannot: a
    masked slot still propagates NaN through a zero weight.
    """
    if not setting:
        return None
    if setting in ("1", "on", "true", "zero"):
        return 0.0
    if setting == "nan":
        return float("nan")
    try:
        return float(setting)
    except ValueError:
        logger.warning(f"{name}={setting!r} is not 1, zero, nan or a number; ignoring")
        return None


def _read_guard_page_setting() -> tuple[str, Optional[float]]:
    """Return the normalized ``TRTLLM_KV_GUARD_PAGE`` setting and its fill value.

    The fill value is ``None`` when no guard page is requested.
    """
    setting = os.environ.get("TRTLLM_KV_GUARD_PAGE", "").strip().lower()
    return setting, _parse_kv_fill_value(setting, "TRTLLM_KV_GUARD_PAGE")


def get_scratch_entry(
    kv_cache: _KVCache, layer_group_id: int
) -> Optional[Tuple[HalfOpenRange, Sequence[int]]]:
    """Return a life cycle's scratch range and the page indices of the slots serving it.

    Returns None when the cache serves none of its blocks there from scratch, which an
    empty range says; the slots are then empty too. A ``PageIndexConverter`` takes the
    two as its ``scratch_range`` and ``scratch_slots``.
    """
    scratch_range = kv_cache.get_swa_scratch_range(layer_group_id)
    if not scratch_range:
        return None
    return scratch_range, kv_cache.get_scratch_slots(layer_group_id)


def _fill_kv_pages(buffer: torch.Tensor, pages: Sequence[int], value: float) -> bool:
    """Write ``value`` into the named pages of one layer's KV buffer.

    Returns ``True`` if the fill was applied, ``False`` if the buffer's dtype has
    no ``index_fill_`` kernel and the fill was skipped (see below).

    A packed sub-byte pool is viewed as int8: 0 stays zero in every sub-byte
    float format it packs, and any non-zero request collapses to 0x7f (every
    exponent bit set). For most packed formats 0x7f is the non-finite pattern,
    so a ``nan``/``inf`` sentinel survives. Packed NVFP4 (e2m1) is the exception:
    e2m1 has no NaN/Inf encoding, so 0x7f decodes to +6.0 (the largest finite
    magnitude), not a non-finite value. A guard/fresh sentinel on a packed e2m1
    pool therefore lands as 6.0 rather than a true poison value -- still a
    recognisable, out-of-band pattern, but not one an ``isnan``/``isinf`` check
    catches. (No packed e2m1 pool reaches this today: the guard's only consumer
    is the FlashInfer SWA path, which does not see an NVFP4 pool.)

    Unpacked FP8 (``float8_e4m3fn``/``float8_e5m2``) has no ``index_fill_`` CUDA
    kernel and raises ``NotImplementedError`` -- the same gap
    ``check_invalid_values_in_kv_cache`` already guards its ``isnan``/``isinf``
    against. Rather than crash a run, the fill is skipped and the caller told so.

    One ``index_fill_`` per layer rather than one per page: a 4k-token prompt
    is 128 pages on each of ~60 layers, and a fill per page there costs more in
    launch overhead than the writes themselves.
    """
    if not pages:
        return True
    index = torch.as_tensor(list(pages), dtype=torch.long, device=buffer.device)
    try:
        if buffer.dtype.is_floating_point:
            buffer.index_fill_(0, index, value)
        else:
            buffer.index_fill_(0, index, 0 if value == 0.0 else 0x7F)
    except NotImplementedError:
        return False
    return True


class CompletionCapacityError(ValueError):
    """A request needs more completion blocks than the KV cache can ever hold.

    Raised on arrival, where the request is refused, and again at admission, where the scheduler fails
    that request alone (`KVCacheV2Scheduler.take_lost_kv_requests`) instead of raising into the executor loop.
    """


class _ForwardHotReloadKeepCacheScope:
    """Warmup bookkeeping for a forward hot reload that keeps the prefix cache.

    A drained hot reload normally clears the reuse tree and then zero-fills
    every KV pool after the recapture warmup. With this scope active instead:

    * ``arm`` fixes two rank-agreed budgets over all ranks of the forward group:
      the minimum truly free GPU slot count (``free_budget``) and a bounded
      reclaimable budget (``budget``, equal to ``free_budget`` when free slots
      suffice, or expanded into the minimum coldest LRU ``evictable`` slots
      needed for minimal warmup, CUDA graph capture, and remote-tail idle rows
      when the prefix cache is full). ``get_num_available_tokens`` clamps to
      ``free_budget`` so long-context warmup cannot sweep cached prefixes.
    * Every page slot a dummy held (including the retired graph padding
      dummies and the newly preallocated ones) is recorded per layer group and,
      at ``finish``, exactly those slots are zeroed in every buffer of the
      group. Addressing uses the native aggregated-page contract
      (``base + stride * i + [0, size)``), the one KV connectors and the
      disaggregated transfer use, so every role is covered (e.g. CSA2's SWA,
      GLOBAL, INDEX and compressor buffers), not only the per-layer KV view.
    * The reuse tree, the host tier and conversation drop plans are untouched.
    """

    def __init__(self, manager: "KVCacheManagerV2") -> None:
        self.manager = manager
        self.pages: Dict[int, set] = defaultdict(set)
        self.refused = 0
        self.armed = False
        self.free_budget: Optional[List[int]] = None
        self.budget: Optional[List[int]] = None
        self.entry_free: Optional[List[int]] = None
        self.entry_evictable: Optional[List[List[int]]] = None
        self.long_seq_min_tokens: int = 0
        self.skipped_long_graph_family: bool = False
        counts: Dict[int, int] = defaultdict(int)
        for pool_group in manager.impl.get_life_cycle_pool_group_indices(GPU_LEVEL):
            counts[int(pool_group)] += 1
        self.life_cycles_per_pool_group = dict(counts)

    def _free_slots(self) -> List[int]:
        return [int(s.free) for s in self.manager._get_storage_statistics(GPU_LEVEL)]

    def _reclaimable_slots(self) -> List[int]:
        return [
            int(s.free) + int(s.evictable) for s in self.manager._get_storage_statistics(GPU_LEVEL)
        ]

    def _evictable_by_level(self) -> List[List[int]]:
        levels = len(self.manager.impl.cache_tier_list)
        return [
            [int(s.evictable) for s in self.manager._get_storage_statistics(CacheLevel(level))]
            for level in range(levels)
        ]

    def arm(
        self,
        allgather: Optional[Callable] = None,
        *,
        min_blocks: int = 0,
        long_seq_min_tokens: int = 0,
    ) -> None:
        """Fix the rank-agreed free and bounded reclaimable GPU slot budgets.

        Free slots are used first; when the prefix cache is full, warmup may
        evict only the bounded coldest LRU blocks needed for minimal warmup,
        graph capture (including the long-sequence graph family when split),
        and remote-tail idle rows while keeping the rest of the prefix cache
        intact.
        """
        # Every rank must reach the allgather; an error string stands for its slots.
        local_reclaimable: List[int] = []
        entry_evictable: List[List[int]] = []
        try:
            local_free = self._free_slots()
            local_reclaimable = self._reclaimable_slots()
            entry_evictable = self._evictable_by_level()
            local: object = (
                local_free,
                local_reclaimable,
                int(min_blocks),
                max(int(long_seq_min_tokens), 0),
            )
        except Exception as error:
            local = f"{type(error).__name__}: {error}"
        per_rank = [local] if allgather is None else list(allgather(local))
        errors = [item for item in per_rank if isinstance(item, str)]
        if errors:
            raise RuntimeError(f"Cannot arm the keep-cache scope: {errors}")

        def _unpack(item: object) -> tuple[List[int], List[int], int, int]:
            if (
                isinstance(item, (tuple, list))
                and len(item) in (2, 3, 4)
                and isinstance(item[0], (tuple, list))
                and isinstance(item[1], (tuple, list))
            ):
                mb = int(item[2]) if len(item) >= 3 else int(min_blocks)
                lmt = int(item[3]) if len(item) >= 4 else max(int(long_seq_min_tokens), 0)
                return [int(x) for x in item[0]], [int(x) for x in item[1]], mb, lmt
            slots = [int(x) for x in item]
            return slots, slots, int(min_blocks), max(int(long_seq_min_tokens), 0)

        unpacked = [_unpack(item) for item in per_rank]
        n_groups = len(unpacked[0][0])
        if any(len(f) != n_groups or len(r) != n_groups for f, r, _, _ in unpacked):
            raise RuntimeError("KV pool groups differ across ranks")
        free_budget = [min(f[i] for f, _, _, _ in unpacked) for i in range(n_groups)]
        reclaimable_budget = [min(r[i] for _, r, _, _ in unpacked) for i in range(n_groups)]
        floor_blocks = max(mb for _, _, mb, _ in unpacked)
        agreed_long_min_tokens = max(lmt for _, _, _, lmt in unpacked)
        if floor_blocks > 0:
            budget = [
                min(
                    reclaimable_budget[g],
                    max(free_budget[g], floor_blocks * self.life_cycles_per_pool_group.get(g, 1)),
                )
                for g in range(n_groups)
            ]
        else:
            budget = reclaimable_budget
        self.entry_free = local_reclaimable
        self.free_budget = free_budget
        self.budget = budget
        self.entry_evictable = entry_evictable
        self.long_seq_min_tokens = agreed_long_min_tokens
        self.skipped_long_graph_family = False
        self.armed = True

    def _available_blocks_for(self, slot_budget: List[int]) -> int:
        current = self._reclaimable_slots()
        blocks = None
        for pool_group, count in self.life_cycles_per_pool_group.items():
            used = self.entry_free[pool_group] - current[pool_group]
            avail = min(slot_budget[pool_group] - used, current[pool_group])
            pool_blocks = max(avail, 0) // count
            blocks = pool_blocks if blocks is None else min(blocks, pool_blocks)
        return blocks or 0

    def available_free_blocks(self) -> int:
        """Blocks every rank can give warmup using truly free slots only."""
        return self._available_blocks_for(self.free_budget)

    def available_blocks(self) -> int:
        """Blocks every rank can still give one more dummy (free, then bounded cold evictable)."""
        return self._available_blocks_for(self.budget)

    def admit(self, token_nums, num_requests, is_gen, max_num_draft_tokens, kv_draft, beam_width):
        """Refuse (as add_dummy_requests' insufficient-capacity None) what exceeds the rank budget."""
        if not self.armed:
            return True
        manager = self.manager
        min_tokens = 2 if (getattr(manager, "_has_cp_helix", False) and is_gen) else 1
        tpb = manager.tokens_per_block
        bw = max(int(beam_width), 1)
        need = 0
        for i in range(num_requests):
            raw_tokens = token_nums[i] if token_nums is not None else 1 + max_num_draft_tokens
            token_num = max(int(raw_tokens), min_tokens)
            capacity = token_num + manager._kv_alloc_extra_tokens
            if is_gen:
                capacity += kv_draft
            if is_gen and bw > 1:
                # Generation beam expansion shares complete prompt blocks and duplicates only the tail.
                prompt_len = max(token_num - 1, 0)
                shared = prompt_len // tpb
                tail = max(capacity - shared * tpb, 1)
                need += shared + ceil_div(tail, tpb) * bw
            else:
                need += ceil_div(capacity, tpb)
        if need <= self.available_blocks():
            return True
        self.refused += 1
        return False

    def record_request(self, request: LlmRequest) -> None:
        kv_cache = self.manager.kv_cache_map.get(request.py_request_id)
        if kv_cache is not None:
            self.record_kv_cache(kv_cache)

    def record_kv_cache(self, kv_cache) -> None:
        if int(kv_cache.num_blocks) <= 0:
            return
        for layer_group_id in range(len(self.manager.impl.buffer_grouping)):
            for beam in range(max(int(kv_cache.beam_width), 1)):
                indices = kv_cache.get_aggregated_page_indices(
                    layer_group_id, BeamIndex(beam), valid_only=False
                )
                self.pages[layer_group_id].update(
                    int(i) for i in indices if int(i) != BAD_PAGE_INDEX and int(i) >= 0
                )

    def _regions(self):
        """Yield ``(layer_group_id, base, size, stride, num_slots)`` for every buffer region."""
        impl = self.manager.impl
        slots_by_group: Dict[int, int] = {}
        for pool_group in impl.pool_group_descs:
            for variant in pool_group.slot_desc.variants:
                slots_by_group[int(variant.layer_group_id)] = int(pool_group.num_slots)
        for layer_group_id, group_buffers in enumerate(impl.buffer_grouping):
            if not self.pages.get(layer_group_id):
                continue
            for desc in impl.get_aggregated_pages(list(group_buffers)):
                if int(desc.layer_group_id) != layer_group_id:
                    continue
                yield (
                    layer_group_id,
                    int(desc.base),
                    int(desc.size),
                    int(desc.stride),
                    slots_by_group[layer_group_id],
                )

    def finish(self) -> Dict[str, object]:
        """Zero every recorded slot in every buffer region of its layer group, then synchronize."""
        zeroed_ranges = 0
        zeroed_page_keys: set[tuple[int, int]] = set()
        for layer_group_id, base, size, stride, num_slots in self._regions():
            slots = sorted(p for p in self.pages[layer_group_id] if p < num_slots)
            if not slots or size <= 0:
                continue
            flat = convert_to_torch_tensor(
                TensorWrapper(base, torch.uint8, [(num_slots - 1) * stride + size])
            )
            view = flat.as_strided((num_slots, size), (stride, 1))
            index = torch.as_tensor(slots, dtype=torch.long, device=view.device)
            view.index_fill_(0, index, 0)
            zeroed_ranges += len(slots)
            zeroed_page_keys.update((layer_group_id, p) for p in slots)
        torch.cuda.synchronize()
        report: Dict[str, object] = dict(
            zeroed_pages=len(zeroed_page_keys),
            zeroed_ranges=zeroed_ranges,
            refused_dummy_allocations=self.refused,
        )
        if self.armed:
            after = self._evictable_by_level()
            report["budget_free_slots"] = list(self.free_budget)
            report["budget_reclaimable_slots"] = list(self.budget)
            report["evictable_before"] = self.entry_evictable
            report["evictable_after"] = after
            report["gpu_cached_pages_lost"] = sum(
                max(before - now, 0) for before, now in zip(self.entry_evictable[0], after[0])
            )
            if self.long_seq_min_tokens > 0:
                report["skipped_long_graph_family"] = self.skipped_long_graph_family
        return report


class Role:
    KEY = DataRole("key")
    VALUE = DataRole("value")
    KEY_BLOCK_SCALE = DataRole("key_block_scale")
    VALUE_BLOCK_SCALE = DataRole("value_block_scale")
    # Sparse-attention per-layer index-K cache (MiniMax-M3 and similar
    # sparse-block-selection backends). Registered as a native V2
    # BufferConfig on sparse layers via the extra_buffers_per_layer hook on
    # _build_base_config, so allocation, free, slot reuse, and prefix reuse
    # share the lifecycle of the main K/V buffers for the same layer.
    INDEX_KEY = DataRole("index_key")
    # NVFP4 MLA per-layer roles: V block scales, optional pre-packed V
    # nibbles, and the compact BF16 high-precision tail ring.
    MLA_V_SCALE = DataRole("mla_v_scale")
    MLA_V_PACKED = DataRole("mla_v_packed")
    MLA_HP_TAIL = DataRole("mla_hp_tail")
    ALL = DataRole("all")


# The roles the base manager splits by KV head (page_table_spec).
_HEAD_SPLIT_ROLES = frozenset(
    str(role) for role in (Role.KEY, Role.VALUE, Role.KEY_BLOCK_SCALE, Role.VALUE_BLOCK_SCALE)
)


class BlockReusePolicy(StrEnum):
    ALL_REUSABLE = "all_reusable"
    PER_REQUEST = "per_request"
    PER_CONVERSATION = "per_conversation"


class KVCacheLayerOwner(StrEnum):
    """Model component that reads and writes a cache layer."""

    TARGET = "target"
    DRAFT = "draft"


@dataclass(frozen=True)
class KVCacheLayerSpec:
    """Rank-local attention-layer storage consumed by costing and construction.

    Tuple position is the C++ local layer id. ``global_layer_id`` is the model
    layer id used by attention metadata.
    """

    global_layer_id: int
    owner: KVCacheLayerOwner
    dtype: DataType
    num_kv_heads: int
    head_dim: int
    buffer_roles: tuple[DataRole, ...]
    sliding_window_size: Optional[int] = None
    num_sink_tokens: Optional[int] = None
    reuse_policy: ReusePolicy = ReusePolicy.REQUIRED

    def __post_init__(self) -> None:
        if self.global_layer_id < 0:
            raise ValueError(f"global_layer_id must be non-negative, got {self.global_layer_id}")
        if self.num_kv_heads <= 0:
            raise ValueError(f"num_kv_heads must be positive, got {self.num_kv_heads}")
        if self.head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {self.head_dim}")
        if not self.buffer_roles:
            raise ValueError("buffer_roles must not be empty")
        if len(set(self.buffer_roles)) != len(self.buffer_roles):
            raise ValueError(
                f"layer {self.global_layer_id} contains duplicate buffer roles: {self.buffer_roles}"
            )
        supported_roles = {
            Role.KEY,
            Role.VALUE,
            Role.KEY_BLOCK_SCALE,
            Role.VALUE_BLOCK_SCALE,
        }
        unsupported_roles = set(self.buffer_roles) - supported_roles
        if unsupported_roles:
            raise ValueError(
                f"layer {self.global_layer_id} has unsupported standard buffer roles: "
                f"{sorted(map(str, unsupported_roles))}"
            )
        if Role.KEY not in self.buffer_roles:
            raise ValueError(f"layer {self.global_layer_id} must contain a key buffer")
        scale_roles = {Role.KEY_BLOCK_SCALE, Role.VALUE_BLOCK_SCALE}
        if any(role in scale_roles for role in self.buffer_roles) and self.dtype != DataType.NVFP4:
            raise ValueError("block-scale roles require NVFP4 KV-cache dtype")
        if self.dtype == DataType.NVFP4:
            if self.head_dim % 2 != 0:
                raise ValueError(f"NVFP4 head_dim must be even, got {self.head_dim}")
            expected_scale_roles = {Role.KEY_BLOCK_SCALE}
            if Role.VALUE in self.buffer_roles:
                expected_scale_roles.add(Role.VALUE_BLOCK_SCALE)
            if scale_roles.intersection(self.buffer_roles) != expected_scale_roles:
                raise ValueError(
                    f"NVFP4 layer {self.global_layer_id} must contain matching block-scale roles"
                )
        if self.sliding_window_size is not None and self.sliding_window_size <= 0:
            raise ValueError(
                f"sliding_window_size must be positive when set, got {self.sliding_window_size}"
            )
        if self.num_sink_tokens is not None and self.num_sink_tokens < 0:
            raise ValueError(
                f"num_sink_tokens must be non-negative when set, got {self.num_sink_tokens}"
            )

    def bytes_per_token(self, role: Optional[DataRole] = None) -> int:
        """Return storage bytes per token for one role or the whole layer."""
        if role is None:
            return sum(self.bytes_per_token(buffer_role) for buffer_role in self.buffer_roles)
        if role not in self.buffer_roles:
            raise ValueError(f"role {role} is not present in layer {self.global_layer_id}")
        elements = self.num_kv_heads * self.head_dim
        if role in (Role.KEY, Role.VALUE):
            return get_size_in_bytes(elements, self.dtype)
        if role in (Role.KEY_BLOCK_SCALE, Role.VALUE_BLOCK_SCALE):
            if elements % 16 != 0:
                raise ValueError(f"NVFP4 layer {self.global_layer_id} size must be divisible by 16")
            return get_size_in_bytes(elements // 16, DataType.FP8)
        raise ValueError(f"unsupported buffer role: {role}")

    @property
    def kv_factor(self) -> int:
        """Number of data planes exposed by the layer's paged tensor view."""
        return 2 if Role.VALUE in self.buffer_roles else 1


# Page eviction priorities of the V2 cache backend: [0, 100], default 35. Lower values are
# evicted first; pages of one priority are evicted least recently used first.
PAGE_PRIORITY_MIN = 0
PAGE_PRIORITY_DEFAULT = 35

PagePriorityCallback = Callable[[int, object], int]
"""Maps (block ordinal, life cycle) to the eviction priority of a page created by one cache."""


def _kept_generation_capacity(
    capacity: int, rewind: int, growth: int, tokens_per_block: int
) -> int:
    """``capacity - rewind``, raised to the first slot of the last allocated block when that shrink
    would release the block and the next growth by ``growth`` slots would allocate it again."""
    new_capacity = capacity - rewind
    if rewind <= 0 or capacity <= 0:
        return new_capacity
    last_start = ((capacity - 1) // tokens_per_block) * tokens_per_block
    if new_capacity <= last_start < new_capacity + growth:
        return last_start + 1
    return new_capacity


def _swa_endpoint_priority(
    prompt_length: int, tokens_per_block: int, rewind_tokens: int
) -> Callable[[int, object], int]:
    """Assign page priorities around a fixed reusable prompt endpoint.

    ``prompt_length`` excludes the final prompt token that is recomputed.
    The callback applies to newly created pages; reused pages keep their priority.
    Intermediate pages remain reusable until evicted.
    """

    def priority(ordinal: int, life_cycle: object) -> int:
        if not isinstance(life_cycle, AttnLifeCycle) or life_cycle.window_size is None:
            return 35
        first_protected_token = max(0, prompt_length - rewind_tokens - life_cycle.window_size)
        block_start = ordinal * tokens_per_block
        if ordinal < life_cycle.num_sink_blocks or (
            block_start < prompt_length and block_start + tokens_per_block > first_protected_token
        ):
            return 70
        return 0

    return priority


_TOKEN_WORD_BYTES = 8


def _token_word(token: TokenIdExt) -> int:
    """Map one token to a signed 64-bit word; integer tokens map to themselves."""
    if isinstance(token, int):
        return token
    payload = token if isinstance(token, bytes) else token.digest
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little", signed=True)


def _token_words(tokens: Sequence[TokenIdExt]) -> bytes:
    """Encode tokens as fixed-width 64-bit words so prefixes can be sliced."""
    try:
        return array.array("q", tokens).tobytes()
    except TypeError:
        return array.array("q", (_token_word(token) for token in tokens)).tobytes()


def _prefix_digests(words: bytes, prefix_lengths: Iterable[int]) -> Dict[int, bytes]:
    """Digest ``words`` truncated to each prefix length (in tokens) in one pass."""
    hasher = hashlib.blake2b(digest_size=16)
    digests: Dict[int, bytes] = {}
    position = 0
    for length in sorted(set(prefix_lengths)):
        hasher.update(words[position * _TOKEN_WORD_BYTES : length * _TOKEN_WORD_BYTES])
        position = length
        digests[length] = hasher.copy().digest()
    return digests


@dataclass(slots=True)
class _RetainedTurn:
    """A completed conversation turn whose committed state is still retained."""

    drop_handle: PlannedDropHandle
    # Set only with drop_extended_turns: identifies the turn's committed tokens.
    num_committed_tokens: int = 0
    reuse_scope: Optional[ReuseScope] = None
    committed_digest: bytes = b""


@dataclass(slots=True)
class _ConversationState:
    current_request_id: Optional[int] = None
    retained_turns: deque[_RetainedTurn] = field(default_factory=deque)
    prefix_length: int = 0
    prefix_hash: bytes | None = None


class ConversationManager:
    """Own conversation KV retention state."""

    def __init__(self, max_num_turns: int, drop_extended_turns: bool = False) -> None:
        self._max_num_turns = max_num_turns
        self._drop_extended_turns = drop_extended_turns
        self._conversation_states: Dict[tuple[str, int | None, str | None], _ConversationState] = {}

    @property
    def num_conversations(self) -> int:
        """Number of tracked conversation IDs scoped by LoRA task and cache salt."""
        return len(self._conversation_states)

    def save_drop_plan(self, request: LlmRequest, kv_cache: _KVCache) -> None:
        """Save a completed context's drop plan and apply the preceding plan on success."""
        request_id = request.py_request_id
        conversation_key = request_conversation_key(request)
        if conversation_key is None:
            return

        # An overlapping request can outlive the conversation's registered
        # request, whose completion may remove the state entirely.
        state = self._conversation_states.get(conversation_key)
        if state is None or state.current_request_id != request_id:
            return

        # The retention limit bounds every retained history under the conversation,
        # forks included, exactly as it bounds continuing turns. The saved prefix
        # anchor tracks the newest queued plan's complete-block prefix, so a later
        # turn can tell whether it extended the retained branch or started a new
        # one; either way, only its own committed blocks are planned, and the
        # oldest plan beyond ``max_num_turns`` is dropped. Trailing partial
        # tokens are not checked.
        drop_handle = kv_cache.plan_committed_block_drop()
        if drop_handle is None:
            logger.warning(
                f"Committed blocks for request {request_id} in conversation "
                f"{conversation_key[0]} have been dropped."
            )
        else:
            prefix_length = (
                kv_cache.num_committed_tokens
                // kv_cache.tokens_per_block
                * kv_cache.tokens_per_block
            )
            prefix_hash = kv_cache._get_committed_prefix_key(prefix_length)
            if prefix_hash is not None:
                state.prefix_length = prefix_length
                state.prefix_hash = prefix_hash
            # Plan the new turn before dropping older ones: pages the turns
            # share keep a planned drop and stay reusable.
            if self._drop_extended_turns:
                turn = self._retain_and_drop_extended(state, drop_handle, kv_cache)
            else:
                turn = _RetainedTurn(drop_handle)
            state.retained_turns.append(turn)
            if len(state.retained_turns) > self._max_num_turns:
                state.retained_turns.popleft().drop_handle.drop()

        self.finish_request(request)

    @staticmethod
    def _retain_and_drop_extended(
        state: _ConversationState, drop_handle: PlannedDropHandle, kv_cache: _KVCache
    ) -> _RetainedTurn:
        """Drop the retained turns the new turn extends and describe the new turn."""
        num_committed_tokens = kv_cache.num_committed_tokens
        reuse_scope = kv_cache.reuse_scope
        words = _token_words(kv_cache.committed_tokens)
        candidates = [
            turn
            for turn in state.retained_turns
            if turn.reuse_scope == reuse_scope and turn.num_committed_tokens <= num_committed_tokens
        ]
        digests = _prefix_digests(
            words, [turn.num_committed_tokens for turn in candidates] + [num_committed_tokens]
        )
        extended = {
            id(turn)
            for turn in candidates
            if digests[turn.num_committed_tokens] == turn.committed_digest
        }
        if extended:
            kept: deque[_RetainedTurn] = deque()
            for turn in state.retained_turns:
                if id(turn) in extended:
                    turn.drop_handle.drop()
                else:
                    kept.append(turn)
            state.retained_turns = kept
        return _RetainedTurn(
            drop_handle,
            num_committed_tokens=num_committed_tokens,
            reuse_scope=reuse_scope,
            committed_digest=digests[num_committed_tokens],
        )

    def prepare_request(self, request: LlmRequest) -> None:
        """Register a context request unless its conversation has another active one."""
        conversation_key = request_conversation_key(request)
        if conversation_key is None:
            return
        request_id = request.py_request_id
        state = self._conversation_states.setdefault(conversation_key, _ConversationState())
        current_request_id = state.current_request_id
        if current_request_id is not None and current_request_id != request_id:
            logger.warning(
                f"Conversation {conversation_key[0]} already has current request "
                f"{current_request_id}. Request {request_id} will ignore "
                "conversation params."
            )
            return

        state.current_request_id = request_id

    def finish_request(self, request: LlmRequest) -> None:
        """Clear a request as active while preserving any saved drop plan."""
        conversation_key = request_conversation_key(request)
        if conversation_key is None:
            return
        state = self._conversation_states.get(conversation_key)
        if state is None or state.current_request_id != request.py_request_id:
            return

        state.current_request_id = None
        if not state.retained_turns:
            self._conversation_states.pop(conversation_key)

    def clear(self) -> None:
        """Clear retention state after a KV-cache clear, preserving admission history."""
        self._conversation_states.clear()


def _estimate_full_attn_size_per_token(
    layer_sizes: Sequence[int], attention_windows: Sequence[Optional[int]]
) -> int:
    return sum(
        layer_size
        for layer_size, window_size in zip(layer_sizes, attention_windows)
        if window_size is None or window_size <= 0
    )


# Shares of a rank's available host memory and of RLIMIT_MEMLOCK that automatic
# host sizing may pin.
AUTO_HOST_MEMORY_SHARE = 0.5
AUTO_HOST_MEMLOCK_SHARE = 0.8


class HostMemoryLimits(NamedTuple):
    """The host memory a rank may plan pinned allocations against.

    Attributes:
        local_ranks: Ranks sharing this node.
        mem_available: The node's available memory in bytes; ``inf`` when unknown.
        memlock_limit: The RLIMIT_MEMLOCK soft limit in bytes; ``inf`` when unlimited.
    """

    local_ranks: int
    mem_available: float
    memlock_limit: float

    @property
    def rank_share(self) -> float:
        """This rank's share of the node's available memory."""
        return self.mem_available / self.local_ranks

    @property
    def auto_pinnable_bytes(self) -> float:
        """Host bytes automatic sizing may pin on this rank; ``inf`` when unbounded."""
        return min(
            self.rank_share * AUTO_HOST_MEMORY_SHARE,
            self.memlock_limit * AUTO_HOST_MEMLOCK_SHARE,
        )


def get_host_memory_limits(mapping: Mapping) -> HostMemoryLimits:
    """Return the host memory a rank may plan pinned allocations against.

    Available memory counts the page cache that pinning reclaims -- weights read at
    startup fill it, so free pages alone can understate usable memory by hundreds of
    GiB -- and is capped by the process's cgroup limits.

    Args:
        mapping: The rank's mapping, which gives the ranks sharing its node.
    """
    import resource

    # Imported here: the models package imports this module.
    from tensorrt_llm._torch.models.checkpoints.hf.rank_striped_read_ahead import (
        effective_available_host_memory,
    )

    local_ranks = max(1, Distributed.get(mapping).local_world_size)
    mem_available = effective_available_host_memory()
    try:
        soft_limit, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        memlock_limit = soft_limit if soft_limit != resource.RLIM_INFINITY else float("inf")
    except (ValueError, OSError):
        memlock_limit = float("inf")
    return HostMemoryLimits(local_ranks, mem_available, memlock_limit)


def _as_host_memory_limits(raw: Any) -> HostMemoryLimits:
    return raw if isinstance(raw, HostMemoryLimits) else HostMemoryLimits(*raw)


def _is_auto_host_cache_size(host_cache_size: Optional[int]) -> bool:
    """Whether ``host_cache_size`` requests automatic host-tier sizing (``None`` or negative)."""
    return host_cache_size is None or host_cache_size < 0


def _compute_auto_host_tier_quota(
    quota: int,
    local_ranks: int,
    mem_available: float,
    memlock_limit: float,
    shares_device_memory: bool = False,
    pins_offloaded_history: bool = False,
    has_process_reservations: bool = False,
    gpu_already_accounted: bool = False,
    fail_closed_on_zero: bool = False,
) -> int:
    """Compute the auto-provisioned host cache tier quota for a single rank.

    The host tier backs the MAX_UTILIZATION scheduler's suspend/resume path,
    so it must be positive. It defaults to the device quota, capped by the
    per-node available-memory budget shared with co-located ranks and by the
    pinnable-memory (RLIMIT_MEMLOCK) limit.

    On an integrated GPU the device pool and the host tier are the same
    physical memory, so ``mem_available`` counts bytes the device quota is
    about to consume unless ``gpu_already_accounted`` is set (when every rank's
    device pool is already resident or subtracted from ``mem_available``).
    Charging the device quota against the budget keeps the two tiers from
    double-counting; when nothing is left the tier is dropped rather than
    falling back to the device quota.

    Args:
        quota: Device (GPU) KV cache quota in bytes; must be positive.
        local_ranks: Number of ranks co-located on this physical node.
        mem_available: Available host memory in bytes, or ``float("inf")``
            if unknown.
        memlock_limit: RLIMIT_MEMLOCK soft limit in bytes, or
            ``float("inf")`` if unlimited or unknown.
        shares_device_memory: Whether host and device memory are one physical
            pool (integrated GPU). Charges ``quota`` against ``mem_available``
            (unless ``gpu_already_accounted``) and allows a zero result.
        pins_offloaded_history: Whether sparse KV cache offload or a KV
            connector pins host memory beside the tier. ``mem_available`` and ``memlock_limit``
            already exclude it, so falling back to the device quota could pin
            past them; allows a zero result instead.
        has_process_reservations: Whether live process host reservations
            (active disk write-behind staging or other live host cache tiers)
            already claim memory from ``mem_available``. When true, exhausted
            headroom returns 0 instead of falling back to the device quota, and
            any memlock-induced fallback is capped at the remaining headroom.
        gpu_already_accounted: When true with ``shares_device_memory``,
            ``mem_available`` already excludes all ranks' device pools so
            ``quota`` is not subtracted a second time.
        fail_closed_on_zero: When true (for example an unreadable cgroup limit),
            never fall back to ``quota`` on non-positive headroom.

    Returns:
        Host cache tier quota in bytes. Positive, except on integrated GPUs,
        beside offloaded history, when fail-closed, or when live process
        reservations exhaust headroom, where 0 means "provision no host tier".
    """
    if shares_device_memory and not gpu_already_accounted and mem_available != float("inf"):
        mem_available = max(0.0, mem_available - quota)
    candidates = [quota]
    if mem_available != float("inf"):
        candidates.append(int(mem_available / local_ranks * AUTO_HOST_MEMORY_SHARE))
    if memlock_limit != float("inf"):
        candidates.append(int(memlock_limit * AUTO_HOST_MEMLOCK_SHARE))
    host_quota = min(candidates)
    if host_quota <= 0:
        if fail_closed_on_zero:
            return 0
        if shares_device_memory:
            # Falling back to the device quota here would request 2x the
            # device quota from a single physical pool and get the process
            # OOM-killed.
            logger.warning(
                "KV cache manager v2 auto host tier sizing has no headroom "
                "left on this integrated GPU after reserving the "
                f"{quota / (1 << 30):.2f}GiB device quota; provisioning no "
                "host tier. Lower kv_cache_config.max_tokens or "
                "free_gpu_memory_fraction, or set an explicit "
                "kv_cache_config.host_cache_size."
            )
            return 0
        if pins_offloaded_history:
            return 0
        if has_process_reservations:
            mem_cap = (
                int(mem_available / local_ranks * AUTO_HOST_MEMORY_SHARE)
                if mem_available != float("inf")
                else quota
            )
            if mem_cap <= 0:
                logger.warning(
                    "KV cache manager v2 auto host tier sizing has no headroom "
                    "left after accounting for live process host reservations; "
                    "provisioning no host tier. Set an explicit "
                    "kv_cache_config.host_cache_size or reduce "
                    "kv_cache_config.disk_write_behind_mib."
                )
                return 0
            capped = min(quota, mem_cap)
            logger.warning(
                f"KV cache manager v2 auto host tier sizing computed a "
                f"non-positive quota ({host_quota}); capping fallback to "
                f"post-reservation headroom {capped / (1 << 30):.2f}GiB"
            )
            return capped
        logger.warning(
            f"KV cache manager v2 auto host tier sizing computed a "
            f"non-positive quota ({host_quota}); falling back to the "
            f"device quota {quota / (1 << 30):.2f}GiB"
        )
        host_quota = quota
    return host_quota


def _sync_host_tier_quota(host_quota: int, mapping: Mapping) -> int:
    """Reduce the auto-provisioned host cache tier quota to the fleet minimum.

    ``_compute_auto_host_tier_quota`` reads rank-local host state (available
    memory and ``RLIMIT_MEMLOCK``, see :func:`get_host_memory_limits`), so co-scheduled ranks can arrive
    at divergent host quotas (observed up to 10x). Divergent host-tier
    retention makes per-rank MAX_UTILIZATION schedulers disagree about which
    suspended requests can resume, which wedges collectives on
    non-attention-DP TP. Reducing to the fleet minimum makes the
    most-constrained rank set the value for everyone, mirroring the device
    quota sync. A single-rank job needs no collective and is returned as-is.

    Args:
        host_quota: This rank's locally-computed host tier quota in bytes.
        mapping: Parallelism mapping; ``world_size`` selects whether a
            collective is needed.

    Returns:
        The globally-agreed host tier quota in bytes (the fleet ``MIN``).
    """
    if mapping.world_size > 1:
        host_quota = Distributed.get(mapping).allreduce(host_quota, op=ReduceOp.MIN)
    return host_quota


class _KVCacheManagerInitStatus(IntEnum):
    # The numeric order is part of the allreduce(MAX) protocol: more severe
    # outcomes must have larger values.
    OK = 0
    ABORT = 1


def _sync_kv_cache_manager_init_status(
    local_status: _KVCacheManagerInitStatus, mapping: Mapping
) -> _KVCacheManagerInitStatus:
    """Return the most severe initialization status across all ranks."""
    if mapping.world_size > 1:
        local_status = _KVCacheManagerInitStatus(
            Distributed.get(mapping).allreduce(int(local_status), op=ReduceOp.MAX)
        )
    return local_status


def _raise_on_every_rank(error: Optional[BaseException], mapping: Mapping, what: str) -> None:
    """Raise on every rank if a check failed on any rank, and on none otherwise.

    A check that reads rank-local state, such as free memory, memory limits or
    the rank's own layers, can fail on some ranks only. A rank that raised alone
    would leave the others waiting in the next collective, so every rank calls
    this at the same point with its own outcome.

    Args:
        error: This rank's error, or None if its check passed.
        mapping: Parallelism mapping; ``world_size`` selects whether a
            collective is needed.
        what: What was checked, for the error the other ranks raise.

    Raises:
        Exception: ``error``, on a rank whose check failed.
        RuntimeError: On the other ranks, when any rank's check failed.
    """
    status = _sync_kv_cache_manager_init_status(
        _KVCacheManagerInitStatus.OK if error is None else _KVCacheManagerInitStatus.ABORT, mapping
    )
    if error is not None:
        raise error
    if status != _KVCacheManagerInitStatus.OK:
        raise RuntimeError(f"{what} failed on another rank; see the other ranks' logs.")


def _resize_tier_synced(
    impl: KVCacheManagerPy,
    level: CacheLevel,
    target_quota: int,
    mapping: Mapping,
    *,
    do_resize: bool = True,
    release_scope: bool = False,
) -> bool:
    """Resize ``level`` across ranks, propagating any fatal exception or poison symmetrically.

    Uses a 3-state ``allreduce(MIN)``: ``-1`` = fatal exception/poison, ``0`` = rejected,
    ``1`` = succeeded. When any rank hits ``-1``, every rank raises without entering
    mismatched follow-up collectives.
    """
    local_error: Optional[Exception] = None
    local_ok = True
    if do_resize:
        try:
            if release_scope:
                with _host_memory_release_scope():
                    local_ok = bool(impl.resize(level, target_quota))
            else:
                local_ok = bool(impl.resize(level, target_quota))
        except Exception as error:
            local_error = error
            local_ok = False
    local_poison = poison_reason()
    if local_error is None and local_poison is not None:
        local_error = CorruptedError(local_poison)
        local_ok = False
    local_code = -1 if local_error is not None else (1 if local_ok else 0)
    code = (
        int(Distributed.get(mapping).allreduce(local_code, op=ReduceOp.MIN))
        if mapping.world_size > 1
        else local_code
    )
    if code < 0:
        if local_error is not None:
            raise local_error
        raise CorruptedError(
            "KVCacheManagerV2 tier resize failed fatally on another rank; see peer logs."
        )
    return code == 1


def _append_cache_tiers(
    config: KVCacheManagerConfigPy, extra_tiers: Sequence[CacheTierConfig]
) -> KVCacheManagerConfigPy:
    if not extra_tiers:
        return config
    return replace(config, cache_tiers=[*config.cache_tiers, *extra_tiers])


def _check_disk_tier_space_local(path: str, quota: int, local_ranks: int) -> Optional[str]:
    """Return an error string if ``path`` cannot fit ``quota * local_ranks``, else None."""
    try:
        if not os.path.isdir(path):
            return f"KV cache disk tier: cannot use {path}: not a directory"
        stat = os.statvfs(path)
        free = stat.f_bavail * stat.f_frsize
        if free < quota * local_ranks:
            return (
                f"KV cache disk tier: {path} has {free / (1 << 30):.1f}GiB free, but "
                f"{local_ranks} co-located rank(s) each preallocate "
                f"{quota / (1 << 30):.1f}GiB there at startup. Free space on that filesystem, "
                "move kv_cache_config.disk_cache_path, or lower kv_cache_config.disk_cache_size."
            )
    except OSError as error:
        return f"KV cache disk tier: cannot use {path}: {error}"
    return None


def _check_disk_tier_space(path: str, quota: int, mapping: Mapping) -> None:
    """Fail on every rank together when the disk tier cannot be preallocated.

    Each rank preallocates its whole quota at construction, and the co-located
    ranks share ``path``. Readings precede the collective and allocations follow
    it, so no reading includes a peer's preallocation.
    """
    local_ranks = max(1, Distributed.get(mapping).local_world_size) if mapping.world_size > 1 else 1
    problem = _check_disk_tier_space_local(path, quota, local_ranks)
    failed = int(problem is not None)
    if mapping.world_size > 1:
        failed = Distributed.get(mapping).allreduce(failed, op=ReduceOp.MAX)
    if problem is not None:
        raise RuntimeError(problem)
    if failed:
        raise RuntimeError("KV cache disk tier: another rank cannot preallocate its quota")


_LIVE_HOST_TIER_QUOTAS_LOCK = threading.Lock()
_LIVE_HOST_TIER_QUOTAS: "weakref.WeakKeyDictionary[KVCacheManagerV2, int]" = (
    weakref.WeakKeyDictionary()
)
_LIVE_SPARSE_HOST_POOL_QUOTAS: "weakref.WeakKeyDictionary[KVCacheManagerV2, int]" = (
    weakref.WeakKeyDictionary()
)
_HOST_RELEASE_IN_FLIGHT = 0
_HOST_RELEASE_BEGIN_EPOCH = 0


@contextmanager
def _host_memory_release_scope():
    """Track host-memory release windows so concurrent budget probes re-sample safely."""
    global _HOST_RELEASE_IN_FLIGHT, _HOST_RELEASE_BEGIN_EPOCH
    with _LIVE_HOST_TIER_QUOTAS_LOCK:
        _HOST_RELEASE_IN_FLIGHT += 1
        _HOST_RELEASE_BEGIN_EPOCH += 1
    try:
        yield
    finally:
        with _LIVE_HOST_TIER_QUOTAS_LOCK:
            _HOST_RELEASE_IN_FLIGHT -= 1


def _local_host_release_state() -> tuple[tuple[int, int], bool]:
    """Return ``((wb_release_epoch, host_release_epoch), any_release_in_flight)``."""
    wb_releasing = 0
    wb_epoch = 0
    wb_probe_failed = False
    snapshot_fn = getattr(_introspection, "disk_write_behind_host_budget_snapshot", None)
    if snapshot_fn is not None:
        try:
            snap = snapshot_fn()
            wb_releasing = int(snap.get("releasing_bytes", 0))
            wb_epoch = int(snap.get("release_begin_epoch", 0))
        except Exception as error:  # noqa: BLE001 - fail conservative on probe error
            wb_probe_failed = True
            logger.warning(
                f"KV cache host memory check: failed to inspect write-behind release state ({error!r}); "
                "falling back to conservative host budget accounting."
            )
    with _LIVE_HOST_TIER_QUOTAS_LOCK:
        host_in_flight = _HOST_RELEASE_IN_FLIGHT
        host_epoch = _HOST_RELEASE_BEGIN_EPOCH
    return (wb_epoch, host_epoch), (wb_probe_failed or wb_releasing > 0 or host_in_flight > 0)


def _register_live_host_tier_quota(
    manager: "KVCacheManagerV2", host_quota: int, *, sparse_host_quota: int = 0
) -> None:
    global _HOST_RELEASE_BEGIN_EPOCH
    with _LIVE_HOST_TIER_QUOTAS_LOCK:
        prev_host = _LIVE_HOST_TIER_QUOTAS.get(manager, 0)
        prev_sparse = _LIVE_SPARSE_HOST_POOL_QUOTAS.get(manager, 0)
        if host_quota > 0:
            _LIVE_HOST_TIER_QUOTAS[manager] = int(host_quota)
        else:
            _LIVE_HOST_TIER_QUOTAS.pop(manager, None)
        if sparse_host_quota > 0:
            _LIVE_SPARSE_HOST_POOL_QUOTAS[manager] = int(sparse_host_quota)
        else:
            _LIVE_SPARSE_HOST_POOL_QUOTAS.pop(manager, None)
        if int(host_quota) < prev_host or int(sparse_host_quota) < prev_sparse:
            _HOST_RELEASE_BEGIN_EPOCH += 1


def _unregister_live_host_tier_quota(manager: "KVCacheManagerV2") -> None:
    global _HOST_RELEASE_BEGIN_EPOCH
    with _LIVE_HOST_TIER_QUOTAS_LOCK:
        popped_host = _LIVE_HOST_TIER_QUOTAS.pop(manager, None)
        popped_sparse = _LIVE_SPARSE_HOST_POOL_QUOTAS.pop(manager, None)
        if (popped_host is not None and popped_host > 0) or (
            popped_sparse is not None and popped_sparse > 0
        ):
            _HOST_RELEASE_BEGIN_EPOCH += 1


def _manager_committed_host_bytes(manager: "KVCacheManagerV2") -> int:
    """Physical bytes currently committed by ``manager``'s host cache tier (0 if unavailable)."""
    impl = getattr(manager, "impl", None)
    committed_fn = getattr(impl, "committed_bytes", None)
    if committed_fn is None:
        return 0
    try:
        return max(0, int(committed_fn(CACHE_LEVEL1)))
    except Exception:
        return 0


def _manager_committed_sparse_host_bytes(manager: "KVCacheManagerV2") -> int:
    """Resident HOST_MEM bytes held by sparse host-backed pools at GPU_LEVEL (0 if unavailable)."""
    impl = getattr(manager, "impl", None)
    if impl is None:
        return 0
    fn = getattr(_introspection, "level_host_committed_bytes", None)
    if fn is None:
        return 0
    try:
        return max(0, int(fn(impl, GPU_LEVEL)))
    except Exception:
        return 0


def _uncommitted_live_host_tier_bytes(
    *, exclude: Optional["KVCacheManagerV2"] = None, conservative: bool = False
) -> int:
    """Host backing promised by live managers in this process that is not yet committed.

    Includes both ``CACHE_LEVEL1`` host cache tiers and ``GPU_LEVEL`` sparse host-backed
    pools (queried via ``level_host_committed_bytes``, never counting GPU physical pages).
    When ``conservative`` is True, resident committed credits are omitted.
    """
    with _LIVE_HOST_TIER_QUOTAS_LOCK:
        host_entries = [
            (mgr, quota)
            for mgr, quota in _LIVE_HOST_TIER_QUOTAS.items()
            if mgr is not exclude and quota > 0
        ]
        sparse_entries = [
            (mgr, quota)
            for mgr, quota in _LIVE_SPARSE_HOST_POOL_QUOTAS.items()
            if mgr is not exclude and quota > 0
        ]
    if conservative:
        return sum(quota for _, quota in host_entries) + sum(quota for _, quota in sparse_entries)
    host_uncommitted = sum(
        max(0, quota - _manager_committed_host_bytes(mgr)) for mgr, quota in host_entries
    )
    sparse_uncommitted = sum(
        max(0, quota - _manager_committed_sparse_host_bytes(mgr)) for mgr, quota in sparse_entries
    )
    return host_uncommitted + sparse_uncommitted


def _has_active_disk_write_behind() -> bool:
    """Whether any active positive disk write-behind instance exists in this process."""
    process_cap, active_positive, _resident = _disk_write_behind_snapshot()
    return active_positive > 0 and process_cap > 0


def _has_live_process_host_reservations(*, exclude: Optional["KVCacheManagerV2"] = None) -> bool:
    """Whether active disk write-behind or another live host pool claims memory in this process."""
    if _has_active_disk_write_behind():
        return True
    with _LIVE_HOST_TIER_QUOTAS_LOCK:
        return any(
            mgr is not exclude and quota > 0 for mgr, quota in _LIVE_HOST_TIER_QUOTAS.items()
        ) or any(
            mgr is not exclude and quota > 0 for mgr, quota in _LIVE_SPARSE_HOST_POOL_QUOTAS.items()
        )


def _disk_write_behind_snapshot() -> tuple[int, int, int]:
    """Return ``(process_capacity_bytes, active_positive_instances, resident_bytes)``.

    Only physically allocated staging buffers (``live_allocated_bytes`` and
    ``free_bytes``) are counted as resident in OS ``mem_available``. Transient
    ``allocating_bytes`` have not yet been allocated from the OS and
    ``releasing_bytes`` are actively returning to it.
    """
    snapshot_fn = getattr(_introspection, "disk_write_behind_host_budget_snapshot", None)
    if snapshot_fn is not None:
        snap = snapshot_fn()
        return (
            int(snap.get("process_capacity_bytes", 0)),
            int(snap.get("active_positive_instances", 0)),
            int(snap.get("resident_bytes", 0)),
        )
    stats_fn = getattr(_introspection, "disk_write_behind_stats_for_testing", None)
    if stats_fn is None:
        return (0, 0, 0)
    stats = stats_fn(False)
    resident = int(stats.get("live_allocated_bytes", 0)) + int(stats.get("free_bytes", 0))
    return (
        int(stats.get("process_capacity_bytes", 0)),
        int(stats.get("active_positive_instances", 0)),
        resident,
    )


def _uncommitted_disk_write_behind_bytes(*, conservative: bool = False) -> int:
    """Host bytes promised by active positive write-behind instances in this process
    that have not yet been physically allocated (counted once per process).
    """
    process_cap, active_positive, resident = _disk_write_behind_snapshot()
    if active_positive <= 0 or process_cap <= 0:
        return 0
    return process_cap if conservative else max(0, process_cap - resident)


def _planned_disk_write_behind_uncommitted_bytes(
    kv_cache_config: KvCacheConfig, *, conservative: bool = False
) -> int:
    """Uncommitted write-behind staging bytes needed by this rank for ``kv_cache_config``."""
    disk_cache_size = kv_cache_config.disk_cache_size
    write_behind_mib = int(getattr(kv_cache_config, "disk_write_behind_mib", 0) or 0)
    if disk_cache_size is not None and disk_cache_size > 0 and write_behind_mib > 0:
        process_cap, _active_positive, resident = _disk_write_behind_snapshot()
        effective_cap = process_cap if process_cap > 0 else (write_behind_mib << 20)
        return effective_cap if conservative else max(0, effective_cap - resident)
    return _uncommitted_disk_write_behind_bytes(conservative=conservative)


def _host_alloc_granularity(quota: int = 0) -> int:
    """Return the native host pool allocation unit (``hostMemSizeGranularity()``)."""
    fn = getattr(_introspection, "tier_allocation_granularity", None)
    if fn is not None:
        try:
            unit = int(fn(CacheTier.HOST_MEM, max(0, int(quota))))
            if unit > 0:
                return unit
        except (AttributeError, RuntimeError, TypeError):
            pass
    page_size = os.sysconf("SC_PAGESIZE") if hasattr(os, "sysconf") else 4096
    return max(2 << 20, int(page_size))


def _effective_donor_bytes(size: int) -> int:
    """Return whole-chunk host memory a local remote donor actually allocates."""
    from .remote_donor import effective_donation_bytes

    return effective_donation_bytes(size)


def _cold_life_cycle_page_bytes(config: Optional[KVCacheManagerConfigPy]) -> list[tuple[Any, int]]:
    """Return ``(effective_pool_reuse_policy, uncompressed_cold_page_bytes)`` per life cycle."""
    if config is None:
        return []
    tokens_per_block = max(1, int(getattr(config, "tokens_per_block", 1) or 1))
    sink_only = getattr(ReusePolicy, "SINK_REQUIRED_ONLY", None)
    default_policy = ReusePolicy.REQUIRED

    lc_bytes: dict[tuple, int] = {}
    lc_policy: dict[tuple, Any] = {}

    def _eff_policy(policy: Any) -> Any:
        return default_policy if (sink_only is not None and policy == sink_only) else policy

    for layer in getattr(config, "layers", ()) or ():
        layer_policy = getattr(layer, "reuse_policy", default_policy)
        if layer_policy is None:
            layer_policy = default_policy
        is_ssm = isinstance(layer, SsmLayerConfig) or not hasattr(layer, "sliding_window_size")
        window_size = None
        sink_blocks = 0
        if not is_ssm:
            window_size = getattr(layer, "sliding_window_size", None)
            num_sink_tokens = int(getattr(layer, "num_sink_tokens", 0) or 0)
            sink_blocks = (num_sink_tokens + tokens_per_block - 1) // tokens_per_block
        for buf in getattr(layer, "buffers", ()) or ():
            buf_size = int(getattr(buf, "size", 0) or 0)
            if buf_size <= 0:
                continue
            buf_policy = getattr(buf, "reuse_policy", None)
            policy = layer_policy if buf_policy is None else buf_policy
            if is_ssm:
                lc_key: tuple = ("ssm", policy, None)
            else:
                lc_key = ("attn", window_size, sink_blocks, policy)
            tpbo = getattr(buf, "tokens_per_block_override", None)
            exp = tokens_per_block // int(tpbo) if tpbo else 1
            lc_bytes[lc_key] = lc_bytes.get(lc_key, 0) + buf_size * exp
            lc_policy[lc_key] = _eff_policy(policy)

    for region_index, region in enumerate(getattr(config, "regions", ()) or ()):
        policy = getattr(region, "reuse_policy", default_policy)
        if policy is None:
            policy = default_policy
        lc_key = ("ssm", policy, region_index)
        eff = _eff_policy(policy)
        for entry in getattr(region, "buffers", ()) or ():
            buf = getattr(entry, "buffer", entry)
            buf_size = int(getattr(buf, "size", 0) or 0)
            if buf_size <= 0:
                continue
            lc_bytes[lc_key] = lc_bytes.get(lc_key, 0) + buf_size
            lc_policy[lc_key] = eff

    return [
        (lc_policy[lc_key], page_bytes) for lc_key, page_bytes in lc_bytes.items() if page_bytes > 0
    ]


_NATIVE_DEFAULT_PAGE_STAGING_BYTES = 64 << 20
_NATIVE_PAGE_STAGING_DEPTH = 3


def _is_direct_remote_fabric(
    has_disk_tier: bool,
    remote_config: Optional[RemoteCacheConfig],
    *,
    has_custom_codec: bool = False,
) -> bool:
    """Whether native ``StorageManager`` bypasses its host staging ring via mapped fabric remote."""
    return (
        not has_disk_tier
        and not has_custom_codec
        and remote_config is not None
        and remote_config.level is not None
        and getattr(getattr(remote_config, "transport", None), "kind", None) == "fabric"
    )


def _external_tier_transfer_buffer_bytes(
    config: Optional[KVCacheManagerConfigPy],
    *,
    has_external_tier: bool,
    remote_staging_bytes: int = 0,
    has_custom_codec: bool = False,
    direct_remote_fabric: bool = False,
) -> Optional[int]:
    """Return the native host page-transfer buffer size for external tiers, or ``None`` if unknown.

    Mirrors ``StorageManager``: ``max(requested_or_64MiB, 3 * max_cold_page_bytes)``.
    Mapped fabric remote tiers without disk or custom codecs bypass the host staging ring.
    """
    if direct_remote_fabric:
        return 0
    if not has_external_tier and remote_staging_bytes <= 0:
        return 0
    if config is None or has_custom_codec:
        return None
    entries = _cold_life_cycle_page_bytes(config)
    if not entries:
        return None
    max_cold_page_bytes = max(page_bytes for _, page_bytes in entries)
    base = (
        int(remote_staging_bytes)
        if remote_staging_bytes > 0
        else _NATIVE_DEFAULT_PAGE_STAGING_BYTES
    )
    return max(base, _NATIVE_PAGE_STAGING_DEPTH * max_cold_page_bytes)


def _min_host_tier_quota_for_config(
    config: Optional[KVCacheManagerConfigPy], granularity: int
) -> int:
    """Minimum physical host bytes for a non-empty host tier of ``config``.

    Mirrors native ``StorageManager`` cold pool grouping: one pool per distinct
    ``(effectivePoolReusePolicy, coldPageBytes)``, sized for at least one slot
    rounded up to ``hostMemSizeGranularity()`` per group.
    """
    cold_groups = set(_cold_life_cycle_page_bytes(config))
    if not cold_groups:
        return granularity
    return sum(
        ((page_bytes + granularity - 1) // granularity) * granularity
        for _policy, page_bytes in cold_groups
    )


def _effective_gpu_physical_bytes(
    quota: int,
    *,
    granularity: Optional[int] = None,
    num_domains: int = 1,
    min_quota: int = 0,
    config: Optional[KVCacheManagerConfigPy] = None,
) -> int:
    """Physical bytes native GPU VMM maps for ``quota`` on a shared-memory (integrated) device."""
    if quota <= 0:
        return 0
    if granularity is None:
        try:
            grain = int(_gpu_alloc_granularity(quota))
        except Exception:
            k_page = 2 << 20
            ratio = int(quota) // (k_page * 512)
            exp = 0 if ratio == 0 else min(4, ratio.bit_length() - 1)
            grain = k_page << exp
    else:
        grain = int(granularity)
    unit = max(1, int(num_domains)) * max(1, grain)
    if min_quota > 0:
        floor_bytes = int(min_quota)
    elif config is not None:
        floor_bytes = int(_introspection.hot_tier_min_quota_bytes(config, grain, num_domains))
    else:
        floor_bytes = unit
    rounded = ((int(quota) + unit - 1) // unit) * unit
    return max(floor_bytes, rounded)


def _manager_gpu_physical_bytes(
    manager: "KVCacheManagerV2", previous_gpu_quota: int, granularity: int
) -> int:
    """Current physical GPU VMM bytes owned by ``manager`` (fallback to rounded quota)."""
    impl = getattr(manager, "impl", None)
    fn = getattr(_introspection, "gpu_physical_bytes", None)
    if impl is not None and fn is not None:
        try:
            return max(0, int(fn(impl)))
        except Exception:
            pass
    return _effective_gpu_physical_bytes(previous_gpu_quota, granularity=granularity)


def _existing_host_tier_min_quota(manager: "KVCacheManagerV2", granularity: int) -> int:
    """Minimum native byte quota for ``manager``'s existing host tier."""
    impl = getattr(manager, "impl", None)
    fn = getattr(_introspection, "level_pool_groups", None)
    if impl is not None and fn is not None:
        try:
            groups = fn(impl, CACHE_LEVEL1)
        except (AttributeError, RuntimeError, TypeError):
            groups = None
        if groups:
            return sum(
                ((max(1, int(slot_bytes)) + granularity - 1) // granularity) * granularity
                for _slots, slot_bytes, _lcs in groups
            )
    return _min_host_tier_quota_for_config(
        getattr(manager, "kv_cache_manager_py_config", None), granularity
    )


def _effective_host_tier_quota(
    requested_quota: int,
    *,
    min_quota: int = 0,
    granularity: Optional[int] = None,
) -> int:
    """Physical host bytes native ``StorageManager`` reserves for a host tier quota.

    An explicit zero quota creates no host tier and stays 0. Any positive quota
    rounds up to ``hostMemSizeGranularity()`` (>= 2 MiB) and rises to at least
    ``min_quota`` (one allocation unit per cold pool group, sized for at least
    one slot per group).
    """
    if requested_quota <= 0:
        return 0
    grain = _host_alloc_granularity(requested_quota) if granularity is None else int(granularity)
    rounded = ((int(requested_quota) + grain - 1) // grain) * grain
    return max(max(grain, int(min_quota)), rounded)


def _read_cgroup_memory_snapshot() -> Any:
    from tensorrt_llm._torch.models.checkpoints.hf.rank_striped_read_ahead import (
        CgroupMemorySnapshot,
        cgroup_memory_snapshot,
    )

    try:
        return cgroup_memory_snapshot()
    except (OSError, ValueError, RuntimeError) as error:
        logger.warning(
            f"KV cache host memory check: failed to inspect cgroup memory limits ({error!r}); "
            "treating ancestor cgroup limits as unreadable."
        )
        return CgroupMemorySnapshot(
            host_available=0,
            ancestors=(),
            constraints=(),
            verified=False,
            unreadable_limit=True,
        )


_HOST_BUDGET_MAX_RETRIES = 2


def _constraint_available(constraint: Any, *, hard: bool) -> int:
    if hard:
        hard_avail = getattr(constraint, "hard_available_bytes", None)
        if hard_avail is not None:
            return max(0, int(hard_avail))
    return max(0, int(constraint.available_bytes))


def _visible_cgroup_cap(cg_snap: Any, mem_available: float, *, hard: bool) -> float:
    """Cap ``mem_available`` by any visible local cgroup constraint (even when unverified)."""
    if cg_snap is None:
        return mem_available
    constraints = getattr(cg_snap, "constraints", ()) or ()
    if not constraints:
        return mem_available
    min_cg = float(min(_constraint_available(c, hard=hard) for c in constraints))
    return min_cg if mem_available == float("inf") else min(mem_available, min_cg)


class _HostBudgetRejected(ValueError):
    """All ranks rejected the proposed allocation. The current quotas remain valid."""


def _gather_node_host_budget(
    mapping: Mapping,
    sample_local: Callable[[bool], tuple[Any, ...]],
    *,
    read_cgroup_single_rank: bool = True,
    evaluate_attempt: Optional[
        Callable[
            [
                tuple[Any, ...],
                Optional[str],
                list[tuple[Any, ...]],
                HostMemoryLimits,
                Any,
                Optional[list[tuple[Any, ...]]],
            ],
            Optional[_HostBudgetRejected],
        ]
    ] = None,
    error_what: str = "KV cache host memory check",
    local_only: bool = False,
) -> tuple[
    tuple[Any, ...],
    Optional[str],
    list[tuple[Any, ...]],
    HostMemoryLimits,
    Any,
    Optional[list[tuple[Any, ...]]],
]:
    """Sample local host commitments, OS/cgroup headroom, and multi-rank topology in lockstep.

    Uses barrier-enveloped release-epoch checks so concurrent write-behind trims or host-tier
    releases cannot cause double-deduction: post-sample release epochs are read only after the
    second ``allgather`` confirms every rank finished OS/cgroup reads. When ``evaluate_attempt``
    is supplied, the final collective encodes ``0=OK / 1=FAIL / 2=RETRY_STALE`` via
    ``ReduceOp.MAX`` so stale-retry and fleet-wide error propagation share one collective.
    """
    if local_only or mapping.world_size <= 1:
        payload: tuple[Any, ...] = ()
        limits = HostMemoryLimits(1, float("inf"), float("inf"))
        cg_snap = None
        for attempt in range(_HOST_BUDGET_MAX_RETRIES + 1):
            conservative = attempt == _HOST_BUDGET_MAX_RETRIES
            epoch_before, in_flight_before = _local_host_release_state()
            payload = sample_local(conservative)
            limits = _as_host_memory_limits(get_host_memory_limits(mapping))
            cg_snap = _read_cgroup_memory_snapshot() if read_cgroup_single_rank else None
            epoch_after, in_flight_after = _local_host_release_state()
            stale = (not conservative) and (
                in_flight_before or in_flight_after or epoch_before != epoch_after
            )
            if not stale:
                if evaluate_attempt is not None:
                    problem = evaluate_attempt(
                        payload, None, [(None, *payload)], limits, cg_snap, None
                    )
                    if problem is not None:
                        raise problem
                break
        return payload, None, [(None, *payload)], limits, cg_snap, None

    dist = Distributed.get(mapping)
    local_host_error: Optional[Exception] = None
    host_id: Optional[str] = None
    try:
        host_id = _verified_local_host_identity()
    except Exception as exc:
        local_host_error = exc
    payload = ()
    entries: list[tuple[Any, ...]] = []
    limits = HostMemoryLimits(1, float("inf"), float("inf"))
    cg_snap = None
    cg_entries: list[tuple[Any, ...]] = []
    for attempt in range(_HOST_BUDGET_MAX_RETRIES + 1):
        conservative = attempt == _HOST_BUDGET_MAX_RETRIES
        pre_error: Optional[Exception] = local_host_error
        epoch_before, in_flight_before = 0, False
        payload = ()
        if pre_error is None:
            try:
                epoch_before, in_flight_before = _local_host_release_state()
                payload = sample_local(conservative)
            except Exception as exc:
                pre_error = exc
        raw_entries = dist.allgather((pre_error is None, host_id, *payload))
        if any(not entry[0] for entry in raw_entries):
            if pre_error is not None:
                raise pre_error
            raise RuntimeError(
                f"{error_what}: local host budget probe failed on another rank; "
                "see the other ranks' logs."
            )
        entries = [entry[1:] for entry in raw_entries]

        probe_error: Optional[Exception] = None
        limits = HostMemoryLimits(1, float("inf"), float("inf"))
        cg_snap = None
        try:
            limits = _as_host_memory_limits(get_host_memory_limits(mapping))
            cg_snap = _read_cgroup_memory_snapshot()
        except Exception as exc:
            probe_error = exc
        cg_raw = dist.allgather(
            (
                cg_snap.ancestors if (probe_error is None and cg_snap is not None) else (),
                bool(cg_snap.verified) if (probe_error is None and cg_snap is not None) else False,
                bool(getattr(cg_snap, "unreadable_limit", False))
                if (probe_error is None and cg_snap is not None)
                else False,
                probe_error is not None,
            )
        )
        if any(bool(entry[3]) for entry in cg_raw):
            if probe_error is not None:
                raise probe_error
            raise RuntimeError(
                f"{error_what}: local host memory probe failed on another rank; "
                "see the other ranks' logs."
            )
        cg_entries = [(entry[0], entry[1], entry[2]) for entry in cg_raw]
        # Read post-sample release state only after allgather #2 guarantees every rank has
        # finished OS and cgroup reads, closing the cross-rank release-during-barrier window.
        post_error: Optional[Exception] = None
        local_stale = False
        problem: Optional[_HostBudgetRejected] = None
        try:
            epoch_after, in_flight_after = _local_host_release_state()
            local_stale = (not conservative) and (
                in_flight_before or in_flight_after or epoch_before != epoch_after
            )
            if evaluate_attempt is not None and not local_stale:
                problem = evaluate_attempt(payload, host_id, entries, limits, cg_snap, cg_entries)
        except Exception as exc:
            post_error = exc
        if evaluate_attempt is not None:
            # 0=OK, 1=FAIL, 2=RETRY_STALE, 3=FATAL_PROBE (highest precedence so fatal probe
            # aborts symmetrically without retrying).
            local_code = (
                3
                if post_error is not None
                else (2 if local_stale else (1 if problem is not None else 0))
            )
            global_code = int(dist.allreduce(local_code, op=ReduceOp.MAX))
            if global_code == 3:
                if post_error is not None:
                    raise post_error
                raise RuntimeError(
                    f"{error_what}: local host memory evaluation failed on another rank; "
                    "see the other ranks' logs."
                )
            if global_code == 2:
                continue
            if global_code == 1:
                if problem is not None:
                    raise problem
                raise _HostBudgetRejected(
                    f"{error_what} failed on another rank; see the other ranks' logs."
                )
            break
        local_code = 2 if post_error is not None else int(local_stale)
        global_code = int(dist.allreduce(local_code, op=ReduceOp.MAX))
        if global_code == 2:
            if post_error is not None:
                raise post_error
            raise RuntimeError(
                f"{error_what}: local host release state check failed on another rank; "
                "see the other ranks' logs."
            )
        if global_code == 0:
            break
    return payload, host_id, entries, limits, cg_snap, cg_entries


def _resolve_planned_num_locality_domains(enable_locality_domains: bool) -> int:
    """Resolve the native locality-domain count before ``self.impl`` is constructed."""
    if not enable_locality_domains:
        return 1
    if is_locality_domain_enabled() or os.environ.get("TRT_LLM_MOCK_LOCALIZATION_SUPPORT") == "1":
        return 2
    return 1


def _pinned_torch_upper_bound(nbytes: int) -> int:
    """Return PyTorch CachingHostAllocator power-of-two upper bound for one pinned tensor."""
    size = int(nbytes)
    if size <= 0:
        return 0
    if not prefer_pinned():
        return size
    return 1 << (size - 1).bit_length()


def _page_table_bytes(
    num_pools: int,
    capacity: int,
    beam_width: int,
    copy_beam_width: int,
    max_blocks: int,
    *,
    use_per_layer: bool,
    op_pools: int,
    uses_device_staging: bool = False,
    enable_swa_scratch_reuse: bool = False,
    max_scratch_slots: Optional[int] = None,
    pinned_upper: bool = False,
) -> tuple[int, int]:
    """Return ``(host_bytes, device_bytes)`` for pinned host + device page-table tensors."""
    if num_pools <= 0 or capacity <= 0 or max_blocks <= 0:
        return 0, 0
    elem_bytes = 4  # torch.int32
    pin = _pinned_torch_upper_bound if pinned_upper else int
    table_bytes = int(num_pools * capacity * beam_width * 2 * max_blocks * elem_bytes)
    output_rows = int(capacity * copy_beam_width)
    scale_bytes = int(num_pools * elem_bytes)
    host_bytes = pin(table_bytes) + pin(scale_bytes) + pin(scale_bytes)
    if use_per_layer:
        per_layer_pool_ids = int(op_pools * 2 * 8)
        per_layer_i32 = int(op_pools * 2 * elem_bytes)
        host_bytes += per_layer_pool_ids + 3 * per_layer_i32
        scratch_slots = max(
            1, int(max_scratch_slots) if max_scratch_slots is not None else max_blocks
        )
        scratch_beg_end = int(num_pools * output_rows * elem_bytes)
        scratch_slot_bytes = int(num_pools * output_rows * scratch_slots * elem_bytes)
        host_bytes += 2 * pin(scratch_beg_end) + pin(scratch_slot_bytes)
        device_bytes = (
            table_bytes
            + int(op_pools * output_rows * 2 * max_blocks * elem_bytes)
            + elem_bytes
            + per_layer_pool_ids
            + 3 * per_layer_i32
            + int(max_blocks * elem_bytes)
            + 2 * scratch_beg_end
            + scratch_slot_bytes
            + int(output_rows * (elem_bytes if enable_swa_scratch_reuse else 8))
        )
        if enable_swa_scratch_reuse:
            device_bytes += (
                int(op_pools * 2 * 3 * elem_bytes)
                + int(op_pools * 2 * elem_bytes)
                + int((num_pools + 1) * elem_bytes)
            )
        if uses_device_staging:
            device_bytes += int(output_rows * elem_bytes) + 2 * scale_bytes
    else:
        if uses_device_staging:
            device_bytes = (
                int(num_pools * output_rows * 2 * max_blocks * elem_bytes)
                + int(output_rows * elem_bytes)
                + 2 * scale_bytes
            )
        else:
            device_bytes = 0
    return host_bytes, device_bytes


def _estimate_lifecycle_pool_count(
    config: Optional[KVCacheManagerConfigPy],
    fallback_windows: Optional[Sequence[Optional[int]]],
) -> int:
    if config is not None:
        return max(1, len(_cold_life_cycle_page_bytes(config)))
    if fallback_windows:
        return max(1, len(set(fallback_windows)))
    return 1


def _max_uniform_host_quota_for_scope(
    rem_bytes: float,
    rank_terms: list[tuple[int, int]],
    upper: int,
) -> int:
    """Largest uniform effective quota ``Q`` in ``[0, upper]`` fitting ``rem_bytes``.

    Each rank ``(current_quota, committed_bytes)`` adds
    ``max(0, max(current_quota, Q) - committed_bytes)``, matching
    ``_check_disk_write_behind_host_budget`` peak accounting without double-deducting
    already resident host tiers.
    """
    if upper <= 0 or not rank_terms:
        return 0
    if rem_bytes == float("inf"):
        return upper
    if rem_bytes < 0:
        return 0
    cap = int(rem_bytes)

    def _cost(q: int) -> int:
        return sum(max(0, max(cur, q) - com) for cur, com in rank_terms)

    if _cost(0) > cap:
        return 0
    if _cost(upper) <= cap:
        return upper
    lo, hi = 0, upper
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _cost(mid) <= cap:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _floor_host_tier_quota_to_cap(
    quota: int,
    hard_cap: int,
    *,
    min_quota: int = 0,
    config: Optional[KVCacheManagerConfigPy] = None,
    granularity: Optional[int] = None,
) -> int:
    """Clamp ``quota`` to ``hard_cap`` and floor so effective rounded quota stays ``<= hard_cap``."""
    clamped = min(int(quota), int(hard_cap))
    if clamped <= 0:
        return 0
    grain = _host_alloc_granularity(clamped) if granularity is None else int(granularity)
    resolved_min = (
        int(min_quota)
        if min_quota > 0
        else (_min_host_tier_quota_for_config(config, grain) if config is not None else grain)
    )
    floored = (clamped // grain) * grain
    if floored < resolved_min:
        eff_min = _effective_host_tier_quota(
            resolved_min,
            min_quota=resolved_min,
            granularity=granularity,
        )
        return resolved_min if eff_min <= hard_cap else 0
    while floored >= resolved_min:
        eff = _effective_host_tier_quota(
            floored,
            min_quota=resolved_min,
            granularity=granularity,
        )
        if eff <= hard_cap:
            return floored
        floored -= grain
    return 0


def _resolve_host_memory_budget(
    mapping: Mapping,
    *,
    local_debt: int,
    local_credit: int = 0,
    local_has_reservations: bool = False,
    pre_synced: bool = False,
    local_debt_fn: Optional[Callable[[bool], int]] = None,
    local_credit_fn: Optional[Callable[[bool], int]] = None,
    local_error: Optional[Exception] = None,
    local_wb_active: bool = False,
    extra_wb_debt: int = 0,
    current_host_quota: int = 0,
    hard_cap_upper: int = 0,
    use_hard_avail_when_wb: bool = False,
    out_shortfall: Optional[list[bool]] = None,
) -> tuple[HostMemoryLimits, bool, Optional[int], bool]:
    """Resolve soft sizing limits and, when write-behind is active, the hard host-quota cap.

    Shares one ``_gather_node_host_budget`` pass so auto host-tier sizing under active
    write-behind clamps against the exact same node/cgroup hard scopes validated by
    ``_check_disk_write_behind_host_budget`` without adding extra collectives.
    """
    debt0 = max(0, int(local_debt))
    credit0 = max(0, int(local_credit))
    wb_flag = bool(local_wb_active)
    wb_extra = max(0, int(extra_wb_debt))
    cur_host = max(0, int(current_host_quota))
    cap_upper = max(cur_host, int(hard_cap_upper))
    has_local_adjustment = debt0 > 0 or credit0 > 0 or local_has_reservations or wb_flag

    def _sample(conservative: bool) -> tuple[int, int, bool, bool, int, int]:
        d = max(0, int(local_debt_fn(conservative))) if local_debt_fn is not None else debt0
        c = (
            max(0, int(local_credit_fn(conservative)))
            if local_credit_fn is not None
            else (0 if conservative else credit0)
        )
        return (d, c, bool(local_has_reservations or d > 0 or wb_flag), wb_flag, wb_extra, cur_host)

    if mapping.world_size <= 1:
        if local_error is not None:
            raise local_error
        # get_host_memory_limits already applies the normal cgroup limit.
        # Only write-behind needs a separate hard-limit snapshot on a single rank.
        (debt, credit, has_res, _, _, _), _, _, limits, cg_snap, _ = _gather_node_host_budget(
            mapping, _sample, read_cgroup_single_rank=wb_flag
        )
        eff_debt = debt + (wb_extra if wb_flag else 0)
        if cg_snap is not None and getattr(cg_snap, "unreadable_limit", False):
            hard_cap = cur_host if wb_flag else None
            return (
                HostMemoryLimits(limits.local_ranks, 0.0, limits.memlock_limit),
                True,
                hard_cap,
                wb_flag,
            )
        raw_mem_available = limits.mem_available
        avail_hard = use_hard_avail_when_wb and wb_flag
        base_avail = _visible_cgroup_cap(cg_snap, raw_mem_available, hard=avail_hard)
        if base_avail != float("inf"):
            raw_rem = base_avail + credit - eff_debt
            if raw_rem < 0 and out_shortfall is not None:
                out_shortfall.append(True)
            avail = max(0.0, raw_rem)
            limits = HostMemoryLimits(limits.local_ranks, avail, limits.memlock_limit)
        hard_cap: Optional[int] = None
        if wb_flag:
            raw_hard_base = _visible_cgroup_cap(cg_snap, raw_mem_available, hard=True)
            rem = (
                float("inf")
                if raw_hard_base == float("inf")
                else raw_hard_base - limits.local_ranks * eff_debt
            )
            hard_cap = _max_uniform_host_quota_for_scope(
                rem, [(cur_host, credit)] * max(1, limits.local_ranks), cap_upper
            )
        return limits, has_res, hard_cap, wb_flag

    if not pre_synced:
        gate = 2 if local_error is not None else int(has_local_adjustment)
        agreed = int(Distributed.get(mapping).allreduce(gate, op=ReduceOp.MAX))
        if agreed == 2:
            if local_error is not None:
                raise local_error
            raise RuntimeError(
                "KV cache automatic host tier sizing failed on another rank; "
                "see the other ranks' logs."
            )
        if agreed == 0:
            return _as_host_memory_limits(get_host_memory_limits(mapping)), False, None, False
    elif local_error is not None:
        raise local_error

    (debt, credit, _has_res, _, _, _), host_id, entries, limits, cg_snap, cg_entries = (
        _gather_node_host_budget(mapping, _sample)
    )
    assert cg_entries is not None

    fleet_has_wb = any(e[4] for e in entries)
    all_hosts_verified = all(peer_host is not None for peer_host, *_ in entries)
    if all_hosts_verified:
        same_host_idx = [idx for idx, e in enumerate(entries) if e[0] == host_id]
        host_ranks = len(same_host_idx) if same_host_idx else limits.local_ranks
        host_has_wb = any(entries[idx][4] for idx in same_host_idx)
        avail_hard = use_hard_avail_when_wb and host_has_wb
        host_debt = sum(
            entries[idx][1] + (entries[idx][5] if host_has_wb else 0) for idx in same_host_idx
        )
        host_has_res = any(entries[idx][3] for idx in same_host_idx)
        any_unreadable = any(cg_entries[idx][2] for idx in same_host_idx)
        all_cg_verified = (
            cg_snap is not None
            and cg_snap.verified
            and all(cg_entries[idx][1] for idx in same_host_idx)
        )
        hard_cap = None
        if any_unreadable:
            avail = 0.0
            host_has_res = True
            if out_shortfall is not None:
                out_shortfall.append(True)
            if host_has_wb:
                hard_cap = cur_host
        elif all_cg_verified:
            host_credit = sum(entries[idx][2] for idx in same_host_idx)
            host_raw_rem = float(cg_snap.host_available) + host_credit - host_debt
            if host_raw_rem < 0 and out_shortfall is not None:
                out_shortfall.append(True)
            avail = max(0.0, host_raw_rem)
            if host_has_wb:
                hard_cap = _max_uniform_host_quota_for_scope(
                    float(cg_snap.host_available) - host_debt,
                    [(entries[idx][6], entries[idx][2]) for idx in same_host_idx],
                    cap_upper,
                )
            for constraint in cg_snap.constraints:
                anc_idx = [idx for idx in same_host_idx if constraint.key in cg_entries[idx][0]]
                if anc_idx:
                    anc_debt = sum(
                        entries[idx][1] + (entries[idx][5] if host_has_wb else 0) for idx in anc_idx
                    )
                    anc_raw_rem = (
                        float(_constraint_available(constraint, hard=avail_hard))
                        + sum(entries[idx][2] for idx in anc_idx)
                        - anc_debt
                    )
                    if anc_raw_rem < 0 and out_shortfall is not None:
                        out_shortfall.append(True)
                    anc_avail = max(0.0, anc_raw_rem)
                    avail = min(avail, anc_avail * (host_ranks / len(anc_idx)))
                    if host_has_wb and hard_cap is not None:
                        hard_cap = min(
                            hard_cap,
                            _max_uniform_host_quota_for_scope(
                                float(_constraint_available(constraint, hard=True)) - anc_debt,
                                [(entries[idx][6], entries[idx][2]) for idx in anc_idx],
                                hard_cap,
                            ),
                        )
        else:
            base_avail = _visible_cgroup_cap(cg_snap, limits.mem_available, hard=avail_hard)
            if base_avail == float("inf"):
                avail = float("inf")
            else:
                raw_rem = base_avail + credit - host_debt
                if raw_rem < 0 and out_shortfall is not None:
                    out_shortfall.append(True)
                avail = max(0.0, raw_rem)
            if host_has_wb:
                hard_base = _visible_cgroup_cap(cg_snap, limits.mem_available, hard=True)
                rem = float("inf") if hard_base == float("inf") else hard_base - host_debt
                hard_cap = _max_uniform_host_quota_for_scope(
                    rem,
                    [(entries[idx][6], entries[idx][2]) for idx in same_host_idx],
                    cap_upper,
                )
        return (
            HostMemoryLimits(host_ranks, avail, limits.memlock_limit),
            host_has_res,
            hard_cap,
            fleet_has_wb,
        )

    all_debt = sum(e[1] + (e[5] if fleet_has_wb else 0) for e in entries)
    if not fleet_has_wb and len(entries) > limits.local_ranks:
        local_idx = mapping.rank if 0 <= mapping.rank < len(entries) else 0
        peer_debts = sorted(
            (entries[i][1] for i in range(len(entries)) if i != local_idx),
            reverse=True,
        )
        advisory_debt = entries[local_idx][1] + sum(peer_debts[: max(0, limits.local_ranks - 1)])
    else:
        advisory_debt = all_debt
    scope_pairs = [(e[6], e[2]) for e in entries]
    any_has_res = any(e[3] for e in entries)
    any_unreadable = any(cg[2] for cg in cg_entries)
    avail_hard = use_hard_avail_when_wb and fleet_has_wb
    hard_cap = None
    if any_unreadable:
        avail = 0.0
        any_has_res = True
        if out_shortfall is not None:
            out_shortfall.append(True)
        if fleet_has_wb:
            hard_cap = cur_host
    else:
        base_avail = _visible_cgroup_cap(cg_snap, limits.mem_available, hard=avail_hard)
        if base_avail == float("inf"):
            avail = float("inf")
        else:
            raw_rem = base_avail + credit - advisory_debt
            if raw_rem < 0 and out_shortfall is not None:
                out_shortfall.append(True)
            avail = max(0.0, raw_rem)
        if fleet_has_wb:
            hard_base = _visible_cgroup_cap(cg_snap, limits.mem_available, hard=True)
            rem = float("inf") if hard_base == float("inf") else hard_base - all_debt
            hard_cap = _max_uniform_host_quota_for_scope(
                rem,
                scope_pairs,
                cap_upper,
            )
    return (
        HostMemoryLimits(limits.local_ranks, avail, limits.memlock_limit),
        any_has_res,
        hard_cap,
        fleet_has_wb,
    )


def _resolve_host_memory_for_sizing(
    mapping: Mapping,
    *,
    local_debt: int,
    local_credit: int = 0,
    local_has_reservations: bool = False,
    pre_synced: bool = False,
    local_debt_fn: Optional[Callable[[bool], int]] = None,
    local_credit_fn: Optional[Callable[[bool], int]] = None,
    local_error: Optional[Exception] = None,
) -> tuple[HostMemoryLimits, bool]:
    """Resolve effective per-host available memory for automatic sizing.

    Caller must sample ``local_debt`` and ``local_credit`` (or supply re-samplers) before
    measuring ``get_host_memory_limits`` so monotonic background host fills cannot be
    double-excluded across reads. Multi-rank calls sum exact per-rank debts on the same
    verified host (and per shared cgroup ancestor when verified) instead of multiplying one
    rank's debt by ``local_ranks``.
    """
    limits, has_res, _, _ = _resolve_host_memory_budget(
        mapping,
        local_debt=local_debt,
        local_credit=local_credit,
        local_has_reservations=local_has_reservations,
        pre_synced=pre_synced,
        local_debt_fn=local_debt_fn,
        local_credit_fn=local_credit_fn,
        local_error=local_error,
    )
    return limits, has_res


def _check_disk_write_behind_host_budget(
    requested_write_behind_bytes: int,
    host_quota: int,
    offload_pinned_bytes: int,
    mapping: Mapping,
    *,
    gpu_quota: int = 0,
    gpu_quota_is_physical: bool = False,
    gpu_quota_fn: Optional[Callable[[], int]] = None,
    gpu_config: Optional[KVCacheManagerConfigPy] = None,
    gpu_num_domains: int = 1,
    extra_device_bytes: int = 0,
    shares_device_memory: Optional[bool] = None,
    unstarted_donor_bytes: int = 0,
    transfer_buffer_bytes: int = 0,
    exclude_manager: Optional["KVCacheManagerV2"] = None,
    adds_host_demand: Optional[bool] = None,
    before_measure: Optional[Callable[[], None]] = None,
    initial_page_table_bytes: Optional[Callable[[], tuple[int, int]]] = None,
    host_config: Optional[KVCacheManagerConfigPy] = None,
    host_min_quota: int = 0,
    self_committed_host_bytes: int = 0,
    self_committed_host_fn: Optional[Callable[[], int]] = None,
    pre_synced: bool = False,
    custom_codec_unbounded: bool = False,
    local_only: bool = False,
) -> int:
    """Validate and resolve the process write-behind cap against available node host memory.

    Enforces bidirectional host-memory admission whenever either the incoming manager
    requests positive write-behind or any co-located rank already holds an active
    positive write-behind reservation, using hard cgroup headroom (``limit - current``),
    visible cgroup caps even when unverified, and barrier-enveloped release epochs.
    Raises ValueError on every rank together when admission fails (or locally when
    ``local_only=True`` avoids entering a conditional distributed collective).
    """
    wb_requested = requested_write_behind_bytes > 0
    process_cap, active_positive, _resident0 = _disk_write_behind_snapshot()
    has_live_wb = active_positive > 0 and process_cap > 0
    local_has_wb = wb_requested or has_live_wb
    if not pre_synced:
        if local_only or mapping.world_size <= 1:
            if not local_has_wb:
                return 0
        else:
            if not Distributed.get(mapping).allreduce(int(local_has_wb), op=ReduceOp.MAX):
                return 0

    if shares_device_memory is None:
        shares_device_memory = is_device_integrated()

    if host_quota > 0:
        host_grain = _host_alloc_granularity(host_quota)
        resolved_min_quota = (
            host_min_quota
            if host_min_quota > 0
            else (
                _min_host_tier_quota_for_config(host_config, host_grain)
                if host_config is not None
                else host_grain
            )
        )
        effective_host_quota = _effective_host_tier_quota(
            host_quota, min_quota=resolved_min_quota, granularity=host_grain
        )
    else:
        effective_host_quota = 0

    offload_charge = max(0, offload_pinned_bytes)
    donor_charge = max(0, unstarted_donor_bytes)
    transfer_charge = max(0, int(transfer_buffer_bytes))
    extra_dev_charge = max(0, int(extra_device_bytes))
    warned_cap_mismatch = False
    state: dict[str, int] = {}

    def _sample_wb(conservative: bool) -> tuple[int, bool, bool, bool]:
        nonlocal warned_cap_mismatch, offload_charge, extra_dev_charge
        # The first gather propagates preparation failures before peers measure memory.
        # Retries resample live reservations but keep these fixed allocation costs.
        if not state:
            if initial_page_table_bytes is not None:
                pt_host, pt_device = initial_page_table_bytes()
                offload_charge += pt_host
                extra_dev_charge += pt_device
            if before_measure is not None:
                before_measure()
        cap_now, active_now, resident_now = _disk_write_behind_snapshot()
        live_now = active_now > 0 and cap_now > 0
        has_wb_now = wb_requested or live_now
        effective_resident = 0 if conservative else max(0, resident_now)
        if wb_requested:
            if cap_now > 0:
                eff_cap = cap_now
                if requested_write_behind_bytes != cap_now and not warned_cap_mismatch:
                    warned_cap_mismatch = True
                    logger.warning(
                        "kv_cache_config.disk_write_behind_mib requested "
                        f"{requested_write_behind_bytes / (1 << 20):.0f}MiB, but the process-wide "
                        f"write-behind cap is already locked at {cap_now / (1 << 20):.0f}MiB; "
                        "this manager shares the process cap up to "
                        f"{min(requested_write_behind_bytes, cap_now) / (1 << 20):.0f}MiB."
                    )
            else:
                eff_cap = requested_write_behind_bytes
            disp_cap = eff_cap
            uncommitted_wb = max(0, eff_cap - effective_resident)
        else:
            eff_cap = 0
            disp_cap = cap_now if live_now else 0
            uncommitted_wb = max(0, cap_now - effective_resident) if live_now else 0

        if conservative:
            self_committed = 0
        elif self_committed_host_fn is not None:
            self_committed = max(0, int(self_committed_host_fn()))
        else:
            self_committed = max(0, int(self_committed_host_bytes))
        host_charge = max(0, effective_host_quota - self_committed)
        if shares_device_memory:
            raw_gpu = (
                max(0, int(gpu_quota_fn())) if gpu_quota_fn is not None else max(0, int(gpu_quota))
            )
            device_charge = (
                raw_gpu
                if gpu_quota_is_physical
                else _effective_gpu_physical_bytes(
                    raw_gpu, num_domains=gpu_num_domains, config=gpu_config
                )
            ) + extra_dev_charge
        else:
            device_charge = 0
        incoming = host_charge + offload_charge + device_charge + donor_charge + transfer_charge
        rank_adds = (
            wb_requested
            or custom_codec_unbounded
            or (
                incoming > 0
                if adds_host_demand is None
                else (adds_host_demand or device_charge > 0)
            )
        )
        uncommitted_existing = _uncommitted_live_host_tier_bytes(
            exclude=exclude_manager, conservative=conservative
        )
        req = uncommitted_wb + uncommitted_existing + incoming
        state.update(
            effective_cap=eff_cap,
            displayed_cap=disp_cap,
            resident=effective_resident,
            uncommitted_wb=uncommitted_wb,
            uncommitted_existing_host=uncommitted_existing,
            host_charge=host_charge,
            device_charge=device_charge,
        )
        return (req, has_wb_now, rank_adds, bool(shares_device_memory))

    def _format_budget_error(
        scope_label: str, scope_ranks: int, required_bytes: int, available_bytes: float
    ) -> _HostBudgetRejected:
        return _HostBudgetRejected(
            "KV cache disk write-behind exceeds available host memory: "
            f"{scope_ranks} co-located rank(s) require "
            f"{required_bytes / (1 << 30):.2f}GiB on {scope_label} "
            f"(this rank: {state['uncommitted_wb'] / (1 << 30):.2f}GiB uncommitted write-behind staging "
            f"[process cap {state['displayed_cap'] / (1 << 30):.2f}GiB, "
            f"resident {state['resident'] / (1 << 30):.2f}GiB], "
            f"{state['uncommitted_existing_host'] / (1 << 30):.2f}GiB existing uncommitted host cache, "
            f"{state['host_charge'] / (1 << 30):.2f}GiB host cache, "
            f"{offload_charge / (1 << 30):.2f}GiB offloaded history, "
            f"{state['device_charge'] / (1 << 30):.2f}GiB shared device cache, "
            f"{donor_charge / (1 << 30):.2f}GiB unstarted remote donor, "
            f"{transfer_charge / (1 << 30):.2f}GiB native transfer buffer), "
            f"but only {available_bytes / (1 << 30):.2f}GiB is available. "
            "Lower kv_cache_config.disk_write_behind_mib or kv_cache_config.host_cache_size."
        )

    def _format_unreadable_cgroup_error(scope_label: str) -> _HostBudgetRejected:
        return _HostBudgetRejected(
            "KV cache disk write-behind cannot verify cgroup ancestor memory limits on "
            f"{scope_label}: at least one ancestor cgroup memory limit or usage file is "
            "unreadable. Ensure cgroup memory limit files are readable or disable "
            "kv_cache_config.disk_write_behind_mib."
        )

    def _format_unbounded_codec_error() -> _HostBudgetRejected:
        return _HostBudgetRejected(
            "KV cache disk write-behind cannot verify host memory headroom with a custom "
            "cold-page codec because encoded cold-page transfer buffer size is not statically "
            "bounded before native pool creation. Set kv_cache_config.disk_write_behind_mib=0 "
            "or disable cold-page compression."
        )

    def _evaluate_wb(
        payload: tuple[Any, ...],
        host_id: Optional[str],
        entries: list[tuple[Any, ...]],
        limits: HostMemoryLimits,
        cg_snap: Any,
        cg_entries: Optional[list[tuple[Any, ...]]],
    ) -> Optional[_HostBudgetRejected]:
        required_this_rank, local_has_wb_now, rank_adds_demand, _ = payload
        local_ranks, mem_available = limits.local_ranks, limits.mem_available
        if mapping.world_size > 1 and not local_only:
            assert cg_entries is not None
            device_modes = {e[4] for e in entries if len(e) > 4}
            if len(device_modes) > 1:
                return _HostBudgetRejected(
                    "KV cache disk write-behind does not support mixed integrated and discrete GPUs "
                    "in the same distributed process group. Set kv_cache_config.disk_write_behind_mib=0 "
                    "or run on homogeneous GPU hardware."
                )
            all_hosts_verified = all(peer_host is not None for peer_host, *_ in entries)
            if all_hosts_verified:
                same_host_idx = [idx for idx, e in enumerate(entries) if e[0] == host_id]
                host_has_wb = any(entries[idx][2] for idx in same_host_idx)
                host_has_new_demand = any(entries[idx][3] for idx in same_host_idx)
                reported_local_ranks = len(same_host_idx) if same_host_idx else local_ranks
                required_node = (
                    sum(entries[idx][1] for idx in same_host_idx)
                    if same_host_idx
                    else local_ranks * required_this_rank
                )
                any_unreadable = any(cg_entries[idx][2] for idx in same_host_idx)
                all_cg_verified = (
                    cg_snap is not None
                    and cg_snap.verified
                    and all(cg_entries[idx][1] for idx in same_host_idx)
                )
                if host_has_wb and host_has_new_demand:
                    if custom_codec_unbounded:
                        return _format_unbounded_codec_error()
                    if any_unreadable:
                        return _format_unreadable_cgroup_error("this node")
                    if all_cg_verified:
                        if required_node > cg_snap.host_available:
                            return _format_budget_error(
                                "this node",
                                reported_local_ranks,
                                required_node,
                                cg_snap.host_available,
                            )
                        for constraint in cg_snap.constraints:
                            anc_idx = [
                                idx for idx in same_host_idx if constraint.key in cg_entries[idx][0]
                            ]
                            anc_required = sum(entries[idx][1] for idx in anc_idx)
                            anc_has_demand = any(entries[idx][3] for idx in anc_idx)
                            hard_avail = _constraint_available(constraint, hard=True)
                            if anc_has_demand and anc_required > hard_avail:
                                return _format_budget_error(
                                    f"cgroup {constraint.key[1]}",
                                    len(anc_idx),
                                    anc_required,
                                    hard_avail,
                                )
                    else:
                        eff_avail = _visible_cgroup_cap(cg_snap, mem_available, hard=True)
                        if eff_avail != float("inf") and required_node > eff_avail:
                            return _format_budget_error(
                                "this node", reported_local_ranks, required_node, eff_avail
                            )
                return None
            any_wb = any(e[2] for e in entries)
            any_demand = any(e[3] for e in entries)
            total_required = sum(e[1] for e in entries)
            if any_wb and any_demand:
                if custom_codec_unbounded:
                    return _format_unbounded_codec_error()
                if any(cg[2] for cg in cg_entries):
                    return _format_unreadable_cgroup_error("this node (unverified host placement)")
                eff_avail = _visible_cgroup_cap(cg_snap, mem_available, hard=True)
                if eff_avail != float("inf") and total_required > eff_avail:
                    return _format_budget_error(
                        "this node (unverified host placement)",
                        len(entries),
                        total_required,
                        eff_avail,
                    )
            return None

        required_node = local_ranks * required_this_rank
        if local_has_wb_now and rank_adds_demand:
            if custom_codec_unbounded:
                return _format_unbounded_codec_error()
            if cg_snap is not None and getattr(cg_snap, "unreadable_limit", False):
                return _format_unreadable_cgroup_error("this node")
            eff_avail = _visible_cgroup_cap(cg_snap, mem_available, hard=True)
            if eff_avail != float("inf") and required_node > eff_avail:
                return _format_budget_error("this node", local_ranks, required_node, eff_avail)
        return None

    _gather_node_host_budget(
        mapping,
        _sample_wb,
        evaluate_attempt=_evaluate_wb,
        error_what="KV cache disk write-behind host memory check",
        local_only=local_only,
    )
    return state["effective_cap"]


def _numa_node_available_bytes(node: int) -> int:
    """Memory node ``node`` can hand out: free plus reclaimable file pages (tmpfs excluded)."""
    fields = {}
    with open(f"/sys/devices/system/node/node{node}/meminfo") as meminfo:
        for line in meminfo:
            # "Node 0 MemFree:  326415936 kB"
            parts = line.split()
            fields[parts[2].rstrip(":")] = int(parts[3]) * 1024
    return fields["MemFree"] + fields["FilePages"] - fields["Shmem"]


def _donor_ranks(remote_config: Optional[RemoteCacheConfig]) -> Optional[frozenset[int]]:
    if remote_config is None or remote_config.donor is None or remote_config.donor.ranks is None:
        return None
    return frozenset(remote_config.donor.ranks)


def _donor_skipped_for_rank(mapping: Mapping, remote_config: Optional[RemoteCacheConfig]) -> bool:
    donor_ranks = _donor_ranks(remote_config)
    return donor_ranks is not None and mapping.rank not in donor_ranks


def _read_host_boot_id() -> Optional[str]:
    """Return Linux kernel boot_id, or None when physical host identity cannot be verified."""
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="utf-8") as f:
            boot_id = f.read().strip()
        if boot_id:
            return boot_id
    except OSError:
        pass
    return None


def _local_host_identity() -> str:
    """Return a per-physical-host identifier resilient to shared container hostnames."""
    boot_id = _read_host_boot_id()
    if boot_id is not None:
        return boot_id
    import socket

    return socket.gethostname()


def _verified_local_host_identity() -> Optional[str]:
    """Return a verified physical-host identifier (Linux ``boot_id``), or None if unavailable."""
    return _read_host_boot_id()


def _count_unstarted_local_donors(
    mapping: Mapping,
    remote_config: Optional[RemoteCacheConfig],
    donation_started: bool,
) -> int:
    """Count co-located ranks on this host whose remote donation has not started yet.

    Only called when ``remote_config.donor.ranks`` is set: gathers
    ``(host_id, will_donate, donation_started)`` across all ranks after early
    donors finish ``wait_started()`` so both donating and skipped ranks measure
    post-donation host memory and subtract the exact unstarted local donation.
    """
    will_donate = not _donor_skipped_for_rank(mapping, remote_config)
    if mapping.world_size <= 1:
        return 1 if (will_donate and not donation_started) else 0
    host_id = _local_host_identity()
    entries = Distributed.get(mapping).allgather((host_id, will_donate, donation_started))
    return sum(
        1
        for peer_host, peer_will_donate, peer_started in entries
        if peer_host == host_id and peer_will_donate and not peer_started
    )


def _host_tier_numa_node(quota: int, mapping: Mapping) -> int:
    """The GPU's host NUMA node, once every rank knows it can hold all host tiers bound to it.

    Readings precede the collective and allocations follow it, so no reading
    includes a peer's tier.
    """
    import socket

    from cuda.bindings import driver as cuda

    attribute = cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID
    result, node = cuda.cuDeviceGetAttribute(attribute, torch.cuda.current_device())
    problem = None
    available = 0
    if result != cuda.CUresult.CUDA_SUCCESS or node < 0:
        problem = (
            "kv_cache_config.host_cache_bind_to_gpu_numa_node: the GPU reports no host NUMA "
            "node; turn the field off."
        )
    else:
        try:
            available = _numa_node_available_bytes(node)
        except (OSError, KeyError, ValueError, IndexError) as error:
            problem = (
                "kv_cache_config.host_cache_bind_to_gpu_numa_node: cannot read the memory of "
                f"NUMA node {node}: {error!r}; turn the field off."
            )
    placement = (socket.gethostname(), int(node) if problem is None else -1)
    placements = (
        Distributed.get(mapping).allgather(placement) if mapping.world_size > 1 else [placement]
    )
    if problem is None:
        ranks_on_node = placements.count(placement)
        if available < quota * ranks_on_node:
            problem = (
                f"kv_cache_config.host_cache_bind_to_gpu_numa_node: NUMA node {node} of "
                f"{placement[0]} has {available} bytes available (after any memory already taken "
                f"on the node, such as a remote cache donation via remote_cache_config.donor.size), "
                f"but {ranks_on_node} rank(s) bind {quota}-byte host cache tiers to it "
                f"({quota * ranks_on_node} bytes). "
                "Lower kv_cache_config.host_cache_size or turn the field off."
            )
    failed = int(problem is not None)
    if mapping.world_size > 1:
        failed = Distributed.get(mapping).allreduce(failed, op=ReduceOp.MAX)
    if problem is not None:
        raise RuntimeError(problem)
    if failed:
        raise RuntimeError(
            "kv_cache_config.host_cache_bind_to_gpu_numa_node: another rank cannot bind its "
            "host cache tier"
        )
    return node


def _disk_tier_init_error(cache_tiers: Sequence[object], error: Exception) -> RuntimeError:
    """Name the disk tier a ``DiskOOMError`` from manager construction came from."""
    where = ", ".join(
        f"{tier.quota / (1 << 30):.1f}GiB at {tier.path}"
        for tier in cache_tiers
        if isinstance(tier, DiskCacheTierConfig)
    )
    return RuntimeError(
        f"KV cache disk tier ({where}) could not be preallocated: {error}. Other processes "
        "on the node may share that filesystem; free space there or lower "
        "kv_cache_config.disk_cache_size."
    )


def _swa_window_blocks(window_size: int, headroom: int, tokens_per_block: int) -> int:
    # The live interval contains window_size + headroom - 1 tokens.
    # Include the extra block that an unaligned interval can touch.
    return ceil_div(window_size + headroom - 2, tokens_per_block) + 1


def _estimate_swa_cache_size(
    layer_sizes: Sequence[int],
    attention_windows: Sequence[Optional[int]],
    tokens_per_block: int,
    *,
    context: bool,
    scratch: bool,
    scratch_group_keys: Sequence[int] | None = None,
    generation_capacity_headroom: int = BASE_GENERATION_TOKEN_COUNT,
    layer_specs: Optional[Sequence[KVCacheLayerSpec]] = None,
) -> tuple[int, int]:
    tokens_per_block = int(tokens_per_block)
    size_per_token = 0
    size_per_request = 0
    scratch_keys = set()
    for layer_idx, (layer_size, window_size) in enumerate(zip(layer_sizes, attention_windows)):
        if window_size is not None and window_size > 0:
            layer = layer_specs[layer_idx] if layer_specs is not None else None
            sink_blocks = math.ceil((layer.num_sink_tokens or 0) / tokens_per_block) if layer else 0
            window_blocks = _swa_window_blocks(
                window_size, generation_capacity_headroom, tokens_per_block
            )
            window_tokens = (sink_blocks + window_blocks) * tokens_per_block
            if not context:
                size_per_request += window_tokens * layer_size
            elif not scratch:
                size_per_token += layer_size
            else:
                # Groups with different reuse policies own separate scratch slots.
                group_key = scratch_group_keys[layer_idx] if scratch_group_keys is not None else 0
                scratch_key = (
                    int(window_size),
                    layer_size,
                    sink_blocks,
                    layer.reuse_policy if layer else None,
                    group_key,
                )
                if scratch_key in scratch_keys:
                    size_per_request += window_tokens * layer_size
                else:
                    scratch_keys.add(scratch_key)
                    size_per_token += layer_size
    return size_per_token, size_per_request


# Model opt-ins for a standalone DFlash / DSpark draft KV cache manager. The KV cache creator reads
# them from the model's RuntimeHooks and passes them to the draft manager it builds and to that
# manager's sizing classmethods as keyword arguments, so they are per manager, never process-wide:
# - draft_kv_reserve_guard (RuntimeHooks.draft_kv_reserve_guard): reserve the drafter's block width
#   per generation step (see _get_generation_kv_capacity) and the guard page (page 0, see
#   KVCacheManagerV2.__init__; TRTLLM_KV_GUARD_PAGE, when set, still wins).
# - draft_pool_fixes (RuntimeHooks.draft_pool_fixes): _resize_draft_context, the committed-history
#   hints and the ceil(heads / tp) cost. Off: a plain kv_cache.resize and the floor(heads / tp) cost.
DRAFT_KV_OPT_IN_KWARGS = ("draft_kv_reserve_guard", "draft_pool_fixes")


def _get_shared_draft_block_width(
    spec_config, layer_specs, shared_draft_block_width: Optional[int] = None
) -> int:
    """Block width of the drafter whose layers share this manager, else 0.

    The creator supplies the checkpoint-resolved width when available.
    """
    from tensorrt_llm._torch.speculative import get_draft_block_width

    if layer_specs is not None and any(
        layer.owner is KVCacheLayerOwner.DRAFT for layer in layer_specs
    ):
        if shared_draft_block_width is not None:
            return shared_draft_block_width
        return get_draft_block_width(spec_config)
    return 0


def _get_kv_alloc_extra_tokens(
    spec_config, layer_specs, shared_draft_block_width: Optional[int] = None
) -> int:
    """Tokens each request is allocated beyond its history, for spec decoding.

    ``get_num_extra_kv_tokens`` is the position-side count. When the drafter's
    layers share this manager, the drafter appends its whole block after the
    request's context, so that block must also fit in the allocation.
    """
    from tensorrt_llm._torch.speculative import get_num_extra_kv_tokens

    return max(
        get_num_extra_kv_tokens(spec_config),
        _get_shared_draft_block_width(spec_config, layer_specs, shared_draft_block_width),
    )


def _get_generation_kv_capacity(
    spec_config,
    *,
    is_draft: bool,
    layer_specs=None,
    shared_draft_block_width: Optional[int] = None,
    draft_kv_reserve_guard: bool = False,
) -> tuple[int, int]:
    """Return draft-token reserve and total capacity headroom over history."""
    if spec_config is None:
        return 0, BASE_GENERATION_TOKEN_COUNT
    reserve = spec_config.max_total_draft_tokens
    if (
        is_draft
        and getattr(spec_config, "use_dynamic_tree", False)
        and getattr(spec_config, "dynamic_tree_max_topK", 0) > 0
    ):
        draft_loop_tokens = spec_config.dynamic_tree_max_topK * spec_config.max_draft_len
        reserve = max(reserve, draft_loop_tokens)
    dynamic_reserve = reserve - spec_config.max_total_draft_tokens
    headroom = (
        _get_kv_alloc_extra_tokens(spec_config, layer_specs, shared_draft_block_width)
        + spec_config.tokens_per_gen_step
        + dynamic_reserve
    )
    if (
        is_draft
        and draft_kv_reserve_guard
        and (spec_config.spec_dec_mode.is_dflash() or spec_config.spec_dec_mode.is_dspark())
    ):
        # A DFlash / DSpark drafter writes its per-step block K/V after its just-advanced context,
        # max_draft_len rows that can run past the max_total_draft_tokens reserve. The cpp KV-v2
        # block-offset copy writes an unallocated entry as page 0, which another request owns, so
        # requests that overflow in the same append launch race on that page and the drafted
        # tokens differ run to run once several requests overflow together. Reserving the block width
        # keeps every drafter write inside its own pages; unaccepted slots are reclaimed after the
        # step.
        reserve += spec_config.max_draft_len
        headroom += spec_config.max_draft_len
    return reserve, headroom


def _estimate_cache_size_components(
    layer_sizes: Sequence[int],
    attention_windows: Sequence[int | None],
    tokens_per_block: int,
    *,
    scratch: bool,
    generation_capacity_headroom: int,
    layer_specs: Optional[Sequence[KVCacheLayerSpec]] = None,
    scratch_group_keys: Sequence[int] | None = None,
) -> tuple[int, int, int]:
    """Return context/generation bytes per token and generation bytes per request.

    Static profiling and runtime quota conversion must charge the same SWA
    retention pages and context scratch space. Resume-watermark normalization
    is separate from these usable-capacity costs.
    """
    full_attn_size = _estimate_full_attn_size_per_token(layer_sizes, attention_windows)
    context_swa_size, _ = _estimate_swa_cache_size(
        layer_sizes,
        attention_windows,
        tokens_per_block,
        context=True,
        scratch=scratch,
        layer_specs=layer_specs,
        scratch_group_keys=scratch_group_keys,
    )
    generation_swa_size, generation_swa_per_request = _estimate_swa_cache_size(
        layer_sizes,
        attention_windows,
        tokens_per_block,
        context=False,
        scratch=False,
        generation_capacity_headroom=generation_capacity_headroom,
        layer_specs=layer_specs,
    )
    return (
        full_attn_size + context_swa_size,
        full_attn_size + generation_swa_size,
        generation_swa_per_request,
    )


def _get_single_swa_pool_slot_bytes(
    layer_sizes: Sequence[int],
    attention_windows: Sequence[Optional[int]],
    tokens_per_block: int,
) -> Optional[int]:
    """Return the slot size when all local layers share one SWA pool."""
    windows = set(attention_windows)
    if not layer_sizes or len(windows) != 1:
        return None
    window = next(iter(windows))
    if window is None or window <= 0:
        return None
    return sum(layer_sizes) * int(tokens_per_block)


def _resolve_v2_max_attention_window_vec(
    max_attention_window_vec: Optional[Sequence[int]],
    max_seq_len: int,
    pp_layers: Sequence[int],
) -> List[Optional[int]]:
    """Resolve a V2 window pattern into exact cache-local layer order."""
    clamped_window_pattern = _clamp_max_attention_window_vec(max_attention_window_vec, max_seq_len)
    local_windows = _project_max_attention_window_vec(clamped_window_pattern, pp_layers)
    return [None if window == max_seq_len else window for window in local_windows]


def _resize_draft_context(kv_cache, capacity: int, history: int) -> bool:
    """Resize a draft mirror for a context chunk, releasing its stale window pages before allocating.

    KvCache::resize keeps the pages it drops out of the window held (for rollback) until it returns, and
    allocates the new chunk while they are still held. With a host tier they are offloaded to make room; when
    the GPU is the last cache level (host_cache_size=0) held pages cannot be evicted, so a windowed pool funded
    for its window plus one chunk per mirror fails the resize ("Impossible to meet free-slot goal"). Committing
    the history first, at the current capacity, allocates nothing and frees those pages on return; the chunk
    then needs only the window plus itself. The end state is the same single resize's.
    """
    if kv_cache.history_length < history <= kv_cache.capacity < capacity:
        if not kv_cache.resize(kv_cache.capacity, history_length=history):
            return False
    return kv_cache.resize(capacity, history_length=history)


def _extend_swa_windows_for_reuse(
    attention_windows: Sequence[Optional[int]],
    reuse_match_backoff: int,
    max_seq_len: Optional[int],
) -> List[Optional[int]]:
    """Extend physical SWA retention to cover a backed-off reuse match."""
    if reuse_match_backoff <= 0:
        return list(attention_windows)

    retention_windows: List[Optional[int]] = []
    for window_size in attention_windows:
        if window_size is None or window_size <= 0:
            retention_windows.append(window_size)
            continue

        retention_window = int(window_size) + reuse_match_backoff
        retention_windows.append(
            None
            if max_seq_len is not None and retention_window >= int(max_seq_len)
            else retention_window
        )
    return retention_windows


def _draft_slot_trail_tokens(
    spec_config: Optional["DecodingBaseConfig"], *, is_draft: bool, tokens_per_block: int
) -> int:
    """SWA retention a DFlash/DSpark draft pool keeps below its windows.

    The drafter seeds a slot that holds no context yet at the first position of
    the page holding the request's position (``DFlashWorker._seed_generation_slot``),
    so the slot's positions trail the request's, which the mirror's history
    follows, by up to a page less one token. The far edge of the drafter's
    window reaches that far below the mirror's window; one more page of
    retention keeps every entry it reads on a page the request holds.
    """
    if not is_draft or spec_config is None:
        return 0
    mode = spec_config.spec_dec_mode
    return int(tokens_per_block) if mode.is_dflash() or mode.is_dspark() else 0


def _derive_request_windows_from_layer_types(
    model_config: ModelConfigPython,
    local_layer_ids: Sequence[int],
    max_seq_len: int,
) -> Optional[List[Optional[int]]]:
    """Per-local-layer retention windows derived from ``layer_types``.

    The static budget estimator only sees ``kv_cache_config.max_attention_window``,
    while runtime manager creation also derives per-layer windows from the model's
    ``layer_types``/``sliding_window`` schedule. This mirrors that derivation for
    per-request spend estimation only (never for the per-token slope, whose
    full-growth accounting is deliberate). Returns ``None`` when the schedule
    yields no window below ``max_seq_len`` or cannot be derived.
    """
    config = model_config.pretrained_config
    if not getattr(config, "layer_types", None):
        return None
    try:
        windows = [get_layer_attention_window(config, layer_idx) for layer_idx in local_layer_ids]
    except (NotImplementedError, ValueError):
        return None
    normalized = [
        None if window is None or int(window) <= 0 or int(window) >= max_seq_len else int(window)
        for window in windows
    ]
    if all(window is None for window in normalized):
        return None
    return normalized


def _gpu_alloc_granularity(quota: int) -> int:
    """Return the native GPU pool allocation unit for ``quota`` bytes."""
    return _introspection.tier_allocation_granularity(CacheTier.GPU_MEM, quota)


def _get_static_cache_size_layer_components(
    model_config: ModelConfigPython,
    mapping: Mapping,
    num_layers: Optional[int] = None,
    *,
    max_seq_len: Optional[int] = None,
    kv_cache_config: Optional[KvCacheConfig] = None,
    is_external_draft: bool = False,
    draft_pool_fixes: bool = False,
) -> tuple[List[int], List[Optional[int]]]:
    config = model_config.pretrained_config
    layer_specs = _get_kv_cache_layer_specs(model_config)
    local_layer_ids = get_cache_layer_ids(model_config, mapping, num_layers)

    mla = hasattr(config, "kv_lora_rank") and config.kv_lora_rank is not None
    if mla:
        cache_sizes_per_token = [config.kv_lora_rank + config.qk_rope_head_dim]
    elif layer_specs:
        tp_size = kv_cache_tp_size(mapping)
        cache_sizes_per_token = []
        for layer_idx in local_layer_ids:
            layer_spec = layer_specs[layer_idx % len(layer_specs)]
            num_kv_heads = layer_spec.num_kv_heads
            num_kv_heads = (num_kv_heads + tp_size - 1) // tp_size
            cache_sizes_per_token.append(2 * layer_spec.head_dim * num_kv_heads)
    else:
        num_key_value_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
        head_dim = getattr(config, "head_dim", None)
        if not isinstance(head_dim, int):
            head_dim = config.hidden_size // config.num_attention_heads
        widths = kv_cache_head_widths(
            mapping,
            head_dim,
            num_key_value_heads,
            local_layer_ids,
            round_up=is_external_draft and draft_pool_fixes,
        )
        cache_sizes_per_token = [2 * width for width in widths]

    quant_config = model_config.quant_config

    def get_layer_size(cache_size_per_token: int) -> int:
        if quant_config is not None and quant_config.quant_mode.has_fp8_kv_cache():
            return cache_size_per_token
        if quant_config is not None and quant_config.quant_mode.has_fp4_kv_cache():
            return math.ceil(cache_size_per_token / 2) + math.ceil(cache_size_per_token / 16)
        assert quant_config is None or (not quant_config.quant_mode.has_kv_cache_quant()), (
            "Quantized kv cache is not expected"
        )
        return cache_size_per_token * 2

    num_attention_layers = len(local_layer_ids)
    if len(cache_sizes_per_token) == 1:
        layer_sizes = [get_layer_size(cache_sizes_per_token[0])] * num_attention_layers
    else:
        layer_sizes = [get_layer_size(size) for size in cache_sizes_per_token]
        assert len(layer_sizes) == num_attention_layers
    window_pattern = kv_cache_config.max_attention_window if kv_cache_config is not None else None

    # Static estimation accepts an unknown max_seq_len and treats recurrent-state
    # sentinels as full-attention cost. Runtime resolution must preserve those
    # sentinels for layer construction, so it cannot be reused here directly.
    def normalize_window_size(window_size: Optional[int]) -> Optional[int]:
        if window_size is None or window_size <= 0:
            return None
        window_size = int(window_size)
        if max_seq_len is not None:
            window_size = min(window_size, int(max_seq_len))
        if max_seq_len is not None and window_size == int(max_seq_len):
            return None
        return window_size

    if window_pattern is None or not isinstance(window_pattern, (list, tuple)):
        attention_windows = [None] * num_attention_layers
    else:
        local_window_pattern = _project_max_attention_window_vec(
            window_pattern,
            local_layer_ids,
        )
        attention_windows = [
            normalize_window_size(window_size) for window_size in local_window_pattern
        ]
    layer_types = getattr(config, "layer_types", None)
    if not is_external_draft and isinstance(layer_types, (list, tuple)) and layer_types:
        # Estimate native full-attention layers as growing with token capacity,
        # even when a cache-window override bounds their runtime retention.
        # Charging max_batch_size saturated windows would turn a capacity cap
        # into a mandatory reservation. Native SWA and external draft windows
        # retain their existing fixed costs; runtime window sizing is unchanged.
        attention_windows = [
            None if layer_types[layer_idx % len(layer_types)] == "full_attention" else window
            for layer_idx, window in zip(local_layer_ids, attention_windows)
        ]
    return layer_sizes, attention_windows


def _get_layer_spec_cache_size_components(
    layer_specs: Sequence[KVCacheLayerSpec],
    *,
    max_seq_len: Optional[int] = None,
) -> tuple[List[int], List[Optional[int]]]:
    """Return the shared costing inputs for an explicit layer-spec sequence."""
    if not layer_specs:
        raise ValueError("layer_specs must contain at least one rank-local layer")
    global_layer_ids = [layer.global_layer_id for layer in layer_specs]
    if len(set(global_layer_ids)) != len(global_layer_ids):
        raise ValueError(f"layer_specs contains duplicate global layer IDs: {global_layer_ids}")
    return (
        [layer.bytes_per_token() for layer in layer_specs],
        [
            None
            if max_seq_len is not None
            and layer.sliding_window_size is not None
            and layer.sliding_window_size >= max_seq_len
            else layer.sliding_window_size
            for layer in layer_specs
        ],
    )


class ConnectorAdmissionOffer(NamedTuple):
    """A KV connector's answer taken while the scheduler admitted the request.

    `epoch` is the scheduling pass it was taken in. `prepare_resources`
    uses the answer only within that pass, and only against the same
    `local_end`.
    """

    # Scheduling pass the answer was taken in.
    epoch: int
    # The local match the connector was asked from.
    local_end: int
    # Tokens the connector offered past `local_end`.
    num_tokens: int
    # Whether the connector loads the offer asynchronously.
    load_async: bool

    @property
    def parks(self) -> bool:
        """Whether the runtime will park the request for an asynchronous load."""
        return self.load_async and self.num_tokens > 0


class _MmRunMetadata(NamedTuple):
    """CPU tensors for exact multimodal run lookup.

    `num_runs` is the total number of flat multimodal runs across all
    multimodal items, i.e. `item_run_cu_offsets[-1]`. All members are 1-D CPU
    int64 tensors with shape `[num_runs]`.
    """

    # Shape [num_runs]; full-prompt start index for each flat run.
    run_positions: torch.Tensor
    # Shape [num_runs]; one-past-last full-prompt index for each flat run.
    run_ends: torch.Tensor
    # Shape [num_runs]; logical multimodal item index for each flat run.
    run_item_indices: torch.Tensor
    # Shape [num_runs]; item-local token offset where each flat run begins.
    run_item_offsets: torch.Tensor


def _hash_to_digest(hash_ints: Sequence[int]) -> bytes:
    # Convert 8 x int32 hash chunks to the 32-byte digest used by C++ block
    # keys. The byte order matches getNthByte(), which extracts MSB first.
    try:
        hash_len = len(hash_ints)
    except TypeError as exc:
        raise ValueError("Expected 8 int32 hash values, got non-sized input") from exc
    if hash_len != 8:
        raise ValueError(f"Expected 8 int32 hash values, got {hash_len}")
    if not all(isinstance(value, int) for value in hash_ints):
        raise ValueError("Expected multimodal hash values to be integers")
    return b"".join(v.to_bytes(4, "big", signed=True) for v in hash_ints)


def _ensure_int64_cpu_tensor(values: Sequence[int] | torch.Tensor) -> torch.Tensor:
    # Block-reuse augmentation is Python-side index math. The metadata is
    # produced by host mm preprocessing and carried in
    # MultimodalInput metadata. A non-CPU tensor here means the upstream
    # contract drifted and would introduce an unexpected sync in the
    # block-reuse path, so fail loudly.
    if isinstance(values, torch.Tensor):
        if values.device.type != "cpu":
            raise ValueError(
                f"multimodal block-reuse metadata must be CPU-resident, got {values.device}"
            )
        return values.to(dtype=torch.int64)
    return torch.as_tensor(values, dtype=torch.int64)


_MM_RUN_METADATA_UNSET = object()


def _resolve_multimodal_run_metadata(req: LlmRequest) -> Optional[_MmRunMetadata]:
    # Memoize on the request. Block reuse resolves this on the first context
    # chunk, again on every commit during chunked prefill, and on prefetch, yet
    # the result is a pure function of the request's immutable multimodal run
    # layout. Caching on the request bounds the cache to the request lifetime,
    # so no separate teardown is needed.
    cached = getattr(req, "py_mm_run_metadata", _MM_RUN_METADATA_UNSET)
    if cached is not _MM_RUN_METADATA_UNSET:
        return cached

    # Worked example for one logical multimodal item split by text:
    #
    #   prompt index: 0    1      2      3    4      5
    #   prompt token: T0   MM0:0  MM0:1  T1   MM0:2  MM0:3
    #   flat run:          run0   run0        run1   run1
    #
    # Inputs encode the prompt layout as:
    #
    #   item_run_cu_offsets = [0, 2]  # item 0 owns flat runs [0, 2)
    #   run_positions       = [1, 4]  # run0 starts at prompt 1, run1 at 4
    #   run_lengths         = [2, 2]  # token counts for run0 and run1
    #
    # The derived arrays below let the augmentation loop map any overlapping
    # flat run back to the item digest and to the item-local token offset:
    #
    #   item_run_counts        = [2]     # item 0 has two runs
    #   cumulative_run_lengths = [0,2,4] # tokens before run0, run1, and end
    #   item_starts            = [0]     # item 0 starts at flat run 0
    #   run_item_indices       = [0,0]   # run0 and run1 both belong to item 0
    #   run_item_offsets       = [0,2]   # run1 begins at MM0 token offset 2
    #
    # So a chunk slice covering prompt [4, 6) uses MM0's digest with token
    # offset 2; a slice covering prompt [5, 6) uses token offset 3.

    # Shape [num_items + 1]; item i owns flat runs [offsets[i], offsets[i + 1]).
    item_run_cu_offsets = req.multimodal_item_run_cu_offsets
    # Shape [num_runs]; full-prompt start index for each flat run.
    run_positions = req.multimodal_run_positions
    # Shape [num_runs]; token count for each flat run.
    run_lengths = req.multimodal_run_lengths

    if all(field is None for field in (item_run_cu_offsets, run_positions, run_lengths)):
        req.py_mm_run_metadata = None
        return None

    if item_run_cu_offsets is None or run_positions is None or run_lengths is None:
        raise ValueError(
            "multimodal run metadata must be validated before block reuse and provided together"
        )

    item_run_cu_offsets = _ensure_int64_cpu_tensor(item_run_cu_offsets)
    run_positions = _ensure_int64_cpu_tensor(run_positions)
    run_lengths = _ensure_int64_cpu_tensor(run_lengths)

    # Shape [num_items]; number of flat runs owned by each logical item.
    item_run_counts = item_run_cu_offsets[1:] - item_run_cu_offsets[:-1]

    # Shape [num_runs + 1]; item-token count before each flat run, plus end.
    cumulative_run_lengths = torch.cat(
        (torch.zeros(1, dtype=torch.int64), torch.cumsum(run_lengths, dim=0))
    )

    # Shape [num_items]; first flat-run index for each logical item.
    item_starts = item_run_cu_offsets[:-1]

    # Shape [num_runs]; logical multimodal item index for each flat run.
    run_item_indices = torch.repeat_interleave(
        torch.arange(item_run_counts.numel(), dtype=torch.int64), item_run_counts
    )

    # Shape [num_runs]; item-local token offset where each flat run begins.
    run_item_offsets = (
        cumulative_run_lengths[:-1] - cumulative_run_lengths[item_starts][run_item_indices]
    )
    # Shape [num_runs]; one-past-last full-prompt index for each flat run.
    run_ends = run_positions + run_lengths

    metadata = _MmRunMetadata(
        run_positions=run_positions,
        run_ends=run_ends,
        run_item_indices=run_item_indices,
        run_item_offsets=run_item_offsets,
    )
    req.py_mm_run_metadata = metadata
    return metadata


def _augment_tokens_with_mm_run_metadata(
    vocab_size: int,
    result: list[TokenIdExt],
    multimodal_hashes: Sequence[Sequence[int]],
    multimodal_uuids: Sequence[str | None] | None,
    metadata: _MmRunMetadata,
    chunk_start: int,
    chunk_end: int,
) -> list[TokenIdExt]:
    # Only rewrite multimodal runs that overlap the materialized prompt slice.
    overlap_mask = (metadata.run_ends > chunk_start) & (metadata.run_positions < chunk_end)
    # Shape [num_overlapping_runs]; flat-run indices that touch this chunk.
    overlap_run_indices = torch.nonzero(overlap_mask).flatten()
    if overlap_run_indices.numel() == 0:
        return result

    # `result` is indexed relative to this chunk, but multimodal cache-key
    # tokens are indexed relative to the logical multimodal item. The rewrite
    # below therefore computes, for each selected run segment:
    # - chunk_result_offset = prompt position - chunk_start
    # - item_token_offset = item-local run start + intra-run prompt offset
    # Shape [num_overlapping_runs]; item index for each selected flat run.
    overlap_run_item_indices = metadata.run_item_indices[overlap_run_indices]
    # Materialize the selected run metadata once before the Python loop. These
    # are CPU tensors by construction, and the loop below is request hot-path
    # bookkeeping.
    overlap_run_positions = metadata.run_positions[overlap_run_indices]
    prompt_overlap_starts = torch.clamp(overlap_run_positions, min=chunk_start)
    prompt_overlap_ends = torch.clamp(metadata.run_ends[overlap_run_indices], max=chunk_end)
    item_token_offsets = (
        metadata.run_item_offsets[overlap_run_indices]
        + prompt_overlap_starts
        - overlap_run_positions
    )
    chunk_result_offsets = prompt_overlap_starts - chunk_start
    lengths = prompt_overlap_ends - prompt_overlap_starts

    current_item_idx: Optional[int] = None
    digest = b""
    uuid: str | None = None
    for item_idx, chunk_result_offset, item_token_offset, length in zip(
        overlap_run_item_indices.tolist(),
        chunk_result_offsets.tolist(),
        item_token_offsets.tolist(),
        lengths.tolist(),
        strict=True,
    ):
        if item_idx != current_item_idx:
            current_item_idx = item_idx
            digest = _hash_to_digest(multimodal_hashes[item_idx])
            uuid = (
                multimodal_uuids[item_idx]
                if multimodal_uuids is not None and item_idx < len(multimodal_uuids)
                else None
            )
        # Feed the coarse item property (content digest) and granular run
        # properties (item-local offset and span length) into the key
        # generator, so cache keys reflect the actual multimodal tokens being
        # rewritten.
        result[chunk_result_offset : chunk_result_offset + length] = (
            gen_multimodal_cache_key_tokens(
                vocab_size,
                digest,
                length,
                token_offset=item_token_offset,
                uuid=uuid,
            )
        )

    return result


def _augment_multimodal_tokens(
    vocab_size: Optional[int], tokens: Sequence[int], req: LlmRequest, start: int, end: int
) -> Sequence[TokenIdExt]:
    """Return ``tokens[start:end]`` with multimodal regions keyed by content."""
    chunk_start = start
    chunk_end = end
    is_sliced = chunk_start != 0 or chunk_end != len(tokens)

    if (
        req.multimodal_hashes is None
        or req.multimodal_positions is None
        or req.multimodal_lengths is None
    ):
        return tokens[chunk_start:chunk_end] if is_sliced else tokens

    # Reached only with block reuse on, since every caller gates on it, and
    # only for a multimodal request. Both augment helpers below mint synthetic
    # ids above vocab_size, so a None here becomes a TypeError inside the key
    # generator; name the fix instead.
    if vocab_size is None:
        raise ValueError(
            "Block reuse needs vocab_size to build multimodal cache keys, but "
            "it could not be resolved from the model config. Add this model's "
            "text-config attribute name to resolve_vocab_size() in "
            "tensorrt_llm/_torch/pyexecutor/config_utils.py, or disable block "
            "reuse."
        )

    # Multimodal path: materialize a Python-int list (digest bytes get spliced in below),
    # which flows through the per-element binding fallback. tokens may be a zero-copy numpy
    # int32 view (get_tokens_view) — use tolist() so elements are Python ints, not np.int32.
    chunk = tokens[chunk_start:chunk_end]
    result: list[TokenIdExt] = chunk.tolist() if hasattr(chunk, "tolist") else list(chunk)
    run_metadata = _resolve_multimodal_run_metadata(req)
    if run_metadata is not None:
        return _augment_tokens_with_mm_run_metadata(
            vocab_size,
            result,
            req.multimodal_hashes,
            req.multimodal_uuids,
            run_metadata,
            chunk_start,
            chunk_end,
        )

    return _augment_tokens_with_contiguous_mm_metadata(
        vocab_size,
        result,
        req.multimodal_hashes,
        req.multimodal_uuids,
        req.multimodal_positions,
        req.multimodal_lengths,
        chunk_start,
        chunk_end,
    )


def _augment_tokens_with_prompt_embeds(
    result: list[TokenIdExt],
    prompt_embeds: "PromptEmbeds",
    chunk_start: int,
    rows: tuple[int, int],
    memo: Optional[tuple[list[int], list[Optional[MmItemContext]]]] = None,
) -> list[TokenIdExt]:
    """Key the embedding positions of ``result`` (the prompt slice from ``chunk_start``).

    ``rows``: the ``[lo, hi)`` supplied rows inside that slice (``PromptEmbeds.chunk_rows``).
    The placeholder id stays in the key because some models still read it. ``prompt_embed``
    marks the key as a row, so KV cache events do not report it as a multimodal item.
    ``memo``: the request's row positions and the keys computed so far, filled in place.
    """
    if memo is None:
        memo = (prompt_embeds.positions.tolist(), [None] * prompt_embeds.num_rows)
    positions, keys = memo
    lo, hi = rows
    for row in range(lo, hi):
        offset = positions[row] - chunk_start
        key = keys[row]
        if key is None:
            key = keys[row] = MmItemContext(
                prompt_embeds_block_key(prompt_embeds.row_digest(row), int(result[offset])),
                None,
                prompt_embed=True,
            )
        result[offset] = key
    return result


def _augment_tokens_with_contiguous_mm_metadata(
    vocab_size: int,
    result: list[TokenIdExt],
    multimodal_hashes: Sequence[Sequence[int]],
    multimodal_uuids: Sequence[str | None] | None,
    multimodal_positions: Sequence[int] | torch.Tensor,
    multimodal_lengths: Sequence[int] | torch.Tensor,
    chunk_start: int,
    chunk_end: int,
) -> list[TokenIdExt]:
    # Legacy metadata assumes every item is one contiguous prompt span. Exact
    # run metadata is preferred for video layouts that interleave text tokens.
    positions = _ensure_int64_cpu_tensor(multimodal_positions)
    lengths = _ensure_int64_cpu_tensor(multimodal_lengths)

    item_ends = positions + lengths
    overlap_mask = (item_ends > chunk_start) & (positions < chunk_end)
    overlap_item_indices = torch.nonzero(overlap_mask).flatten()
    for item_idx_tensor in overlap_item_indices:
        item_idx = int(item_idx_tensor)
        pos = positions[item_idx].item()
        length = lengths[item_idx].item()
        overlap_start = max(pos, chunk_start)
        overlap_end = min(pos + length, chunk_end)
        source_offset = overlap_start - pos
        result_offset = overlap_start - chunk_start
        overlap_length = overlap_end - overlap_start
        result[result_offset : result_offset + overlap_length] = gen_multimodal_cache_key_tokens(
            vocab_size,
            _hash_to_digest(multimodal_hashes[item_idx]),
            overlap_length,
            token_offset=source_offset,
            uuid=(
                multimodal_uuids[item_idx]
                if multimodal_uuids is not None and item_idx < len(multimodal_uuids)
                else None
            ),
        )

    return result


def _effective_partial_reuse(requested: bool, supported: bool, manager_name: str) -> bool:
    """Resolve ``enable_partial_reuse`` against a manager's support for it."""
    if requested and not supported:
        logger.warning(
            f"{manager_name} does not support partial-block reuse; forcing "
            f"enable_partial_reuse=False. Full-block reuse is unaffected. This "
            f"manager has pools that are not addressed at tokens_per_block token "
            f"granularity, so a prefix stopping mid-block would inherit boundary "
            f"rows computed from tokens that prefix does not contain."
        )
        return False
    return requested


def _locate_accepted_draft_tokens(requests: List[LlmRequest]):
    num_accepted_draft_tokens = []
    accepted_draft_tokens_indices = []
    rewind_draft_token_separate_adjustments = []
    # for context requests, the py_num_accepted_draft_tokens = 0, and py_num_accepted_draft_tokens_indices = []
    for seq in requests:
        num_accepted_draft_tokens.append(seq.py_num_accepted_draft_tokens)
        rewind_draft_token_separate_adjustments.append(
            seq.py_rewind_draft_token_separate_adjustment
        )
        accepted_draft_tokens_indices.extend(seq.py_num_accepted_draft_tokens_indices)
    batch_size = len(requests)
    num_accepted_draft_tokens_offset = torch.zeros(batch_size + 1, dtype=torch.int32, device="cuda")
    num_accepted_draft_tokens_offset[1:] = torch.cumsum(
        torch.tensor(num_accepted_draft_tokens, dtype=torch.int32), dim=0
    )
    accepted_draft_tokens_indices = torch.tensor(
        accepted_draft_tokens_indices, dtype=torch.int32, device="cuda"
    )
    rewind_draft_token_separate_adjustments = torch.tensor(
        rewind_draft_token_separate_adjustments, dtype=torch.int32, device="cuda"
    )
    return (
        num_accepted_draft_tokens_offset,
        accepted_draft_tokens_indices,
        rewind_draft_token_separate_adjustments,
    )


def _update_kv_cache_draft_token_location(
    cache_manager,
    scheduled_batch: ScheduledRequests,
    attn_metadata: "AttentionMetadata",
    kv_cache_dtype_byte_size: float,
    include_finished_requests: bool = False,
) -> None:
    run_kv_cache_relocation = False
    for request in scheduled_batch.generation_requests:
        # Most steps accept no draft token: test that before the costlier state read.
        if request.py_num_accepted_draft_tokens > 0 and (
            include_finished_requests or request.state != LlmRequestState.GENERATION_COMPLETE
        ):
            if len(request.py_num_accepted_draft_tokens_indices) > 0:
                run_kv_cache_relocation = True
    if not run_kv_cache_relocation:
        return
    requests = scheduled_batch.all_requests()
    (
        accepted_draft_token_offsets,
        packed_accepted_draft_tokens_indices,
        rewind_draft_token_separate_adjustments,
    ) = _locate_accepted_draft_tokens(requests)
    past_key_value_lengths = attn_metadata.kv_lens_cuda[: len(requests)]
    if (
        attn_metadata.kv_cache_block_offsets is not None
        and attn_metadata.host_kv_cache_pool_pointers is not None
        and attn_metadata.host_kv_cache_pool_mapping is not None
    ):
        use_paged_kv_cache = True
    else:
        use_paged_kv_cache = False
    assert use_paged_kv_cache, "Only paged kv cache is supported"
    assert len(set(cache_manager.max_attention_window_vec)) == 1, (
        "Currently, only one max attention window size is supported."
    )
    max_attention_window = cache_manager.max_attention_window_vec[0]
    if max_attention_window is None:
        max_attention_window = cache_manager.max_seq_len

    if use_paged_kv_cache:
        assert len(set(cache_manager.num_kv_heads_per_layer)) == 1, (
            "update_kv_cache_draft_token_location requires uniform num_kv_heads across all layers, "
            f"but got {cache_manager.num_kv_heads_per_layer}"
        )
        local_pool_ids = {
            int(cache_manager.kv_cache_pool_mapping[layer_idx][0])
            for layer_idx in range(cache_manager.num_local_layers)
        }
        assert len(local_pool_ids) == 1, (
            "update_kv_cache_draft_token_location requires all local layers "
            f"in one KV pool, got pools {sorted(local_pool_ids)}"
        )
        layer_specs = getattr(cache_manager, "layer_specs", None)
        if layer_specs is not None:
            if len({(layer.head_dim, layer.dtype) for layer in layer_specs}) != 1:
                raise ValueError(
                    "update_kv_cache_draft_token_location requires uniform head_dim and dtype "
                    "for explicit layer specs"
                )
            if any(set(layer.buffer_roles) != {Role.KEY, Role.VALUE} for layer in layer_specs):
                raise ValueError(
                    "update_kv_cache_draft_token_location requires explicit layer specs "
                    "with only KEY and VALUE buffers"
                )
            # The kernel advances each layer base by one contiguous K/V pair.
            if any(
                int(cache_manager.kv_cache_pool_mapping[layer_idx][1]) != layer_idx
                for layer_idx in range(cache_manager.num_local_layers)
            ):
                raise ValueError(
                    "update_kv_cache_draft_token_location requires explicit layers "
                    "in contiguous local-layer order within the KV pool"
                )
            layer = layer_specs[0]
            head_size_in_bytes = get_size_in_bytes(layer.head_dim, layer.dtype)
        else:
            head_size_in_bytes = int(cache_manager.head_dim * kv_cache_dtype_byte_size)
        pool_idx = local_pool_ids.pop()
        torch.ops.tensorrt_llm.update_kv_cache_draft_token_location(
            accepted_draft_token_offsets,
            packed_accepted_draft_tokens_indices,
            past_key_value_lengths,
            True,
            cache_manager.num_local_layers,
            # Use TP-sharded num_kv_heads (per-rank) instead of the unsharded
            # total so the C++ kernel computes correct strides and grid dims.
            cache_manager.num_kv_heads_per_layer[0],
            head_size_in_bytes,
            cache_manager.max_total_draft_tokens,
            max_attention_window,
            rewind_draft_token_separate_adjustments,
            None,
            cache_manager.kv_cache_pool_pointers[pool_idx],
            attn_metadata.kv_cache_block_offsets[pool_idx],
            cache_manager.max_blocks_per_seq,
            cache_manager.tokens_per_block,
            None,
        )


@maybe_compile(options={"max-autotune": True})
def _copy_per_layer_block_offsets_compiled(
    block_offsets: torch.Tensor,
    copy_idx: torch.Tensor,
    pool_ids: torch.Tensor,
    scales: torch.Tensor,
    layer_offsets: torch.Tensor,
    output: torch.Tensor,
) -> None:
    base = block_offsets[pool_ids[:, :, None], copy_idx[None, None, :], 0, :]
    converted = torch.where(
        base == BAD_PAGE_INDEX,
        BAD_PAGE_INDEX,
        base * scales[:, :, None, None] + layer_offsets[:, :, None, None],
    )
    output.copy_(converted.permute(0, 2, 1, 3))


@maybe_compile(options={"max-autotune": True})
def _overlay_swa_scratch_pages_compiled(
    tables: torch.Tensor,
    pool_ids: torch.Tensor,
    scales: torch.Tensor,
    layer_offsets: torch.Tensor,
    scratch_pages: torch.Tensor,
    block_positions: torch.Tensor,
    scratch_begs: torch.Tensor,
    scratch_ends: torch.Tensor,
    scratch_slots: torch.Tensor,
    num_contexts: torch.Tensor,
) -> None:
    """Point each context row's scratch block range at its scratch slots.

    ``tables`` already holds the converted per-layer pages for every row.
    """
    context_positions = torch.arange(
        scratch_begs.shape[1],
        dtype=torch.int32,
        device=scratch_begs.device,
    )
    active_context = context_positions < num_contexts
    scratch_mask_by_pool = (
        (block_positions >= scratch_begs[:, :, None])
        & (block_positions < scratch_ends[:, :, None])
        & active_context[None, :, None]
    )
    range_index = torch.where(
        scratch_mask_by_pool,
        block_positions - scratch_begs[:, :, None],
        0,
    )
    total_offset = range_index[pool_ids] * scratch_pages[:, :, None, None]
    slot_idx = (total_offset // scales[:, :, None, None]).clamp(max=scratch_slots.shape[-1] - 1)
    slot_id = scratch_slots[pool_ids].gather(-1, slot_idx.long())
    offset = total_offset % scales[:, :, None, None]
    scratch_index = (
        slot_id * scales[:, :, None, None]
        + (offset + layer_offsets[:, :, None, None]) % scales[:, :, None, None]
    )
    converted = tables.permute(0, 2, 1, 3)
    scratch_mask = scratch_mask_by_pool[pool_ids] & (converted == BAD_PAGE_INDEX)
    tables.copy_(torch.where(scratch_mask, scratch_index, converted).permute(0, 2, 1, 3))


def _rewind_context_cursor(req: LlmRequest, reuse: int) -> None:
    """Pull a context cursor back to a shallower prefix. ``setPrepopulatedPromptLen``
    only moves forward, so leave the forward case to it -- it re-floors chunk size too.
    """
    if reuse < req.context_current_position:
        req.context_current_position = reuse


def _settle_context_cursor(req: LlmRequest, reuse: int, tokens_per_block: int) -> None:
    """Point a context cursor at a ``reuse``-token prefix, chunk included.

    The chunk is position-relative, so moving the position without it leaves the
    pair describing two different ranges -- a request re-entering after a
    narrowed chunk comes back with ``position + chunk`` short of ``prompt_len``,
    silently chunked. Spanning to the end is the right floor: the chunked
    scheduler overwrites it, and the non-chunked path wants exactly this value.
    """
    # ``reuse`` is ``num_committed_tokens``: the locally matched prefix alone. A
    # prefix served from outside the manager (a connector's load, or a staging
    # fetch the request resumes from) is held -- pages, and the cache's
    # ``history_length`` -- but not yet committed when the first chunk settles:
    # the commit after a context step covers it. Settling a re-entering first
    # chunk on the commit depth alone therefore points it below KV the cache
    # holds, and ``history_length`` cannot be lowered to agree.
    reuse = max(reuse, req.py_served_prefix_end)
    _rewind_context_cursor(req, reuse)
    # The native setter aligns the existing chunk against the new prefix.
    # Seed the full suffix so a zero or shortened chunk cannot round below reuse.
    req.context_chunk_size = req.prompt_len - reuse
    req.set_prepopulated_prompt_len(reuse, tokens_per_block)
    req.context_chunk_size = req.context_remaining_length


def _requests_prompt_logprobs(req: LlmRequest) -> bool:
    """Whether ``req`` requests prompt logprobs (requiring full prompt forward).

    Accepts non-negative ``int`` values (including ``bool``, which
    ``SamplingParams`` and ``context_logits_plan`` also accept as enabled)
    while ignoring ``None``, negative sentinels, and unset test ``Mock``
    attributes.
    """
    prompt_logprobs = getattr(req, "py_prompt_logprobs", None)
    return isinstance(prompt_logprobs, int) and prompt_logprobs >= 0


def _spec_recompute_claim_limit(
    req: LlmRequest,
    *,
    tail: int,
    tokens_per_block: int,
    is_draft: bool,
) -> int | None:
    """Reuse-claim cap leaving at least ``tail`` prompt tokens to recompute.

    Hidden-state drafters (DFlash/DSpark) capture target hidden states only
    for tokens that pass through a target forward, so a prefix-cache hit
    starves the drafter and acceptance length drops (measured -15% AL at a
    100% hit rate). Capping the reuse claim (not rewinding after it) keeps the
    recompute sound for sliding-window layers: the core prunes a match to an
    endpoint whose required pages exist, whereas a post-claim rewind walks the
    cursor into spans whose pages an SWA life cycle never onboarded.

    ``tail`` is the manager's ``_spec_recompute_tail`` (see __init__). Returns
    None for no cap, 0 for a full re-prefill (``tail`` < 0), else the
    block-aligned claim limit.
    """
    if not tail or is_draft or req.is_dummy:
        return None
    if tail < 0:
        return 0
    return max(0, (req.prompt_len - tail) // tokens_per_block * tokens_per_block)


def _swa_branch_snapshot_point(
    divergence: int,
    num_lookup_tokens: int,
    reused: int,
    prompt_len: int,
    alignment: int,
) -> Optional[int]:
    """Return the fork to commit, or None when committing there gains nothing.

    ``divergence`` is where the prompt leaves the radix tree before any pruning,
    and ``reused`` is the prefix the cache actually reused.
    """
    # The whole lookup range matched, so there is no fork here.
    if divergence >= num_lookup_tokens:
        return None
    # Align down: tokens past a block boundary come from a partial-match child
    # rather than a confirmed shared prefix, and an unaligned commit takes the
    # partial-block snapshot path.
    point = divergence // alignment * alignment
    # Nothing to share, or reuse already reached the fork and its window is in
    # the tree, or the point is the prompt end, which is committed anyway.
    if point == 0 or point <= reused or point >= prompt_len:
        return None
    return point


_DEVICE_PAGE_TABLE_ENV = "TLLM_KVCM_V2_DEVICE_PAGE_TABLE"
_ENV_TRUE = frozenset(("1", "true", "on", "yes"))
_ENV_FALSE = frozenset(("0", "false", "off", "no"))


def _use_device_page_table(host_block_offsets: torch.Tensor) -> bool:
    """Whether the per-step page table must be expanded from device memory.

    ``copyBatchBlockOffsetsToDevice`` dereferences the host page table (and
    ``index_scales``/``kv_offset``) from *inside* the kernel, so it only works
    while those allocations are mapped into the GPU's address space. Pageable
    memory never is, and Confidential Compute does not map host memory at all,
    so pinning would not make the kernel safe there either. ``auto`` therefore
    keys off :func:`prefer_pinned`, the allocation policy whose CC-mode
    ``False`` first exposed the mismatch (NVBug 6248648).
    """
    setting = os.getenv(_DEVICE_PAGE_TABLE_ENV, "auto").strip().lower()
    if setting in _ENV_TRUE:
        return True
    if setting in _ENV_FALSE:
        return False
    if setting != "auto":
        raise ValueError(
            f"{_DEVICE_PAGE_TABLE_ENV} must be 'auto', one of "
            f"{sorted(_ENV_TRUE)}, or one of {sorted(_ENV_FALSE)}; got {setting!r}"
        )
    return not prefer_pinned() or not host_block_offsets.is_pinned()


def _check_page_table_is_gpu_addressable(**tensors: torch.Tensor) -> None:
    """Fail at startup instead of with an async illegal access mid-run.

    See :func:`_use_device_page_table` for the contract being checked. Without
    this the symptom is a CUDA fault reported at an arbitrary later point --
    in NVBug 6248648 it surfaced as an unrelated CUDA graph teardown abort.
    """
    pageable = sorted(name for name, tensor in tensors.items() if not tensor.is_pinned())
    if pageable:
        raise RuntimeError(
            f"KVCacheManagerV2 page-table tensors {pageable} are pageable, but "
            "copyBatchBlockOffsetsToDevice dereferences them from the GPU. The native "
            "path also requires a host mapping in the GPU address space, which CC does "
            f"not provide even for pinned memory. Set {_DEVICE_PAGE_TABLE_ENV} to "
            "'auto' or '1' to expand the page table from device memory instead."
        )


class _BasePageTableMaterializer:
    """Materialize batch-dense tables from V2's stable base-page rows.

    The native kernel pulls the batch's page-table rows straight out of host
    memory over the zero-copy mapping when all inputs are GPU-addressable. CC
    gathers stable rows on the host and moves those base indices through a
    runtime-managed H2D copy before invoking that same K/V expansion kernel.
    Pinned snapshots can invoke the kernel directly from their dense host
    staging. This deliberately shares materialization semantics without
    forcing the established non-CC paths through the CC transport policy.

    Deleting that gather needs KVCM to report which stable rows changed since
    the previous step; both the gather and the upload would then shrink to the
    dirty rows. That is the intended follow-up. The upload is issued separately
    for each pool and skips the unused V plane, minimizing H2D volume. CUDA does
    not guarantee host-asynchronous ``cudaMemcpy2DAsync`` from pageable memory,
    however, so its CPU critical-path cost must be measured on CC hardware.
    """

    def __init__(
        self,
        host_block_offsets: torch.Tensor,
        stream: torch.cuda.Stream,
        index_scales: Optional[torch.Tensor] = None,
        kv_offset: Optional[torch.Tensor] = None,
        allocate_device_source: bool = True,
        output_row_capacity: Optional[int] = None,
    ) -> None:
        assert host_block_offsets.ndim == 4 and host_block_offsets.shape[2] == 2
        self._host_block_offsets = host_block_offsets
        self._host_base_page_indices = host_block_offsets[:, :, 0, :]
        self._num_pools, self._row_capacity, self._max_blocks_per_seq = (
            self._host_base_page_indices.shape
        )
        self._stream = stream
        self._device = stream.device
        if (index_scales is None) != (kv_offset is None):
            raise ValueError("index_scales and kv_offset must be provided together")
        self._index_scales = index_scales
        self._kv_offset = kv_offset
        self._use_device_staging = _use_device_page_table(host_block_offsets)
        self._use_device_expansion = index_scales is not None and self._use_device_staging
        if index_scales is not None and not self._use_device_expansion:
            _check_page_table_is_gpu_addressable(
                host_kv_cache_block_offsets=host_block_offsets,
                index_scales=index_scales,
                kv_offset=kv_offset,
            )
        self._index_scales_device = (
            index_scales.to(device=self._device) if self._use_device_expansion else None
        )
        self._kv_offset_device = (
            kv_offset.to(device=self._device) if self._use_device_expansion else None
        )
        if self._use_device_expansion:
            # Cross-attention broadcasts source beam zero to multiple output beams.
            output_row_capacity = (
                self._row_capacity if output_row_capacity is None else output_row_capacity
            )
            self._identity_copy_idx_device = torch.arange(
                output_row_capacity,
                dtype=torch.int32,
                device=self._device,
            )
            # Only plane 0 is initialized by the pitched H2D. The existing
            # expansion kernel reads exactly that plane and materializes both
            # K and V in its destination.
            self._device_base_page_rows = (
                torch.empty(
                    (self._num_pools, output_row_capacity, 2, self._max_blocks_per_seq),
                    dtype=host_block_offsets.dtype,
                    device=self._device,
                )
                if allocate_device_source
                else None
            )
        else:
            self._identity_copy_idx_device = None
            self._device_base_page_rows = None

    @property
    def uses_device_expansion(self) -> bool:
        return self._use_device_expansion

    @property
    def uses_device_staging(self) -> bool:
        """Whether host pointers must be hidden behind runtime-managed H2D copies."""
        return self._use_device_staging

    def _prepare_host_rows(
        self,
        num_seqs: int,
        *,
        num_blocks: Optional[int] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Prepare the dense destination used by a native host-row gather.

        A fresh output is the default because an asynchronous H2D may still be
        reading iteration N after the overlap scheduler starts iteration N+1.
        ``out`` is a reusable, base-aligned staging tensor: it must already
        own enough storage for the exact batch shape, is resized in place, and
        is populated. The resize is forbidden from reallocating so its pinned
        state cannot change. Callers supplying it must externally order its
        reuse.
        """
        num_blocks = self._max_blocks_per_seq if num_blocks is None else num_blocks
        assert 0 < num_blocks <= self._max_blocks_per_seq
        expected_shape = (self._num_pools, num_seqs, 2, num_blocks)
        if out is None:
            rows = torch.empty(
                expected_shape,
                dtype=self._host_base_page_indices.dtype,
                device="cpu",
                # Fresh staging on the device path must be pageable: this raw
                # CUDA copy is not visible to PyTorch's pinned allocator, so a
                # freshly freed pinned buffer could otherwise be recycled while
                # the transfer is still in flight. Reusable caller-owned pinned
                # staging has an explicit lifetime/reuse contract instead.
                pin_memory=prefer_pinned() and not self._use_device_staging,
            )
        else:
            assert out.ndim == 4
            assert out.shape[0] == self._num_pools and out.shape[2:] == (2, num_blocks)
            assert out.device.type == "cpu" and out.dtype == self._host_base_page_indices.dtype
            assert out.is_contiguous() and out.storage_offset() == 0, (
                "out must be a contiguous, base-aligned staging tensor"
            )
            required_storage_bytes = math.prod(expected_shape) * out.element_size()
            available_storage_bytes = out.untyped_storage().nbytes()
            if available_storage_bytes < required_storage_bytes:
                raise ValueError(
                    f"out storage holds {available_storage_bytes} bytes, "
                    f"but gathering {expected_shape} requires {required_storage_bytes}"
                )
            data_ptr = out.data_ptr()
            was_pinned = out.is_pinned()
            out.resize_(expected_shape)
            if out.data_ptr() != data_ptr:
                raise RuntimeError("out resize unexpectedly reallocated storage")
            if out.is_pinned() != was_pinned:
                raise RuntimeError("out resize unexpectedly changed pinned state")
            rows = out

        return rows

    def _gather_host_rows(
        self,
        copy_idx: torch.Tensor,
        *,
        num_blocks: Optional[int] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Snapshot ``copy_idx`` rows in batch order with native row copies."""
        assert copy_idx.ndim == 1 and copy_idx.device.type == "cpu"
        num_blocks = self._max_blocks_per_seq if num_blocks is None else num_blocks
        rows = self._prepare_host_rows(copy_idx.shape[0], num_blocks=num_blocks, out=out)
        gather_base_page_rows(self._host_block_offsets, rows, copy_idx, num_blocks)
        return rows

    def _get_device_conversion_metadata(self) -> Tuple[torch.Tensor, torch.Tensor]:
        # These immutable copies are built before any CUDA graph capture and
        # may therefore be consumed safely from every materialization stream.
        assert self._index_scales_device is not None and self._kv_offset_device is not None
        return self._index_scales_device, self._kv_offset_device

    def copy_gathered_rows_to(
        self,
        dst_tensor: torch.Tensor,
        host_rows: torch.Tensor,
        *,
        device_source: Optional[torch.Tensor] = None,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        """Expand already-dense host base rows into the attention ABI."""
        assert self._use_device_expansion
        assert host_rows.ndim == 4 and host_rows.device.type == "cpu" and host_rows.is_contiguous()
        num_pools, num_seqs, kv_factor, num_blocks = host_rows.shape
        assert kv_factor == 2
        assert dst_tensor.ndim == 4 and dst_tensor.is_cuda
        assert dst_tensor.shape[0] == num_pools == self._num_pools
        assert dst_tensor.shape[1] >= num_seqs and dst_tensor.shape[2] == 2
        assert dst_tensor.shape[3] == num_blocks
        if num_seqs == 0:
            return
        assert num_blocks % 4 == 0, "blocks per sequence must be a multiple of 4"
        assert self._identity_copy_idx_device is not None
        assert num_seqs <= self._identity_copy_idx_device.numel(), (
            "Batch rows exceed the materializer's output row capacity"
        )
        assert self._index_scales is not None and self._kv_offset is not None
        stream = self._stream if stream is None else stream

        with torch.cuda.stream(stream):
            source = (
                torch.empty_like(host_rows, device=self._device)
                if device_source is None
                else device_source
            )
            assert source.ndim == 4 and source.is_cuda and source.is_contiguous()
            assert source.shape[0] == num_pools and source.shape[1] >= num_seqs
            assert source.shape[2:] == (2, num_blocks)
            copy_base_page_rows_to_device(
                host_rows,
                source,
                num_seqs,
                stream.cuda_stream,
            )
        copy_idx = self._identity_copy_idx_device[:num_seqs]
        index_scales, kv_offset = self._get_device_conversion_metadata()

        copy_batch_block_offsets_to_device(
            source,
            dst_tensor,
            copy_idx,
            index_scales,
            kv_offset,
            stream.cuda_stream,
        )

    def copy_block_offsets_to(
        self,
        dst_tensor: torch.Tensor,
        copy_idx: torch.Tensor,
        *,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        """Materialize the attention ABI ``[pool, batch, K/V, block]`` table."""
        assert self._use_device_expansion
        assert dst_tensor.ndim == 4 and dst_tensor.is_cuda
        num_pools, _, kv_factor, max_blocks_per_seq = dst_tensor.shape
        assert num_pools == self._num_pools and kv_factor == 2, (
            f"dst_tensor has {num_pools} pools and kv factor {kv_factor}, "
            f"expected {self._num_pools} and 2"
        )
        assert max_blocks_per_seq <= self._max_blocks_per_seq, (
            f"dst_tensor holds {max_blocks_per_seq} blocks per sequence, "
            f"but the stable table holds only {self._max_blocks_per_seq}"
        )
        num_seqs = copy_idx.shape[0]
        if num_seqs == 0:
            return
        assert max_blocks_per_seq % 4 == 0, "blocks per sequence must be a multiple of 4"
        assert self._index_scales is not None and self._kv_offset is not None
        stream = self._stream if stream is None else stream

        host_rows = self._gather_host_rows(
            copy_idx,
            num_blocks=max_blocks_per_seq,
        )
        device_source = (
            self._device_base_page_rows if max_blocks_per_seq == self._max_blocks_per_seq else None
        )
        self.copy_gathered_rows_to(
            dst_tensor,
            host_rows,
            device_source=device_source,
            stream=stream,
        )


_InitT = TypeVar("_InitT", bound=Callable[..., None])


def _withdraws_remote_donation_on_error(init: _InitT) -> _InitT:
    """Wrap ``__init__`` so a construction that raises undoes what it set up (``_abandon_construction``).

    Every subclass's ``__init__`` is wrapped too (``KVCacheManagerV2.__init_subclass__``), so that its own finalization
    after ``super().__init__()`` is guarded; the outermost wrapper does the cleanup, and ``shutdown()`` inside it leaves
    the donation to that cleanup.
    """

    @functools.wraps(init)
    def wrapper(self: "KVCacheManagerV2", *args: Any, **kwargs: Any) -> None:
        if self.__dict__.get("_guarding_construction", False):
            init(self, *args, **kwargs)
            return
        self._guarding_construction = True
        try:
            init(self, *args, **kwargs)
        except BaseException as error:
            self._abandon_construction(error)
            raise
        finally:
            self._guarding_construction = False

    return cast(_InitT, wrapper)


def resolve_fork_join_attn(
    num_locality_domains: int,
    enable_locality_domains: bool,
    *,
    runtime_enabled: bool,
    mock_localization: bool,
) -> bool:
    """Whether attention forks one stream per locality domain.

    A localized KV cache needs the locality domain runtime to fork; mock
    localization keeps the split cache on one stream, and a disabled runtime
    with the flag on is a configuration error rather than a silent downgrade.
    """
    if num_locality_domains <= 1 or not enable_locality_domains:
        return False
    if runtime_enabled:
        # Balanced generation dispatch splits rows in half (runner.py).
        if num_locality_domains != 2:
            raise ValueError(
                "fork-join attention supports exactly 2 locality domains; "
                f"got {num_locality_domains}"
            )
        return True
    if mock_localization:
        logger.info(
            "Mock localization: KV cache split across %d domains, attention stays on one stream",
            num_locality_domains,
        )
        return False
    raise RuntimeError(
        "enable_locality_domains=True, but locality domain execution is disabled on this "
        "device (DISABLE_LOCALITY_DOMAINS=1 or no runtime support), so the KV cache would "
        "be localized without matching streams"
    )


@dataclass(slots=True)
class _BlockOffsetPatch:
    staging: torch.Tensor
    image: np.ndarray
    event: torch.cuda.Event
    pending: bool = False


class KVCacheManagerV2(BaseResourceManager):
    gen_preemption_headroom: int = 0
    # kv_cache_config.enable_kv_pool_rebalance; on the class for instances built without __init__.
    enable_kv_pool_rebalance: bool = False
    # The model's generation-init completion reservation opt-in
    # (RuntimeHooks.disagg_gen_completion_reservation, passed by the KV cache creator).
    gen_completion_reservation: bool = False
    # Active only inside a forward hot reload that keeps the prefix cache.
    _fhr_keep_cache_scope: Optional[_ForwardHotReloadKeepCacheScope] = None
    # Block keys carry prompt_embeds rows (_augment_tokens_for_block_reuse); managers
    # without this flag get the embedding identity through the cache salt instead.
    keys_prompt_embeds_rows: bool = True
    # Host memory this rank donates to remote cache levels (remote_cache_config.donor); closed by shutdown().
    _remote_donor: Optional["RemoteMemDonor"] = None
    _donation_prefers_gpu_node: bool = True
    # The remote config of a donation this manager owns, started or not; a failure leaves its marker.
    _planned_donation: Optional[RemoteCacheConfig] = None
    # True while a __init__ wrapped by _withdraws_remote_donation_on_error runs.
    _guarding_construction: bool = False
    # Filled lazily by _cold_pool_group_membership(); the grouping is fixed after construction.
    # Declared on the class so it is present even when an instance is built without running __init__.
    _cold_pool_group_membership_cache: Optional[tuple[tuple[int, frozenset[int]], ...]] = None
    # Per-request (served, recomputed) alignment forfeits awaiting the request's first
    # forward. Created on first use; declared on the class like the cache above.
    _pending_alignment_forfeits: Optional[dict[int, tuple[int, int]]] = None
    # Declared on the class for the same reason: prepare_context and the
    # connector-reservation cap read it on instances tests build without
    # running __init__. Zero disables the spec recompute tail.
    _spec_recompute_tail: int = 0
    # Set by the executor; see `set_first_token_close_out`.
    _first_token_closes_out: bool = False
    #: Whether the executor can schedule a pass before the previous one's
    #: results are processed: under the overlap scheduler or pipeline
    #: parallelism. Set in `__init__`; True is the conservative default.
    _schedules_before_results: bool = True
    #: Decode steps the executor can schedule for a request after the one that
    #: produced its last token. Under the overlap scheduler alone the executor
    #: marks a request that its pending decode completes
    #: (`_update_generation_requests_that_will_complete_next_iteration`), so a
    #: request that stops at its output limit takes no further step. That check
    #: assumes one token per step, so with speculation a step that accepts
    #: drafts can finish a request the next pass already holds. Pipeline
    #: parallelism stays conservative. Set in `__init__`; 1 is the conservative
    #: default.
    _steps_past_final_token: int = 1
    # GUARANTEED_NO_EVICT ledger state, declared on the class for the same reason.
    _reserves_completion: bool = False
    _completion_capacity: int | None = None
    _completion_waiter_seq: int | None = None
    # Ledger blocks kept free for the attention DP pad dummy; 0 without attention DP.
    _completion_adp_dummy_blocks: int = 0
    # Slots per GPU pool the ledger keeps free so a resume stays under max_util_for_resume.
    _completion_resume_slots: dict[int, int] | None = None
    # Staging rows per batch for recurrent-state snapshots taken inside the
    # forward (the GDN cache manager's in-forward snapshots); 0 = none.
    inforward_snapshot_rows: int = 0
    # The group sharing this manager's target attention blocks.
    dkv: Optional[Dkv] = None
    # Native layer IDs whose local heads store all tokens in each logical block.
    independent_draft_layer_ids: frozenset[int] = frozenset()
    # Block width of a drafter whose layers share this manager, else 0.
    _shared_draft_block_width: int = 0
    # Deferred KvCache closes of finished generation-only requests (enable_deferred_close);
    # __init__ gives each instance its own queue.
    _defer_close_enabled: bool = False
    _deferred_closes: "deque[tuple[int, _KVCache]] | tuple[()]" = ()
    # Local layer id -> storage of the draft-owned layers a subclass appends
    # after the layers it describes itself (KimiK3HybridCacheManager).
    # Empty when ``layer_specs`` describes every layer.
    _appended_draft_layer_specs: dict[int, KVCacheLayerSpec] = {}

    _numa_local_pinned_buffers: bool = False

    # Standalone-drafter opt-ins (DRAFT_KV_OPT_IN_KWARGS); off for instances built without __init__.
    _draft_kv_reserve_guard: bool = False
    _draft_pool_fixes: bool = False

    @classmethod
    def accepts_appended_draft_layers(cls) -> bool:
        """Whether the KV cache creator may append a standalone drafter's
        layers (``layer_specs``) after this manager's target layers.

        This plain manager takes its target layers through ``layer_specs``
        and accepts the drafter's right after them; subclasses that lay out
        layers themselves (sparse attention, hybrid models) stay refused
        until they override this to hold the drafter's on their terms.
        """
        return cls is KVCacheManagerV2

    # Whether the manager lays out its target layers itself, so that
    # ``layer_specs`` carries only a drafter's layers appended after them.
    describes_own_target_layers: bool = False
    # Whether a drafter's appended layers are paged with the target's
    # ``kv_factor`` instead of the one in their own layer spec.
    appended_draft_layers_use_target_kv_factor: bool = False

    def is_local_recurrent_layer(self, local_layer_idx: int) -> bool:
        """Whether this rank's local layer stores recurrent state."""
        return False

    @property
    def spec_recompute_tail(self) -> int:
        """Prompt-tail tokens recomputed on a prefix hit for a hidden-state
        drafter: 0 off, -1 the whole prompt."""
        return self._spec_recompute_tail

    @property
    def _kv_alloc_extra_tokens(self) -> int:
        """Tokens a request is allocated beyond its history for spec decoding.

        ``num_extra_kv_tokens`` is the position-side count; a shared drafter's
        block must also fit in the allocation.
        """
        return max(self.num_extra_kv_tokens, self._shared_draft_block_width)

    # Mixed-precision state as seen by instances built without __init__;
    # _init_mixed_precision assigns fresh per-instance values.
    mixed_precision_low_dtype: DataType | None = None
    mixed_precision_high_layers: dict[int, int] = {}
    mixed_precision_high_dtype: DataType | None = None
    # A subclass opts in, and its own subclasses inherit that; the base class always supports it.
    _supports_mixed_precision_kv = False
    # True when the manager's own pool already holds the history in the mixed-precision low format.
    _own_pool_is_mixed_precision_low = False
    # KvCacheConfig.mixed_precision_reuse; "strict" is plain reuse, as without mixed precision.
    mixed_precision_reuse = "strict"
    # Request id -> length of the prefix it reused without the high-precision last-N window
    # (0: none), set by its first resume; those window tokens read the history.
    _mixed_precision_low_prefix_len: dict[int, int] = {}
    _reserves_disagg_completion: bool = False
    # Whether max_seq_len is lowered to fit the free pool; see `_clamp_max_seq_len_to_completion_pool`.
    _clamps_to_completion_pool: bool = False
    _disagg_completion_capacity: int | None = None
    _completion_waiter: int | None = None
    # Disaggregated completion reservation (see __init__): a logical bound in
    # ledger blocks per admitted request, and the GPU slots one ledger block
    # takes in each pool group. Declared on the class for instances built
    # without __init__; __init__ assigns fresh per-instance dicts, and only
    # `_reserves_disagg_completion` lets anything write the limits.
    _disagg_completion_limits: dict[int, int] = {}
    _disagg_completion_pool_counts: dict[int, int] = {}
    # Ledger blocks the free GPU pool holds for one completion bound, measured at construction
    # and again after warmup where `_clamps_to_completion_pool`; None otherwise.
    _disagg_completion_cap_blocks: Optional[int] = None
    # Whether the post-warmup remeasure lowered max_seq_len below the length the
    # executor and sampler were sized with; generation-init requests are then
    # held to it on arrival (see `cap_to_clamped_max_seq_len`).
    _disagg_max_seq_len_clamped_after_warmup: bool = False
    # Scheduling pass of admission-time connector answers (see
    # `query_connector_at_admission`), on the class for the same reason: the
    # connector prefix path reads it on instances tests build without __init__.
    _connector_admission_epoch: int = 0
    # Read by KvCacheCreator: a subclass that overrides the context
    # commit/history protocol opts out of generic reuse-match backoff.
    _supports_reuse_match_backoff = True
    # The same question for a separate one-model draft pool, which holds only
    # the speculation layers and may therefore support the protocol when the
    # pool holding the model's own layers does not.
    _supports_draft_reuse_match_backoff = True
    # Set by a subclass whose target truncates reuse to a coarse grid, where the
    # draft's one-token backoff costs it a whole interval. Takes effect only
    # with TLLM_DRAFT_REUSE_SKIP_BACKOFF=1; see _skips_draft_reuse_backoff.
    _drop_advisory_draft_lookahead = False
    # A subclass whose pools are not all addressed at `tokens_per_block` token
    # granularity opts out of *partial*-block reuse. Full-block reuse stays on.
    #
    # Partial reuse hands a sequence a prefix that stops mid-block. That is sound
    # only if every pool of that layer maps token i to a fixed slot derivable from
    # i alone. A pool holding one row per N tokens, or one row pooled *over* a
    # window of tokens, does not: its boundary row is a function of tokens the
    # matched prefix does not include, so the new sequence inherits a row that was
    # computed from a longer sequence than its own. Nothing raises -- the row is
    # well-formed, just not the row this sequence would have produced -- so the
    # symptom is a small perturbation that flips an argmax a couple of steps into
    # decode, which reads as ordinary sampling variation rather than as a bug.
    _supports_partial_reuse = True
    # The lender sharing.attach_lender installs, one per manager for its life; None without one.
    # On the class so it exists without running __init__.
    _sharing = None
    # Branch snapshots (block_reuse_config.enable_branch_snapshot); declared on
    # the class for instances built without running __init__.
    _commit_branch_snapshots = False
    _record_branch_snapshots = False
    # Request id -> points of its prompt that requests waiting for its prefix
    # need snapshotted (request_prefix_snapshot); kept apart from the request's
    # own expect_snapshot_points, which other code rewrites. Created on first use.
    _waiter_snapshot_points: Optional[Dict[int, set[int]]] = None
    # A subclass opts in, and its own subclasses inherit that; the base class always supports it.
    _supports_defer_decode_resize: bool = False
    # Deferred decode resize and disaggregated preallocation state; declared on
    # the class so stubs built without __init__ read safe defaults.
    # __init__ replaces every map with a fresh per-instance dict and resets
    # _defer_decode_resize_flag to None so eligible instances auto-enable it.
    _enable_kv_pool_rebalance: bool = False
    _defer_decode_resize_flag: Optional[bool] = False
    _swa_life_cycles_cached: list[tuple[int, int]] | None = None
    _lazy_max_cap: Optional[int] = None
    _disagg_prealloc_tokens_cached: int = 0
    _disagg_prealloc_warned: bool = False
    _logical_cap: dict[int, int] = {}
    _cpp_cap: dict[int, int] = {}
    _prealloc_floor_cpp: dict[int, int] = {}
    _next_swa_sync_hist: dict[int, int] = {}
    _deferred_hist_len: dict[int, int] = {}
    _disagg_prealloc_credit: dict[int, int] = {}
    _disagg_prealloc_inflight_used: dict[int, int | list[int]] = {}
    # Declared on the class so managers built without __init__ have no layer specs.
    layer_specs: Optional[Tuple["KVCacheLayerSpec", ...]] = None
    # A subclass whose extra buffers may join explicit layer specs (draft layers then get their own lifecycle).
    hosts_unified_draft_layers: bool = False
    # Layer specs coalesce NVFP4 data and scales apart; a subclass addressing its pools by size opts out.
    _separate_nvfp4_coalescing: bool = True
    # Declared regions and, once laid out, the ownership of their buffers; see region_layout.
    _region_layout: Optional[RegionLayout] = None
    # In-flight prefix sharing counters, logged by managers that report them:
    # scheduler passes a request waited for a prefix (count_prefix_waits),
    # distinct snapshot points asked of prefix owners, and those committed.
    _inflight_prefix_deferrals_total = 0
    _inflight_prefix_points_requested_total = 0
    _inflight_prefix_points_taken_total = 0
    # Sizing of sparse attention history offloaded to host memory; None without
    # offload. Declared on the class so it is present even when an instance is
    # built without running __init__.
    _sparse_kv_offload: Optional[SparseKvCacheOffloadConfig] = None
    # Host history pages admitted requests hold through their last token; None
    # unless offload runs with no host or disk level below the hot one.
    _host_history_reservations: Optional[HostHistoryReservations] = None
    # Whether the configured tiers have a level below the GPU, and whether all of them are remote levels, which retire
    # at run time when a transfer or their donor fails (see can_evict).
    _can_evict: bool = False
    _only_remote_below_gpu: bool = False
    # Host history pages the smallest rank's pool has for requests once dummy
    # requests are set aside, the most one request can be given; None when no
    # rank offloads sparse history.
    _host_history_capacity_blocks: Optional[int] = None
    # Host bytes the host-backed sparse pools may take; 0 without offload.
    _host_history_budget: int = 0
    # Host bytes the history pools need for the manager's constraint batches, such
    # as one max_seq_len request; 0 without offload.
    _host_history_floor_bytes: int = 0
    # Host bytes automatic sizing may pin on this rank beside an explicit host
    # tier; inf until offload plans its history.
    _host_pinnable_bytes: float = float("inf")
    # Host bytes automatic history sizing keeps for the host cache tier.
    _host_tier_reserve_bytes: int = 0
    # Whether the automatic host tier takes the host memory the automatically
    # sized history pools leave, and so grows once they report what they pinned.
    _host_tier_follows_history: bool = False
    # Device bytes offload allocates once for max_batch_size rows, outside the
    # pools and the arenas, and the pinned host bytes of the Batch's staging
    # copy; 0 without offload.
    _sparse_batch_buffer_bytes: int = 0
    _sparse_batch_staging_bytes: int = 0
    # The manager config offload is sized from, built once with a placeholder
    # device quota; None until offload sizing first asks for it.
    _offload_sizing_config: Optional[KVCacheManagerConfigPy] = None
    # Opt-in (RuntimeHooks.skip_unchanged_draft_block_offsets): copy_batch_block_offsets skips a decode-only copy
    # whose destination, copied rows and the rows' host page indices equal the previous copy's into that
    # destination (see _block_offsets_unchanged). On the class so it exists without running __init__. Named apart
    # from the MiniMax-M3 MSA manager's own skip_unchanged_block_offsets, which this guard does not follow.
    skip_unchanged_draft_block_offsets: bool = False
    _block_offset_guard: Optional[dict] = None
    _block_offset_host: Optional[np.ndarray] = None
    # With skip_unchanged_draft_block_offsets, opt-in (RuntimeHooks.patch_unchanged_draft_block_offsets): a
    # decode-only copy whose destination view and rows equal the last copy's and whose rows' page indices differ in
    # at most BLOCK_OFFSET_PATCH_MAX entries rewrites those rows from host-transformed values with one host-to-device
    # row copy per pool instead of the copy kernel (see _patch_block_offsets).
    patch_unchanged_draft_block_offsets: bool = False
    BLOCK_OFFSET_PATCH_MAX = 64
    BLOCK_OFFSET_PATCH_SLOTS = 8
    _block_offset_patch_ring: Optional[list[_BlockOffsetPatch | None]] = None
    _block_offset_images: Optional[dict] = None
    block_offset_patches: int = 0
    # On the class for instances built without running __init__.
    _keep_growth_block = False
    # Context-MLA admission token cap attached by KvCacheCreator after capacity
    # estimation; None when uncapped or before final sizing.
    fp8_ctx_mla_kv_len_cap: Optional[int] = None
    # Monotonic counter bumped whenever expand_from_estimation() grows this
    # manager's pools in place, so FMHA libraries that cache get_buffers()
    # views per manager invalidate estimation-sized views.
    pool_generation: int = 0

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        init = cls.__dict__.get("__init__")
        if init is not None:
            cls.__init__ = _withdraws_remote_donation_on_error(init)

    @_withdraws_remote_donation_on_error
    def __init__(
        self,
        kv_cache_config: KvCacheConfig,
        kv_cache_type: CacheTypeCpp,
        *,
        num_layers: int,
        num_kv_heads: Union[int, List[Optional[int]]],
        head_dim: Union[int, List[int]],
        tokens_per_block: int,
        # Note that max_seq_len is not necessarily equal to kv_cache_config.num_tokens.
        # It's derived from the model's BuildConfig for consistency with the C++ backend.
        max_seq_len: int,
        max_batch_size: int,
        mapping: Mapping,
        dtype: DataType = DataType.HALF,
        spec_config=None,
        layer_mask: Optional[List[bool]] = None,
        vocab_size: int = None,
        max_num_tokens: int = 8192,
        model_config: Optional[ModelConfigCpp] = None,
        max_beam_width: int = 1,
        max_copy_beam_width: Optional[int] = None,
        is_draft: bool = False,
        kv_connector_manager: Optional[KvCacheConnectorManager] = None,
        execution_stream: Optional[torch.cuda.Stream] = None,
        is_disagg: bool = False,
        enable_stats: bool = False,
        enable_locality_domains: bool = False,
        num_reserved_index_slots: int = 1,
        disable_overlap_scheduler: bool = False,
        kv_events_config: Optional[KVEventsConfig] = None,
        is_estimating_kv_cache: bool = False,
        cold_page_codec_provider: Optional[object] = None,
        joint_kv_cache_reuse: bool = False,
        max_cuda_graph_batch_size: Optional[int] = None,
        layer_specs: Optional[Sequence[KVCacheLayerSpec]] = None,
        sparse_kv_offload_config: Optional[SparseKvCacheOffloadConfig] = None,
        shared_draft_block_width: Optional[int] = None,
        remote_donor: Optional["RemoteMemDonor"] = None,
        gen_preemption_headroom: int = 0,
        draft_kv_reserve_guard: bool = False,
        draft_pool_fixes: bool = False,
        gen_completion_reservation: bool = False,
        guaranteed_no_evict: bool = False,
        enable_dkv: bool = False,
        numa_local_pinned_buffers: bool = False,
        **kwargs,
    ) -> None:
        """Initialize the V2 KV cache manager.

        Args:
            numa_local_pinned_buffers: Prefer the GPU's NUMA node for the standard
                pinned host block table. Custom layouts control their own allocation.
                Defaults to False.
        """
        # A donation started before this manager (remote_donor.start_donation) is owned from here and closed by
        # shutdown(). A draft manager gets the target's donation only to wait for it before measuring host memory.
        remote_config = kv_cache_config.remote_cache_config
        self._startup_remote_donor = remote_donor
        if not is_draft:
            self._remote_donor = remote_donor
            if (
                remote_config is not None
                and remote_config.donor is not None
                and not _donor_skipped_for_rank(mapping, remote_config)
            ):
                self._planned_donation = remote_config
        self.mapping = mapping
        if enable_dkv:
            if kv_cache_config.enable_kv_pool_rebalance:
                raise ValueError("DKV requires fixed GPU pools. Disable KV pool rebalance.")
            if kv_connector_manager is not None:
                raise ValueError("DKV does not support KV cache connectors")
            if kv_cache_config.disk_cache_size:
                raise ValueError("DKV does not support disk cache levels")
            if not is_disagg and remote_config is not None and remote_config.level is not None:
                raise ValueError("DKV requires disaggregated context for a remote cache level")
            if sparse_kv_offload_config is not None:
                raise ValueError("DKV requires GPU-backed attention pools")
        # Standalone-drafter opt-ins of this manager (see DRAFT_KV_OPT_IN_KWARGS).
        self._draft_kv_reserve_guard = draft_kv_reserve_guard
        self._draft_pool_fixes = draft_pool_fixes
        self._numa_local_pinned_buffers = numa_local_pinned_buffers
        self.gen_completion_reservation = gen_completion_reservation
        self.gen_preemption_headroom = gen_preemption_headroom
        self.dtype = dtype
        self._declared_target_layer_count = num_layers
        self.layer_specs = tuple(layer_specs) if layer_specs is not None else None
        if (
            self.layer_specs is not None
            and type(self)._extra_buffers_per_layer is not KVCacheManagerV2._extra_buffers_per_layer
            and not self.hosts_unified_draft_layers
        ):
            raise ValueError(
                f"{type(self).__name__} does not support layer_specs with "
                "an overridden _extra_buffers_per_layer."
            )
        if (
            self.layer_specs is not None
            and getattr(kv_cache_config, "mixed_precision_kv", None) is not None
        ):
            raise ValueError("layer_specs does not support mixed-precision KV cache.")
        # A separate drafter manager without MTP keeps a plain cache.
        window_provider = cold_page_codec_provider
        if (
            is_draft
            and spec_config is not None
            and not spec_config.spec_dec_mode.is_mtp_one_model()
        ):
            window_provider = None
        self._init_mixed_precision(
            kv_cache_config,
            kwargs.get("pretrained_config"),
            max_seq_len,
            dtype,
            cold_page_codec_provider=window_provider,
            enable_dkv=enable_dkv,
        )
        # A subclass that declares sparse buffers whose history lives in host
        # memory passes their sizing; the manager then accounts for that memory.
        if sparse_kv_offload_config is not None:
            self._check_sparse_kv_offload_config(
                sparse_kv_offload_config, kv_cache_config, mapping, spec_config=spec_config
            )
        self._sparse_kv_offload = sparse_kv_offload_config
        self._validate_speculative_config(spec_config)
        self.is_disagg = is_disagg
        # Read by _windowed_draft_pool_ratio, which runs before max_admissible_sequences is set.
        self._disable_overlap_scheduler = disable_overlap_scheduler
        self._schedules_before_results = not disable_overlap_scheduler or mapping.pp_size > 1
        self._steps_past_final_token = int(
            mapping.pp_size > 1 or (not disable_overlap_scheduler and spec_config is not None)
        )
        self.kv_connector_manager = kv_connector_manager
        # The scheduler runs GUARANTEED_NO_EVICT: admit only what can complete on the GPU.
        self._guaranteed_no_evict = guaranteed_no_evict
        # Scheduling pass of admission-time connector answers; see
        # `query_connector_at_admission`.
        self._connector_admission_epoch = 0
        codec_config = getattr(cold_page_codec_provider, "config", None)
        self._has_lossy_cold_page_codec = (
            getattr(codec_config, "algorithm", None) == "quantization_for_cold_page"
        )
        # The method whose codec this manager's cold pages go through; see cold_page_encoding_fingerprint.
        self._cold_page_codec_provider = (
            cold_page_codec_provider
            if getattr(cold_page_codec_provider, "provides_cold_page_codec", False)
            else None
        )
        # Filled on first use; the layer grouping does not change after init.
        self._layer_group_life_cycles: Optional[List[AttnLifeCycle]] = None

        self.kv_cache_type = kv_cache_type
        if self.layer_specs is None:
            self.pp_layers, self.num_layers = get_pp_layers(
                num_layers,
                mapping,
                spec_config=spec_config,
                layer_mask=layer_mask,
            )
        else:
            self.pp_layers = [layer.global_layer_id for layer in self.layer_specs]
            if len(set(self.pp_layers)) != len(self.pp_layers):
                raise ValueError(f"layer-spec global layer ids must be unique: {self.pp_layers}")
            self.num_layers = max(num_layers, max(self.pp_layers, default=-1) + 1)
        self.is_draft = is_draft
        # Draft layers follow the model's own layers; under a layer_mask only the model config tells
        # where they start.
        first_draft_layer = (
            self._declared_target_layer_count
            if layer_mask is None
            else getattr(kwargs.get("pretrained_config"), "num_hidden_layers", None)
        )
        self._legacy_draft_layer_ids = {
            global_layer_id
            for global_layer_id in self.pp_layers
            if is_draft
            or (
                spec_config is not None
                and first_draft_layer is not None
                and global_layer_id >= first_draft_layer
            )
        }
        # Appended Eagle3 layers keep a plain cache in hot mode; in cold mode they need a high
        # layer so their group keeps the high layers' page geometry.
        self._plain_draft_layers = set()
        if (
            self.mixed_precision_low_dtype is not None
            and self.mixed_precision_low_dtype != self.mixed_precision_high_dtype
            and spec_config is not None
            and not is_draft
            and not spec_config.spec_dec_mode.is_mtp_one_model()
        ):
            self._plain_draft_layers = self._legacy_draft_layer_ids
        if self.layer_specs is not None:
            if is_draft and any(
                layer.owner is not KVCacheLayerOwner.DRAFT for layer in self.layer_specs
            ):
                raise ValueError("a draft mirror manager cannot own target cache layers")
        for local_layer_id, layer in self._appended_draft_layer_specs.items():
            if (
                layer.owner is not KVCacheLayerOwner.DRAFT
                or self.pp_layers[local_layer_id] != layer.global_layer_id
            ):
                raise ValueError(
                    f"appended draft layer {layer.global_layer_id} must be a draft-owned "
                    f"layer at local id {local_layer_id}"
                )
        # Explicit storage of the layers a drafter owns in this manager.
        draft_layer_specs = (
            self.layer_specs
            if self.layer_specs is not None
            else tuple(self._appended_draft_layer_specs.values()) or None
        )

        # Retained so consumers (e.g. CUDAGraphRunner.preallocate_padding_dummies)
        # can distinguish the throwaway estimation-phase managers from the
        # final ones: the estimation cache is sized with no headroom for
        # retained dummy requests.
        self.is_estimating_kv_cache = is_estimating_kv_cache

        # Set True by a compression manager; generation-step resize then leaves history untouched.
        self.kv_compression_manages_history: bool = False
        self.enable_swa_scratch_reuse = (
            kv_cache_config.enable_swa_scratch_reuse
            and not self.is_draft
            and not any(layer.owner is KVCacheLayerOwner.DRAFT for layer in draft_layer_specs or ())
        )
        block_reuse_config = kv_cache_config.block_reuse_config
        self.block_reuse_policy = BlockReusePolicy(block_reuse_config.policy)
        self._swa_endpoint_rewind = block_reuse_config.swa_endpoint_rewind_tokens
        # Recompute tail for hidden-state drafters with block reuse: cap the
        # reuse claim of cache-hit context requests so at least this many
        # prompt tokens pass through the target forward (see
        # _spec_recompute_claim_limit). None on the spec config means the auto
        # value never resolved; recompute everything rather than silently
        # serving a degraded drafter.
        tail = getattr(spec_config, "context_recompute_tail", 0)
        tail = -1 if tail is None else int(tail)
        if tail and self.block_reuse_policy is not BlockReusePolicy.ALL_REUSABLE:
            # The cap acts on fresh radix claims. per_conversation reuse
            # resumes the prior turn's cache (no claim to cap), and the
            # deferred-commit protocols are unvalidated with the tail.
            logger.warning(
                "context_recompute_tail requires block_reuse_config.policy="
                f"'{BlockReusePolicy.ALL_REUSABLE}' (got "
                f"'{self.block_reuse_policy}'). Disabling the spec recompute "
                "tail."
            )
            tail = 0
        if tail > 0 and self.keeps_recurrent_state:
            # Conservative: a capped claim is equivalent to a shorter match,
            # but the hybrid snapshot/commit protocol is unvalidated with a
            # partial tail, so take the full re-prefill.
            logger.warning(
                "context_recompute_tail > 0 is unsupported on recurrent-state "
                "cache managers. Forcing a full re-prefill "
                "(context_recompute_tail=-1)."
            )
            tail = -1
        self._spec_recompute_tail = tail
        self.num_local_layers = len(self.pp_layers)
        self.layer_offsets = {idx: offset for offset, idx in enumerate(self.pp_layers)}
        self.max_beam_width = max_beam_width
        self.max_copy_beam_width = (
            max_beam_width if max_copy_beam_width is None else max_copy_beam_width
        )
        assert self.max_copy_beam_width >= self.max_beam_width

        tp_size = kv_cache_tp_size(mapping)

        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.tokens_per_block = tokens_per_block
        self._has_cp_helix = mapping.has_cp_helix()
        self._helix_cp_rank = mapping.cp_rank if self._has_cp_helix else 0
        self._helix_cp_size = mapping.cp_size if self._has_cp_helix else 1
        if enable_dkv:
            if is_draft:
                raise ValueError("DKV does not support a separate draft manager")
            if not is_disagg and self.draft_layer_ids:
                raise ValueError("DKV requires disaggregated context for draft-owned layers")
            self.dkv = make_dkv(mapping, tokens_per_block)
        # tokens_per_block stays the physical page size. Each Helix or DKV
        # ledger block covers one physical page per rank.
        kv_shard_size = self.dkv.size if self.dkv is not None else self._helix_cp_size
        self._ledger_tokens_per_block = tokens_per_block * kv_shard_size
        if self._has_cp_helix:
            if kv_cache_config.enable_block_reuse and is_disagg:
                raise ValueError(
                    "KVCacheManagerV2 does not support block reuse with "
                    "disaggregated helix context parallelism: each rank "
                    "holds only its slice of the prompt, so ranks cannot "
                    "agree on prefix hashes. "
                    "Set kv_cache_config.enable_block_reuse=False."
                )
            if is_draft or (
                not is_disagg
                and any(
                    layer.owner is KVCacheLayerOwner.DRAFT and layer.kv_factor != 1
                    for layer in draft_layer_specs or ()
                )
            ):
                raise ValueError(
                    "KVCacheManagerV2 does not support a draft cache manager or "
                    "draft-owned K/V layers with helix context parallelism."
                )
            if mapping.enable_attention_dp and mapping.pp_size > 1:
                # Only the pp=1 executor loops call
                # DisaggTransferCoordinator.align_gen_admission_across_cp. Without
                # it a CP rank can admit a gen-init request its peers did not
                # admit and hang alone in the gen transfer status collective.
                # KvCacheTransceiverV2._check_compatible rejects the same
                # combination; lift both together.
                raise ValueError(
                    "KVCacheManagerV2 does not support attention-DP with helix "
                    "context parallelism when pp_size > 1 "
                    f"(got pp_size={mapping.pp_size}). Set "
                    "pipeline_parallel_size=1 or enable_attention_dp=False."
                )
            if kv_cache_config.enable_kv_pool_rebalance:
                raise ValueError(
                    "KVCacheManagerV2 does not support KV pool rebalance with "
                    "helix context parallelism: a rebalance changes pool sizes "
                    "on each rank independently of the cross-rank quota agreed "
                    "at construction. Set "
                    "kv_cache_config.enable_kv_pool_rebalance=False."
                )
            if not is_disagg:
                if (kv_cache_config.disk_cache_size or 0) > 0:
                    raise ValueError(
                        "KVCacheManagerV2 does not support a disk cache tier "
                        "with aggregated helix context parallelism: suspending "
                        "to disk is not validated to make the same decisions "
                        "on every CP rank. Set "
                        "kv_cache_config.disk_cache_size=0."
                    )
                if remote_config is not None and remote_config.level is not None:
                    raise ValueError(
                        "KVCacheManagerV2 does not support a remote cache level "
                        "with aggregated helix context parallelism, for the same "
                        "reason as a disk tier. Unset "
                        "kv_cache_config.remote_cache_config.level."
                    )
                if kv_connector_manager is not None:
                    raise ValueError(
                        "KVCacheManagerV2 does not support a KV cache "
                        "connector with aggregated helix context parallelism: "
                        "its loads, saves and deferred preemptions are not "
                        "validated to make the same decisions on every CP "
                        "rank. Unset kv_connector_config."
                    )
        self.max_seq_len = max_seq_len
        # The engine's sequence limit, speculative padding included; `max_seq_len` can later be lowered to fit the pool.
        self._engine_max_seq_len = max_seq_len
        self.max_batch_size = max_batch_size
        self.max_cuda_graph_batch_size = max_cuda_graph_batch_size
        self.max_num_tokens = max_num_tokens
        self.kv_factor = 1 if kv_cache_type == CacheTypeCpp.SELFKONLY else 2
        from tensorrt_llm._torch.speculative import draft_prompt_lookahead, get_num_extra_kv_tokens

        self.num_extra_kv_tokens = get_num_extra_kv_tokens(spec_config)
        self._shared_draft_block_width = _get_shared_draft_block_width(
            spec_config, draft_layer_specs, shared_draft_block_width
        )
        # The draft request view (LlmRequest.use_draft_model) reads the context
        # position and chunk a separate draft engine advances for its own
        # prefill; a one-engine external drafter (DFlash, DSpark, PARD,
        # DraftTarget one-model) has no such engine, so those fields stay at
        # position 0 / chunk = prompt length and its mirror follows the
        # target's chunking instead.
        self._mirror_uses_draft_view = not (
            is_draft and spec_config is not None and spec_config.spec_dec_mode.is_external_drafter()
        )
        # DFlash and DSpark drafters store a chunk at its target position
        # (DFlashWorker._ctx_store_start).
        self._is_dflash_draft = (
            is_draft
            and spec_config is not None
            and (spec_config.spec_dec_mode.is_dflash() or spec_config.spec_dec_mode.is_dspark())
        )
        # Mirror V1: expose max_draft_len so the native disagg AuxBuffer
        # (_make_aux_buffer's getattr fallback) is sized for MTP/spec decoding.
        self.max_draft_len = spec_config.max_draft_len if spec_config is not None else 0
        self.max_total_draft_tokens = (
            spec_config.max_total_draft_tokens if spec_config is not None else 0
        )
        # KvCacheCreator owns the pairing decision; never re-derive it here, or
        # the two predicates drift apart and so do the two pools.
        self.enable_joint_kv_cache_reuse = joint_kv_cache_reuse
        # A draft manager only publishes to its radix tree when it is paired.
        self._can_publish_block_reuse = joint_kv_cache_reuse or not self.is_draft
        # Prompt tokens past a position that one-model draft layers read. The lender's refusal
        # check needs this raw value even where a subclass opts out of reuse-match backoff:
        # a block's reuse key covers no token past its end.
        self._draft_prompt_lookahead = draft_prompt_lookahead(spec_config) or 0
        # Unsupported adapters keep their main-like reuse endpoint, and so does
        # a manager whose KV connector asks for whole local matches instead.
        supports_backoff = (
            self._supports_draft_reuse_match_backoff
            if self.is_draft
            else self._supports_reuse_match_backoff
        )
        self.reuse_match_backoff = self._draft_prompt_lookahead
        if not supports_backoff:
            self.reuse_match_backoff = 0
        elif self._skips_draft_reuse_backoff(spec_config, joint_kv_cache_reuse):
            self.reuse_match_backoff = 0
        elif self.reuse_match_backoff and self._connector_drops_reuse_match_backoff():
            logger.info(
                "[KVCacheManager] The KV connector takes whole local prefix matches: "
                f"dropping the {self.reuse_match_backoff}-token one-model draft reuse "
                "backoff. Draft KV at the tail of a reused block may belong to another "
                "continuation. This can reduce acceptance; relaxed acceptance and seeded "
                "sampling can also produce different text."
            )
            self.reuse_match_backoff = 0
        self.enable_partial_reuse = _effective_partial_reuse(
            kv_cache_config.enable_partial_reuse,
            self._supports_partial_reuse,
            type(self).__name__,
        )
        if kv_cache_config.enable_block_reuse and self.enable_partial_reuse and self._has_cp_helix:
            if "enable_partial_reuse" in getattr(kv_cache_config, "model_fields_set", ()):
                logger.warning(
                    "Helix context parallelism reuses whole ledger blocks only; "
                    "forcing enable_partial_reuse=False."
                )
            self.enable_partial_reuse = False
        if (
            self.kv_connector_manager is not None
            and self.kv_connector_manager.requires_block_aligned_reuse
            and self.enable_partial_reuse
        ):
            logger.warning(
                "KV connector requires block-aligned reuse; disabling enable_partial_reuse"
            )
            self.enable_partial_reuse = False
        # Mirror V1's KV reserve sizing (see V1 __init__ for rationale).
        self._kv_reserve_draft_tokens, self._generation_kv_capacity_headroom = (
            _get_generation_kv_capacity(
                spec_config,
                is_draft=self.is_draft,
                layer_specs=draft_layer_specs,
                shared_draft_block_width=self._shared_draft_block_width,
                draft_kv_reserve_guard=draft_kv_reserve_guard,
            )
        )

        self.event_buffer_max_size = kv_cache_config.event_buffer_max_size
        self.enable_stats = enable_stats
        kv_cache_event_hash_algo = get_effective_kv_cache_event_hash_algo(
            kv_cache_config.kv_cache_event_hash_algo,
            use_kv_cache_manager_v2=True,
        )

        self._stream = (
            execution_stream if execution_stream is not None else torch.cuda.current_stream()
        )
        logger.info(f"[KVCacheManager] execution_stream: {self._stream}")

        # Materialize an exact per-local-layer vector for cache and attention consumers.
        self.max_attention_window_vec = _resolve_v2_max_attention_window_vec(
            kv_cache_config.max_attention_window,
            max_seq_len,
            self.pp_layers,
        )
        assert len(self.max_attention_window_vec) == self.num_local_layers
        if self.layer_specs is not None:
            self.max_attention_window_vec = [
                None
                if layer.sliding_window_size is None or layer.sliding_window_size >= max_seq_len
                else layer.sliding_window_size
                for layer in self.layer_specs
            ]
        for local_layer_id, layer in self._appended_draft_layer_specs.items():
            window = layer.sliding_window_size
            self.max_attention_window_vec[local_layer_id] = (
                None if window is None or window >= max_seq_len else window
            )

        # A D-token match backoff needs D more physical SWA history at the
        # committed endpoint so commit_min_snapshot still covers the rewind.
        if kv_cache_config.enable_block_reuse and self.reuse_match_backoff:
            self.max_attention_window_vec = _extend_swa_windows_for_reuse(
                self.max_attention_window_vec,
                self.reuse_match_backoff,
                max_seq_len,
            )
        # The drafter's own windows come from its model config, so this widens
        # only what the pool retains (see _draft_slot_trail_tokens).
        self.draft_slot_trail_tokens = _draft_slot_trail_tokens(
            spec_config, is_draft=is_draft, tokens_per_block=tokens_per_block
        )
        self.max_attention_window_vec = _extend_swa_windows_for_reuse(
            self.max_attention_window_vec, self.draft_slot_trail_tokens, max_seq_len
        )

        event_window_size = max(
            self.max_seq_len if window_size is None else int(window_size)
            for window_size in self.max_attention_window_vec
        )
        self.event_manager: Optional[KVCacheEventManager | StreamingKVCacheEventManager] = None
        streaming_events_enabled = (
            kv_events_config is not None and kv_events_config.enable_kv_cache_events
        )
        if streaming_events_enabled:
            assert kv_events_config is not None
            # Reject unsupported parallelism and colliding publish/replay port ranges
            # before any socket is bound.
            validate_streaming_support(
                kv_events_config,
                pp_size=mapping.pp_size,
                cp_size=mapping.cp_size,
                # Ranks bind by global rank; only those sharing a host can collide.
                ranks_per_host=min(mapping.dp_size, mapping.gpus_per_node),
                data_parallel_size=mapping.dp_size,
                has_cp_ulysses=mapping.has_cp_ulysses(),
                enable_attention_dp=mapping.enable_attention_dp,
            )
            if self.event_buffer_max_size > 0:
                logger.warning(
                    "Both kv_cache_config.event_buffer_max_size and streaming "
                    "kv_events_config are enabled; streaming publishing takes "
                    "precedence and the buffered get_kv_cache_events() poll path "
                    "will return no events."
                )
            if mapping.enable_attention_dp or mpi_rank() == 0:
                # Constructing it is side-effect free; start() below binds the socket
                # and starts the publisher thread once every other check has passed.
                event_rank = mapping.rank if mapping.enable_attention_dp else 0
                self.event_manager = StreamingKVCacheEventManager(
                    kv_events_config,
                    data_parallel_rank=event_rank,
                    block_size=self._ledger_tokens_per_block,
                    max_window_size=event_window_size,
                    mm_token_id_offset=vocab_size,
                )
        elif self.event_buffer_max_size > 0:
            if mapping.enable_attention_dp:
                self.event_manager = KVCacheEventManager(
                    self.event_buffer_max_size,
                    window_size=event_window_size,
                    attention_dp_rank=mapping.rank,
                    attention_dp_gather=Distributed.get(mapping).allgather,
                    hash_algo=kv_cache_event_hash_algo,
                    mm_token_id_offset=vocab_size,
                )
            elif mpi_rank() == 0:
                self.event_manager = KVCacheEventManager(
                    self.event_buffer_max_size,
                    window_size=event_window_size,
                    hash_algo=kv_cache_event_hash_algo,
                    mm_token_id_offset=vocab_size,
                )

        if self.layer_specs is not None:
            self.num_kv_heads_per_layer = [layer.num_kv_heads for layer in self.layer_specs]
            self.total_num_kv_heads_per_layer = [0] * self.num_layers
            for layer in self.layer_specs:
                self.total_num_kv_heads_per_layer[layer.global_layer_id] = layer.num_kv_heads
        elif isinstance(num_kv_heads, int):
            self.num_kv_heads_per_layer = [
                (num_kv_heads + tp_size - 1) // tp_size for _ in range(self.num_local_layers)
            ]
            self.total_num_kv_heads_per_layer = [
                (num_kv_heads + tp_size - 1) // tp_size for _ in range(self.num_layers)
            ]
        else:
            assert len(num_kv_heads) == self.num_layers, (
                f"num_kv_heads list length ({len(num_kv_heads)}) must match "
                f"num_layers ({self.num_layers})"
            )

            def append_to_kv_heads_per_layer(
                num_kv_heads_per_layer: List[int], kv_head: Optional[int]
            ):
                if kv_head is not None:
                    num_kv_heads_per_layer.append((kv_head + tp_size - 1) // tp_size)
                else:
                    num_kv_heads_per_layer.append(0)

            self.num_kv_heads_per_layer = []
            if self.num_local_layers > 0:
                for i in self.pp_layers:
                    kv_head = num_kv_heads[i]
                    append_to_kv_heads_per_layer(self.num_kv_heads_per_layer, kv_head)

            self.total_num_kv_heads_per_layer = []
            for i in range(self.num_layers):
                kv_head = num_kv_heads[i]
                append_to_kv_heads_per_layer(self.total_num_kv_heads_per_layer, kv_head)

        # Build per-layer head_dim (similar to num_kv_heads_per_layer)
        if self.layer_specs is not None:
            self.head_dim_per_layer = [layer.head_dim for layer in self.layer_specs]
        elif isinstance(head_dim, int):
            self.head_dim_per_layer = [head_dim for _ in range(self.num_local_layers)]
        else:
            assert len(head_dim) == self.num_layers, (
                f"head_dim list length ({len(head_dim)}) must match num_layers ({self.num_layers})"
            )
            self.head_dim_per_layer = []
            if self.num_local_layers > 0:
                for i in self.pp_layers:
                    self.head_dim_per_layer.append(head_dim[i])
            if len(set(self.head_dim_per_layer)) > 1:
                logger.info(
                    f"Per-layer head_dim: {len(self.head_dim_per_layer)} layers, "
                    f"unique values={set(self.head_dim_per_layer)}"
                )
        # The appended draft specs are rank-local: writing the rank-local head count
        # into total_num_kv_heads_per_layer is only the global count for a K-only
        # (one-head) draft cache, or when every rank holds the whole draft latent.
        for local_layer_id, layer in self._appended_draft_layer_specs.items():
            assert layer.num_kv_heads == 1 or tp_size == 1, (
                f"Appended draft layer {layer.global_layer_id} has "
                f"{layer.num_kv_heads} rank-local KV heads; only a K-only draft "
                "cache or attention tensor parallelism 1 keeps the "
                "disaggregated head mapping consistent."
            )
            self.num_kv_heads_per_layer[local_layer_id] = layer.num_kv_heads
            self.total_num_kv_heads_per_layer[layer.global_layer_id] = layer.num_kv_heads
            self.head_dim_per_layer[local_layer_id] = layer.head_dim

        self.is_vswa = uses_vswa_kv_cache_layout(self.max_attention_window_vec)

        # Both diagnostics below are off unless their environment variable is
        # set; with neither set nothing here changes any allocation, any page
        # content or any reported count.
        self._guard_page_fill, self._guard_page_value = _read_guard_page_setting()
        if (
            self._guard_page_value is None
            and self.is_draft
            and draft_kv_reserve_guard
            and spec_config is not None
            and (spec_config.spec_dec_mode.is_dflash() or spec_config.spec_dec_mode.is_dspark())
        ):
            # RuntimeHooks.draft_kv_reserve_guard: the block-offset copy writes an unallocated
            # entry as page 0. A DFlash / DSpark drafter writes its per-step block through the
            # tables of padding rows and of rows past their allocation, so page 0 is written every
            # step; when page 0 belongs to a request, its drafter K/V is clobbered and the write
            # order decides the drafts. The guard page is reserved at init, before any request, so
            # page 0 is owned by no request. Draft manager only: the target manager keeps its
            # pages and CUDA-graph warmups unchanged.
            self._guard_page_fill = "zero"
            self._guard_page_value = _parse_kv_fill_value("zero", "TRTLLM_KV_GUARD_PAGE")
        self._guard_page_by_layer: dict[int, int] = {}
        self._fresh_page_fill = _parse_kv_fill_value(
            os.environ.get("TRTLLM_KV_FRESH_PAGE_FILL", "").strip().lower(),
            "TRTLLM_KV_FRESH_PAGE_FILL",
        )
        # request id -> pool id -> the pool's last-seen base page-index array
        # (indexed by block ordinal). Comparing it against the current array is
        # both the early-out (unchanged -> nothing handed out since the previous
        # step) and the per-ordinal freshness key (see ``_fill_fresh_kv_pages``).
        self._fresh_pages_filled: Dict[int, Dict[int, np.ndarray]] = {}
        self._fresh_fill_announced = False
        self._fresh_fill_unavailable_announced = False
        # The IndexMapper capacity bounds the living KV caches, which region
        # declarations and the quota read; see _compute_index_mapper_capacity.
        max_num_sequences = max_batch_size * mapping.pp_size
        self.max_admissible_sequences, self._index_mapper_capacity = _compute_index_mapper_capacity(
            max_batch_size,
            mapping,
            is_disagg=is_disagg,
            disable_overlap_scheduler=disable_overlap_scheduler,
            num_reserved_index_slots=num_reserved_index_slots,
            has_guard_page=self._guard_page_value is not None,
            gen_preemption_headroom=self.gen_preemption_headroom,
            prefetch_headroom=disagg_gen_prefetch_leases(is_disagg=is_disagg, mapping=mapping),
        )
        index_mapper_capacity = self._index_mapper_capacity
        # Costing the memory budget below already reads the declared regions.
        self._declare_regions()

        max_util_for_resume = kv_cache_config.max_util_for_resume
        quota = sys.maxsize
        # With sparse KV cache offload, the sparse cache arenas and the buffers
        # sized for max_batch_size rows are allocated beside the pools, outside
        # the device tier's quota, so they come out of the device byte budget.
        # A lease is held only while a cache is seated in the attention Batch, so
        # the arena needs one per row rather than one per admitted sequence.
        reserved_arena_bytes = self._get_sparse_arena_bytes(
            kv_cache_config, tokens_per_block=tokens_per_block, max_leases=self.max_batch_size
        )
        self._sparse_batch_buffer_bytes, self._sparse_batch_staging_bytes = (
            self._get_sparse_batch_buffer_bytes(kv_cache_config, tokens_per_block=tokens_per_block)
        )
        reserved_bytes = reserved_arena_bytes + self._sparse_batch_buffer_bytes
        offload_error: Optional[ValueError] = None
        if (
            kv_cache_config.max_gpu_total_bytes is not None
            and kv_cache_config.max_gpu_total_bytes > 0
        ):
            quota = int(kv_cache_config.max_gpu_total_bytes)
            logger.info(f"max_gpu_total_bytes is provided. New quota is {quota / (1 << 30)}GiB")

        # The arenas and buffers sit beside the pools, so they come out of the device
        # memory budget. max_tokens below sizes the pools alone and does not pay for them.
        if reserved_bytes > 0 and quota < sys.maxsize:
            reserved = (
                f"{reserved_arena_bytes / (1 << 30):.2f}GiB of sparse cache arena for "
                f"{self.max_batch_size} leases and "
                f"{self._sparse_batch_buffer_bytes / (1 << 30):.2f}GiB of offload buffers for "
                f"max_batch_size={self.max_batch_size}"
            )
            if reserved_bytes >= quota:
                # Raised below, once every rank has sized its offload.
                offload_error = ValueError(
                    f"Sparse KV cache offload needs {reserved}, more than the "
                    f"{quota / (1 << 30):.2f}GiB device KV budget. Lower max_batch_size or "
                    "the sparse cache size, or raise the device KV budget."
                )
            else:
                quota -= reserved_bytes
                logger.info(
                    f"Reserved {reserved} from the device KV budget. "
                    f"New quota is {quota / (1 << 30)}GiB"
                )
        # Model-owned buffers beside the pools also come out of the byte budget
        # before the pools are sized; max_tokens sizes the pools alone.
        model_reserved_bytes = self._get_reserved_device_bytes()
        self._model_reserved_bytes = model_reserved_bytes
        model_reserved_error: Optional[ValueError] = None
        if model_reserved_bytes > 0 and quota < sys.maxsize:
            if model_reserved_bytes >= quota:
                model_reserved_error = ValueError(
                    f"{model_reserved_bytes / (1 << 30):.2f}GiB of buffers beside the KV cache "
                    f"pools exceed the {quota / (1 << 30):.2f}GiB device KV budget."
                )
            else:
                quota -= model_reserved_bytes
                logger.info(
                    f"Reserved {model_reserved_bytes / (1 << 30):.2f}GiB beside the KV cache "
                    f"pools. New quota is {quota / (1 << 30)}GiB"
                )
        # Each rank checks its own budget, so the check can fail on some ranks only. Every
        # rank of a manager class that reserves such buffers raises together; the class is
        # the same on every rank.
        if type(self)._get_reserved_device_bytes is not KVCacheManagerV2._get_reserved_device_bytes:
            _raise_on_every_rank(
                model_reserved_error, mapping, "Reserving the buffers beside the KV cache pools"
            )
        gpu_byte_limit = quota
        if kv_cache_config.max_tokens is not None:
            quota_from_max_tokens = self._gpu_quota_for_max_tokens(
                kv_cache_config.max_tokens, max_util_for_resume
            )
            quota = min(quota, quota_from_max_tokens)
            logger.info(
                f"max_tokens {kv_cache_config.max_tokens} is provided. "
                f"Allowed quota from max_tokens is {quota_from_max_tokens / (1 << 30)}GiB. "
                f"New quota is {quota / (1 << 30)}GiB"
            )

        assert quota < sys.maxsize, (
            "Quota not set. Check kv_cache_config.max_tokens or kv_cache_config.max_gpu_total_bytes"
        )
        if self._sparse_kv_offload is not None:
            # Each rank sizes offload from its own device budget, host memory and
            # layers, so sizing can fail on some ranks only. _plan_host_history_budget
            # synchronizes errors across all ranks so no peer hangs in the token sync below.
            self._plan_host_history_budget(
                kv_cache_config,
                tokens_per_block=tokens_per_block,
                offload_error=offload_error,
            )
            # Each rank sizes the budget from its own host memory. Ranks whose history
            # pools differ would suspend and resume different requests and wedge in
            # collectives, as the device quota sync below and _sync_host_tier_quota
            # explain, so the most constrained rank sets it for all.
            # A rank that offloads no history plans 0 and takes no part in the minimum.
            if mapping.world_size > 1:
                synced_budget = Distributed.get(mapping).allreduce(
                    self._host_history_budget or sys.maxsize, op=ReduceOp.MIN
                )
                if self._host_history_budget and synced_budget < sys.maxsize:
                    self._host_history_budget = int(synced_budget)
        elif offload_error is not None:
            raise offload_error

        # Sync resumable token capacity across ranks so the scheduler produces
        # identical batches. Normalize to tokens because cache costs vary
        # across PP ranks, including fixed per-rank costs.
        local_quota = quota
        quota = self._sync_gpu_quota_across_ranks(quota, max_util_for_resume)

        logger.info(f"KV cache manager v2 device quota set to {quota / (1 << 30)}GiB")

        cache_tiers: List[CacheTierConfig] = [
            GpuCacheTierConfig(quota=int(quota), enable_locality_domains=enable_locality_domains)
        ]
        # A remote-tier failure on one rank, raised once every rank has agreed on the init status.
        remote_init_error: Optional[Exception] = None
        # A capacity-only connector registers nothing for migration to
        # invalidate, and one that accepts tiers below GPU transfers only pages
        # migration never moves, so both keep the tier the scheduler spills to.
        # The rejection of non-GPU tiers in `PyExecutor` exempts them to match.
        connector_registers_pages = (
            kv_connector_manager is not None
            and not kv_connector_manager.capacity_only
            and getattr(kv_connector_manager, "accepts_cache_tiers_below_gpu", False) is not True
        )
        if connector_registers_pages and _is_auto_host_cache_size(kv_cache_config.host_cache_size):
            # A connector holds device addresses for its pages, and evicting a
            # page to another tier reassigns its GPU slot underneath it. The
            # automatic host tier only exists to give MAX_UTILIZATION somewhere
            # to spill to, which a connector run never uses, so drop it here; an
            # explicitly configured host_cache_size is rejected at bring-up.
            # Without a tier to spill to, suspension frees nothing and pages
            # are reclaimed by preemption instead; see preempt_request.
            host_quota = 0
            logger.info(
                "KV cache manager v2 host tier disabled: a KV connector is attached "
                "and registers GPU page addresses that tier migration would invalidate."
            )
        elif not _is_auto_host_cache_size(kv_cache_config.host_cache_size):
            assert kv_cache_config.host_cache_size is not None
            host_quota = kv_cache_config.host_cache_size
        else:
            # The V2 MAX_UTILIZATION scheduler relies on suspend/resume to
            # evict and later restore KV cache pages. Without a secondary
            # tier, suspended held pages cannot migrate out of GPU, so
            # suspension cannot free capacity and scheduling can deadlock.
            #
            # Automatically provision a host tier matching the GPU quota so
            # suspend/resume works out of the box.  Cap at available host
            # memory and pinnable memory limit to avoid allocation failures.
            #
            # Rank-aware host tier sizing: divide the per-node memory budget
            # by the number of ranks sharing this physical node.  Each rank
            # independently provisions a host tier; without this, N
            # co-located ranks each reserving a device-quota-sized block can
            # OOM the host (observed on GB300 NVL72 with 4 ranks/node and
            # ~170GiB device quota each on a 975GiB node).
            remote_config = kv_cache_config.remote_cache_config
            donation_started = remote_donor is not None
            local_unstarted_donor_bytes = 0
            if remote_config is not None and remote_config.donor is not None:
                if donation_started:
                    # The co-located ranks started their donations as early as this one: measure with them resident.
                    remote_donor.wait_started()
                elif not _donor_skipped_for_rank(mapping, remote_config) and not self.is_draft:
                    local_unstarted_donor_bytes = _effective_donor_bytes(remote_config.donor.size)
            # Sample uncommitted process reservations before get_host_memory_limits so
            # monotonic background host fills cannot disappear between the two reads.
            uncommitted_process_bytes = (
                _planned_disk_write_behind_uncommitted_bytes(kv_cache_config)
                + _uncommitted_live_host_tier_bytes()
            )
            # Every rank on the node also pins its host-backed sparse pools, its
            # sparse Batch's staging copy, its external-tier host transfer ring (if any),
            # and what its KV connector pins once this manager is built.
            offload_pinned_bytes = self._host_history_budget + self._sparse_batch_staging_bytes
            connector_pinned_bytes = (
                getattr(kv_connector_manager, "pinned_host_bytes", 0)
                if kv_connector_manager is not None
                else 0
            )
            if not isinstance(connector_pinned_bytes, int):
                connector_pinned_bytes = 0
            auto_has_disk = bool(
                kv_cache_config.disk_cache_size is not None and kv_cache_config.disk_cache_size > 0
            )
            auto_has_remote_level = (
                remote_config is not None and remote_config.level is not None and not self.is_draft
            )
            planned_num_domains = _resolve_planned_num_locality_domains(enable_locality_domains)
            auto_has_custom_codec = (
                cold_page_codec_provider is not None and not self.is_estimating_kv_cache
            )
            auto_direct_fabric = _is_direct_remote_fabric(
                auto_has_disk,
                remote_config if auto_has_remote_level else None,
                has_custom_codec=auto_has_custom_codec,
            )
            auto_transfer_buf = 0
            est_min_host_quota = 0
            pre_sizing_error: Optional[Exception] = None
            auto_wb_active = (
                auto_has_disk and kv_cache_config.disk_write_behind_mib > 0
            ) or _has_active_disk_write_behind()
            init_pt_host, init_pt_device = 0, 0
            try:
                cold_entries = self._estimate_cold_page_entries_without_build(tokens_per_block)
                if cold_entries:
                    est_grain = _host_alloc_granularity(int(quota))
                    cold_groups = set(cold_entries)
                    est_min_host_quota = sum(
                        ((page_bytes + est_grain - 1) // est_grain) * est_grain
                        for _policy, page_bytes in cold_groups
                    )
                if (auto_has_disk or auto_has_remote_level) and not auto_direct_fabric:
                    auto_remote_staging = (
                        int(getattr(remote_config.level, "staging_buffer_size", 0) or 0)
                        if auto_has_remote_level
                        else 0
                    )
                    base_ring = (
                        auto_remote_staging
                        if auto_remote_staging > 0
                        else _NATIVE_DEFAULT_PAGE_STAGING_BYTES
                    )
                    if cold_entries:
                        max_cold_page = max(page_bytes for _, page_bytes in cold_entries)
                        auto_transfer_buf = max(
                            base_ring, _NATIVE_PAGE_STAGING_DEPTH * max_cold_page
                        )
                    else:
                        auto_transfer_buf = base_ring
                if auto_wb_active or mapping.world_size > 1:
                    init_pt_host, init_pt_device = self._estimate_initial_page_table_bytes(
                        kv_cache_config.max_tokens,
                        pinned_upper=auto_wb_active,
                    )
            except Exception as error:
                pre_sizing_error = error
            shares_device = is_device_integrated()
            auto_wb_extra_debt = (
                init_pt_host + (init_pt_device if shares_device else 0) + auto_transfer_buf
            )
            pinned_bytes = offload_pinned_bytes + connector_pinned_bytes
            local_memlock_debt = pinned_bytes + local_unstarted_donor_bytes
            incoming_gpu_phys = (
                _effective_gpu_physical_bytes(int(quota), num_domains=planned_num_domains)
                if shares_device
                else 0
            )
            extra_shared_device_bytes = (
                reserved_bytes + model_reserved_bytes + incoming_gpu_phys if shares_device else 0
            )
            local_fixed_debt = local_memlock_debt + extra_shared_device_bytes
            shortfall_flags: list[bool] = []
            sizing_limits, host_has_process_reservations, auto_hard_cap, _ = (
                _resolve_host_memory_budget(
                    mapping,
                    local_debt=local_fixed_debt + uncommitted_process_bytes,
                    local_has_reservations=(
                        uncommitted_process_bytes > 0
                        or local_unstarted_donor_bytes > 0
                        or extra_shared_device_bytes > 0
                        or _has_live_process_host_reservations()
                    ),
                    local_debt_fn=lambda conservative: (
                        local_fixed_debt
                        + _planned_disk_write_behind_uncommitted_bytes(
                            kv_cache_config, conservative=conservative
                        )
                        + _uncommitted_live_host_tier_bytes(conservative=conservative)
                    ),
                    local_error=pre_sizing_error,
                    local_wb_active=auto_wb_active,
                    extra_wb_debt=auto_wb_extra_debt,
                    current_host_quota=0,
                    hard_cap_upper=int(quota),
                    use_hard_avail_when_wb=True,
                    out_shortfall=shortfall_flags,
                )
            )
            local_ranks, mem_available, raw_memlock_limit = sizing_limits
            # RLIMIT_MEMLOCK is per-process: only subtract this rank's own pinned and unstarted donor bytes.
            memlock_limit = max(
                0.0,
                raw_memlock_limit
                - local_memlock_debt
                - ((init_pt_host + auto_transfer_buf) if auto_hard_cap is not None else 0),
            )
            memlock_exhausted = raw_memlock_limit != float("inf") and memlock_limit <= 0
            if (
                remote_config is not None
                and remote_config.donor is not None
                and local_unstarted_donor_bytes > 0
                and ((not shares_device and mem_available <= 0) or bool(shortfall_flags))
            ):
                remote_init_error = ValueError(
                    "remote_cache_config.donor.size leaves none of the available host memory "
                    "to the automatic host tier; set kv_cache_config.host_cache_size."
                )
                self._report_unstarted_donation(remote_init_error)
            host_quota = _compute_auto_host_tier_quota(
                quota,
                local_ranks,
                mem_available,
                memlock_limit,
                shares_device_memory=shares_device,
                pins_offloaded_history=(
                    self._sparse_kv_offload is not None or connector_pinned_bytes > 0
                ),
                has_process_reservations=host_has_process_reservations,
                gpu_already_accounted=shares_device,
                fail_closed_on_zero=memlock_exhausted,
            )
            history_sized_automatically = (
                self._sparse_kv_offload is not None
                and self._sparse_kv_offload.host_history_size is None
            )
            if history_sized_automatically:
                # The history pools come first; the tier takes what they leave of the
                # host memory automatic sizing may pin. They may pin less than their
                # budget, which _grow_host_tier_into_unpinned_history hands over once
                # the manager is built.
                room = self._get_host_bytes_beside_history(self._host_history_budget)
                host_quota = int(min(host_quota, max(0.0, room)))
            if raw_memlock_limit != float("inf") and host_quota > 0:
                host_quota = _floor_host_tier_quota_to_cap(
                    int(host_quota),
                    int(memlock_limit),
                    min_quota=est_min_host_quota,
                )
            if auto_hard_cap is not None:
                host_quota = _floor_host_tier_quota_to_cap(
                    int(host_quota),
                    auto_hard_cap,
                    min_quota=est_min_host_quota,
                )
            logger.info(
                f"KV cache manager v2 auto host tier sizing: "
                f"{local_ranks} co-located rank(s) on this node, "
                f"available host memory {mem_available / (1 << 30):.2f}GiB"
            )
            # Reduce the rank-local auto quota to the fleet minimum; see
            # _sync_host_tier_quota for why divergence wedges collectives.
            host_quota = _sync_host_tier_quota(host_quota, mapping)
            self._host_tier_follows_history = (
                history_sized_automatically and host_quota > 0 and not is_device_integrated()
            )
            disk_cache_size = kv_cache_config.disk_cache_size
            if (
                host_quota <= 0
                and self._sparse_kv_offload is not None
                and not (disk_cache_size is not None and disk_cache_size > 0)
            ):
                # Every rank holds the same synced quota, so every rank raises.
                raise ValueError(
                    "Sparse KV cache offload pins "
                    f"{offload_pinned_bytes / (1 << 30):.2f}GiB of host memory on this rank, "
                    "which leaves none for the host cache tier. Without a tier to evict to, "
                    "suspending a request cannot free its KV cache pages, and a decode-only "
                    "worker cannot recompute them, so scheduling can stall. Lower "
                    "sparse_attention_config.kv_cache_offload_config.host_history_size, or set "
                    "kv_cache_config.host_cache_size (0 runs without a host tier)."
                )
        host_tier_numa_node = None
        if host_quota > 0:
            logger.info(
                f"KV cache manager v2 host cache quota set to {host_quota / (1 << 30):.2f}GiB"
            )
            if kv_cache_config.host_cache_bind_to_gpu_numa_node:
                host_tier_numa_node = _host_tier_numa_node(int(host_quota), mapping)
            cache_tiers.append(HostCacheTierConfig(quota=int(host_quota)))
        self._donation_prefers_gpu_node = host_tier_numa_node is None
        disk_cache_size = kv_cache_config.disk_cache_size
        self.has_disk_tier = bool(disk_cache_size is not None and disk_cache_size > 0)
        write_behind_bytes = (
            int(kv_cache_config.disk_write_behind_mib) << 20 if self.has_disk_tier else 0
        )
        disk_cache_path: Optional[str] = None
        if self.has_disk_tier:
            disk_cache_path = kv_cache_config.disk_cache_path
            assert disk_cache_path is not None
            cache_tiers.append(
                DiskCacheTierConfig(
                    quota=int(disk_cache_size),
                    path=disk_cache_path,
                    num_io_threads=kv_cache_config.disk_io_threads,
                    keep_copy_after_restore=kv_cache_config.disk_keep_copy_after_restore,
                    write_through=kv_cache_config.disk_write_through,
                    protected_copy_fraction=kv_cache_config.disk_protected_copy_fraction,
                    write_behind_bytes=write_behind_bytes,
                )
            )
            logger.info(
                f"KV cache manager v2 disk cache quota set to {disk_cache_size / (1 << 30):.2f}GiB "
                f"at {disk_cache_path} (io_threads={kv_cache_config.disk_io_threads}, "
                f"keep_copy_after_restore={kv_cache_config.disk_keep_copy_after_restore}, "
                f"write_through={kv_cache_config.disk_write_through}, "
                f"protected_copy_fraction={kv_cache_config.disk_protected_copy_fraction}, "
                f"write_behind_mib={kv_cache_config.disk_write_behind_mib})"
            )
        self.vocab_size = vocab_size

        # Preflight disk path and free space uniformly across the world group before
        # _build_manager_config and _lay_out_regions (which may run PP-only collectives).
        disk_preflight_problem: Optional[str] = None
        if self.has_disk_tier:
            assert disk_cache_path is not None and disk_cache_size is not None
            disk_local_ranks = (
                max(1, Distributed.get(mapping).local_world_size) if mapping.world_size > 1 else 1
            )
            disk_preflight_problem = _check_disk_tier_space_local(
                disk_cache_path, int(disk_cache_size), disk_local_ranks
            )
        disk_preflight_failed = int(disk_preflight_problem is not None)
        if mapping.world_size > 1 and (self.has_disk_tier or disk_preflight_failed):
            disk_preflight_failed = int(
                Distributed.get(mapping).allreduce(disk_preflight_failed, op=ReduceOp.MAX)
            )
        if disk_preflight_failed:
            preflight_err = RuntimeError(
                disk_preflight_problem
                or "KV cache disk tier: another rank cannot preallocate its quota"
            )
            if (
                kv_cache_config.remote_cache_config is not None
                and kv_cache_config.remote_cache_config.donor is not None
                and self._remote_donor is None
            ):
                try:
                    self._report_unstarted_donation(preflight_err)
                except Exception as report_err:
                    logger.warning(
                        f"Failed to report unstarted donation after disk preflight error: {report_err}"
                    )
            raise preflight_err

        def create_cold_page_codec(cache_config: object) -> Optional[object]:
            # The estimation run never migrates a page, so it builds no codec.
            if cold_page_codec_provider is None or self.is_estimating_kv_cache:
                return None
            if (
                self.layer_specs is not None
                and len({layer.dtype for layer in self.layer_specs}) > 1
            ):
                raise NotImplementedError(
                    "cold-page compression does not yet support mixed-dtype KV-cache layer specs"
                )
            if self.mixed_precision_high_layers:
                # The high layers stay out of the codec, so their pages migrate unchanged.
                high_layers = set(self.mixed_precision_high_layers.values())
                cache_config = replace(
                    cache_config,
                    layers=[
                        layer
                        for layer in cache_config.layers
                        if int(layer.layer_id) not in high_layers
                    ],
                )
            return cold_page_codec_provider.create_cold_page_codec(
                cache_config,
                runtime_dtype=self.layer_specs[0].dtype if self.layer_specs else self.dtype,
                pp_layers=self.pp_layers,
                num_kv_heads_per_layer=self.num_kv_heads_per_layer,
                head_dim_per_layer=self.head_dim_per_layer,
                is_draft=self.is_draft,
            )

        planned_num_domains_d = _resolve_planned_num_locality_domains(enable_locality_domains)
        config: Optional[KVCacheManagerConfigPy] = None
        independent_draft: set[int] = set()
        arena_bytes = 0
        wb_connector_pinned = 0
        wb_remote_config = kv_cache_config.remote_cache_config
        wb_transfer_buf: Optional[int] = 0
        wb_unstarted_donor_bytes = 0
        wb_before_measure: Optional[Callable[[], None]] = None
        resolved_cold_page_codec: Optional[object] = None
        stage_d_local_error: Optional[Exception] = None
        try:
            config = self._build_manager_config(
                kv_cache_config,
                tokens_per_block=tokens_per_block,
                cache_tiers=cache_tiers,
            )
            if host_tier_numa_node is not None:
                config = replace(
                    config,
                    host_mem_backing=HostMemBackingConfig(
                        numa_node=host_tier_numa_node, allow_remote_numa_fallback=False
                    ),
                )
            config = self._add_mixed_precision_layers(config)
            config = self._lay_out_regions(config)
            # A model can append draft layers after virtual target layers during region registration.
            independent_draft = self._independent_draft_layers()
            self.independent_draft_layer_ids = frozenset(independent_draft)
            arena_bytes = sparse_arena_bytes(config, self.max_batch_size)
            if arena_bytes > reserved_arena_bytes:
                stage_d_local_error = RuntimeError(
                    f"The sparse cache arenas take {arena_bytes} bytes of device memory, but only "
                    f"{reserved_arena_bytes} bytes were reserved for them. A manager whose layers "
                    "declare a sparse_cache must pass sparse_kv_offload_config, and its layer "
                    "configs must not depend on the cache tier quotas."
                )
            if stage_d_local_error is None:
                resolved_cold_page_codec = create_cold_page_codec(config)
            if getattr(kv_connector_manager, "defers_staging_wb_admission", False) is True:
                wb_connector_pinned = 0
            else:
                wb_connector_pinned = (
                    getattr(
                        kv_connector_manager,
                        "pending_pinned_host_bytes",
                        getattr(kv_connector_manager, "pinned_host_bytes", 0),
                    )
                    if kv_connector_manager is not None
                    else 0
                )
            if not isinstance(wb_connector_pinned, int):
                wb_connector_pinned = 0
            wb_has_remote_level = (
                wb_remote_config is not None
                and wb_remote_config.level is not None
                and not self.is_draft
            )
            wb_remote_staging = (
                int(getattr(wb_remote_config.level, "staging_buffer_size", 0) or 0)
                if wb_has_remote_level
                else 0
            )
            wb_has_custom_codec = resolved_cold_page_codec is not None
            wb_direct_fabric = _is_direct_remote_fabric(
                self.has_disk_tier,
                wb_remote_config if wb_has_remote_level else None,
                has_custom_codec=wb_has_custom_codec,
            )
            wb_transfer_buf = _external_tier_transfer_buffer_bytes(
                config,
                has_external_tier=self.has_disk_tier or wb_has_remote_level,
                remote_staging_bytes=wb_remote_staging,
                has_custom_codec=wb_has_custom_codec,
                direct_remote_fabric=wb_direct_fabric,
            )
            effective_donor = self._remote_donor if self._remote_donor is not None else remote_donor
            if (
                wb_remote_config is not None
                and wb_remote_config.donor is not None
                and remote_init_error is None
                and not self.is_draft
            ):
                if effective_donor is not None:
                    # Ensure started local donations are physically resident in
                    # mem_available before measuring host headroom (no-op if already waited).
                    wb_before_measure = effective_donor.wait_started
                elif not _donor_skipped_for_rank(mapping, wb_remote_config):
                    # Relax chunk truncation only when the external transfer buffer bound is known.
                    wb_unstarted_donor_bytes = (
                        _effective_donor_bytes(wb_remote_config.donor.size)
                        if wb_transfer_buf is not None
                        else int(wb_remote_config.donor.size)
                    )
        except Exception as error:
            stage_d_local_error = error
        # Stage D unified 3-state gate: 0=NO_ACTION, 1=NEED_WB_BUDGET, 2=FAILED.
        # Ensures pre-allocation failures on any rank fail cleanly on all ranks before
        # entering write-behind allgather/allreduce collectives.
        stage_d_need_wb = write_behind_bytes > 0 or _has_active_disk_write_behind()
        stage_d_local_code = 2 if stage_d_local_error is not None else (1 if stage_d_need_wb else 0)
        stage_d_code = (
            int(Distributed.get(mapping).allreduce(stage_d_local_code, op=ReduceOp.MAX))
            if mapping.world_size > 1
            else stage_d_local_code
        )
        try:
            if stage_d_code == 2:
                if stage_d_local_error is not None:
                    raise stage_d_local_error
                raise RuntimeError(
                    "KV cache disk tier: another rank cannot preallocate its quota"
                    if self.has_disk_tier
                    else "KV cache manager pre-allocation check failed on another rank; see the other ranks' logs."
                )
            assert config is not None
            if stage_d_code == 1:
                _check_disk_write_behind_host_budget(
                    write_behind_bytes,
                    int(host_quota),
                    self._host_history_budget
                    + self._sparse_batch_staging_bytes
                    + wb_connector_pinned,
                    mapping,
                    gpu_quota=int(quota),
                    gpu_config=config,
                    gpu_num_domains=planned_num_domains_d,
                    extra_device_bytes=(
                        arena_bytes + self._sparse_batch_buffer_bytes + self._model_reserved_bytes
                    ),
                    initial_page_table_bytes=lambda: self._estimate_initial_page_table_bytes(
                        kv_cache_config.max_tokens, config=config, pinned_upper=True
                    ),
                    unstarted_donor_bytes=wb_unstarted_donor_bytes,
                    transfer_buffer_bytes=wb_transfer_buf or 0,
                    before_measure=wb_before_measure,
                    host_config=config,
                    pre_synced=True,
                    custom_codec_unbounded=wb_transfer_buf is None,
                )
        except Exception as error:
            if (
                wb_remote_config is not None
                and wb_remote_config.donor is not None
                and self._remote_donor is None
            ):
                self._report_unstarted_donation(error)
            raise
        if kv_cache_config.remote_cache_config is not None and remote_init_error is None:
            tiers_before_remote = len(cache_tiers)
            try:
                self._add_remote_level(kv_cache_config.remote_cache_config, cache_tiers)
            except Exception as error:
                remote_init_error = error
                self._report_unstarted_donation(error)
            if len(cache_tiers) != tiers_before_remote:
                config = _append_cache_tiers(config, cache_tiers[tiers_before_remote:])
        if self._sparse_kv_offload is not None:
            self._warn_if_lower_tiers_cannot_take_history(cache_tiers)
        has_host_cache_tier = any(
            isinstance(tier, HostCacheTierConfig) for tier in config.cache_tiers
        )

        candidate: Optional[KVCacheManagerPy] = None
        event_manager = self.event_manager
        event_sink = (
            event_manager.event_sink
            if isinstance(event_manager, StreamingKVCacheEventManager)
            else event_manager
        )
        # All pipeline stages must enter the same collective. Only some stages
        # may have independent draft layers to validate.
        sync_init_status = (
            has_host_cache_tier
            or self.has_disk_tier
            or kv_cache_config.remote_cache_config is not None
            or self.dkv is not None
            or self._has_cp_helix
        )
        if not sync_init_status:
            try:
                candidate = self._allocate_cache_pools(
                    config,
                    event_manager=event_sink,
                    cold_page_codec=resolved_cold_page_codec,
                    max_gpu_total_bytes=kv_cache_config.max_gpu_total_bytes,
                )
            except KVCacheDiskOOMError as error:
                raise _disk_tier_init_error(config.cache_tiers, error) from error
        else:
            init_error: Optional[Exception] = remote_init_error
            local_init_status = _KVCacheManagerInitStatus.OK
            if init_error is not None:
                local_init_status = _KVCacheManagerInitStatus.ABORT
            else:
                try:
                    if independent_draft:
                        self._validate_draft_storage(config, independent_draft)
                        if kv_cache_config.max_tokens is not None:
                            # Only the final layout includes layers appended after virtual targets.
                            gpu = config.cache_tiers[0]
                            tokens = kv_cache_config.max_tokens
                            if quota < local_quota:
                                # Respect the smaller token limit from another pipeline stage.
                                synced_tokens = self._max_tokens_for_gpu_quota(
                                    quota, max_util_for_resume
                                )
                                tokens = int(min(tokens, synced_tokens))
                            required = self._attention_quota_for_tokens(config, tokens)
                            gpu.quota = min(gpu_byte_limit, max(gpu.quota, required))
                    candidate = self._allocate_cache_pools(
                        config,
                        event_manager=event_sink,
                        cold_page_codec=resolved_cold_page_codec,
                        max_gpu_total_bytes=kv_cache_config.max_gpu_total_bytes,
                    )
                    if self.dkv is not None or independent_draft:
                        self._configure_sharded_groups(config, candidate, independent_draft)
                except Exception as error:
                    if isinstance(error, KVCacheDiskOOMError):
                        init_error = _disk_tier_init_error(config.cache_tiers, error)
                    else:
                        init_error = error.with_traceback(None)
                    local_init_status = _KVCacheManagerInitStatus.ABORT

            init_status = _sync_kv_cache_manager_init_status(local_init_status, mapping)

            if init_status == _KVCacheManagerInitStatus.ABORT:
                if candidate is not None:
                    with _host_memory_release_scope():
                        candidate.shutdown()
                # The construction guard withdraws the donation and leaves its failure marker.
                if init_error is not None:
                    raise init_error
                raise RuntimeError("KV cache manager initialization failed on another rank")

        assert candidate is not None
        if host_tier_numa_node is not None:
            logger.info(f"KV cache manager v2 host tier bound to NUMA node {host_tier_numa_node}")
        if self._get_external_cache_bytes(candidate):
            config = replace(
                config,
                cache_tiers=[
                    GpuCacheTierConfig(quota=candidate.get_quota(GPU_LEVEL)),
                    *config.cache_tiers[1:],
                ],
            )
        self.kv_cache_manager_py_config = config
        self.impl = candidate
        _register_live_host_tier_quota(
            self,
            int(candidate.get_quota(CACHE_LEVEL1)) if host_quota > 0 else 0,
            sparse_host_quota=(
                self._get_host_backed_pool_bytes() if self._sparse_kv_offload is not None else 0
            ),
        )
        # Cached at construction so the per-locality-domain metadata invariants
        # stay stable for the manager's lifetime.
        self._fork_join_attn = resolve_fork_join_attn(
            self.num_locality_domains,
            enable_locality_domains,
            runtime_enabled=is_locality_domain_enabled(),
            mock_localization=os.environ.get("TRT_LLM_MOCK_LOCALIZATION_SUPPORT") == "1",
        )
        self._next_locality_domain = 0
        # Live KV caches per locality domain, the load that prefix-aware placement balances against.
        self._locality_domain_load = [0] * self.num_locality_domains
        # Placed requests whose KV cache does not exist yet: a burst of arrivals is placed before any is scheduled.
        self._locality_domain_pending = [0] * self.num_locality_domains
        if self._remote_donor is not None:
            # This rank's claims are done: place the donation now (a no-op once placed, as after the estimation), so
            # it does not fault in and register beside warmup, CUDA-graph capture and the first serving steps.
            self._remote_donor.wait_started()
        self._can_evict = len(config.cache_tiers) > 1
        self._only_remote_below_gpu = self._can_evict and all(
            isinstance(tier, RemoteCacheTierConfig) for tier in config.cache_tiers[1:]
        )
        # Completion bounds are logical: no page is allocated early.
        self._completion_limits: dict[int, int] = {}
        self._completion_pool_counts: dict[int, int] = {}
        self._completion_dummy_ids: set[int] = set()
        # Ledger blocks a padding cache reaches in the forward it pads.
        self._completion_dummy_limits: dict[int, int] = {}
        self._kv_pool_rebalance = bool(kv_cache_config.enable_kv_pool_rebalance)
        # Only the serving target cache keeps the ledger; the estimation pass admits no requests.
        self._reserves_completion = False
        if self._guaranteed_no_evict and not self.is_draft and not self.is_estimating_kv_cache:
            blocker = self._completion_reservation_blocker()
            if blocker is None:
                self._reserves_completion = True
                self._completion_pool_counts = self._gpu_slots_per_block()
            else:
                logger.warning(
                    f"GUARANTEED_NO_EVICT is not supported here ({blocker}); "
                    "KV cache manager v2 schedules with MAX_UTILIZATION instead."
                )
        if self._sparse_kv_offload is not None and (
            not self._can_evict or self._only_remote_below_gpu
        ):
            logger.warning(
                "Sparse KV cache offload runs without a host or disk cache tier: suspending a "
                "request cannot free its KV cache pages (a remote level stops taking them once "
                "its donor fails), and a decode-only worker cannot "
                "recompute them, so scheduling can stall once the device KV cache is full. "
                "Admission therefore reserves each request's offloaded history through its last "
                "token, which admits fewer requests. Set kv_cache_config.host_cache_size to give "
                "evicted pages a host tier."
            )
        if self.event_manager is not None:
            self.event_manager.set_layer_group_window_sizes(
                self._get_event_window_sizes_by_layer_group(
                    attention_only=isinstance(self.event_manager, StreamingKVCacheEventManager)
                )
            )
            self.event_manager.add_created_event(
                self._get_event_num_blocks_per_cache_level(config.cache_tiers, tokens_per_block),
                self._get_event_layer_group_ids(),
            )

        # Buffer membership has no physical ordering guarantee. The layer order
        # within a group is not part of its contract. Cache a stable physical-
        # layout representative for each role from the public pool descriptors.
        self.num_pools = len(self._layer_ids_by_group)
        self._pool_layer_ids_by_role: Dict[Tuple[int, DataRole], LayerId] = {}
        self._buffer_roles: set[tuple[int, DataRole]] = set()
        for pool_group in self.impl.pool_group_descs:
            for variant in pool_group.slot_desc.variants:
                pool_id = int(variant.layer_group_id)
                for coalesced in variant.coalesced_buffers:
                    for buffer_id in coalesced.buffer_ids:
                        self._buffer_roles.add((int(buffer_id.layer_id), buffer_id.role))
                        self._pool_layer_ids_by_role.setdefault(
                            (pool_id, buffer_id.role), buffer_id.layer_id
                        )
        groups_by_layer: dict[int, set[int]] = defaultdict(set)
        for group_id, buffers in enumerate(self.impl.buffer_grouping):
            for buffer in buffers:
                groups_by_layer[int(buffer.layer_id)].add(group_id)
        self.layer_to_pool_mapping_dict = {
            layer_id: next(iter(groups))
            for layer_id, groups in groups_by_layer.items()
            if len(groups) == 1
        }

        self.kv_cache_map: dict[int, _KVCache] = {}
        self._sleep_restore_mode: RestoreMode | None = None
        self._disagg_receive_ready: dict[int, torch.cuda.Event] = {}
        # See `wait_allocation_fences`.
        self._allocation_stream: torch.cuda.Stream | None = None
        self._on_allocation_stream: set[int] = set()
        # Each adopted request's ready events, by the kind of wait made on them.
        self._allocation_ready: dict[int, dict[str, torch.cuda.Event]] = {}
        self._request_stats_enabled_ids: set[int] = set()

        # Lazily built map of layer-group id -> sliding window size, restricted
        # to groups that are actually windowed. Only used by the debug-level
        # window-crossing log below.
        self._windowed_layer_group_sizes: Optional[Dict[int, int]] = None

        # Tracks the draft length allocated by try_allocate_generation per
        # request.  Used by extend_capacity_for_tokens to compute the exact
        # padding delta instead of blindly extending, which would cause
        # unbounded capacity growth.

        self._allocated_draft_lens: dict[int, int] = {}
        self._retained_generation_allocations: dict[int, int] = {}
        # Local reuse forfeited to connector block alignment since the last stats
        # report: tokens the connector served, and tokens recomputed.
        self._alignment_forfeited_served_tokens = 0
        self._alignment_forfeited_recomputed_tokens = 0

        # Draft widths of generation allocations that update_resources has not
        # reconciled yet, oldest first. Under the overlap scheduler step N+1 is
        # allocated (and possibly reverted or padded) before step N's update,
        # so the latest width in _allocated_draft_lens belongs to step N+1;
        # update_resources must rewind step N by the width step N was given.
        self._inflight_draft_lens: dict[int, list[int]] = {}
        # Armed by keep_growth_blocks().
        self._keep_growth_block = False
        # Per request, the slots kept above the rewound capacity; the next update gives them back.
        self._kept_growth_slack: dict[int, int] = {}
        # Automatic block-granular deferred decode resize / history sync state.
        self._enable_kv_pool_rebalance = bool(kv_cache_config.enable_kv_pool_rebalance)
        self._defer_decode_resize_flag: Optional[bool] = None
        self._swa_life_cycles_cached: list[tuple[int, int]] | None = None
        self._lazy_max_cap: Optional[int] = None
        self._logical_cap: dict[int, int] = {}
        self._cpp_cap: dict[int, int] = {}
        self._prealloc_floor_cpp: dict[int, int] = {}
        self._next_swa_sync_hist: dict[int, int] = {}
        self._deferred_hist_len: dict[int, int] = {}
        # Opt-in disaggregated generation admission token preallocation credits.
        self._disagg_prealloc_tokens_cached: int = int(kv_cache_config.disagg_gen_prealloc_tokens)
        self._disagg_prealloc_warned: bool = False
        self._disagg_prealloc_credit: dict[int, int] = {}
        self._disagg_prealloc_inflight_used: dict[int, int | list[int]] = {}
        # Defensive cap for get_num_available_tokens: when host cache is
        # enabled, clamp_max_seq_len_for_mem may return a value that spans
        # both GPU and host tiers.  Storing the explicit max_tokens (if set)
        # lets us cap the result to GPU-only capacity so callers like CUDA
        # graph warmup don't over-allocate beyond the GPU pool.
        # None when max_tokens is not explicitly configured — other config
        # paths (max_gpu_total_bytes, free_gpu_memory_fraction) are already
        # bounded by the GPU quota passed to GpuCacheTierConfig.
        self._gpu_max_tokens = kv_cache_config.max_tokens

        max_num_tokens = self.get_num_available_tokens(token_num_upper_bound=max_seq_len)

        if max_seq_len > max_num_tokens:
            logger.warning(
                f"max_seq_len {max_seq_len} is greater than max_num_tokens {max_num_tokens} "
                "that can be allocated in kv cache manager, setting "
                f"max_seq_len to {max_num_tokens}"
            )
            # max_num_tokens is a float from clamp_max_seq_len_for_mem; cast
            # so downstream int-only consumers (torch.randint size, range)
            # stay int.
            self.max_seq_len = int(max_num_tokens)

        self.max_blocks_per_seq = self._get_max_blocks_per_seq(self.max_seq_len)
        self._lazy_max_cap = self.max_seq_len + self._kv_alloc_extra_tokens

        self.enable_block_reuse = kv_cache_config.enable_block_reuse
        # Rebalancing grows pools in place after startup; attention sizes the KV pool
        # extents it keeps across steps by it.
        self.enable_kv_pool_rebalance = bool(kv_cache_config.enable_kv_pool_rebalance)
        self.disk_prefetch_num_reqs = kv_cache_config.disk_prefetch_num_reqs
        # With no eviction tier and a connector or the configuration asking for
        # it, an admitted full-attention request must keep the pages it needs
        # to finish: decode its output growth, a connector prefill its
        # remaining prompt, so a final-batch restore is not truncated by other
        # requests' chunks. Bounds are logical; no page is allocated early.
        # The connector is bound above, so the gate can read its declaration.
        self.enable_disagg_completion_reservation = (
            kv_cache_config.enable_disagg_completion_reservation
        )
        self._disagg_completion_limits: dict[int, int] = {}
        self._disagg_completion_pool_counts: dict[int, int] = {}
        self._completion_waiter = None
        self._disagg_completion_capacity = None
        self._completion_dummy_ids: set[int] = set()
        # Ledger blocks a padding cache from `add_dummy_requests` reaches in the
        # forward it pads, including the generation step the scheduler adds.
        self._completion_dummy_limits: dict[int, int] = {}
        blocker = self._disagg_completion_reservation_blocker()
        self._reserves_disagg_completion = blocker is None
        # A model that opts in (RuntimeHooks.disagg_gen_completion_reservation)
        # keeps every request within the free pool by lowering max_seq_len;
        # otherwise an impossible request is rejected when it arrives.
        self._clamps_to_completion_pool = self._reserves_disagg_completion and (
            gen_completion_reservation_default(self.gen_completion_reservation)
        )
        if self._reserves_disagg_completion:
            slots_per_block = self._gpu_slots_per_block()
            self._disagg_completion_pool_counts = dict(slots_per_block)
            if self._clamps_to_completion_pool and not self.is_estimating_kv_cache:
                self._clamp_max_seq_len_to_completion_pool()
        elif (
            self.enable_disagg_completion_reservation
            or (
                self.kv_connector_manager is not None
                and self.kv_connector_manager.requires_completion_reservation
            )
            or (
                self._reserves_completion
                and gen_completion_reservation_default(self.gen_completion_reservation)
            )
        ):
            if not self.is_draft and not self.is_estimating_kv_cache:
                logger.warning(
                    "The disaggregated completion reservation (enable_disagg_completion_reservation, "
                    "the connector, TRTLLM_DISAGG_GEN_COMPLETION_RESERVATION or the model's opt-in) "
                    f"is disabled: {blocker}"
                )

        enable_conversation_manager = (
            self.enable_block_reuse
            and self.block_reuse_policy == BlockReusePolicy.PER_CONVERSATION
            and self._can_publish_block_reuse
        )
        self.conversation_manager = (
            ConversationManager(
                block_reuse_config.max_num_turns,
                drop_extended_turns=block_reuse_config.drop_extended_turns,
            )
            if enable_conversation_manager
            else None
        )
        # Commit the SWA window where a prompt leaves the radix tree; see
        # _record_branch_snapshot_point. A draft pool commits at the target's
        # points, which live on the shared request, but records none itself.
        self._commit_branch_snapshots = (
            block_reuse_config.enable_branch_snapshot and self.enable_block_reuse
        )
        has_swa_layers = self._commit_branch_snapshots and self._has_windowed_layer_groups
        # A paired draft pool caps the target lookup at the common reuse depth,
        # which hides the fork, so joint reuse records no SWA branch points.
        if has_swa_layers and self.enable_joint_kv_cache_reuse and not self.is_draft:
            logger.warning(
                "block_reuse_config.enable_branch_snapshot is not applied to SWA "
                "layers with joint target/draft KV cache reuse."
            )
        self._record_branch_snapshots = (
            has_swa_layers
            and self._can_publish_block_reuse
            and not self.is_draft
            and not self.enable_joint_kv_cache_reuse
            and not self._has_cp_helix
        )
        self.can_share_inflight_prefix = self._can_share_inflight_prefix()

        logger.info(
            f"KVCacheManagerV2: IndexMapper capacity={index_mapper_capacity} "
            f"(max_num_sequences={max_num_sequences}, is_disagg={is_disagg}, "
            f"disable_overlap_scheduler={disable_overlap_scheduler}, "
            f"pp_size={mapping.pp_size}, "
            f"num_reserved_index_slots={num_reserved_index_slots}, "
            f"max_beam_width={max_beam_width}, "
            f"max_copy_beam_width={self.max_copy_beam_width})"
        )
        self.index_mapper = IndexMapper(
            index_mapper_capacity, max_beam_width, self.max_copy_beam_width
        )
        self._early_freed_index_requests: set[int] = set()
        # Finished generation-only requests whose KvCache.close() (a host-side
        # page release) waits for flush_deferred_closes, oldest first.
        self._defer_close_enabled = False
        self._deferred_closes: deque[tuple[int, _KVCache]] = deque()
        # Requests whose pages a connector is still reading from, so the
        # release half of `preempt_request` has to wait.
        self._pending_preemption: Dict[int, LlmRequest] = {}
        self._use_per_layer_page_tables = False
        self._prepare_page_table_tensor(index_mapper_capacity)
        self._init_mixed_precision_high_layer_offsets()

        self._log_kv_cache_pool_lifecycle_mapping()
        self._reserve_guard_page()
        if self._sparse_kv_offload is not None:
            self._setup_sparse_kv_offload(kv_cache_config, max_seq_len, num_reserved_index_slots)
        if self._reserves_completion:
            # Permanent diagnostic allocations are not part of idle capacity.
            stats = self._get_storage_statistics(GPU_LEVEL)
            # A resume is refused above this utilization, so the ledger never
            # admits work into the slots past it.
            resume_util = float(np.float32(kv_cache_config.max_util_for_resume))
            self._completion_resume_slots = {
                pool_id: int(stats[pool_id].total)
                - math.floor(resume_util * int(stats[pool_id].total))
                for pool_id in self._completion_pool_counts
            }
            self._completion_capacity = max(0, self._completion_free_blocks())
            if self.mapping.enable_attention_dp:
                self._completion_adp_dummy_blocks = self._adp_dummy_completion_blocks()

        if self._reserves_disagg_completion:
            self._measure_disagg_completion_capacity()

        # Last: bind the publisher socket and start its thread only once every check
        # above has passed. Constructing the manager is side-effect free, so a failure
        # anywhere earlier -- including the rank-coordinated aborts, where this rank
        # raises because a peer failed -- leaves nothing bound to clean up.
        if isinstance(event_manager, StreamingKVCacheEventManager):
            event_manager.start()
            logger.info("Streaming KV event fast path reuses V2 radix block hashes")

    def _measure_disagg_completion_capacity(self) -> None:
        """Measure the idle completion capacity from the GPU pool as it stands.

        Runs once the guard page is reserved: permanent diagnostic allocations
        are allocated pages, so the free count already leaves them out.
        """
        stats = self._get_storage_statistics(GPU_LEVEL)
        self._disagg_completion_capacity = min(
            (
                int(stats[pool_id].available) // count
                for pool_id, count in self._disagg_completion_pool_counts.items()
            ),
            default=0,
        )

    def _validate_speculative_config(self, spec_config: Optional["DecodingBaseConfig"]) -> None:
        """Validate speculative decoding after dtype resolution, before cache setup.

        Overrides may use ``self.dtype`` and ``spec_config``; other cache state
        has not been initialized yet. The base manager adds no restrictions.
        """

    def _iter_guard_candidate_buffers(self) -> Iterable[Tuple[int, torch.Tensor]]:
        """Yield ``(layer_idx, buffer)`` pairs a guard page can be parked on.

        Subclasses whose ``get_buffers`` needs extra arguments (e.g. the
        DeepSeekV4 override requires an ``attn_type``) or that expose pools
        unfit to host a guard page override this hook. The base iterates the
        pipeline-parallel attention layers and skips any pool ``get_buffers``
        reports as absent.
        """
        for layer_idx in self.pp_layers:
            buffer = self.get_buffers(layer_idx)
            if buffer is None:
                continue
            yield layer_idx, buffer

    def _resolve_guard_candidate(
        self, candidate: Tuple[int, torch.Tensor]
    ) -> Tuple[object, torch.Tensor, Sequence[int]]:
        """Resolve one guard candidate to ``(key, buffer, page_indices)``.

        ``key`` is what ``_guard_page_by_layer`` records the reserved page
        under; ``page_indices`` are the guard request's pages in ``buffer``.
        The base has one buffer and one page-index scale per ``layer_idx``,
        resolves the pages through the ``(layer_idx, Role.KEY)`` page-index
        path and keys by ``layer_idx``. Subclasses whose buffers are not
        identified by a bare ``layer_idx`` -- e.g. DeepSeekV4's
        per-(layer, attn-type) buffers, which allocate no generic ``Role.KEY``
        buffer -- override this to resolve the page indices for that specific
        buffer and to key by a buffer-unique value, so one buffer cannot
        clobber another's guard page.
        """
        layer_idx, buffer = candidate
        pages = self.get_batch_cache_indices([_GUARD_PAGE_REQUEST_ID], layer_idx=layer_idx)[0]
        return layer_idx, buffer, pages

    def _guard_reservation_detail(self) -> str:
        """Sample ``layer -> page`` tail for the guard-reservation warning.

        Subclasses whose guard keys are not a bare ``layer_idx`` override this
        so the message stays accurate instead of reporting ``page None``.
        """
        first = self.pp_layers[0]
        return f"(layer {first} -> page {self._guard_page_by_layer.get(first)})"

    def release_guard_page_for_sleep(self) -> bool:
        """Release the diagnostic cache after its GPU readers have retired.

        Returns:
            Whether a guard cache must be recreated before inference resumes.
        """
        if _GUARD_PAGE_REQUEST_ID not in self.kv_cache_map:
            return False
        self._remove_kv_cache(_GUARD_PAGE_REQUEST_ID)
        self._guard_page_by_layer.clear()
        return True

    def restore_guard_page_after_sleep(self) -> None:
        """Recreate a previously reserved guard cache on usable backing.

        Raises:
            RuntimeError: The diagnostic reservation could not be rebuilt.
                The caller must keep inference admission closed.
        """
        self._reserve_guard_page()
        if not self._guard_page_by_layer:
            raise RuntimeError("Could not recreate the KV cache guard page")

    def _reserve_guard_page(self) -> None:
        """Diagnostic: park masked-out page-table entries on a page nobody owns.

        Attention backends keep every entry of a row's page list in range, even
        entries a sliding window has evicted (FlashInfer dereferences a page id
        before applying ``window_left``). Those entries default to page 0, a
        live page some request owns, so the kernel reads a stranger's keys and
        values and trusts the mask to discard them. This reserves one page no
        request can be given, fills it with a recognisable pattern, and
        publishes its per-layer index so the backends park there instead: a
        masking bug then reads a detectable signature rather than silent garbage.

        ``TRTLLM_KV_GUARD_PAGE=1``/``zero`` fills zeros, ``nan`` fills NaN (any
        uncovered read fails visibly), a number fills that number. Unset -- the
        default -- reserves nothing. When on it costs one page and one index
        slot.
        """
        setting = self._guard_page_fill
        value = self._guard_page_value
        if value is None:
            self._guard_page_fill = ""
            return
        if self.num_locality_domains > 1:
            # The sentinel is restored per layer buffer after warmup scrubs, and a
            # localized pool has no single layer buffer to index it against.
            logger.warning(
                "TRTLLM_KV_GUARD_PAGE is not supported with locality domains; "
                "no guard page reserved"
            )
            self._guard_page_fill = ""
            self._guard_page_value = None
            return
        kv_cache = self._create_kv_cache(_GUARD_PAGE_REQUEST_ID, None, [1], is_dummy=True)
        if kv_cache is None:
            logger.warning("KVCacheManagerV2: could not reserve a guard page")
            self._guard_page_fill = ""
            return
        if not kv_cache.resume(self._stream.cuda_stream):
            logger.warning("KVCacheManagerV2: could not reserve a guard page")
            self.kv_cache_map.pop(_GUARD_PAGE_REQUEST_ID, None)
            kv_cache.close()
            self.index_mapper.remove_sequence(_GUARD_PAGE_REQUEST_ID)
            # The dummy create marked this id stats-excluded; free_resources
            # clears that on the normal teardown, so the bail-outs must too.
            self.impl.clear_stats_excluded(_GUARD_PAGE_REQUEST_ID)
            self._guard_page_fill = ""
            return
        # Never committed, so the reuse tree can never hand this page to a
        # request as a matched prefix.
        kv_cache.stop_committing()
        if not kv_cache.resize(1 + self._kv_alloc_extra_tokens):
            logger.warning("KVCacheManagerV2: could not size the guard page")
            self.kv_cache_map.pop(_GUARD_PAGE_REQUEST_ID, None)
            kv_cache.close()
            self.index_mapper.remove_sequence(_GUARD_PAGE_REQUEST_ID)
            # The dummy create marked this id stats-excluded; free_resources
            # clears that on the normal teardown, so the bail-outs must too.
            self.impl.clear_stats_excluded(_GUARD_PAGE_REQUEST_ID)
            self._guard_page_fill = ""
            return
        unfillable_dtype = False
        for candidate in self._iter_guard_candidate_buffers():
            key, buffer, pages = self._resolve_guard_candidate(candidate)
            page = next((int(p) for p in pages if p != BAD_PAGE_INDEX), None)
            if page is None or not 0 <= page < buffer.shape[0]:
                continue
            # Record the page only when the sentinel actually landed: a dtype
            # with no index_fill_ kernel (e.g. FP8) would leave the page holding
            # whatever it held before, so publishing it as a guard would be a
            # false claim.
            if _fill_kv_pages(buffer, [page], value):
                self._guard_page_by_layer[key] = page
            else:
                unfillable_dtype = True
        torch.cuda.synchronize()
        if not self._guard_page_by_layer:
            reason = (
                "no index_fill_ kernel for the KV dtype (e.g. FP8)"
                if unfillable_dtype
                else "no layer resolved it"
            )
            logger.warning(f"KVCacheManagerV2: guard page reserved but {reason}")
            self.kv_cache_map.pop(_GUARD_PAGE_REQUEST_ID, None)
            kv_cache.close()
            self.index_mapper.remove_sequence(_GUARD_PAGE_REQUEST_ID)
            # The dummy create marked this id stats-excluded; free_resources
            # clears that on the normal teardown, so the bail-outs must too.
            self.impl.clear_stats_excluded(_GUARD_PAGE_REQUEST_ID)
            self._guard_page_fill = ""
            return
        # Warning, not info: this is the only proof a run has that the switch
        # actually took. It stands down silently on several paths above, and a
        # run recorded as "guard page on" that was in fact unmitigated is worse
        # than no run at all. Nothing turns this on by default, so it cannot
        # add noise to a normal run.
        logger.warning(
            f"KVCacheManagerV2: TRTLLM_KV_GUARD_PAGE={setting} reserved a page on "
            f"{len(self._guard_page_by_layer)} layers "
            f"{self._guard_reservation_detail()}"
        )

    def guard_page_index(self, layer_idx: int) -> Optional[int]:
        """Page index the attention backend should park masked entries on.

        ``None`` when no guard page is reserved, which is the default; callers
        then keep their existing behaviour.
        """
        return self._guard_page_by_layer.get(layer_idx)

    def guard_page_indices(self) -> frozenset:
        """Every page index reserved as a guard, across layers.

        Layers in one pool can carry different page-index scales, so one
        reservation can surface as more than one index; callers that reason
        about a whole pool's page ids need all of them.
        """
        return frozenset(self._guard_page_by_layer.values())

    def _fill_fresh_kv_pages(self, request_id: int) -> None:
        """Diagnostic: write a known pattern into pages as they are handed out.

        A page recycled from one request to another still holds the previous
        owner's keys and values, so a decode that reads past what its own
        request wrote sees a stranger's data. Filling on assignment turns such a
        read into the pattern instead. Only pages not yet given to the request
        are written, and only beyond ``num_committed_tokens`` (rounded up, so a
        partially reused block stays protected) -- overwriting the matched or
        committed prefix would corrupt a correct answer.

        ``TRTLLM_KV_FRESH_PAGE_FILL=zero`` fills zeros; ``nan`` poisons (any read
        of an unwritten slot fails visibly). Unset -- the default -- touches
        nothing. This runs every generation step, so the no-new-page common case
        stays cheap: the per-pool page list is compared against the host copy
        the cache already maintains, and per-layer work happens only on a change.
        """
        if self._fresh_page_fill is None:
            return
        kv_cache = self.kv_cache_map.get(request_id)
        if kv_cache is None:
            return
        committed = int(getattr(kv_cache, "num_committed_tokens", 0) or 0)
        protected = ceil_div(committed, self._ledger_tokens_per_block)
        num_blocks = int(kv_cache.num_blocks)
        state = self._fresh_pages_filled.setdefault(request_id, {})
        filled = 0
        fill_stream = None
        unfillable_dtype = False
        for pool_id in range(self.num_pools):
            base = np.frombuffer(
                kv_cache.get_base_page_indices(pool_id), dtype=np.int32, count=num_blocks
            )
            previous = state.get(pool_id)
            if (
                previous is not None
                and previous.size == base.size
                and np.array_equal(previous, base)
            ):
                continue
            # Freshness is keyed off the block ORDINAL, not the physical page
            # id. ``get_base_page_indices`` is indexed by block ordinal, and an
            # ordinal names the same logical block across a request's life even
            # when its physical page moves: ``resume`` after an offload can
            # onboard an existing generated block into a different GPU slot,
            # copying the block's KV with it. Keying off the raw page id would
            # see that new slot as a brand-new allocation and overwrite the
            # restored KV. A page is fresh only when its ordinal had no page
            # last time -- a block newly appended past the previous length, or
            # an ordinal whose slot was empty (``BAD_PAGE_INDEX``). A block that
            # was already present and only changed page is a relocation of an
            # existing logical block, so it is left alone. A page released by a
            # shrink and later handed back regrows past the (then shorter)
            # previous length, so it is refilled -- the recycled-page leak the
            # fill exists to catch stays covered. (Every in-place shrink trims
            # ``_fresh_pages_filled`` via ``_after_shrink`` or runs a fill call
            # before regrowth, and release clears the state.)
            prev_size = 0 if previous is None else int(previous.size)
            fresh = []
            for ordinal, page in enumerate(base):
                page = int(page)
                if ordinal < protected or page == BAD_PAGE_INDEX:
                    continue
                if ordinal >= prev_size or int(previous[ordinal]) == BAD_PAGE_INDEX:
                    fresh.append(page)
            state[pool_id] = base.copy()
            if not fresh:
                continue
            # Staging and the previous owner's forward use the manager stream; native tier
            # copies hand their dependencies back to it before pages are handed out.
            # Order the diagnostic fill after that work without waiting for unrelated streams.
            if fill_stream is None:
                fill_stream = torch.cuda.current_stream(device=self._stream.device)
                fill_stream.wait_stream(self._stream)
            for layer_idx in self.pp_layers:
                if self._get_layer_execution_group(self.layer_offsets[layer_idx]) != pool_id:
                    continue
                buffer = self.get_buffers(layer_idx)
                if buffer is None:
                    continue
                # Same conversion the attention backends index the buffer
                # with: layers in one pool can carry different scales.
                scale = self.get_layer_page_index_scale(layer_idx)
                layer_offset = self.layer_offsets[layer_idx]
                kv_factor = self._get_layer_kv_factor_by_local_id(layer_offset)
                view_stride = self._get_cache_view_page_stride(scale, kv_factor)
                pages = [page * scale // view_stride for page in fresh]
                pages = [page for page in pages if 0 <= page < buffer.shape[0]]
                if pages:
                    if _fill_kv_pages(buffer, pages, self._fresh_page_fill):
                        filled += len(pages)
                    else:
                        unfillable_dtype = True
        if unfillable_dtype and not self._fresh_fill_unavailable_announced:
            # FP8 and other dtypes without an index_fill_ kernel can't carry the
            # pattern; say so once rather than silently doing nothing.
            self._fresh_fill_unavailable_announced = True
            logger.warning(
                "KVCacheManagerV2: TRTLLM_KV_FRESH_PAGE_FILL set but the KV dtype "
                "has no index_fill_ kernel (e.g. FP8); fresh-page fill skipped"
            )
        if filled:
            # The forward pass reads these pages in the same iteration, so the
            # fill has to be complete before it starts, whichever stream the model uses.
            # Waiting for the fill stream also covers its dependency on the manager stream.
            fill_stream.synchronize()
            if not self._fresh_fill_announced:
                # Once per process, at warning level, for the same reason the
                # guard page announces itself: a run needs proof from its own
                # log that the switch did something, not just that it was set.
                self._fresh_fill_announced = True
                logger.warning(
                    f"KVCacheManagerV2: TRTLLM_KV_FRESH_PAGE_FILL={self._fresh_page_fill} "
                    f"first fill covered {filled} pages for request {request_id}"
                )

    def _get_pool_roles(self, pool_id: int) -> Tuple[DataRole, Optional[DataRole]]:
        """Return the roles represented by the two page-table index lanes.

        When present, role B must be addressable from role A using a constant
        page-index offset.
        """
        if self.layer_specs is not None:
            layer_id = self._pool_layer_ids_by_role[(pool_id, Role.KEY)]
            roles = self._get_layer_roles_by_local_id(int(layer_id))
            return Role.KEY, Role.VALUE if Role.VALUE in roles else None
        role_b = None if self.kv_cache_type == CacheTypeCpp.SELFKONLY else Role.VALUE
        return Role.KEY, role_b

    def _explicit_layer_spec(self, local_layer_id: int) -> Optional[KVCacheLayerSpec]:
        """Explicitly supplied storage of a local layer, or None."""
        if self.layer_specs is not None:
            return self.layer_specs[local_layer_id]
        return self._appended_draft_layer_specs.get(local_layer_id)

    def _get_layer_kv_factor_by_local_id(self, local_layer_id: int) -> int:
        layer = self._explicit_layer_spec(local_layer_id)
        if layer is not None:
            return layer.kv_factor
        return self.kv_factor

    def _independent_draft_layers(self) -> set[int]:
        """Return native draft IDs that require a separate window and full logical blocks."""
        if self.dkv is None and not self._has_cp_helix:
            return set()
        draft = {self.layer_offsets[layer] for layer in self.draft_layer_ids}
        if self.dkv is not None:
            return draft
        # Helix shards implicit model layers and K-only draft latents with the target.
        return {
            local_id
            for local_id in draft
            if (spec := self._explicit_layer_spec(local_id)) is not None and spec.kv_factor == 2
        }

    def _validate_draft_storage(self, config: KVCacheManagerConfigPy, draft: set[int]) -> None:
        """Check that each local draft head can store every token in a logical block."""
        attention = {
            int(layer.layer_id): layer
            for layer in config.layers
            if isinstance(layer, AttentionLayerConfig)
        }
        for local_id in draft:
            spec = self._explicit_layer_spec(local_id)
            layer = attention.get(local_id)
            if (
                not self.is_disagg
                or spec is None
                or spec.kv_factor != 2
                or layer is None
                or layer.sliding_window_size is None
            ):
                raise ValueError(
                    "DKV and Helix require disaggregated serving and an explicit history "
                    "window for independent draft-owned K/V layers"
                )
            sizes = {buf.role: buf.size for buf in layer.buffers}
            expected = {
                role: spec.bytes_per_token(role) * self._ledger_tokens_per_block
                for role in spec.buffer_roles
            }
            if sizes != expected:
                raise ValueError(
                    f"Draft layer {local_id} must store a full logical block for each local head"
                )

    def _attention_quota_for_tokens(self, config: KVCacheManagerConfigPy, max_tokens: int) -> int:
        """Price each attention slot at its registered width before the native pool split."""
        width = config.tokens_per_block
        blocks = ceil_div(max_tokens, width)
        context_blocks = ceil_div(min(max_tokens, self.max_num_tokens), width)
        total = 0
        for layer in config.layers:
            if not isinstance(layer, AttentionLayerConfig):
                continue
            slots = blocks
            if layer.sliding_window_size is not None:
                # Retain one context chunk and the live windows of resident requests.
                window = _swa_window_blocks(
                    layer.sliding_window_size, self._generation_kv_capacity_headroom, width
                ) + ceil_div(layer.num_sink_tokens or 0, width)
                slots = min(
                    blocks, context_blocks + self._get_generation_request_capacity() * window
                )
            total += slots * sum(buffer.size for buffer in layer.buffers)
        return math.ceil(total / config.max_util_for_resume) + self._fixed_region_quota()

    def _configure_sharded_groups(
        self, config: KVCacheManagerConfigPy, impl: KVCacheManagerPy, draft: set[int]
    ) -> None:
        """Keep independent draft storage out of every target group and physical pool."""
        targets = {
            int(layer.layer_id)
            for layer in config.layers
            if isinstance(layer, AttentionLayerConfig)
        } - draft
        target_groups = []
        draft_groups = set()
        # A layer can split its buffers across several native groups.
        for group, buffers in enumerate(impl.buffer_grouping):
            layers = {int(buffer.layer_id) for buffer in buffers}
            if not draft.isdisjoint(layers):
                if not layers <= draft:
                    raise ValueError("Target and draft layers cannot share a layer group")
                draft_groups.add(group)
            elif not targets.isdisjoint(layers):
                target_groups.append(group)
        if draft:
            for pool in impl.pool_group_descs:
                groups = {int(v.layer_group_id) for v in pool.slot_desc.variants}
                if not draft_groups.isdisjoint(groups) and not groups <= draft_groups:
                    raise ValueError("Target and draft layers cannot share a cache pool")
        if self.dkv is not None:
            if not target_groups:
                raise ValueError("DKV requires at least one target attention group")
            self.dkv.life_cycles = tuple(target_groups)

    @cached_property
    def _layer_ids_by_group(self) -> list[list[int]]:
        # A split layer can occur in several groups. This is membership metadata,
        # not the partition promised by the deprecated layer_grouping API. The
        # grouping is fixed once `impl` is constructed, so it is built once.
        return [
            list(dict.fromkeys(int(buffer.layer_id) for buffer in buffers))
            for buffers in self.impl.buffer_grouping
        ]

    def _get_layer_execution_group(self, layer_id: int) -> int:
        group = self.layer_to_pool_mapping_dict.get(layer_id)
        if group is not None:
            return group
        return int(self.impl.get_buffer_group_id(layer_id, Role.KEY))

    def _get_layer_page_table_roles(
        self, local_layer_id: int, pool_id: int
    ) -> Tuple[DataRole, Optional[DataRole]]:
        layer = self._explicit_layer_spec(local_layer_id)
        if layer is None:
            return self._get_pool_roles(pool_id)
        return Role.KEY, (Role.VALUE if layer.kv_factor == 2 else None)

    def _get_layer_dtype_by_local_id(self, local_layer_id: int) -> DataType:
        layer = self._explicit_layer_spec(local_layer_id)
        if layer is not None:
            return layer.dtype
        return self.dtype

    def _get_layer_roles_by_local_id(self, local_layer_id: int) -> tuple[DataRole, ...]:
        layer = self._explicit_layer_spec(local_layer_id)
        if layer is not None:
            return layer.buffer_roles
        return tuple(self._get_buffer_roles_for_layer(local_layer_id))

    def _get_block_scale_role(self, role_a: DataRole, layer_id: int) -> Optional[DataRole]:
        """Select block scales for a role and local layer in the pool mapping."""
        if self._get_layer_dtype_by_local_id(layer_id) != DataType.NVFP4 or role_a != Role.KEY:
            return None
        # Mixed-precision high layers hold plain rows without block scales.
        if int(layer_id) in self.mixed_precision_high_layers.values():
            return None
        return Role.KEY_BLOCK_SCALE

    def _build_pool_mapping_tensors(self):
        """Build the (kv_cache_pool_pointers, kv_cache_pool_mapping) tensors.

        An overridable hook for subclasses whose pools coalesce extra
        per-layer buffers alongside K/V.
        """
        kv_cache_pool_pointers_list = []
        kv_cache_pool_mapping_list = []
        block_scale_pool_pointers_list = []
        uses_block_scale_pointers = any(
            self._get_layer_dtype_by_local_id(layer_id) == DataType.NVFP4
            for layer_id in range(self.num_local_layers)
        )
        if self._use_per_layer_page_tables:
            for layer_id in typed_range(LayerId(self.num_local_layers)):
                pool_id = self._get_layer_execution_group(layer_id)
                role_a, _ = self._get_layer_page_table_roles(layer_id, pool_id)
                kv_cache_pool_pointers_list.append(
                    [
                        self.impl.get_mem_pool_base_address(
                            layer_id, role_a, PageIndexMode.PER_LAYER
                        ),
                        0,
                    ]
                )
                if uses_block_scale_pointers:
                    block_scale_role = self._get_block_scale_role(role_a, layer_id)
                    block_scale_pool_pointers_list.append(
                        [
                            self.impl.get_mem_pool_base_address(
                                layer_id, block_scale_role, PageIndexMode.PER_LAYER
                            )
                            if block_scale_role is not None
                            else 0,
                            0,
                        ]
                    )
                kv_cache_pool_mapping_list.append([int(layer_id), 0])
        else:
            for pool_id in range(self.num_pools):
                role_a, _ = self._get_pool_roles(pool_id)
                layer_id = self._pool_layer_ids_by_role[(pool_id, role_a)]
                key_base_addr = self.impl.get_mem_pool_base_address(
                    layer_id, role_a, PageIndexMode.SHARED
                )
                kv_cache_pool_pointers_list.append([key_base_addr, 0])
                if uses_block_scale_pointers:
                    # The KEY/scale pointers are a (rep-layer, 0-offset) origin
                    # against which each layer's kv_cache_pool_mapping offset is
                    # resolved. The block-scale origin must reproduce the SAME
                    # per-layer offset() as KEY, so mirror the KEY base for the
                    # same representative layer and shift it back by that layer's
                    # offset. For the base manager offset(rep) == 0, so this is
                    # just the rep layer's scale base; for address-ranked
                    # subclasses (MiniMax-M3) offset(rep) may be non-zero, and the
                    # shift lands the origin on the pool's slot-0 scale address.
                    # This keeps block_scale_offset == offset without depending on
                    # the non-contractual layer_grouping order.
                    block_scale_role = self._get_block_scale_role(role_a, layer_id)
                    if block_scale_role is not None:
                        rep_offset = self._kv_pool_mapping_offset(layer_id, pool_id, key_base_addr)
                        scale_stride = (
                            self.get_layer_bytes_per_token(layer_id, block_scale_role)
                            * self._get_layer_kv_factor_by_local_id(layer_id)
                            * self.tokens_per_block
                        )
                        scale_base_addr = (
                            self.impl.get_mem_pool_base_address(
                                layer_id, block_scale_role, PageIndexMode.SHARED
                            )
                            - rep_offset * scale_stride
                        )
                    else:
                        scale_base_addr = 0
                    block_scale_pool_pointers_list.append([scale_base_addr, 0])

            for layer_id in typed_range(LayerId(self.num_local_layers)):
                layer_group_id = self._get_layer_execution_group(layer_id)
                role_a, role_b = self._get_pool_roles(layer_group_id)
                index_base_addr = kv_cache_pool_pointers_list[layer_group_id][0]
                if role_a == Role.KEY:
                    offset = self._kv_pool_mapping_offset(layer_id, layer_group_id, index_base_addr)
                else:
                    addr_offset = (
                        self.impl.get_mem_pool_base_address(layer_id, role_a, PageIndexMode.SHARED)
                        - index_base_addr
                    )
                    offset_divisor = self.impl.get_page_stride(layer_id, role_a)
                    if role_b is not None:
                        offset_divisor *= self._get_layer_kv_factor_by_local_id(layer_id)
                    offset = exact_div(
                        addr_offset,
                        offset_divisor,
                    )

                if (
                    self._get_layer_dtype_by_local_id(layer_id) != DataType.NVFP4
                    or role_a != Role.KEY
                ):
                    block_scale_offset = None
                else:
                    block_scale_role = self._get_block_scale_role(role_a, layer_id)
                    if block_scale_role is None:
                        block_scale_offset = None
                    else:
                        block_scale_base_addr = block_scale_pool_pointers_list[layer_group_id][0]
                        block_scale_addr_offset = (
                            self.impl.get_mem_pool_base_address(
                                layer_id, block_scale_role, PageIndexMode.SHARED
                            )
                            - block_scale_base_addr
                        )
                        block_scale_offset = exact_div(
                            block_scale_addr_offset,
                            self.get_layer_bytes_per_token(layer_id, block_scale_role)
                            * self._get_layer_kv_factor_by_local_id(layer_id)
                            * self.tokens_per_block,
                        )

                if block_scale_offset is not None:
                    assert block_scale_offset == offset, (
                        "Block scale offset and offset should be the same"
                    )

                kv_cache_pool_mapping_list.append([layer_group_id, offset])

        if uses_block_scale_pointers:
            for pool_id, block_scale_pool_pointers in enumerate(block_scale_pool_pointers_list):
                pool_pointers = kv_cache_pool_pointers_list[pool_id]
                kv_cache_pool_pointers_list[pool_id] = [
                    [pool_pointers[0], block_scale_pool_pointers[0]],
                    [pool_pointers[1], block_scale_pool_pointers[1]],
                ]

        kv_cache_pool_pointers = torch.tensor(
            kv_cache_pool_pointers_list,
            dtype=torch.int64,
            device="cpu",
            pin_memory=prefer_pinned(),
        )
        kv_cache_pool_mapping = torch.tensor(
            kv_cache_pool_mapping_list,
            dtype=torch.int32,
            device="cpu",
            pin_memory=prefer_pinned(),
        )
        return kv_cache_pool_pointers, kv_cache_pool_mapping

    def _prepare_page_table_tensor(self, index_mapper_capacity: int) -> None:
        # The default attention view shares indices between K/V and their scales.
        # Custom backends with separate tables override this initializer.
        for layer in self.kv_cache_manager_py_config.layers:
            if isinstance(layer, AttentionLayerConfig):
                groups = {
                    self.impl.get_buffer_group_id(layer.layer_id, buffer.role)
                    for buffer in layer.buffers
                }
                if len(groups) > 1:
                    raise ValueError(
                        f"Attention layer {layer.layer_id} has different buffer reuse policies; "
                        "the default attention backend requires one shared page-index table"
                    )
        # Keep role-dependent checks in this default page-table initializer:
        # custom layouts such as DeepSeek V4 override it with their own roles.
        # A lifecycle group can contain different page sizes in separate
        # physical pools (e.g. Gemma's heterogeneous head dimensions). Those
        # layers cannot share a pool pointer or page-index scale. Use the
        # per-layer conversion path, also required for SWA scratch slots,
        # while keeping the underlying lifecycle grouping unchanged.
        self._use_per_layer_page_tables = self.enable_swa_scratch_reuse or any(
            len(
                {
                    self.impl.get_page_stride(layer_id, self._get_pool_roles(pool_id)[0])
                    for layer_id in layer_ids
                    if self.has_buffer(layer_id, self._get_pool_roles(pool_id)[0])
                }
            )
            > 1
            for pool_id, layer_ids in enumerate(self._layer_ids_by_group)
        )
        if self.layer_specs is not None:
            storage_layouts = {(layer.dtype, layer.kv_factor) for layer in self.layer_specs}
            self._use_per_layer_page_tables |= len(storage_layouts) > 1
        elif self._appended_draft_layer_specs:
            storage_layouts = {(self.dtype, self.kv_factor)} | {
                (layer.dtype, layer.kv_factor)
                for layer in self._appended_draft_layer_specs.values()
            }
            self._use_per_layer_page_tables |= len(storage_layouts) > 1
        if self._use_per_layer_page_tables:
            self.num_attention_op_pools = self.num_local_layers
        else:
            self.num_attention_op_pools = self.num_pools

        self.kv_cache_pool_pointers, self.kv_cache_pool_mapping = self._build_pool_mapping_tensors()
        self.index_scales = torch.empty(
            self.num_pools, dtype=torch.int32, pin_memory=prefer_pinned(), device="cpu"
        )
        self.kv_offset = torch.empty(
            self.num_pools, dtype=torch.int32, pin_memory=prefer_pinned(), device="cpu"
        )
        for pool_id in range(self.num_pools):
            role_a, role_b = self._get_pool_roles(pool_id)
            layer_id = self._pool_layer_ids_by_role[(pool_id, role_a)]
            self.index_scales[pool_id] = self.impl.get_page_index_scale(layer_id, role_a)
            if role_b is not None:
                offset = exact_div(
                    self.impl.get_mem_pool_base_address(layer_id, role_b, PageIndexMode.SHARED)
                    - self.impl.get_mem_pool_base_address(layer_id, role_a, PageIndexMode.SHARED),
                    self.impl.get_page_stride(layer_id, role_a),
                )
                # This page table reaches the second role by its distance from the first,
                # which holds only while both sit in one medium. A host-backed pool beside
                # a device one is further apart than a page index can say, and the managers
                # whose layouts address them directly override this method.
                if not -(2**31) <= offset <= 2**31 - 1:
                    raise ValueError(
                        f"pool {pool_id} puts {role_b} {offset} pages from {role_a}, which a "
                        f"page index cannot carry; a layer whose roles live in different media "
                        f"needs a manager that addresses them directly"
                    )
                self.kv_offset[pool_id] = offset
            else:
                self.kv_offset[pool_id] = 0
        # Plain-int mirror of index_scales so the per-step block-table build
        # does not index a tensor per request (see get_batch_cache_indices*).
        self._index_scale_ints: List[int] = self.index_scales.tolist()

        # Keep unused block offsets as safe block index 0.
        if self._numa_local_pinned_buffers:
            from ..numa_pinned import numa_pinned_zeros

            host_zeros = functools.partial(numa_pinned_zeros, enabled=True)
        else:
            host_zeros = functools.partial(torch.zeros, device="cpu")
        self.host_kv_cache_block_offsets = host_zeros(
            self.num_pools,
            index_mapper_capacity * self.max_beam_width,
            2,  # key and value
            self.max_blocks_per_seq,
            dtype=torch.int32,
            pin_memory=prefer_pinned(),
        )
        self._prepare_page_table_materializer(index_mapper_capacity)
        if self._use_per_layer_page_tables:
            self._prepare_swa_scratch_copy_tensors(index_mapper_capacity)

    def _prepare_page_table_materializer(self, index_mapper_capacity: int) -> None:
        """Initialize transport after a layout has allocated its host tables."""
        self._page_table_materializer = _BasePageTableMaterializer(
            self.host_kv_cache_block_offsets,
            self._stream,
            self.index_scales,
            self.kv_offset,
            allocate_device_source=not self._use_per_layer_page_tables,
            output_row_capacity=index_mapper_capacity * self.max_copy_beam_width,
        )
        if not self._page_table_materializer.uses_device_expansion:
            # get_copy_index always slices the mapper's persistent copy-index
            # allocation. Probe that allocation once here instead of adding a
            # pinned-memory query to the non-CC per-step critical path.
            _check_page_table_is_gpu_addressable(
                copy_idx=self.index_mapper.get_copy_index([], 0, 1)
            )
        if self._page_table_materializer.uses_device_expansion:
            logger.info(
                "[KVCacheManager] Expanding the V2 page table from device memory: "
                "the host table is not addressable by the native page-table kernel."
            )

    def _kv_pool_mapping_offset(
        self, layer_id: LayerId, layer_group_id: int, key_base_addr: int
    ) -> int:
        """Per-layer offset recorded in ``kv_cache_pool_mapping``.

        The default derives the layer's position within its pool from the K
        base address, assuming every layer contributes exactly K(+V) to the
        pool slot so the layer stride is uniform. Managers whose pool slots
        may interleave extra per-layer buffers between layers (non-uniform
        layer strides — e.g. MiniMax M3 when the index-K buffer coalesces
        into the K/V pool) must override this with a positional formula.
        """
        addr_offset = (
            self.impl.get_mem_pool_base_address(layer_id, Role.KEY, PageIndexMode.SHARED)
            - key_base_addr
        )
        layer_stride = (
            self.get_layer_bytes_per_token(layer_id, Role.KEY)
            * self._get_layer_kv_factor_by_local_id(layer_id)
            * self.tokens_per_block
        )
        offset, remainder = divmod(addr_offset, layer_stride)
        if remainder:
            raise RuntimeError(
                f"Layer {int(layer_id)}'s K page starts {addr_offset} B into its pool slot, "
                f"which is not a multiple of one layer's K/V pages ({layer_stride} B). "
                "V2 coalesces a lifecycle's buffers by page size, so another buffer of this "
                "page size shares the K/V pool and the attention op cannot address the layer. "
                "Register that buffer with a different page size or override "
                "_kv_pool_mapping_offset."
            )
        return offset

    def _get_runtime_cache_size_layer_components(self) -> tuple[List[int], List[Optional[int]]]:
        if self.layer_specs is not None:
            # A spec covers K/V and scales; the manager's extra buffers (e.g. MiniMax-M3's
            # index-K) share the layer's pages, so they cost the same tokens.
            extra_buffers = (
                self._extra_buffers_per_layer(tokens_per_block=self.tokens_per_block) or {}
            )
            return (
                [
                    layer.bytes_per_token()
                    + sum(buffer.size for buffer in extra_buffers.get(local_layer_id, ()))
                    // self.tokens_per_block
                    for local_layer_id, layer in enumerate(self.layer_specs)
                ],
                list(self.max_attention_window_vec),
            )
        layer_sizes = []
        attention_windows = []
        for local_layer_idx in range(self.num_local_layers):
            layer_sizes.append(
                self.get_layer_bytes_per_token(local_layer_idx=local_layer_idx, data_role=Role.ALL)
            )
            attention_windows.append(self.max_attention_window_vec[local_layer_idx])
        return layer_sizes, attention_windows

    def _get_runtime_cache_size_scratch_group_keys(self) -> Sequence[int] | None:
        """Optional per-layer keys separating otherwise identical scratch groups."""
        return None

    def _get_generation_request_capacity(self) -> int:
        """Return the resident generation requests used for SWA sizing."""
        return self.max_batch_size + self.gen_preemption_headroom

    def _gpu_quota_for_max_tokens(self, max_tokens: float, max_util_for_resume: float) -> int:
        """GPU quota holding ``max_tokens`` at ``max_util_for_resume``, plus the fixed regions."""
        ratio_sized_quota = self._get_quota_from_max_tokens(max_tokens)
        return int(math.ceil(ratio_sized_quota / max_util_for_resume)) + self._fixed_region_quota()

    def _max_tokens_for_gpu_quota(self, quota: int, max_util_for_resume: float) -> float:
        """Tokens ``quota`` holds at ``max_util_for_resume`` once the fixed regions are taken out."""
        ratio_sized_quota = max(quota - self._fixed_region_quota(), 0)
        return self._get_max_tokens_from_quota(int(ratio_sized_quota * max_util_for_resume))

    @property
    def capacity_tokens_per_block(self) -> int:
        """Report global DKV capacity and preserve the per-rank page size for Helix."""
        return self._ledger_tokens_per_block if self.dkv is not None else self.tokens_per_block

    def map_dkv_pools(self, *, verify: bool = False) -> AbstractContextManager[list[PeerRegion]]:
        """Map peer attention pools after the manager finishes sizing the cache.

        Args:
            verify: Test each mapping before the cache stores any requests.
        """
        if self.dkv is None or self.is_estimating_kv_cache:
            raise ValueError("Peer mapping requires a DKV manager with final pool sizes")
        return map_peer_regions(self.dkv, self.impl, verify=verify)

    def _get_max_tokens_from_quota(self, quota: int) -> float:
        """Convert the rank-local byte quota to global token capacity."""
        tokens = self._get_max_tokens_from_quota_impl(quota)
        if self._ledger_tokens_per_block != self.tokens_per_block and not math.isinf(tokens):
            # Only whole physical pages can contribute to the shared ledger.
            tokens = int(tokens) // self.tokens_per_block * self._ledger_tokens_per_block
        return tokens

    def _get_max_tokens_from_quota_impl(self, quota: int) -> float:
        layer_sizes, attention_windows = self._get_runtime_cache_size_layer_components()
        (
            context_size_per_token,
            generation_size_per_token,
            generation_swa_size_per_request,
        ) = _estimate_cache_size_components(
            layer_sizes,
            attention_windows,
            self.tokens_per_block,
            scratch=self.enable_swa_scratch_reuse,
            generation_capacity_headroom=self._generation_kv_capacity_headroom,
            layer_specs=self.layer_specs,
            scratch_group_keys=self._get_runtime_cache_size_scratch_group_keys(),
        )
        size_per_batch = self._get_generation_request_capacity() * generation_swa_size_per_request
        if quota < size_per_batch:
            return 0
        context_limit_quota = self.max_num_tokens * context_size_per_token + size_per_batch
        if quota <= context_limit_quota:
            if context_size_per_token <= 0:
                return float("inf")
            return (quota - size_per_batch) / context_size_per_token

        if generation_size_per_token <= 0:
            return float("inf")
        return self.max_num_tokens + (quota - context_limit_quota) / generation_size_per_token

    def _get_quota_from_max_tokens(self, max_tokens: int) -> int:
        """Convert global token capacity to the rank-local byte quota."""
        if self._ledger_tokens_per_block != self.tokens_per_block:
            # Every ledger block costs one physical page on each rank.
            blocks = ceil_div(int(max_tokens), self._ledger_tokens_per_block)
            max_tokens = blocks * self.tokens_per_block
        return self._get_quota_from_max_tokens_impl(max_tokens)

    def _get_quota_from_max_tokens_impl(self, max_tokens: int) -> int:
        layer_sizes, attention_windows = self._get_runtime_cache_size_layer_components()
        (
            context_size_per_token,
            generation_size_per_token,
            generation_swa_size_per_request,
        ) = _estimate_cache_size_components(
            layer_sizes,
            attention_windows,
            self.tokens_per_block,
            scratch=self.enable_swa_scratch_reuse,
            generation_capacity_headroom=self._generation_kv_capacity_headroom,
            layer_specs=self.layer_specs,
            scratch_group_keys=self._get_runtime_cache_size_scratch_group_keys(),
        )
        context_tokens = min(max_tokens, self.max_num_tokens)
        generation_tokens = max_tokens - context_tokens
        return int(
            context_tokens * context_size_per_token
            + generation_tokens * generation_size_per_token
            + self._get_generation_request_capacity() * generation_swa_size_per_request
        )

    def _get_event_num_blocks_per_cache_level(
        self,
        cache_tiers: List[CacheTierConfig],
        tokens_per_block: int,
    ) -> List[int]:
        bytes_per_block = self.get_cache_bytes_per_token() * tokens_per_block
        if bytes_per_block <= 0:
            return []
        return [int(tier.quota // bytes_per_block) for tier in cache_tiers]

    def _get_event_layer_group_ids(self) -> List[int]:
        return [int(layer_group_id) for layer_group_id in range(len(self._layer_ids_by_group))]

    def _get_windowed_layer_group_sizes(self) -> Dict[int, int]:
        """Layer-group id -> window size, for groups whose window is smaller than max_seq_len.

        Groups whose window equals max_seq_len are not windowed and are skipped.
        """
        if self._windowed_layer_group_sizes is None:
            self._windowed_layer_group_sizes = {
                group_id: window_size
                for group_id, window_size in self._get_event_window_sizes_by_layer_group().items()
                if 0 < window_size < self.max_seq_len
            }
        return self._windowed_layer_group_sizes

    def _describe_page_indices(self, kv_cache: _KVCache, layer_group_id: int) -> str:
        """Block ids backing a layer group, abbreviated to a count and a range."""
        try:
            # get_base_page_indices() pads to max_blocks_per_seq with BAD_PAGE_INDEX;
            # only the first num_blocks entries belong to the sequence, and recycled
            # (windowed) blocks within that range are BAD_PAGE_INDEX too.
            indices = [
                p
                for p in kv_cache.get_base_page_indices(layer_group_id)[: kv_cache.num_blocks]
                if p != BAD_PAGE_INDEX
            ]
        except Exception as exc:  # pragma: no cover - diagnostics must never break a run
            return f"<unavailable: {exc}>"
        if not indices:
            return "num_blocks=0"
        return f"num_blocks={len(indices)}, block_range=[{min(indices)}, {max(indices)}]"

    def _log_window_crossing(
        self,
        req: LlmRequest,
        kv_cache: _KVCache,
        pre_capacity: int,
        new_capacity: int,
        phase: str,
    ) -> None:
        """Log once per sequence per windowed pool when KV capacity crosses the window.

        The crossing (capacity <= window before, > window after) is where a
        windowed pool starts recycling blocks, so it is the first suspect when
        an attention kernel fails at a sequence length near the window.
        Capacity grows monotonically within a request, so the condition below
        fires at most once per request per pool without extra bookkeeping.

        Debug level only. This runs for every request on every step, so the
        integer crossing test comes first and the logger is consulted only for
        an actual crossing: ``is_debug_enabled`` resolves the caller's module
        from the stack, which at a 1024-request batch costs more per step than
        the allocation it follows.
        """
        if new_capacity <= pre_capacity:
            return
        for layer_group_id, window_size in self._get_windowed_layer_group_sizes().items():
            if not (pre_capacity <= window_size < new_capacity):
                continue
            if not logger.is_debug_enabled():
                return
            logger.debug(
                f"[KVCacheManagerV2] request {req.py_request_id} crossed the sliding window "
                f"during {phase}: layer_group_id={layer_group_id}, window={window_size}, "
                f"capacity {pre_capacity} -> {new_capacity} tokens, "
                f"tokens_per_block={self.tokens_per_block}, "
                f"{self._describe_page_indices(kv_cache, layer_group_id)}"
            )

    def _get_event_window_sizes_by_layer_group(
        self, attention_only: bool = False
    ) -> Dict[int, int]:
        # Assumes every layer listed in a group shares the same sliding_window_size,
        # which is part of the lifecycle identity. Only the
        # first layer's window is read; if the grouping policy ever permits
        # mixed windows in one group, this needs to fan out per-layer. A layer
        # can belong to several groups through buffer policy overrides.
        #
        # `attention_only` is set for the streaming event manager, which tracks
        # attention prefix reuse only: excluding SSM and other non-attention life cycles
        # prevents a state life cycle (which reports max_seq_len as its window) from
        # tying with the attention life cycle and being selected as the event target.
        # The buffered manager keeps every layer group, so its windows are unchanged.

        def get_event_window_size(layer_config: object) -> int:
            window_size = getattr(layer_config, "sliding_window_size", None)
            return self.max_seq_len if window_size is None else int(window_size)

        window_sizes: Dict[int, int] = {}
        for layer_group_id, layer_ids in enumerate(self._layer_ids_by_group):
            # Native bindings expose grouping, not the private Python lifecycle registry.
            layer_config = self.kv_cache_manager_py_config.layers[int(layer_ids[0])]
            if attention_only and not isinstance(layer_config, AttentionLayerConfig):
                continue
            window_sizes[int(layer_group_id)] = get_event_window_size(layer_config)
        return window_sizes

    def _format_kv_cache_pool_lifecycle_entry(self, layer_id: LayerId, role: DataRole) -> str:
        for pool_group in self.impl.pool_group_descs:
            for variant in pool_group.slot_desc.variants:
                for coalesced in variant.coalesced_buffers:
                    for buffer_id in coalesced.buffer_ids:
                        if int(buffer_id.layer_id) == int(layer_id) and str(buffer_id.role) == str(
                            role
                        ):
                            return (
                                f"role={role!s}, "
                                f"pool_group_id={int(pool_group.pool_group_index)}, "
                                f"layer_group_id={int(variant.layer_group_id)}"
                            )
        return f"role={role!s}, pool_group_id=?, layer_group_id=?"

    def get_gpu_pool_bytes(self) -> list[int]:
        """Return the device-backed bytes of each GPU pool group: slot count times slot bytes.

        With sparse KV cache offload a GPU-level pool group also holds pools of pinned host
        memory mapped into the device. The storage statistics give a slot size for every pool
        of the group, so the host-backed pools' slot bytes are left out.
        """
        host_slot_bytes = {
            int(group.pool_group_index): sum(
                int(pool.slot_bytes)
                for pool in group.pools
                if pool.storage_medium != CacheTier.GPU_MEM
            )
            for group in self.impl.pool_group_descs
        }
        pool_bytes = []
        for pool_group_id, stat in enumerate(self._get_storage_statistics(GPU_LEVEL)):
            slot_bytes = sum(int(size) for size in stat.slot_sizes)
            slot_bytes -= host_slot_bytes.get(pool_group_id, 0)
            pool_bytes.append(int(stat.total) * slot_bytes)
        return pool_bytes

    def _log_kv_cache_pool_lifecycle_mapping(self) -> None:
        entries = OrderedDict()
        for layer in self.kv_cache_manager_py_config.layers:
            for buffer in layer.buffers:
                entries.setdefault(
                    self._format_kv_cache_pool_lifecycle_entry(layer.layer_id, buffer.role), None
                )

        if not entries:
            return

        logger.info(f"{type(self).__name__} role-to-pool/lifecycle mapping:")
        for entry in entries:
            logger.info(entry)

    def _prepare_swa_scratch_copy_tensors(self, index_mapper_capacity: int) -> None:
        pool_ids = torch.empty(
            self.num_attention_op_pools,
            2,
            dtype=torch.long,
            device="cpu",
        )
        scales = torch.empty(
            self.num_attention_op_pools,
            2,
            dtype=torch.int32,
            device="cpu",
        )
        layer_offsets = torch.empty_like(scales)
        scratch_pages = torch.empty_like(scales)
        for local_layer_idx in range(self.num_local_layers):
            layer_id = LayerId(local_layer_idx)
            pool_id = self._get_layer_execution_group(layer_id)
            role_a, role_b = self._get_layer_page_table_roles(layer_id, pool_id)
            roles = [
                role_a,
                role_a if role_b is None else role_b,
            ]
            for role_idx, role in enumerate(roles):
                converter = self.impl.get_page_index_converter(layer_id, role)
                if converter.expansion != 1:
                    raise NotImplementedError(
                        "SWA scratch block-table conversion does not support "
                        f"expanded page indices yet: layer={layer_id}, role={role}, "
                        f"expansion={converter.expansion}"
                    )
                pool_ids[local_layer_idx, role_idx] = pool_id
                scales[local_layer_idx, role_idx] = int(converter.scale)
                layer_offsets[local_layer_idx, role_idx] = int(converter.layer_offset)
                scratch_pages[local_layer_idx, role_idx] = int(converter.scratch_pages_per_block)

        staging_capacity = index_mapper_capacity * self.max_copy_beam_width
        device = torch.device("cuda", torch.cuda.current_device())
        self._device_kv_cache_block_offsets_input = torch.empty_like(
            self.host_kv_cache_block_offsets,
            device=device,
        )
        self._device_attention_op_block_offsets_staging = torch.empty(
            self.num_attention_op_pools,
            staging_capacity,
            2,
            self.max_blocks_per_seq,
            dtype=torch.int32,
            device=device,
        )
        self._device_num_contexts = torch.empty((), dtype=torch.int32, device=device)
        self._device_attention_op_pool_ids = pool_ids.to(device=device)
        self._device_attention_op_scales = scales.to(device=device)
        self._device_attention_op_layer_offsets = layer_offsets.to(device=device)
        if self.enable_swa_scratch_reuse:
            # Lane ``layer * 2 + role`` is relative to the full per-layer output.
            lane_pools = pool_ids.reshape(-1)
            pool_lanes = torch.argsort(lane_pools, stable=True).to(dtype=torch.int32)
            pool_lane_offsets = torch.zeros(self.num_pools + 1, dtype=torch.int32)
            pool_lane_offsets[1:] = torch.cumsum(
                torch.bincount(lane_pools, minlength=self.num_pools), dim=0
            )
            self._device_copy_idx_int32_staging = torch.zeros(
                staging_capacity, dtype=torch.int32, device=device
            )
            self._device_attention_op_converters = torch.stack(
                (pool_ids.to(dtype=torch.int32), scales, layer_offsets), dim=-1
            ).to(device=device)
            self._device_attention_op_pool_lanes = pool_lanes.to(device=device)
            self._device_attention_op_pool_lane_offsets = pool_lane_offsets.to(device=device)
        else:
            self._device_copy_idx_staging = torch.zeros(
                staging_capacity, dtype=torch.long, device=device
            )
        self._device_attention_op_scratch_pages = scratch_pages.to(device=device)
        self._device_block_positions = torch.arange(
            self.max_blocks_per_seq,
            dtype=torch.int32,
            device=device,
        )

        # Asked rather than derived: a block still in the window, or held as a sink, is
        # never stale and so never scratch, and that reasoning belongs with the window and
        # rewind margins the manager already holds.
        self._max_scratch_slots = max(1, self.impl.max_scratch_slots(self.max_blocks_per_seq))
        scratch_slots_shape = (
            self.num_pools,
            staging_capacity,
            self._max_scratch_slots,
        )
        self._host_scratch_begs_staging = torch.zeros(
            self.num_pools,
            staging_capacity,
            dtype=torch.int32,
            pin_memory=prefer_pinned(),
            device="cpu",
        )
        self._host_scratch_ends_staging = torch.zeros(
            self.num_pools,
            staging_capacity,
            dtype=torch.int32,
            pin_memory=prefer_pinned(),
            device="cpu",
        )
        self._host_scratch_slots_staging = torch.zeros(
            scratch_slots_shape,
            dtype=torch.int32,
            pin_memory=prefer_pinned(),
            device="cpu",
        )
        self._device_scratch_begs_staging = torch.zeros(
            self.num_pools,
            staging_capacity,
            dtype=torch.int32,
            device=device,
        )
        self._device_scratch_ends_staging = torch.zeros(
            self.num_pools,
            staging_capacity,
            dtype=torch.int32,
            device=device,
        )
        self._device_scratch_slots_staging = torch.zeros(
            scratch_slots_shape,
            dtype=torch.int32,
            device=device,
        )

    def _copy_scratch_metadata_to_device(
        self,
        request_ids: List[int],
        num_contexts: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        host_begs = self._host_scratch_begs_staging[:, :num_contexts]
        host_ends = self._host_scratch_ends_staging[:, :num_contexts]
        host_slots = self._host_scratch_slots_staging[:, :num_contexts, :]
        host_begs.zero_()
        host_ends.zero_()
        host_slots.zero_()

        for pool_id in range(self.num_pools):
            for context_idx, request_id in enumerate(request_ids[:num_contexts]):
                entry = get_scratch_entry(self.kv_cache_map[request_id], pool_id)
                if entry is None:
                    continue
                scratch_range, slot_ids = entry
                if len(slot_ids) > self._max_scratch_slots:
                    raise RuntimeError(
                        f"Scratch slot count {len(slot_ids)} exceeds staging capacity "
                        f"{self._max_scratch_slots}"
                    )
                host_begs[pool_id, context_idx] = int(scratch_range.beg)
                host_ends[pool_id, context_idx] = int(scratch_range.end)
                for slot_idx, slot_id in enumerate(slot_ids):
                    host_slots[pool_id, context_idx, slot_idx] = int(slot_id)

        self._device_scratch_begs_staging.copy_(
            self._host_scratch_begs_staging,
            non_blocking=True,
        )
        self._device_scratch_ends_staging.copy_(
            self._host_scratch_ends_staging,
            non_blocking=True,
        )
        self._device_scratch_slots_staging.copy_(
            self._host_scratch_slots_staging,
            non_blocking=True,
        )
        return (
            self._device_scratch_begs_staging,
            self._device_scratch_ends_staging,
            self._device_scratch_slots_staging,
        )

    def _copy_per_layer_block_offsets(
        self,
        dst_tensor: torch.Tensor,
        copy_idx: torch.Tensor,
        num_seqs: int,
        num_blocks: int,
        stream: torch.cuda.Stream,
    ) -> None:
        """Convert the batch's base-table rows into per-layer tables in ``dst_tensor``."""
        if self._page_table_materializer.uses_device_staging:
            # The kernel cannot read the host table here, so it reads a device copy.
            with torch.cuda.stream(stream):
                self._device_kv_cache_block_offsets_input.copy_(
                    self.host_kv_cache_block_offsets,
                    non_blocking=True,
                )
                rows = self._device_copy_idx_int32_staging[:num_seqs]
                rows.copy_(copy_idx, non_blocking=True)
            source = self._device_kv_cache_block_offsets_input
        else:
            # Both the table and IndexMapper's int32 row map are pinned host buffers.
            source = self.host_kv_cache_block_offsets
            rows = copy_idx
        copy_per_layer_block_offsets_to_device(
            source,
            dst_tensor[: self.num_attention_op_pools],
            rows,
            self._device_attention_op_converters,
            self._device_attention_op_pool_lane_offsets,
            self._device_attention_op_pool_lanes,
            num_blocks,
            stream.cuda_stream,
        )

    def _copy_batch_block_offsets_per_layer(
        self,
        dst_tensor: torch.Tensor,
        request_ids: List[int],
        copy_idx: torch.Tensor,
        num_contexts: int,
        num_seqs: int,
        max_blocks: Optional[int],
    ) -> None:
        if not self.enable_swa_scratch_reuse:
            self._device_kv_cache_block_offsets_input.copy_(
                self.host_kv_cache_block_offsets, non_blocking=True
            )
            self._device_copy_idx_staging[:num_seqs].copy_(copy_idx, non_blocking=True)
            # Conversion tensors and staging can contain only a subclass's output layers.
            _copy_per_layer_block_offsets_compiled(
                self._device_kv_cache_block_offsets_input,
                self._device_copy_idx_staging,
                self._device_attention_op_pool_ids,
                self._device_attention_op_scales,
                self._device_attention_op_layer_offsets,
                self._device_attention_op_block_offsets_staging,
            )
            dst_tensor[: self.num_attention_op_pools, :num_seqs].copy_(
                self._device_attention_op_block_offsets_staging[:, :num_seqs],
                non_blocking=True,
            )
            return
        has_scratch = num_contexts > 0 and any(
            self.kv_cache_map[request_id].has_scratch_slots
            for request_id in request_ids[:num_contexts]
        )
        uses_device_staging = self._page_table_materializer.uses_device_staging
        if not has_scratch:
            # A staged copy stays on the current stream, where the scratch path
            # also refills the shared device input.
            self._copy_per_layer_block_offsets(
                dst_tensor,
                copy_idx,
                num_seqs,
                self.max_blocks_per_seq if max_blocks is None else max_blocks,
                torch.cuda.current_stream() if uses_device_staging else self._stream,
            )
            return
        # The compiled overlay works on the full fixed-shape staging buffer, so
        # convert every column there; both run on the current stream.
        self._copy_per_layer_block_offsets(
            self._device_attention_op_block_offsets_staging,
            copy_idx,
            num_seqs,
            self.max_blocks_per_seq,
            torch.cuda.current_stream(),
        )
        scratch_begs, scratch_ends, scratch_slots = self._copy_scratch_metadata_to_device(
            request_ids,
            num_contexts,
        )
        self._device_num_contexts.fill_(num_contexts)
        _overlay_swa_scratch_pages_compiled(
            self._device_attention_op_block_offsets_staging,
            self._device_attention_op_pool_ids,
            self._device_attention_op_scales,
            self._device_attention_op_layer_offsets,
            self._device_attention_op_scratch_pages,
            self._device_block_positions,
            scratch_begs,
            scratch_ends,
            scratch_slots,
            self._device_num_contexts,
        )
        dst_tensor[: self.num_attention_op_pools, :num_seqs].copy_(
            self._device_attention_op_block_offsets_staging[
                : self.num_attention_op_pools,
                :num_seqs,
            ],
            non_blocking=True,
        )

    def _get_buffer_roles_for_layer(self, local_layer_idx: int) -> List[DataRole]:
        """Return the primary cache roles allocated for one local layer."""
        layer = self._explicit_layer_spec(local_layer_idx)
        if layer is not None:
            return list(layer.buffer_roles)
        roles = [Role.KEY]
        if self.kv_cache_type != CacheTypeCpp.SELFKONLY:
            roles.append(Role.VALUE)
        if self.dtype == DataType.NVFP4:
            head_dim = self.head_dim_per_layer[local_layer_idx]
            assert head_dim % 2 == 0, (
                f"head_dim must be divisible by 2 for nvfp4 kv cache, "
                f"but layer {local_layer_idx} has head_dim={head_dim}"
            )
            roles.append(Role.KEY_BLOCK_SCALE)
            if self.kv_cache_type != CacheTypeCpp.SELFKONLY:
                roles.append(Role.VALUE_BLOCK_SCALE)
        return roles

    def _explicit_layer_config(
        self,
        local_layer_id: int,
        layer: KVCacheLayerSpec,
        tokens_per_block: int,
        extra_buffers: Sequence[BufferConfig] = (),
    ) -> AttentionLayerConfig:
        """Storage config of a layer described by an explicit layer spec."""
        scale_roles = (Role.KEY_BLOCK_SCALE, Role.VALUE_BLOCK_SCALE)
        return AttentionLayerConfig(
            layer_id=LayerId(local_layer_id),
            buffers=[
                BufferConfig(
                    role=role,
                    size=layer.bytes_per_token(role) * tokens_per_block,
                    # Keep NVFP4 data (1), its scales (2), and other data (0)
                    # separate while preserving matching K/V page order.
                    coalescing_group=(
                        1 + int(role in scale_roles)
                        if layer.dtype == DataType.NVFP4 and self._separate_nvfp4_coalescing
                        else 0
                    ),
                )
                for role in (Role.KEY, Role.VALUE, *scale_roles)
                if role in layer.buffer_roles
            ]
            + list(extra_buffers),
            sliding_window_size=self.max_attention_window_vec[local_layer_id],
            num_sink_tokens=layer.num_sink_tokens,
            reuse_policy=layer.reuse_policy,
        )

    def _build_base_config(
        self,
        kv_cache_config: KvCacheConfig,
        *,
        tokens_per_block: int,
        cache_tiers: List[CacheTierConfig],
    ) -> KVCacheManagerConfigPy:
        """Build the general cache configuration used by most models.

        Models that need a custom configuration should subclass
        :class:`KVCacheManagerV2` and override :meth:`_build_cache_config` to
        update the necessary fields.
        """
        scratch_reuse_config = None
        if self.enable_swa_scratch_reuse:
            # Context requests allocate num_extra_kv_tokens for spec decoding.
            # They should not count toward the scratch range.
            scratch_reuse_config = SwaScratchReuseConfig(max_rewind_len=self.num_extra_kv_tokens)

        # Beam search only replicates blocks from the prompt tail onward, so
        # KVCacheDesc splits each request into a shared prefix (prompt_length)
        # and a per-beam tail. Nothing here knows how a typical sequence divides
        # into prompt and output, so the descs leave prompt_length at 0: every
        # block counts as per-beam, which over-provisions rather than under-
        # provisions the block counts the CUDA-graph warmup constraints depend
        # on. Because the factor is then uniform across life cycles it cancels
        # out in the normalized ratio, leaving the static split exactly where it
        # is today; the runtime tuner refines it once avg_prompt_length has real
        # samples (see KvCacheManager::tryUpdateTargetRatios). Set
        # kv_cache_config.pool_ratio explicitly to pin the split instead.
        #
        # Context requests always run at beam width 1 -- beams are only added at
        # the first generation step (_ensure_generation_beam_width).
        beam_width = self.max_beam_width
        typical_step = None
        constraints = []
        if kv_cache_config.pool_ratio is None:
            typical_seq_len = self._get_typical_seq_len(kv_cache_config)
            if typical_seq_len is not None and typical_seq_len > self.max_seq_len:
                raise ValueError(
                    f"kv_cache_config.avg_seq_len ({typical_seq_len}) must be less than or "
                    f"equal to max_seq_len ({self.max_seq_len})"
                )

            if self._sparse_kv_offload is not None:
                # A worker that offloads sparse history only decodes: every resident
                # request is a generation request, and warmup runs no context batch.
                # Size its step for the length offload is sized for, which is
                # max_seq_len when avg_seq_len is not set.
                typical_seq_len = self._get_sparse_offload_seq_len(kv_cache_config)
                # Use the first token in the last ledger block: full-history pools
                # still need the same number of pages, while sliding windows span
                # their maximum number of pages as decode crosses a block boundary.
                typical_seq_len = (
                    (typical_seq_len - 1) // self._ledger_tokens_per_block
                ) * self._ledger_tokens_per_block + 1

            if typical_seq_len is not None:
                # Model enough generation requests to fill the resident request
                # capacity without over-provisioning windowed cache pools, beside one
                # context request unless the worker only decodes.
                generation_request_capacity = self._get_generation_request_capacity()
                generation_history_length = max(0, typical_seq_len - self.max_draft_len - 1)
                generation = KVCacheDesc(
                    capacity=typical_seq_len,
                    history_length=generation_history_length,
                    beam_width=beam_width,
                )
                if self._sparse_kv_offload is not None:
                    typical_step = BatchDesc([generation] * generation_request_capacity)
                else:
                    context_capacity = (
                        self.max_num_tokens if self.max_num_tokens is not None else typical_seq_len
                    ) + self._kv_alloc_extra_tokens
                    typical_step = BatchDesc(
                        [KVCacheDesc(capacity=context_capacity, history_length=0)]
                        + [generation] * (generation_request_capacity - 1)
                    )
                    # General and chunked-prefill warmup uses one fresh context request
                    # at the per-iteration token budget.
                    if self.max_num_tokens is not None:
                        constraints.append(
                            BatchDesc(
                                [
                                    KVCacheDesc(
                                        capacity=self.max_num_tokens + self._kv_alloc_extra_tokens,
                                        history_length=0,
                                    )
                                ]
                            )
                        )

        initial_pool_ratio = kv_cache_config.pool_ratio
        if self.layer_specs is not None:
            # Subclass buffers beyond K/V/scales (e.g. MiniMax-M3's index-K) follow the spec-built ones.
            extra_buffers_per_layer = (
                self._extra_buffers_per_layer(tokens_per_block=tokens_per_block) or {}
            )
            layer_configs = [
                self._explicit_layer_config(
                    local_layer_id,
                    layer,
                    tokens_per_block,
                    extra_buffers=extra_buffers_per_layer.get(local_layer_id, ()),
                )
                for local_layer_id, layer in enumerate(self.layer_specs)
            ]
            # Only a manager hosting draft layers sizes their windowed lifecycle itself; other
            # layer-spec managers keep the backend's split.
            if (
                self.hosts_unified_draft_layers
                and initial_pool_ratio is None
                and typical_step is None
            ):
                initial_pool_ratio = self._windowed_draft_pool_ratio(
                    layer_configs,
                    cache_tiers[0].quota,
                    tokens_per_block,
                    kv_cache_config.max_util_for_resume,
                )
                if initial_pool_ratio is not None:
                    # Allocation rounds the ratio's byte target; this floor keeps one fresh
                    # context chunk admissible in every lifecycle.
                    constraints.append(
                        BatchDesc(
                            [
                                KVCacheDesc(
                                    capacity=self.max_num_tokens + self._kv_alloc_extra_tokens,
                                    history_length=0,
                                )
                            ]
                        )
                    )
        else:
            # Subclasses (e.g. MiniMax-M3 sparse cache) can register additional
            # per-layer BufferConfig entries — for example a sparse index-K
            # buffer — without overriding the K/V/NVFP4 scale wiring above.
            # The dict maps local layer id -> list of extra BufferConfig. Each
            # extra buffer's role must be unique within the layer (asserted by
            # AttentionLayerConfig.__post_init__) and its size must be in bytes
            # per block (= bytes_per_token * tokens_per_block).
            extra_buffers_per_layer = (
                self._extra_buffers_per_layer(tokens_per_block=tokens_per_block) or {}
            )

            layer_configs: List[AttentionLayerConfig] = []
            for layer_id in typed_range(LayerId(self.num_local_layers)):
                appended_layer = self._appended_draft_layer_specs.get(int(layer_id))
                if appended_layer is not None:
                    layer_configs.append(
                        self._explicit_layer_config(int(layer_id), appended_layer, tokens_per_block)
                    )
                    continue
                buffer_type = self._get_buffer_roles_for_layer(layer_id)
                buffers = [
                    BufferConfig(
                        role=role,
                        size=self.get_layer_bytes_per_token(
                            local_layer_idx=layer_id, data_role=role
                        )
                        * tokens_per_block,
                    )
                    for role in buffer_type
                ]
                for extra in extra_buffers_per_layer.get(int(layer_id), ()):
                    assert extra.role not in buffer_type, (
                        f"extra buffer role {extra.role!r} for layer "
                        f"{int(layer_id)} duplicates a standard K/V/scale role"
                    )
                    buffers.append(extra)
                layer_configs.append(
                    AttentionLayerConfig(
                        layer_id=layer_id,
                        buffers=buffers,
                        sliding_window_size=self.max_attention_window_vec[layer_id],
                        num_sink_tokens=None,
                    )
                )

        rebalance_cfg = kv_cache_config.kv_pool_rebalance_config
        reuse_match_alignment = self._connector_reuse_match_alignment()
        return KVCacheManagerConfigPy(
            # Used by the backend only for token<->block arithmetic and
            # radix hashing; BufferConfig.size above stays the physical page.
            tokens_per_block=self._ledger_tokens_per_block,
            cache_tiers=cache_tiers,
            layers=layer_configs,
            typical_step=typical_step,
            constraints=constraints,
            max_util_for_resume=kv_cache_config.max_util_for_resume,
            # self, not kv_cache_config: __init__ may have forced this off for a
            # manager whose pools cannot take a mid-block prefix. Re-reading the
            # config here would let the two predicates drift and hand the backend
            # the unsound setting anyway -- the same reason `reuse_match_backoff`
            # below is read off self.
            enable_partial_reuse=self.enable_partial_reuse,
            # Partial commit hands the prompt's trailing partial block to the
            # radix tree and canonicalizes it to beam 0, but that block is
            # exactly where the beams diverge and each needs its own writable
            # page. set_beam_width() therefore rejects partial commit outright.
            # Partial *reuse* is unaffected: it matches a token prefix inside
            # ordinary full blocks, and the matched partial block is copied into
            # a private uncommitted page on first resume, before beams are added.
            enable_partial_commit=self.max_beam_width == 1,
            # Keep the lookahead evidence and its backoff in the same tree match.
            # A paired scheduler caps the claim by retaining D evidence past the
            # common usable depth, so this still trims exactly once.
            # Alignment follows the backoff in the same match, so it also trims once.
            reuse_match_backoff=self.reuse_match_backoff,
            reuse_match_alignment=reuse_match_alignment,
            enable_stats=self.enable_stats,
            swa_scratch_reuse=scratch_reuse_config,
            commit_min_snapshot=(
                kv_cache_config.enable_block_reuse
                and self.block_reuse_policy != BlockReusePolicy.ALL_REUSABLE
            ),
            initial_pool_ratio=initial_pool_ratio,
            pool_rebalance=PoolRebalanceConfig(
                min_sampled_kv_caches=rebalance_cfg.min_sampled_kv_caches,
                cooldown_secs=rebalance_cfg.cooldown_secs,
                target_ratio_update_interval=rebalance_cfg.target_ratio_update_interval,
                ratio_tolerance=rebalance_cfg.ratio_tolerance,
                moving_average_decay=rebalance_cfg.moving_average_decay,
            ),
            cold_tier_offload_min_priority=(
                DEFAULT_COLD_TIER_OFFLOAD_MIN_PRIORITY
                if kv_cache_config.cold_tier_offload_min_priority is None
                else kv_cache_config.cold_tier_offload_min_priority
            ),
        )

    def _sync_gpu_quota_across_ranks(self, quota: int, max_util_for_resume: float) -> int:
        """Normalize and min-sync GPU quota across ranks in tokens."""
        if self.mapping.world_size > 1:
            dist = Distributed.get(self.mapping)
            max_tokens = self._max_tokens_for_gpu_quota(quota, max_util_for_resume)
            max_tokens = dist.allreduce(max_tokens, op=ReduceOp.MIN)
            # inf max_tokens means all layers are SWA and every rank quota can
            # fit all SWA fixed cache.
            if not math.isinf(max_tokens):
                # allreduce(MIN) must never increase the local quota. The
                # token↔quota round-trip is not identity when SWA layers
                # dominate (full_attn_size_per_token==0), so clamp to guard
                # against a bogus inflation (nvbugs/6418103).
                synced_quota = self._gpu_quota_for_max_tokens(max_tokens, max_util_for_resume)
                quota = min(quota, synced_quota)
        return int(quota)

    def _resolve_gpu_quota_from_config(self, kv_cache_config: KvCacheConfig) -> int:
        """Compute rank-synced GPU quota in bytes from ``kv_cache_config``."""
        max_util_for_resume = kv_cache_config.max_util_for_resume
        quota = sys.maxsize
        if (
            kv_cache_config.max_gpu_total_bytes is not None
            and kv_cache_config.max_gpu_total_bytes > 0
        ):
            quota = int(kv_cache_config.max_gpu_total_bytes)
        if kv_cache_config.max_tokens is not None:
            quota_from_max_tokens = self._gpu_quota_for_max_tokens(
                kv_cache_config.max_tokens, max_util_for_resume
            )
            quota = min(quota, quota_from_max_tokens)
        assert quota < sys.maxsize, (
            "Quota not set. Check kv_cache_config.max_tokens or kv_cache_config.max_gpu_total_bytes"
        )
        return self._sync_gpu_quota_across_ranks(quota, max_util_for_resume)

    def can_expand_from_estimation(
        self,
        kv_cache_config: KvCacheConfig,
        *,
        kv_connector_manager: Optional[KvCacheConnectorManager] = None,
        enable_stats: bool = False,
        kv_events_config: Optional[KVEventsConfig] = None,
        cold_page_codec_provider: Optional[object] = None,
        remote_donor: Optional["RemoteMemDonor"] = None,
    ) -> bool:
        """Return whether this estimation-phase manager may attempt in-place expansion.

        In-place expansion reuses the VMM-backed pools already constructed during
        profiling via ``impl.resize()``, avoiding a second ``KVCacheManagerV2``
        construction while keeping every pool's virtual base address unchanged.
        Configurations whose final manager would alter pool topology, tier
        membership, event/stats wiring, or subclass-owned storage fall back to
        the standard teardown-and-rebuild path.

        Args:
            kv_cache_config: Reconstructed final serving KV cache configuration.
            kv_connector_manager: Active KV connector manager, if any.
            enable_stats: Whether serving enables KV cache iteration statistics.
            kv_events_config: Serving KV cache event publisher configuration.
            cold_page_codec_provider: Optional cold-page codec provider for compression.
            remote_donor: Optional remote memory donor attached to the final manager.

        Returns:
            ``True`` if this manager is compatible with an in-place attempt via
            :meth:`expand_from_estimation`, which can still decline expansion;
            ``False`` to fall back to rebuild.
        """
        if type(self) is not KVCacheManagerV2:
            return False
        if not self.is_estimating_kv_cache or self.is_draft:
            return False
        if (
            kv_connector_manager is not None
            or self.kv_connector_manager is not None
            or cold_page_codec_provider is not None
            or remote_donor is not None
            or self._remote_donor is not None
            or self._sparse_kv_offload is not None
            or self.mixed_precision_low_dtype is not None
            or self.layer_specs is not None
            or bool(self._appended_draft_layer_specs)
            or bool(self.region_layout.regions)
            or self._get_external_cache_bytes(self.impl) != 0
        ):
            return False
        if bool(enable_stats) != bool(self.enable_stats):
            return False
        if kv_events_config is not None and kv_events_config.enable_kv_cache_events:
            return False
        if self.event_manager is not None:
            return False
        if (kv_cache_config.disk_cache_size or 0) > 0:
            return False
        if kv_cache_config.remote_cache_config is not None:
            return False
        # Multi-group / VSWA layouts may change pool_ratio or derived attention
        # windows between estimation and serving; keep rebuild for those.
        if self.num_pools != 1 or self.is_vswa or kv_cache_config.pool_ratio is not None:
            return False
        # Host tier membership and NUMA placement must match the tiers already
        # constructed on impl: resize() can adjust an existing tier's quota, not
        # add/remove tiers or rebind NUMA placement.
        has_host_tier = len(self.kv_cache_manager_py_config.cache_tiers) > 1
        if has_host_tier and kv_cache_config.host_cache_size == 0:
            return False
        if not has_host_tier and (
            _is_auto_host_cache_size(kv_cache_config.host_cache_size)
            or (kv_cache_config.host_cache_size is not None and kv_cache_config.host_cache_size > 0)
        ):
            return False
        if kv_cache_config.host_cache_bind_to_gpu_numa_node:
            return False
        return True

    def expand_from_estimation(
        self,
        kv_cache_config: KvCacheConfig,
        *,
        max_seq_len: int,
    ) -> bool:
        """Expand an estimation-phase V2 manager in place for serving.

        Collective across ``self.mapping`` when ``world_size > 1``. Flushes
        deferred closes, releases any temporary guard page, verifies all
        non-reserved profiling KV caches are closed across every rank. Accepted
        attempts reset reuse state, scrub profiling caches, and resize the
        existing GPU (and optional host) VMM pools to the final capacity without
        rebuilding the native manager, preserving every pool's virtual base
        address. Because ``StorageManager`` fixes the GPU allocator's physical
        chunk granularity at construction from the estimation quota, returns
        ``False`` on every rank before resetting reuse state or scrubbing
        profiling caches whenever the final GPU quota requires a different
        allocation granularity so the caller falls back to rebuilding. On GPU or
        host resize rejection (for example when the requested quota is below the
        tier's ``min_slots`` floor where construction clamps upward), rolls back
        the resized tier(s), leaves ``is_estimating_kv_cache`` True, and returns
        ``False`` on every rank so the caller can rebuild the manager.

        Args:
            kv_cache_config: Final serving KV cache configuration.
            max_seq_len: Target maximum sequence length for serving.

        Returns:
            ``True`` if expanded in place, or ``False`` if any rank needs a
            rebuild or its tier resize was rejected.
        """
        if not self.is_estimating_kv_cache:
            raise RuntimeError("expand_from_estimation requires an estimation-phase manager")

        self.enable_deferred_close(False)
        guard_released = self.release_guard_page_for_sleep()
        open_ids = sorted(self.kv_cache_map.keys() - _RESERVED_REQUEST_IDS)
        _raise_on_every_rank(
            RuntimeError(
                "expand_from_estimation requires all profiling KV caches to be released; "
                f"still open: {open_ids[:8]}"
            )
            if open_ids
            else None,
            self.mapping,
            "Expanding the KV cache in place",
        )

        gpu_quota = self._resolve_gpu_quota_from_config(kv_cache_config)
        initial_gpu_quota = self.kv_cache_manager_py_config.cache_tiers[0].quota
        initial_granularity = _gpu_alloc_granularity(initial_gpu_quota)
        final_granularity = _gpu_alloc_granularity(gpu_quota)
        can_resize_gpu = initial_granularity == final_granularity
        if self.mapping.world_size > 1:
            can_resize_gpu = bool(
                Distributed.get(self.mapping).allreduce(int(can_resize_gpu), op=ReduceOp.MIN)
            )
        if not can_resize_gpu:
            logger.info(
                "KVCacheManagerV2: final GPU quota requires a different allocation granularity "
                "on at least one rank; rebuilding instead of expanding the estimation pools."
            )
            return False

        # Validate host-tier topology and peak host growth against any live write-behind
        # reservations before resetting reuse state or resizing existing GPU/host tiers.
        previous_gpu_quota = int(self.impl.get_quota(GPU_LEVEL))
        existing_tiers = self.kv_cache_manager_py_config.cache_tiers
        has_host_tier = len(existing_tiers) > 1 and isinstance(
            existing_tiers[1], HostCacheTierConfig
        )
        if not has_host_tier and _is_auto_host_cache_size(kv_cache_config.host_cache_size):
            if guard_released:
                self.restore_guard_page_after_sleep()
            return False

        process_cap, active_positive, _resident = _disk_write_behind_snapshot()
        has_live_wb = active_positive > 0 and process_cap > 0
        fleet_has_live_wb = (
            bool(Distributed.get(self.mapping).allreduce(int(has_live_wb), op=ReduceOp.MAX))
            if self.mapping.world_size > 1
            else has_live_wb
        )
        page_table_host_peak, page_table_device_peak = self._estimate_page_table_replacement_bytes(
            max_seq_len,
            gpu_quota=gpu_quota,
            previous_gpu_quota=previous_gpu_quota,
            max_tokens=kv_cache_config.max_tokens,
            pinned_upper=fleet_has_live_wb,
        )

        def _gpu_physical_growth_bytes() -> int:
            current_gpu_phys = _manager_gpu_physical_bytes(
                self, previous_gpu_quota, initial_granularity
            )
            planned_gpu_phys = _effective_gpu_physical_bytes(
                gpu_quota,
                granularity=initial_granularity,
                num_domains=self.num_locality_domains,
                config=self.kv_cache_manager_py_config,
            )
            return max(0, planned_gpu_phys - current_gpu_phys)

        current_host_quota = int(self.impl.get_quota(CACHE_LEVEL1)) if has_host_tier else 0
        host_grain = _host_alloc_granularity(current_host_quota) if has_host_tier else 0
        host_min_quota = _existing_host_tier_min_quota(self, host_grain) if has_host_tier else 0

        # When automatic host sizing would drop an existing host tier to 0 (e.g. a sibling
        # writer now claims available host memory), decline in-place reuse before scrubbing
        # or resizing GPU so teardown + fresh construction can drop the tier cleanly.
        # Compute discrete auto target before the pre-resize hard budget check so active
        # write-behind clamps and validates the exact final max(current, target) once.
        # All ranks synchronize phase participation so mixed discrete/integrated fleets
        # enter every pre- and post-resize sizing collective together.
        precomputed_auto_host_quota: Optional[int] = None
        pre_admitted_auto_host_quota: Optional[int] = None
        any_integrated = False
        is_auto_host = has_host_tier and _is_auto_host_cache_size(kv_cache_config.host_cache_size)
        if is_auto_host:
            shares_device_pre = is_device_integrated()
            has_local_res = _has_live_process_host_reservations(exclude=self) or has_live_wb
            pre_phase_needed = (not shares_device_pre) or has_local_res
            if self.mapping.world_size > 1:
                any_pre_phase = bool(
                    Distributed.get(self.mapping).allreduce(int(pre_phase_needed), op=ReduceOp.MAX)
                )
                any_integrated = bool(
                    Distributed.get(self.mapping).allreduce(int(shares_device_pre), op=ReduceOp.MAX)
                )
            else:
                any_pre_phase = pre_phase_needed
                any_integrated = shares_device_pre
            if any_pre_phase:
                self_committed_pre = _manager_committed_host_bytes(self)
                uncommitted_pre = (
                    _uncommitted_disk_write_behind_bytes()
                    + _uncommitted_live_host_tier_bytes(exclude=self)
                )
                gpu_growth_pre = 0
                pre_local_error: Optional[Exception] = None
                if shares_device_pre:
                    try:
                        gpu_growth_pre = _gpu_physical_growth_bytes()
                    except Exception as error:
                        pre_local_error = error
                try:
                    pre_limits, host_has_res, pre_hard_cap, _ = _resolve_host_memory_budget(
                        self.mapping,
                        local_debt=uncommitted_pre + gpu_growth_pre,
                        local_credit=self_committed_pre,
                        local_has_reservations=(
                            has_local_res or uncommitted_pre > 0 or shares_device_pre
                        ),
                        local_debt_fn=lambda conservative: (
                            _uncommitted_disk_write_behind_bytes(conservative=conservative)
                            + _uncommitted_live_host_tier_bytes(
                                exclude=self, conservative=conservative
                            )
                            + (_gpu_physical_growth_bytes() if shares_device_pre else 0)
                        ),
                        local_credit_fn=lambda conservative: (
                            0 if conservative else _manager_committed_host_bytes(self)
                        ),
                        local_error=pre_local_error,
                        local_wb_active=has_live_wb,
                        extra_wb_debt=(
                            page_table_host_peak
                            + (page_table_device_peak if shares_device_pre else 0)
                        ),
                        current_host_quota=current_host_quota,
                        hard_cap_upper=max(gpu_quota, current_host_quota),
                    )
                except Exception:
                    if guard_released:
                        self.restore_guard_page_after_sleep()
                    raise
                pre_target = _compute_auto_host_tier_quota(
                    gpu_quota,
                    pre_limits.local_ranks,
                    pre_limits.mem_available,
                    pre_limits.memlock_limit,
                    shares_device_memory=shares_device_pre,
                    pins_offloaded_history=False,
                    has_process_reservations=host_has_res,
                    gpu_already_accounted=shares_device_pre,
                )
                if pre_hard_cap is not None:
                    pre_target = _floor_host_tier_quota_to_cap(
                        pre_target,
                        pre_hard_cap,
                        min_quota=host_min_quota,
                        granularity=host_grain,
                    )
                pre_target = _sync_host_tier_quota(pre_target, self.mapping)
                if pre_target <= 0:
                    if guard_released:
                        self.restore_guard_page_after_sleep()
                    return False
                pre_admitted_auto_host_quota = pre_target
                if not any_integrated:
                    precomputed_auto_host_quota = pre_target

        if self.mapping.world_size > 1 or fleet_has_live_wb:
            if has_host_tier:
                if (
                    kv_cache_config.host_cache_size is not None
                    and kv_cache_config.host_cache_size > 0
                ):
                    planned_host_quota = _effective_host_tier_quota(
                        int(kv_cache_config.host_cache_size),
                        min_quota=host_min_quota,
                        granularity=host_grain,
                    )
                    host_grows = planned_host_quota > current_host_quota
                elif precomputed_auto_host_quota is not None:
                    planned_host_quota = _effective_host_tier_quota(
                        int(precomputed_auto_host_quota),
                        min_quota=host_min_quota,
                        granularity=host_grain,
                    )
                    host_grows = planned_host_quota > current_host_quota
                elif pre_admitted_auto_host_quota is not None and fleet_has_live_wb:
                    planned_host_quota = _effective_host_tier_quota(
                        int(pre_admitted_auto_host_quota),
                        min_quota=host_min_quota,
                        granularity=host_grain,
                    )
                    host_grows = planned_host_quota > current_host_quota
                else:
                    # Integrated auto host sizing recomputes target after GPU resize and runs
                    # a post-GPU hard validation; validate current + GPU growth here first.
                    planned_host_quota = current_host_quota
                    host_grows = False
                # GPU resizes before host; HostMem::resize joins any in-flight background
                # fill to current_host_quota before shrinking, so the transient peak reaches
                # max(current_host_quota, planned_host_quota).
                peak_host_quota = max(current_host_quota, planned_host_quota)

                def _self_committed_host() -> int:
                    return _manager_committed_host_bytes(self)

                self_committed_fn: Optional[Callable[[], int]] = _self_committed_host
            else:
                peak_host_quota = 0
                host_grows = False
                self_committed_fn = None
            try:
                _check_disk_write_behind_host_budget(
                    0,
                    peak_host_quota,
                    page_table_host_peak,
                    self.mapping,
                    gpu_quota_is_physical=True,
                    gpu_quota_fn=_gpu_physical_growth_bytes,
                    extra_device_bytes=page_table_device_peak,
                    exclude_manager=self,
                    adds_host_demand=host_grows or page_table_host_peak > 0,
                    host_min_quota=host_min_quota,
                    self_committed_host_fn=self_committed_fn,
                )
            except Exception:
                if guard_released:
                    self.restore_guard_page_after_sleep()
                raise

        # Discard any blocks cached during profiling and scrub any NaNs/Infs
        # written to the small estimation pages before expanding the pool.
        prep_error: Optional[Exception] = None
        try:
            self.reset_reuse_state()
            self.check_invalid_values_in_kv_cache(fill_with_zero=True)
        except Exception as error:
            prep_error = error
        _raise_on_every_rank(prep_error, self.mapping, "Preparing KV cache for in-place expansion")

        logger.info(
            f"KVCacheManagerV2: expanding in place from estimation to a device quota of "
            f"{gpu_quota / (1 << 30):.2f}GiB"
        )

        # Resize GPU tier (collective status sync when world_size > 1 so ranks
        # decide together whether to continue in place or fall back to rebuild).
        gpu_resized = _resize_tier_synced(self.impl, GPU_LEVEL, gpu_quota, self.mapping)
        if not gpu_resized:
            _resize_tier_synced(self.impl, GPU_LEVEL, previous_gpu_quota, self.mapping)
            logger.warning(
                "KVCacheManagerV2: in-place GPU tier resize to "
                f"{gpu_quota / (1 << 30):.2f}GiB was rejected; falling back to rebuild."
            )
            return False

        final_gpu_quota = int(self.impl.get_quota(GPU_LEVEL))
        logger.info(
            f"KV cache manager v2 device quota set to {final_gpu_quota / (1 << 30)}GiB "
            "(expanded in place from estimation)"
        )

        tiers = list(self.kv_cache_manager_py_config.cache_tiers)
        tiers[0] = GpuCacheTierConfig(
            quota=final_gpu_quota,
            enable_locality_domains=getattr(tiers[0], "enable_locality_domains", False),
        )

        # Resize existing host tier to match final config / GPU quota if present.
        if len(tiers) > 1 and isinstance(tiers[1], HostCacheTierConfig):
            current_host_quota = int(self.impl.get_quota(CACHE_LEVEL1))
            if kv_cache_config.host_cache_size is not None and kv_cache_config.host_cache_size > 0:
                target_host_quota = int(kv_cache_config.host_cache_size)
            elif precomputed_auto_host_quota is not None:
                target_host_quota = precomputed_auto_host_quota
            else:
                # Sample committed/uncommitted host state before get_host_memory_limits
                # so monotonic background host fills cannot overstate available memory.
                has_process_reservations = _has_live_process_host_reservations(exclude=self)
                self_committed_host = _manager_committed_host_bytes(self)
                shares_device = is_device_integrated()
                page_table_peak = page_table_host_peak + (
                    page_table_device_peak if shares_device else 0
                )
                uncommitted_process_bytes = (
                    _uncommitted_disk_write_behind_bytes()
                    + _uncommitted_live_host_tier_bytes(exclude=self)
                )
                # Both the already-grown GPU pool (on integrated GPUs) and the
                # resident estimation host tier are already excluded from
                # mem_available. Credit back resident host tiers and pass
                # gpu_already_accounted=True on integrated GPUs so the already-
                # resized GPU pools are neither subtracted twice nor over-credited.
                sizing_limits, host_has_process_reservations, post_hard_cap, post_fleet_has_wb = (
                    _resolve_host_memory_budget(
                        self.mapping,
                        local_debt=uncommitted_process_bytes,
                        local_credit=self_committed_host,
                        local_has_reservations=(
                            has_process_reservations or uncommitted_process_bytes > 0
                        ),
                        local_debt_fn=lambda conservative: (
                            _uncommitted_disk_write_behind_bytes(conservative=conservative)
                            + _uncommitted_live_host_tier_bytes(
                                exclude=self, conservative=conservative
                            )
                        ),
                        local_credit_fn=lambda conservative: (
                            0 if conservative else _manager_committed_host_bytes(self)
                        ),
                        local_wb_active=_has_active_disk_write_behind(),
                        extra_wb_debt=page_table_peak,
                        current_host_quota=current_host_quota,
                        hard_cap_upper=max(gpu_quota, current_host_quota),
                    )
                )
                target_host_quota = _compute_auto_host_tier_quota(
                    gpu_quota,
                    sizing_limits.local_ranks,
                    sizing_limits.mem_available,
                    sizing_limits.memlock_limit,
                    shares_device_memory=shares_device,
                    pins_offloaded_history=False,
                    has_process_reservations=host_has_process_reservations,
                    gpu_already_accounted=shares_device,
                )
                if post_hard_cap is not None:
                    target_host_quota = _floor_host_tier_quota_to_cap(
                        target_host_quota,
                        post_hard_cap,
                        min_quota=host_min_quota,
                        granularity=host_grain,
                    )
                if post_fleet_has_wb and pre_admitted_auto_host_quota is not None:
                    target_host_quota = min(target_host_quota, pre_admitted_auto_host_quota)
                target_host_quota = _sync_host_tier_quota(target_host_quota, self.mapping)
                post_zero_veto = target_host_quota <= 0 and not shares_device
                if self.mapping.world_size > 1:
                    post_zero_veto = bool(
                        Distributed.get(self.mapping).allreduce(
                            int(post_zero_veto), op=ReduceOp.MAX
                        )
                    )
                if post_zero_veto:
                    _resize_tier_synced(self.impl, GPU_LEVEL, previous_gpu_quota, self.mapping)
                    if guard_released:
                        self.restore_guard_page_after_sleep()
                    return False
                if post_fleet_has_wb and target_host_quota > 0:
                    planned_post_host = _effective_host_tier_quota(
                        target_host_quota,
                        min_quota=host_min_quota,
                        granularity=host_grain,
                    )
                    try:
                        _check_disk_write_behind_host_budget(
                            0,
                            max(current_host_quota, planned_post_host),
                            page_table_host_peak,
                            self.mapping,
                            gpu_quota=0,
                            extra_device_bytes=page_table_device_peak,
                            shares_device_memory=shares_device,
                            exclude_manager=self,
                            adds_host_demand=(
                                planned_post_host > current_host_quota or page_table_peak > 0
                            ),
                            host_min_quota=host_min_quota,
                            self_committed_host_fn=lambda: _manager_committed_host_bytes(self),
                            pre_synced=True,
                        )
                    except Exception:
                        _resize_tier_synced(self.impl, GPU_LEVEL, previous_gpu_quota, self.mapping)
                        if guard_released:
                            self.restore_guard_page_after_sleep()
                        raise
            # On integrated GPUs a 0 target means no headroom remains beyond the
            # GPU quota; keep the existing minimal estimation host tier since
            # resize() cannot remove an already-created tier. Note: every rank
            # with a host tier participates in the status allreduce even when
            # its local current_host_quota already equals target_host_quota
            # (native quotas can differ slightly across PP ranks).
            if target_host_quota > 0:
                needs_host_resize = target_host_quota != current_host_quota
                host_resized = _resize_tier_synced(
                    self.impl,
                    CACHE_LEVEL1,
                    target_host_quota,
                    self.mapping,
                    do_resize=needs_host_resize,
                    release_scope=needs_host_resize and target_host_quota < current_host_quota,
                )
                if not host_resized:
                    _resize_tier_synced(
                        self.impl,
                        CACHE_LEVEL1,
                        current_host_quota,
                        self.mapping,
                        do_resize=needs_host_resize,
                        release_scope=(
                            needs_host_resize and current_host_quota < target_host_quota
                        ),
                    )
                    _resize_tier_synced(self.impl, GPU_LEVEL, previous_gpu_quota, self.mapping)
                    logger.warning(
                        "KVCacheManagerV2: in-place host tier resize to "
                        f"{target_host_quota / (1 << 30):.2f}GiB was rejected; "
                        "falling back to rebuild."
                    )
                    return False
                if needs_host_resize:
                    logger.info(
                        "KV cache manager v2 host cache quota set to "
                        f"{self.impl.get_quota(CACHE_LEVEL1) / (1 << 30):.2f}GiB "
                        "(expanded in place from estimation)"
                    )
            new_host_quota = int(self.impl.get_quota(CACHE_LEVEL1))
            tiers[1] = HostCacheTierConfig(quota=new_host_quota)
            _register_live_host_tier_quota(
                self,
                new_host_quota,
                sparse_host_quota=(
                    self._get_host_backed_pool_bytes()
                    if getattr(self, "_sparse_kv_offload", None) is not None
                    else 0
                ),
            )

        self.pool_generation += 1
        self.kv_cache_manager_py_config = replace(
            self.kv_cache_manager_py_config,
            cache_tiers=tiers,
        )
        self._gpu_max_tokens = kv_cache_config.max_tokens

        # Restore max_seq_len against the expanded pool capacity, mirroring __init__.
        self.max_seq_len = max_seq_len
        max_num_tokens = self.get_num_available_tokens(token_num_upper_bound=max_seq_len)
        if max_seq_len > max_num_tokens:
            logger.warning(
                f"max_seq_len {max_seq_len} is greater than max_num_tokens {max_num_tokens} "
                "that can be allocated in kv cache manager, setting "
                f"max_seq_len to {max_num_tokens}"
            )
            self.max_seq_len = int(max_num_tokens)

        self._lazy_max_cap = self.max_seq_len + self._kv_alloc_extra_tokens
        self._defer_decode_resize_flag = None
        self._windowed_layer_group_sizes = None
        new_max_blocks_per_seq = self._get_max_blocks_per_seq(self.max_seq_len)
        if new_max_blocks_per_seq != self.max_blocks_per_seq:
            self.max_blocks_per_seq = new_max_blocks_per_seq
            self._prepare_page_table_tensor(self._index_mapper_capacity)

        if guard_released:
            self.restore_guard_page_after_sleep()

        self.is_estimating_kv_cache = False
        if self._reserves_disagg_completion:
            # The capacity measured at construction is the profiling pool's.
            # Every profiling cache is closed and the guard page is back, so
            # measure the serving pool as a fresh manager would, then clamp
            # max_seq_len to it where the model opted in, as construction does.
            self._measure_disagg_completion_capacity()
            if self._clamps_to_completion_pool:
                self._clamp_max_seq_len_to_completion_pool()
        return True

    def _uses_device_page_table_staging(self) -> bool:
        """Whether the page-table materializer allocates device staging buffers."""
        materializer = getattr(self, "_page_table_materializer", None)
        if materializer is not None:
            return bool(materializer.uses_device_staging)
        setting = os.environ.get(_DEVICE_PAGE_TABLE_ENV, "auto").strip().lower()
        if setting in _ENV_TRUE:
            return True
        if setting in _ENV_FALSE:
            return False
        if setting != "auto":
            raise ValueError(
                f"{_DEVICE_PAGE_TABLE_ENV} must be 'auto', one of "
                f"{sorted(_ENV_TRUE)}, or one of {sorted(_ENV_FALSE)}; got {setting!r}"
            )
        return not prefer_pinned()

    def _estimate_cold_page_entries_without_build(
        self, tokens_per_block: int
    ) -> list[tuple[Any, int]]:
        """Return ``(lifecycle_key, page_bytes)`` per attention layer without building config or mutating state."""
        num_local = int(getattr(self, "num_local_layers", 0) or 0)
        windows = getattr(self, "max_attention_window_vec", None)
        layer_specs = getattr(self, "layer_specs", None)
        if num_local <= 0 and not layer_specs:
            return []
        extra_buffers_per_layer = (
            self._extra_buffers_per_layer(tokens_per_block=tokens_per_block) or {}
            if callable(getattr(self, "_extra_buffers_per_layer", None))
            else {}
        )
        entries: list[tuple[Any, int]] = []
        base_layer_bytes: dict[int, int] = {}
        if layer_specs is not None:
            for local_layer_id, layer in enumerate(layer_specs):
                page_bytes = int(layer.bytes_per_token() * tokens_per_block) + sum(
                    int(buf.size) for buf in extra_buffers_per_layer.get(local_layer_id, ())
                )
                base_layer_bytes[local_layer_id] = page_bytes
                if page_bytes > 0:
                    window = (
                        windows[local_layer_id]
                        if windows is not None and local_layer_id < len(windows)
                        else None
                    )
                    entries.append(
                        ((window, layer.num_sink_tokens, layer.reuse_policy), page_bytes)
                    )
        else:
            appended_draft = getattr(self, "_appended_draft_layer_specs", None) or {}
            for local_layer_id in range(num_local):
                appended_layer = appended_draft.get(local_layer_id)
                if appended_layer is not None:
                    page_bytes = int(appended_layer.bytes_per_token() * tokens_per_block)
                    lc_key: Any = (
                        windows[local_layer_id]
                        if windows is not None and local_layer_id < len(windows)
                        else None,
                        appended_layer.num_sink_tokens,
                        appended_layer.reuse_policy,
                    )
                else:
                    roles = self._get_buffer_roles_for_layer(LayerId(local_layer_id))
                    page_bytes = sum(
                        int(
                            self.get_layer_bytes_per_token(
                                local_layer_idx=LayerId(local_layer_id), data_role=role
                            )
                            * tokens_per_block
                        )
                        for role in roles
                    ) + sum(
                        int(buf.size) for buf in extra_buffers_per_layer.get(local_layer_id, ())
                    )
                    lc_key = (
                        windows[local_layer_id]
                        if windows is not None and local_layer_id < len(windows)
                        else None,
                        None,
                        ReusePolicy.OPTIONAL,
                    )
                base_layer_bytes[local_layer_id] = page_bytes
                if page_bytes > 0:
                    entries.append((lc_key, page_bytes))
        if getattr(self, "mixed_precision_low_dtype", None) is not None:
            high_policy = (
                ReusePolicy.REQUIRED
                if getattr(self, "mixed_precision_reuse", None) == "strict"
                else ReusePolicy.SINK_REQUIRED_ONLY
            )
            high_lc_key = (self.last_n + 1, self.first_n, high_policy)
            role_count = 1 if self.kv_factor == 1 else 2
            for local in range(num_local):
                if not self._is_mixed_precision_layer(local):
                    continue
                if self.mixed_precision_low_dtype == self.mixed_precision_high_dtype:
                    # Only logical layers exist here. The write-behind check uses the
                    # final layout, including any virtual layers built by the backend.
                    high_page_bytes = base_layer_bytes.get(local, 0)
                else:
                    per_role = get_size_in_bytes(
                        self._mixed_precision_rows_per_page(local)
                        * self.num_kv_heads_per_layer[local]
                        * self.head_dim_per_layer[local],
                        self.mixed_precision_high_dtype,
                    )
                    high_page_bytes = int(per_role) * role_count
                if high_page_bytes > 0:
                    entries.append((high_lc_key, high_page_bytes))
        return entries

    def _estimate_initial_page_table_bytes(
        self,
        max_tokens: Optional[int] = None,
        *,
        config: Optional[KVCacheManagerConfigPy] = None,
        pinned_upper: bool = False,
    ) -> tuple[int, int]:
        """Return ``(host_bytes, device_bytes)`` for the initial ``_prepare_page_table_tensor`` allocation."""
        if getattr(self, "_ledger_tokens_per_block", 0) <= 0:
            return 0, 0
        seq_len = getattr(self, "max_seq_len", 0)
        if seq_len <= 0:
            return 0, 0
        extra_tokens = int(getattr(self, "_kv_alloc_extra_tokens", 0) or 0)
        upper_seq_len = (
            min(seq_len, max(0, int(max_tokens) - extra_tokens))
            if max_tokens is not None and max_tokens > 0
            else seq_len
        )
        max_blocks = self._get_max_blocks_per_seq(upper_seq_len)
        num_pools = _estimate_lifecycle_pool_count(
            config, getattr(self, "max_attention_window_vec", None)
        )
        capacity = getattr(self, "_index_mapper_capacity", 0)
        beam_width = getattr(self, "max_beam_width", 1)
        copy_beam_width = getattr(self, "max_copy_beam_width", beam_width)
        layer_specs = getattr(self, "layer_specs", None)
        draft_specs = getattr(self, "_appended_draft_layer_specs", None) or {}
        has_heterogeneous_pool_strides = False
        if config is not None and getattr(config, "layers", None):
            layouts_by_lifecycle: dict[Any, set[tuple[Any, ...]]] = {}
            for layer in config.layers:
                if isinstance(layer, AttentionLayerConfig) and layer.buffers:
                    lc_key = (
                        layer.sliding_window_size,
                        getattr(layer, "num_sink_tokens", None),
                    )
                    layout = tuple((buf.role, int(buf.size)) for buf in layer.buffers)
                    layouts = layouts_by_lifecycle.setdefault(lc_key, set())
                    layouts.add(layout)
                    if len(layouts) > 1:
                        has_heterogeneous_pool_strides = True
                        break
        enable_swa_scratch = bool(getattr(self, "enable_swa_scratch_reuse", False))
        use_per_layer = bool(
            enable_swa_scratch
            or getattr(self, "_use_per_layer_page_tables", False)
            or has_heterogeneous_pool_strides
            or (
                layer_specs is not None
                and len({(layer.dtype, layer.kv_factor) for layer in layer_specs}) > 1
            )
            or (
                layer_specs is None
                and draft_specs
                and len(
                    {(getattr(self, "dtype", None), getattr(self, "kv_factor", None))}
                    | {(layer.dtype, layer.kv_factor) for layer in draft_specs.values()}
                )
                > 1
            )
        )
        op_pools = (
            len(getattr(config, "layers", ()) or ())
            if config is not None
            else max(num_pools, int(getattr(self, "num_local_layers", num_pools) or num_pools))
        )
        return _page_table_bytes(
            num_pools,
            capacity,
            beam_width,
            copy_beam_width,
            max_blocks,
            use_per_layer=use_per_layer,
            op_pools=max(num_pools, op_pools),
            uses_device_staging=self._uses_device_page_table_staging(),
            enable_swa_scratch_reuse=enable_swa_scratch,
            pinned_upper=pinned_upper,
        )

    def _estimate_page_table_replacement_bytes(
        self,
        max_seq_len: int,
        *,
        gpu_quota: Optional[int] = None,
        previous_gpu_quota: Optional[int] = None,
        max_tokens: Optional[int] = None,
        pinned_upper: bool = False,
    ) -> tuple[int, int]:
        """Return ``(host_bytes, device_bytes)`` transiently added when ``_prepare_page_table_tensor`` rebuilds."""
        if getattr(self, "_ledger_tokens_per_block", 0) <= 0:
            return 0, 0
        extra_tokens = int(getattr(self, "_kv_alloc_extra_tokens", 0) or 0)
        upper_seq_len = (
            min(max_seq_len, max(0, int(max_tokens) - extra_tokens))
            if max_tokens is not None and max_tokens > 0
            else max_seq_len
        )
        new_max_blocks = self._get_max_blocks_per_seq(upper_seq_len)
        quota_non_shrinking = (
            gpu_quota is not None
            and previous_gpu_quota is not None
            and gpu_quota >= previous_gpu_quota
        )
        existing_max_blocks = getattr(self, "max_blocks_per_seq", None)
        existing_seq_len = int(getattr(self, "max_seq_len", 0) or 0)
        lower_seq_len = min(upper_seq_len, existing_seq_len)
        if (
            existing_max_blocks is not None
            and new_max_blocks == existing_max_blocks
            and quota_non_shrinking
            and self._get_max_blocks_per_seq(lower_seq_len) == existing_max_blocks
        ):
            return 0, 0
        num_pools = getattr(self, "num_pools", 0)
        capacity = getattr(self, "_index_mapper_capacity", 0)
        beam_width = getattr(self, "max_beam_width", 1)
        copy_beam_width = getattr(self, "max_copy_beam_width", beam_width)
        use_per_layer = bool(getattr(self, "_use_per_layer_page_tables", False))
        op_pools = getattr(self, "num_attention_op_pools", num_pools)
        max_scratch_slots: Optional[int] = None
        if use_per_layer:
            impl = getattr(self, "impl", None)
            scratch_fn = getattr(impl, "max_scratch_slots", None)
            if callable(scratch_fn):
                max_scratch_slots = max(1, int(scratch_fn(new_max_blocks)))
        return _page_table_bytes(
            num_pools,
            capacity,
            beam_width,
            copy_beam_width,
            new_max_blocks,
            use_per_layer=use_per_layer,
            op_pools=op_pools,
            uses_device_staging=self._uses_device_page_table_staging(),
            enable_swa_scratch_reuse=bool(getattr(self, "enable_swa_scratch_reuse", False)),
            max_scratch_slots=max_scratch_slots,
            pinned_upper=pinned_upper,
        )

    def _has_cold_cache_tier(
        self, kv_cache_config: KvCacheConfig, cache_tiers: Sequence[Any]
    ) -> bool:
        """Whether this manager has (or will attach) a cold tier below GPU."""
        if len(cache_tiers) > 1:
            return True
        remote_cfg = kv_cache_config.remote_cache_config
        return (
            not getattr(self, "is_draft", False)
            and not getattr(self, "is_estimating_kv_cache", False)
            and remote_cfg is not None
            and remote_cfg.level is not None
        )

    def _get_external_cache_bytes(self, cache: KVCacheManagerPy) -> int:
        """Return GPU storage owned outside the native pools for this capacity."""
        return 0

    def _get_reserved_device_bytes(self) -> int:
        """GPU bytes a subclass allocates beside the pools, taken from the byte budget first.

        Called once the regions are declared, before the device quota is set.
        Unlike ``_get_external_cache_bytes``, these bytes do not depend on the
        pools' capacity, so the pools are sized for what remains.
        """
        return 0

    def _allocate_cache_pools(
        self,
        config: KVCacheManagerConfigPy,
        *,
        event_manager,
        cold_page_codec,
        max_gpu_total_bytes: int | None = None,
    ) -> KVCacheManagerPy:
        """Fit native pools and external storage within the physical GPU budget."""
        cache = KVCacheManagerPy(
            config, event_manager=event_manager, cold_page_codec=cold_page_codec
        )
        external_bytes = self._get_external_cache_bytes(cache)
        # A token limit sizes the native pools; their minimum slots and allocation
        # granularity can exceed that logical size. Only a byte limit caps the
        # combined physical allocation, including model-owned scratch.
        if not external_bytes or not max_gpu_total_bytes:
            return cache
        native_bytes = cache.get_quota(GPU_LEVEL)
        if native_bytes + external_bytes <= max_gpu_total_bytes:
            return cache

        lower_quota = 0
        upper_quota = config.cache_tiers[0].quota
        pool_quota = min(
            upper_quota - 1,
            native_bytes * max_gpu_total_bytes // (native_bytes + external_bytes),
        )
        best_quota = None
        resized_quota = None
        while lower_quota < pool_quota < upper_quota:
            if not cache.resize(GPU_LEVEL, pool_quota):
                resized_quota = None
                if best_quota is None:
                    # A quota below the native minimum cannot be resized. Search
                    # above it before concluding that the combined budget cannot fit.
                    lower_quota = pool_quota
                else:
                    # A failed probe above a known fit cannot be below the native minimum.
                    upper_quota = pool_quota
            else:
                resized_quota = pool_quota
                external_bytes = self._get_external_cache_bytes(cache)
                if cache.get_quota(GPU_LEVEL) + external_bytes <= max_gpu_total_bytes:
                    best_quota = lower_quota = pool_quota
                else:
                    upper_quota = pool_quota
            # Keep searching above a fitting quota until the bracket is within 1/4096 of its top.
            if best_quota is not None and upper_quota - lower_quota <= upper_quota >> 12:
                break
            pool_quota = (lower_quota + upper_quota) // 2
        if best_quota is not None and (
            resized_quota == best_quota or cache.resize(GPU_LEVEL, best_quota)
        ):
            external_bytes = self._get_external_cache_bytes(cache)
            if cache.get_quota(GPU_LEVEL) + external_bytes <= max_gpu_total_bytes:
                return cache
        cache.shutdown()
        raise ValueError(
            "The GPU cache quota cannot accommodate native pools and "
            f"external cache storage ({external_bytes} bytes)."
        )

    def _windowed_draft_pool_ratio(
        self,
        layer_configs: List[AttentionLayerConfig],
        gpu_quota: int,
        tokens_per_block: int,
        max_util_for_resume: float = 1.0,
    ) -> Optional[List[float]]:
        """Hot-tier ``[target, draft]`` byte ratios when the draft layers form one windowed lifecycle.

        Without a pool ratio or typical step the backend splits the hot tier for one 2048-token
        request, which says nothing about how many sequences hold a draft window at once. The
        draft layers get a window for every sequence that can hold KV at once (as
        max_admissible_sequences counts them, which can exceed the max_batch_size windows the KV
        cache cost charges) plus one context chunk, over the resume watermark and capped at an
        equal-token share.
        """
        if self.max_num_tokens is None or gpu_quota <= 0:
            # Without a context-chunk bound or a quota the backend's split is the safe one.
            return None
        owners = [spec.owner for spec in self.layer_specs]
        # Key layers as the backend groups them into lifecycles (sinks count in whole blocks).
        life_cycles = [
            AttnLifeCycle.make(
                c.sliding_window_size, c.num_sink_tokens, tokens_per_block, c.reuse_policy
            )
            for c in layer_configs
        ]
        keys = [(lc.window_size, lc.num_sink_blocks, lc.reuse_policy) for lc in life_cycles]
        target_keys = {key for key, owner in zip(keys, owners) if owner is KVCacheLayerOwner.TARGET}
        draft_keys = {key for key, owner in zip(keys, owners) if owner is KVCacheLayerOwner.DRAFT}
        # Lifecycle ids follow first appearance, so the target's must come first.
        if (
            len(target_keys) != 1
            or len(draft_keys) != 1
            or target_keys == draft_keys
            or not next(iter(draft_keys))[0]
            or owners[0] is not KVCacheLayerOwner.TARGET
        ):
            return None
        draft_specs = [spec for spec in self.layer_specs if spec.owner is KVCacheLayerOwner.DRAFT]
        draft_sizes = [spec.bytes_per_token() for spec in draft_specs]
        _, window_bytes_per_sequence = _estimate_swa_cache_size(
            draft_sizes,
            [next(iter(draft_keys))[0]] * len(draft_specs),
            tokens_per_block,
            context=False,
            scratch=False,
            generation_capacity_headroom=self._generation_kv_capacity_headroom,
            layer_specs=draft_specs,
        )
        # Sequences that can hold KV at once, as max_admissible_sequences counts them.
        num_sequences = _max_admissible_sequences(
            self.max_batch_size,
            self.mapping,
            is_disagg=self.is_disagg,
            disable_overlap_scheduler=self._disable_overlap_scheduler,
            gen_preemption_headroom=self.gen_preemption_headroom,
            prefetch_headroom=disagg_gen_prefetch_leases(
                is_disagg=self.is_disagg, mapping=self.mapping
            ),
        )
        draft_bytes = (
            window_bytes_per_sequence * num_sequences + sum(draft_sizes) * self.max_num_tokens
        ) / max_util_for_resume
        bytes_per_block = {KVCacheLayerOwner.TARGET: 0, KVCacheLayerOwner.DRAFT: 0}
        for config, owner in zip(layer_configs, owners):
            bytes_per_block[owner] += sum(buffer.size for buffer in config.buffers)
        # The context-chunk floor declared with this ratio: every lifecycle holds one fresh chunk
        # below the resume watermark, each pool rounded to the allocation granularity (bounded
        # here per buffer). Without room for it the backend keeps its own split.
        chunk_blocks = -(-(self.max_num_tokens + self._kv_alloc_extra_tokens) // tokens_per_block)
        floor_slots = math.ceil(chunk_blocks / float(np.float32(max_util_for_resume)))
        granularity = _gpu_alloc_granularity(gpu_quota)
        floor_bytes = sum(
            -(-floor_slots * buffer.size // granularity) * granularity
            for config in layer_configs
            for buffer in config.buffers
        )
        if floor_bytes > gpu_quota:
            return None
        token_share = bytes_per_block[KVCacheLayerOwner.DRAFT] / sum(bytes_per_block.values())
        draft_ratio = min(draft_bytes / gpu_quota, token_share)
        return [1.0 - draft_ratio, draft_ratio]

    def _build_cache_config(self, config: KVCacheManagerConfigPy) -> KVCacheManagerConfigPy:
        """Customize the general cache config for a specialized cache manager.

        Runs before the declared regions are laid out (see ``_lay_out_regions``);
        a region's buffers never appear in the layer configs.
        """
        return config

    def _region_providers(self) -> Sequence[RegionProvider]:
        """Return the providers whose regions this manager stores.

        Their regions are declared once the per-layer views (``pp_layers``,
        ``layer_offsets``) are known, before the memory budget is costed.
        """
        return ()

    def _declare_regions(self) -> None:
        """Collect the providers' regions; their buffers are laid out with the cache config."""
        self._region_layout = RegionLayout(
            regions=tuple(
                region
                for provider in self._region_providers()
                for region in provider.declare_regions()
            )
        )

    def _lay_out_regions(self, config: KVCacheManagerConfigPy) -> KVCacheManagerConfigPy:
        """Add the declared regions to the final layer list as native region configs."""
        if self._region_layout is None:
            self._declare_regions()
        regions = self._region_layout.regions
        region_configs, self._region_layout = lay_out_regions(regions, config.layers)
        if not regions:
            return config
        return replace(config, regions=region_configs)

    @property
    def region_layout(self) -> RegionLayout:
        """The declared regions and which region owns each buffer; empty without regions."""
        if self._region_layout is None:
            return RegionLayout()
        return self._region_layout

    def get_region_group_ids(self, region: str) -> Tuple[int, ...]:
        """Layer group ids of ``region``'s buffers, ascending; empty for an undeclared region."""
        return self.region_layout.group_ids(region, self.impl)

    def _fixed_region_quota(self) -> int:
        """GPU bytes of the declared regions' fixed pools.

        A fixed slot count already carries the headroom ``KvCache.resume``
        needs, so the quota adds these bytes as they are, outside the
        ``1 / max_util_for_resume`` scaling of the ratio-sized pools.
        """
        return self.region_layout.fixed_bytes()

    def _build_manager_config(
        self,
        kv_cache_config: KvCacheConfig,
        *,
        tokens_per_block: int,
        cache_tiers: List[CacheTierConfig],
    ) -> KVCacheManagerConfigPy:
        """Build the config the native manager is constructed from.

        Args:
            kv_cache_config: The user's KV cache config.
            tokens_per_block: Tokens per block.
            cache_tiers: The cache tiers and their quotas.
        """
        config = self._build_base_config(
            kv_cache_config,
            tokens_per_block=tokens_per_block,
            cache_tiers=cache_tiers,
        )
        config = self._build_cache_config(config)
        config = self._remove_zero_size_buffers(config)
        if self._sparse_kv_offload is not None and self._host_history_budget > 0:
            # The manager divides the device quota and this budget together, holding the
            # host-backed pools inside it rather than being handed a quota already lowered.
            # It splits both by the decode-only typical step, host-backed pools included.
            config = replace(config, host_sparse_pool_quota=self._host_history_budget)
        return config

    def _get_offload_sizing_config(
        self, kv_cache_config: KvCacheConfig, *, tokens_per_block: int
    ) -> KVCacheManagerConfigPy:
        """Return the manager config sparse KV cache offload is sized from, built once.

        Offload is sized before the device quota is known. Layer configs and
        constraints do not depend on the tier quotas, so a config built with a
        placeholder quota has the same arenas, Batch and host floor as the real one.
        """
        if self._offload_sizing_config is None:
            config: Optional[KVCacheManagerConfigPy] = None
            error: Optional[Exception] = None
            try:
                config = self._build_manager_config(
                    kv_cache_config,
                    tokens_per_block=tokens_per_block,
                    cache_tiers=[GpuCacheTierConfig(quota=sys.maxsize)],
                )
                validate_sparse_max_seq_len(config.layers, max_seq_len=self.max_seq_len)
            except Exception as exc:
                error = exc
            _raise_on_every_rank(error, self.mapping, "Sparse KV cache offload sizing config check")
            assert config is not None
            self._offload_sizing_config = config
        return self._offload_sizing_config

    def _get_sparse_arena_bytes(
        self, kv_cache_config: KvCacheConfig, *, tokens_per_block: int, max_leases: int
    ) -> int:
        """Return the device bytes of the sparse cache arenas the manager will allocate.

        The device quota must leave room for the arenas before the cache config
        is built.
        """
        if self._sparse_kv_offload is None:
            return 0
        config = self._get_offload_sizing_config(kv_cache_config, tokens_per_block=tokens_per_block)
        return sparse_arena_bytes(config, max_leases)

    def _get_sparse_batch_buffer_bytes(
        self, kv_cache_config: KvCacheConfig, *, tokens_per_block: int
    ) -> tuple[int, int]:
        """Return the bytes offload allocates once for ``max_batch_size`` rows.

        These are the native Batch the sparse fetch reads and the model's offload
        scratch, each sized for every row whatever a step holds. The Batch sizes
        its page tables for the configured ``max_seq_len``, an upper bound on the
        length the manager settles on.

        Returns:
            The device bytes, and the pinned host bytes of the Batch's staging copy.
        """
        if self._sparse_kv_offload is None:
            return 0, 0
        config = self._get_offload_sizing_config(kv_cache_config, tokens_per_block=tokens_per_block)
        batch = sparse_batch_shape(
            config.layers,
            tokens_per_block=config.tokens_per_block,
            max_batch_size=self.max_batch_size,
            max_blocks_per_seq=self._get_max_blocks_per_seq(self.max_seq_len),
        )
        device_bytes = batch.device_bytes + self.get_sparse_offload_scratch_bytes(config)
        return device_bytes, batch.staging_bytes

    def get_sparse_offload_scratch_bytes(self, config: KVCacheManagerConfigPy) -> int:
        """Return the device bytes the model allocates for sparse KV cache offload.

        These are buffers outside the cache manager sized for ``max_batch_size``
        rows, such as the attention metadata's selection, fetch and
        dequantization scratch, counted once for every copy the model holds. A
        manager whose model allocates any overrides this.

        Args:
            config: The manager config, built before the device quota is known.
        """
        return 0

    def _get_max_blocks_per_seq(self, max_seq_len: int) -> int:
        """Return the page-table width for requests of up to ``max_seq_len`` tokens.

        It includes the generation lead that allocation and sizing reserve, and
        is padded to a multiple of 4 for the copy_block_offsets kernel.
        """
        max_seq_capacity = max_seq_len + self._generation_kv_capacity_headroom
        return pad_up(ceil_div(max_seq_capacity, self._ledger_tokens_per_block), 4)

    def _get_sparse_offload_seq_len(self, kv_cache_config: KvCacheConfig) -> int:
        """Return the request length sparse KV cache offload is sized for."""
        typical_seq_len = self._get_typical_seq_len(kv_cache_config)
        return typical_seq_len if typical_seq_len is not None else self.max_seq_len

    def _plan_host_history_budget(
        self,
        kv_cache_config: KvCacheConfig,
        *,
        tokens_per_block: int,
        offload_error: Optional[ValueError] = None,
    ) -> None:
        """Settle the host memory the offloaded history may pin.

        The manager is given this budget and holds its host-backed pools inside it while
        dividing the device quota, so nothing is lowered here: a bound applied before the
        manager and again inside it would size the level twice. The manager also keeps
        the host-backed slots its constraint batches need, such as one ``max_seq_len``
        request, and refuses a budget below them, so the budget never plans less.

        The budget is a memory bound and assumes no request length: the history pools
        share their slot count with the device-backed pools of their group, so they pin
        only what the device quota's slots pair with, up to the budget, and requests take
        slots as they decode. Sized automatically, the history pools come first: the
        budget is the host memory this rank may pin beside the staging buffers and a
        reserve for the host cache tier, which takes whatever the pools leave.
        """
        _raise_on_every_rank(offload_error, self.mapping, "Sizing sparse KV cache offload")
        config = self._get_offload_sizing_config(kv_cache_config, tokens_per_block=tokens_per_block)
        host_tier_bytes = max(0, kv_cache_config.host_cache_size or 0)
        pending_donor_bytes = 0
        uncommitted_process = 0
        plan_transfer_buf = 0
        plan_has_disk = (
            kv_cache_config.disk_cache_size is not None
            and kv_cache_config.disk_cache_size > 0
            and not getattr(self, "is_estimating_kv_cache", False)
        )
        local_has_wb = (
            plan_has_disk and kv_cache_config.disk_write_behind_mib > 0
        ) or _has_active_disk_write_behind()
        prep_error: Optional[Exception] = None
        try:
            # An explicit host cache tier is pinned too, beside the offloaded history.
            self._host_history_floor_bytes = sparse_history_floor_bytes(
                config.layers,
                config.constraints,
                tokens_per_block=config.tokens_per_block,
                max_util_for_resume=config.max_util_for_resume,
            )
            remote_config = kv_cache_config.remote_cache_config
            startup_donor = getattr(self, "_startup_remote_donor", None) or getattr(
                self, "_remote_donor", None
            )
            if remote_config is not None and remote_config.donor is not None:
                if startup_donor is not None:
                    startup_donor.wait_started()
                elif not _donor_skipped_for_rank(self.mapping, remote_config):
                    pending_donor_bytes = _effective_donor_bytes(remote_config.donor.size)
            plan_has_remote_level = (
                remote_config is not None
                and remote_config.level is not None
                and not getattr(self, "is_draft", False)
                and not getattr(self, "is_estimating_kv_cache", False)
            )
            if not is_device_integrated() and (plan_has_disk or plan_has_remote_level):
                plan_direct_fabric = _is_direct_remote_fabric(
                    plan_has_disk,
                    remote_config if plan_has_remote_level else None,
                    has_custom_codec=False,
                )
                if not plan_direct_fabric:
                    plan_remote_staging = (
                        int(getattr(remote_config.level, "staging_buffer_size", 0) or 0)
                        if plan_has_remote_level
                        else 0
                    )
                    est_ring = _external_tier_transfer_buffer_bytes(
                        config,
                        has_external_tier=True,
                        remote_staging_bytes=plan_remote_staging,
                        has_custom_codec=False,
                        direct_remote_fabric=False,
                    )
                    if est_ring is not None:
                        plan_transfer_buf = est_ring
            uncommitted_wb = _planned_disk_write_behind_uncommitted_bytes(kv_cache_config)
            uncommitted_live_host = _uncommitted_live_host_tier_bytes()
            uncommitted_process = uncommitted_wb + uncommitted_live_host + pending_donor_bytes
        except Exception as error:
            prep_error = error
        # Stage A 3-state gate: 0=NO_ACTION, 1=NEED_BUDGET, 2=FAILED.
        # Prevents a rank that failed local prep from skipping the host-budget allgathers
        # while healthy peers enter _resolve_host_memory_budget.
        stage_a_local = (
            2
            if prep_error is not None
            else (1 if (uncommitted_process > 0 or local_has_wb or plan_transfer_buf > 0) else 0)
        )
        stage_a_code = (
            int(Distributed.get(self.mapping).allreduce(stage_a_local, op=ReduceOp.MAX))
            if self.mapping.world_size > 1
            else stage_a_local
        )
        if stage_a_code == 2:
            if prep_error is not None:
                raise prep_error
            raise RuntimeError(
                "Sizing sparse KV cache offload failed on another rank; see the other ranks' logs."
            )
        if stage_a_code == 1 or self.mapping.world_size <= 1:
            adjusted_limits, _, _, _ = _resolve_host_memory_budget(
                self.mapping,
                local_debt=uncommitted_process,
                local_has_reservations=uncommitted_process > 0,
                pre_synced=True,
                local_debt_fn=lambda conservative: (
                    _planned_disk_write_behind_uncommitted_bytes(
                        kv_cache_config, conservative=conservative
                    )
                    + _uncommitted_live_host_tier_bytes(conservative=conservative)
                    + pending_donor_bytes
                ),
                local_wb_active=local_has_wb,
                extra_wb_debt=plan_transfer_buf,
                use_hard_avail_when_wb=True,
            )
        else:
            adjusted_limits = _as_host_memory_limits(get_host_memory_limits(self.mapping))
        self._host_pinnable_bytes = max(0.0, adjusted_limits.auto_pinnable_bytes - host_tier_bytes)
        self._host_tier_reserve_bytes = self._get_host_tier_reserve_bytes(kv_cache_config, config)
        plan_error: Optional[Exception] = None
        try:
            self._host_history_budget = plan_host_history_bytes(
                host_history_size=self._sparse_kv_offload.host_history_size,
                offloads_history=sparse_history_bytes_per_block(config.layers) > 0,
                pinnable_host_bytes=self._host_pinnable_bytes,
                staging_bytes=self._sparse_batch_staging_bytes,
                floor_bytes=self._host_history_floor_bytes,
                host_tier_reserve_bytes=self._host_tier_reserve_bytes,
            )
        except ValueError as error:
            plan_error = error
        _raise_on_every_rank(plan_error, self.mapping, "Sizing sparse KV cache offload")
        logger.info(
            f"Sparse KV cache offload may pin {self._host_history_budget / (1 << 30):.2f}GiB of "
            "host memory for its history; the cache manager holds its host-backed pools to it."
        )

    def _get_host_tier_reserve_bytes(
        self, kv_cache_config: KvCacheConfig, config: KVCacheManagerConfigPy
    ) -> int:
        """Return the host bytes automatic history sizing keeps for the host cache tier.

        Suspending a request moves its pages to the host tier, so the automatic tier
        keeps room for one ``max_seq_len`` request's pages at their uncompressed size:
        all of its history, but only the pages a sliding window keeps live. An explicit
        ``host_cache_size`` is set aside already, and a disk tier takes suspended pages
        when the host tier has no room.
        """
        disk_cache_size = kv_cache_config.disk_cache_size
        if not _is_auto_host_cache_size(kv_cache_config.host_cache_size) or (
            disk_cache_size is not None and disk_cache_size > 0
        ):
            return 0
        return request_page_bytes(
            config.layers,
            tokens_per_block=config.tokens_per_block,
            num_tokens=self.max_seq_len + self._kv_alloc_extra_tokens,
            generation_capacity_headroom=self._generation_kv_capacity_headroom,
        )

    def _get_host_bytes_beside_history(self, history_bytes: int) -> float:
        """Return the host bytes automatic sizing may still pin beside offloaded history.

        Args:
            history_bytes: Host bytes the history pools take or may take.
        """
        return self._host_pinnable_bytes - self._sparse_batch_staging_bytes - history_bytes

    def _grow_host_tier_into_unpinned_history(self) -> None:
        """Give the automatic host tier the host memory the history pools left unpinned.

        The history budget is settled before the manager is built, but the pools pin
        only what the device quota's slots pair with. The tier was sized beside the
        whole budget, so it grows into what they left, up to the device quota. Every
        rank calls this at the same point: the target is reduced to the smallest rank's,
        and if any rank cannot grow, every rank keeps the tier it has.
        """
        current = int(self.impl.get_quota(CACHE_LEVEL1))
        pinned = self._get_host_backed_pool_bytes()
        room = self._get_host_bytes_beside_history(pinned)
        uncommitted_other = (
            _uncommitted_disk_write_behind_bytes() + _uncommitted_live_host_tier_bytes(exclude=self)
        )
        local_has_wb = _has_active_disk_write_behind()
        any_uncommitted = (
            bool(
                Distributed.get(self.mapping).allreduce(
                    int(uncommitted_other > 0 or local_has_wb), op=ReduceOp.MAX
                )
            )
            if self.mapping.world_size > 1
            else (uncommitted_other > 0 or local_has_wb)
        )
        hard_cap: Optional[int] = None
        fleet_has_wb = False
        gpu_quota = int(self.impl.get_quota(GPU_LEVEL))
        if any_uncommitted:
            self_committed = _manager_committed_host_bytes(self)
            self_uncommitted_sparse = max(0, pinned - _manager_committed_sparse_host_bytes(self))
            live_limits, _, hard_cap, fleet_has_wb = _resolve_host_memory_budget(
                self.mapping,
                local_debt=uncommitted_other + self_uncommitted_sparse,
                local_credit=self_committed,
                local_has_reservations=uncommitted_other > 0,
                pre_synced=True,
                local_debt_fn=lambda conservative: (
                    _uncommitted_disk_write_behind_bytes(conservative=conservative)
                    + _uncommitted_live_host_tier_bytes(exclude=self, conservative=conservative)
                    + (
                        pinned
                        if conservative
                        else max(0, pinned - _manager_committed_sparse_host_bytes(self))
                    )
                ),
                local_credit_fn=lambda conservative: (
                    0 if conservative else _manager_committed_host_bytes(self)
                ),
                local_wb_active=local_has_wb,
                current_host_quota=current,
                hard_cap_upper=max(gpu_quota, current),
            )
            if live_limits.mem_available != float("inf"):
                room = min(room, live_limits.auto_pinnable_bytes)
        raw_target = int(min(gpu_quota, max(0.0, room)))
        host_grain = _host_alloc_granularity(current) if fleet_has_wb else 0
        host_min = _existing_host_tier_min_quota(self, host_grain) if fleet_has_wb else 0
        if fleet_has_wb:
            unused_history = max(0, int(getattr(self, "_host_history_budget", pinned)) - pinned)
            max_whole_grain_growth = (unused_history // host_grain) * host_grain
            raw_target = min(raw_target, current + max_whole_grain_growth)
        if hard_cap is not None:
            raw_target = _floor_host_tier_quota_to_cap(
                raw_target,
                hard_cap,
                min_quota=host_min,
                granularity=host_grain,
            )
        target = max(current, raw_target)
        target = _sync_host_tier_quota(target, self.mapping)
        needs_grow = target > current
        any_grow = (
            bool(Distributed.get(self.mapping).allreduce(int(needs_grow), op=ReduceOp.MAX))
            if self.mapping.world_size > 1
            else needs_grow
        )
        if not any_grow:
            return
        planned_target = current
        if fleet_has_wb:
            planned_target = (
                _effective_host_tier_quota(target, min_quota=host_min, granularity=host_grain)
                if needs_grow
                else current
            )
            try:
                _check_disk_write_behind_host_budget(
                    0,
                    max(current, planned_target),
                    max(0, pinned - _manager_committed_sparse_host_bytes(self)),
                    self.mapping,
                    exclude_manager=self,
                    adds_host_demand=needs_grow,
                    host_min_quota=host_min,
                    self_committed_host_fn=lambda: _manager_committed_host_bytes(self),
                    pre_synced=True,
                )
            except _HostBudgetRejected:
                logger.warning(
                    f"KV cache manager v2 skipped growing the host cache tier to "
                    f"{target / (1 << 30):.2f}GiB beside active write-behind; it stays at "
                    f"{current / (1 << 30):.2f}GiB."
                )
                return
        prev_reuse_version = (
            self.impl.get_reuse_state_version()
            if callable(getattr(self.impl, "get_reuse_state_version", None))
            else None
        )
        if not isinstance(prev_reuse_version, int):
            prev_reuse_version = None
        if needs_grow:
            _register_live_host_tier_quota(
                self,
                max(current, planned_target if fleet_has_wb else target),
                sparse_host_quota=pinned,
            )
        grown = _resize_tier_synced(
            self.impl, CACHE_LEVEL1, target, self.mapping, do_resize=needs_grow
        )
        if not grown:
            rolled_back = _resize_tier_synced(
                self.impl,
                CACHE_LEVEL1,
                current,
                self.mapping,
                do_resize=needs_grow,
                release_scope=needs_grow and current < target,
            )
            after_quota = int(self.impl.get_quota(CACHE_LEVEL1))
            reuse_changed = (
                prev_reuse_version is not None
                and self.impl.get_reuse_state_version() != prev_reuse_version
            )
            is_poisoned_fn = getattr(self.impl, "is_poisoned", None)
            poisoned = poison_reason() is not None or (
                callable(is_poisoned_fn) and is_poisoned_fn() is True
            )
            rollback_ok = (
                rolled_back
                and (not needs_grow or after_quota == current)
                and not reuse_changed
                and not poisoned
            )
            all_rollback_ok = (
                bool(Distributed.get(self.mapping).allreduce(int(rollback_ok), op=ReduceOp.MIN))
                if self.mapping.world_size > 1
                else rollback_ok
            )
            if not all_rollback_ok:
                if needs_grow:
                    _register_live_host_tier_quota(
                        self, max(current, after_quota), sparse_host_quota=pinned
                    )
                raise RuntimeError(
                    "KV cache manager v2 failed to roll back host cache tier growth cleanly; "
                    f"requested rollback to {current / (1 << 30):.2f}GiB, "
                    f"observed {after_quota / (1 << 30):.2f}GiB."
                )
            if needs_grow:
                _register_live_host_tier_quota(self, current, sparse_host_quota=pinned)
            logger.warning(
                f"KV cache manager v2 could not grow the host cache tier to "
                f"{target / (1 << 30):.2f}GiB beside the offloaded history; it stays at "
                f"{current / (1 << 30):.2f}GiB."
            )
            return
        if needs_grow:
            _register_live_host_tier_quota(
                self, int(self.impl.get_quota(CACHE_LEVEL1)), sparse_host_quota=pinned
            )
            logger.info(
                f"KV cache manager v2 host cache quota grown to {target / (1 << 30):.2f}GiB: the "
                f"history pools pin {pinned / (1 << 30):.2f}GiB of their "
                f"{self._host_history_budget / (1 << 30):.2f}GiB budget."
            )

    def _connector_drops_reuse_match_backoff(self) -> bool:
        """Whether the attached KV connector asks for local matches without backoff.

        A connector that serves from block boundaries can prefer reusing whole local
        blocks to aligning a backed-off match down and loading the trimmed block itself;
        see `_connector_reuse_match_alignment`. The draft KV at the end of such a block may
        then belong to a different next token, changing acceptance and seeded sampling;
        relaxed acceptance can also change output distribution. A draft manager
        never drops its own backoff.

        Returns:
            True when this target manager should drop the one-model draft backoff.
        """
        return (
            not self.is_draft
            and self.kv_connector_manager is not None
            and self.kv_connector_manager.drops_reuse_match_backoff
        )

    def _connector_reuse_match_alignment(self) -> int:
        """Alignment a whole-block KV connector needs of every local prefix match.

        Such a connector serves only from a block boundary, and its offer starts where
        the local match ends. Disabling partial matching is not enough: a lookahead
        backoff, or trimming to the pages a layer holds (for example a sliding window),
        can end a whole-block match mid-block and leave the connector nothing to offer.
        Aligning gives up that partial block so the connector can serve it and the rest.

        Returns:
            The ledger `tokens_per_block` when the connector requires block-aligned reuse;
            otherwise 1.
        """
        if (
            self.kv_connector_manager is None
            or not self.kv_connector_manager.requires_block_aligned_reuse
        ):
            return 1
        return self._ledger_tokens_per_block

    def _remove_zero_size_buffers(self, config: KVCacheManagerConfigPy) -> KVCacheManagerConfigPy:
        """Exclude empty buffers before creating the runtime storage pools."""
        if config.layers and all(
            layer.buffers and all(buffer.size != 0 for buffer in layer.buffers)
            for layer in config.layers
        ):
            return config

        # Inspect the final buffers: a layer with no attention KV heads can
        # still own recurrent-state or other buffers added by a subclass.
        layers: list[AttentionLayerConfig | SsmLayerConfig] = []
        retained_layer_ids = []
        for layer in config.layers:
            buffers = [buffer for buffer in layer.buffers if buffer.size != 0]
            if buffers:
                retained_layer_ids.append(int(layer.layer_id))
                layer_id = LayerId(len(layers))
                if isinstance(layer, AttentionLayerConfig):
                    layers.append(
                        AttentionLayerConfig(
                            layer_id=layer_id,
                            buffers=buffers,
                            sliding_window_size=layer.sliding_window_size,
                            num_sink_tokens=layer.num_sink_tokens,
                            reuse_policy=layer.reuse_policy,
                            # The fetch path stays while a sparse buffer remains to use it.
                            sparse_cache=layer.sparse_cache
                            if any(buffer.is_sparse for buffer in buffers)
                            else None,
                        )
                    )
                else:
                    layers.append(
                        SsmLayerConfig(
                            layer_id=layer_id, buffers=buffers, reuse_policy=layer.reuse_policy
                        )
                    )

        if not layers:
            raise ValueError("KVCacheManagerV2 requires at least one non-empty local cache layer")

        # Regions are declared against the uncompacted layer ids and laid out after this.
        if self._region_layout is not None and self._region_layout.regions:
            self._region_layout = self._region_layout.renumbered(retained_layer_ids)
        # Runtime layer IDs are local offsets. Compact every per-layer view
        # together while preserving the model's global layer IDs and count.
        self.pp_layers = [self.pp_layers[i] for i in retained_layer_ids]
        self.num_local_layers = len(self.pp_layers)
        self.layer_offsets = {layer_id: offset for offset, layer_id in enumerate(self.pp_layers)}
        self.num_kv_heads_per_layer = [self.num_kv_heads_per_layer[i] for i in retained_layer_ids]
        self.head_dim_per_layer = [self.head_dim_per_layer[i] for i in retained_layer_ids]
        self.max_attention_window_vec = [
            self.max_attention_window_vec[i] for i in retained_layer_ids
        ]
        self.is_vswa = uses_vswa_kv_cache_layout(self.max_attention_window_vec)
        return replace(config, layers=layers)

    # Mixed-precision KV: full-attention layers keep their history in a low pool and each sequence's
    # first_n/last_n tokens in a high pool, built as a native SWA+sink layer group.

    def _init_mixed_precision(
        self,
        kv_cache_config: KvCacheConfig,
        pretrained_config,
        max_seq_len: int,
        dtype: DataType,
        cold_page_codec_provider: Optional[object] = None,
        enable_dkv: bool = False,
    ) -> None:
        """Record the mixed-precision layout from kv_cache_config.dtype or the cold-page window."""
        # Local layer id -> layer id of its mixed-precision high layer.
        self.mixed_precision_high_layers: dict[int, int] = {}
        self.mixed_precision_low_dtype: DataType | None = None
        self.mixed_precision_high_dtype: DataType | None = None
        self.first_n = self.last_n = 0
        # The engine's sequence capacity. KV estimation lowers self.max_seq_len
        # to fit the temporary cache; the attention staging copy is sized from
        # this value so the profiling run allocates it at its final size.
        self.mixed_precision_max_seq_len = max_seq_len
        self._shared_kv_layers: set[int] = set()
        self._mixed_precision_low_prefix_len: dict[int, int] = {}
        # Tests pass plain config stand-ins that predate the mixed-precision fields.
        mixed = getattr(kv_cache_config, "mixed_precision_kv", None)
        # (first_n, last_n) of the cold-page compression config, if it asks for the window.
        cold_page_window = getattr(cold_page_codec_provider, "mixed_precision_high_window", None)
        if mixed is None and cold_page_window is None:
            return
        requested = (
            f"kv_cache_config.dtype={kv_cache_config.dtype!r}"
            if mixed is not None
            else "kv_cache_compression_config.mixed_precision_first_n/last_n"
        )
        if enable_dkv:
            raise ValueError(f"DKV does not support mixed-precision KV from {requested}")
        if type(self) is not KVCacheManagerV2 and not self._supports_mixed_precision_kv:
            raise NotImplementedError(f"{requested} is not supported by {type(self).__name__}")
        if torch.cuda.get_device_capability()[0] not in (10, 12):
            raise NotImplementedError("Mixed-precision KV requires Blackwell")
        self.mixed_precision_reuse = getattr(kv_cache_config, "mixed_precision_reuse", "default")
        if mixed is not None:
            self.first_n, self.last_n = mixed.first_n, mixed.last_n
            self.mixed_precision_low_dtype = _MIXED_PRECISION_LOW_DTYPES[mixed.low]
            self.mixed_precision_high_dtype = str_dtype_to_binding(mixed.high)
            # The model's KV dtype is the high dtype unless the manager's own pool is the low format.
            if (
                not self._own_pool_is_mixed_precision_low
                and dtype != self.mixed_precision_high_dtype
            ):
                raise ValueError(
                    f"kv_cache_config.dtype={kv_cache_config.dtype!r} keeps the first/last "
                    f"tokens in {mixed.high}, but the model's KV cache dtype resolved to {dtype}."
                )
        else:
            # Cold-page window: the GPU history keeps the model's KV dtype, so the low and the high
            # dtype are the same; only pages in the cold tiers are quantized.
            self.first_n, self.last_n = cold_page_window
            self.mixed_precision_low_dtype = self.mixed_precision_high_dtype = dtype
        # Reuse without the last N tokens keeps the sinks; with none, reuse is strict.
        if not self.first_n:
            self.mixed_precision_reuse = "strict"
        if getattr(pretrained_config, "num_kv_shared_layers", 0):
            config = pretrained_config
            first_shared = config.num_hidden_layers - config.num_kv_shared_layers
            self._shared_kv_layers.update(range(first_shared, config.num_hidden_layers))
            # Keep shared KV readers and their source layers on the native path.
            source_types = config.layer_types[:first_shared]
            for layer_type in set(config.layer_types[first_shared:]):
                if layer_type in source_types:
                    self._shared_kv_layers.add(
                        first_shared - 1 - source_types[::-1].index(layer_type)
                    )

    def _is_mixed_precision_layer(self, local_layer_idx: int) -> bool:
        """Whether this local layer stores its history in the mixed-precision low pool."""
        layer_id = self.pp_layers[local_layer_idx]
        return (
            self.mixed_precision_low_dtype is not None
            and self.num_kv_heads_per_layer[local_layer_idx] > 0
            and self.max_attention_window_vec[local_layer_idx] is None
            and layer_id not in self._shared_kv_layers
            and layer_id not in self._plain_draft_layers
        )

    def _mixed_precision_layer_bytes_per_token(self, local_layer_idx: int, data_role: Role) -> int:
        """Bytes per token of the mixed-precision low pool, scales included."""
        from ...attention.kernels.blackwell.mixed_precision_kv import (
            get_mixed_precision_kv_row_bytes,
        )

        return (
            self.num_kv_heads_per_layer[local_layer_idx]
            * get_mixed_precision_kv_row_bytes(
                self.mixed_precision_low_dtype, self.head_dim_per_layer[local_layer_idx]
            )
            * (self.kv_factor if data_role == Role.ALL else 1)
        )

    def _init_mixed_precision_high_layer_offsets(self) -> None:
        """Record where each cold-page high layer sits in its pool.

        For every high layer: its page offset inside the pool slot, and per pool the block
        distance from a layer's block to its high layer's block (None if the pool's high
        layers are not all at the same distance).
        """
        self.mixed_precision_high_layer_offsets: dict[int, int] = {}
        self.mixed_precision_high_block_deltas: dict[int, int | None] = {}
        if self.mixed_precision_low_dtype != self.mixed_precision_high_dtype:
            return
        # Dense attention redirects the block offsets of a whole pool, so every layer of a pool
        # that holds a mixed-precision layer must have a high layer itself; a layer that takes no
        # mixed precision (one whose KV cache another layer shares) would read and write the high
        # pages without its rows ever being copied back.
        source_layers = {
            int(self._mixed_precision_layer_page(local_layer)[0])
            for local_layer in self.mixed_precision_high_layers
        }
        for source_layer in sorted(source_layers):
            pool_id = self._get_layer_execution_group(source_layer)
            for layer_id in self._layer_ids_by_group[pool_id]:
                if int(layer_id) not in source_layers:
                    raise ValueError(
                        f"Layer {int(layer_id)} takes no first/last-N mixed precision but shares KV "
                        f"cache pool {pool_id} with layers that do (for example a layer whose KV "
                        "cache another layer shares). This model is not supported."
                    )
        for local_layer, high_layer in self.mixed_precision_high_layers.items():
            source_layer, row_role = self._mixed_precision_layer_page(local_layer)
            source_converter = self.impl.get_page_index_converter(source_layer, row_role)
            high_converter = self.impl.get_page_index_converter(high_layer, Role.KEY)
            page_stride = int(self.impl.get_page_stride(source_layer, row_role))
            pool_base = int(
                self.impl.get_mem_pool_base_address(source_layer, row_role, PageIndexMode.SHARED)
            )
            pool_base -= int(source_converter.layer_offset) * page_stride
            high_address = int(
                self.impl.get_mem_pool_base_address(high_layer, Role.KEY, PageIndexMode.SHARED)
            )
            if (
                int(high_converter.scale) != int(source_converter.scale)
                or int(high_converter.expansion) != 1
                or high_address != pool_base + int(high_converter.layer_offset) * page_stride
            ):
                raise ValueError(
                    f"Mixed-precision high layer {high_layer} must be in the pool of layer "
                    f"{source_layer} with the same page layout."
                )
            self.mixed_precision_high_layer_offsets[local_layer] = int(high_converter.layer_offset)
            block_delta = int(high_converter.layer_offset) - int(source_converter.layer_offset)
            pool_id = self._get_layer_execution_group(source_layer)
            if (
                self.mixed_precision_high_block_deltas.setdefault(pool_id, block_delta)
                != block_delta
            ):
                self.mixed_precision_high_block_deltas[pool_id] = None

    def _mixed_precision_rows_per_page(self, local_layer_idx: int) -> int:
        """Rows per mixed-precision high layer page; a page covers tokens_per_block tokens."""
        return self.tokens_per_block

    def _mixed_precision_layer_page(self, local_layer_idx: int) -> tuple[int, DataRole]:
        """Manager layer whose page the cold-page high layer copies, and the role of its KV rows."""
        return local_layer_idx, Role.KEY

    def _add_mixed_precision_layers(self, config: KVCacheManagerConfigPy) -> KVCacheManagerConfigPy:
        """Append the mixed-precision high layer group for every mixed-precision layer."""
        if self.mixed_precision_low_dtype is None:
            return config
        # Disaggregated transfer and KV cache sharing name every layer through this hook, also on a
        # pipeline rank that holds no mixed-precision layer.
        self.get_disagg_global_layer_ids = self._mixed_precision_global_layer_ids
        if self.kv_cache_type not in (CacheTypeCpp.SELF, CacheTypeCpp.SELFKONLY):
            raise NotImplementedError(
                "Mixed precision currently supports dense self Attention only"
            )
        if self.mapping.cp_size != 1:
            raise NotImplementedError("Mixed precision requires CP=1")
        if self.mixed_precision_high_dtype not in (DataType.HALF, DataType.BF16, DataType.FP8):
            raise ValueError("Mixed precision requires FP16/BF16/FP8 high KV")
        layers = list(config.layers)
        layer_by_id = {int(layer.layer_id): layer for layer in layers}
        roles = (Role.KEY,) if self.kv_factor == 1 else (Role.KEY, Role.VALUE)
        # Sinks come with a reused prefix; the last-N window is optional unless reuse is strict.
        high_policy = (
            ReusePolicy.REQUIRED
            if self.mixed_precision_reuse == "strict"
            else ReusePolicy.SINK_REQUIRED_ONLY
        )
        if self.mixed_precision_low_dtype == self.mixed_precision_high_dtype:
            self._check_high_layers_share_no_page_group(layers, high_policy)
        for local in range(self.num_local_layers):
            if not self._is_mixed_precision_layer(local):
                continue
            if self.mixed_precision_low_dtype == self.mixed_precision_high_dtype:
                # Cold-page window: the high layer copies its layer's page, so both sit in one pool.
                source_layer, row_role = self._mixed_precision_layer_page(local)
                buffers = [
                    BufferConfig(
                        role=Role.KEY if buffer.role == row_role else buffer.role,
                        size=buffer.size,
                        tokens_per_block_override=buffer.tokens_per_block_override,
                        is_sparse=buffer.is_sparse,
                        coalescing_group=buffer.coalescing_group,
                        sparse_unit_chunks=buffer.sparse_unit_chunks,
                    )
                    for buffer in layer_by_id[source_layer].buffers
                ]
            else:
                page_bytes = get_size_in_bytes(
                    self._mixed_precision_rows_per_page(local)
                    * self.num_kv_heads_per_layer[local]
                    * self.head_dim_per_layer[local],
                    self.mixed_precision_high_dtype,
                )
                buffers = [BufferConfig(role=role, size=page_bytes) for role in roles]
            self.mixed_precision_high_layers[local] = len(layers)
            layers.append(
                AttentionLayerConfig(
                    layer_id=LayerId(len(layers)),
                    buffers=buffers,
                    # Native SWA includes the next query's write position.
                    sliding_window_size=self.last_n + 1,
                    num_sink_tokens=self.first_n,
                    reuse_policy=high_policy,
                )
            )

        if not self.mixed_precision_high_layers and not self.is_estimating_kv_cache:
            option = (
                "kv_cache_config.dtype=mixed_nvfp4_*"
                if self.mixed_precision_low_dtype != self.mixed_precision_high_dtype
                else "kv_cache_compression_config.mixed_precision_first_n/last_n"
            )
            logger.warning(
                f"{option} has no effect on this KV cache manager: none of its attention "
                "layers takes mixed precision. Every layer has a sliding window, shares its "
                "KV cache with another layer, or is a plain draft layer."
            )
        # A configured pool_ratio must now cover the appended mixed-precision high
        # group as well; the runtime rejects a mismatched length.
        return replace(config, layers=layers)

    def _check_high_layers_share_no_page_group(
        self, layers: Sequence[object], high_policy: ReusePolicy
    ) -> None:
        """Reject a first/last-N setting whose high layers would share a page group with a model layer.

        The KV cache manager groups layers by retention window, sink pages and reuse policy, and the
        cold-page codec quantizes or keeps such a group as a whole. The high layers are built with a
        window of ``mixed_precision_last_n + 1`` tokens and ``mixed_precision_first_n`` sink tokens;
        a sliding-window layer with that same retention would land in their group, and the codec
        could not quantize it while leaving the high layers alone.
        """
        tokens_per_block = self.tokens_per_block
        high_window = self.last_n + 1
        high_sink_pages = math.ceil(self.first_n / tokens_per_block)
        for layer in layers:
            window = getattr(layer, "sliding_window_size", None)
            if window != high_window:
                continue
            sink_pages = math.ceil((layer.num_sink_tokens or 0) / tokens_per_block)
            if sink_pages != high_sink_pages or layer.reuse_policy != high_policy:
                continue
            raise ValueError(
                f"mixed_precision_first_n={self.first_n} with mixed_precision_last_n={self.last_n} "
                f"cannot be used with this model: layer {int(layer.layer_id)} has a sliding window of "
                f"{window} tokens and {sink_pages} sink pages, the same retention as the first/last-N "
                "mixed-precision high layers (mixed_precision_last_n + 1 tokens, "
                "mixed_precision_first_n sink tokens). The KV cache manager would store both in one "
                "page group, which the cold-page codec cannot split. Choose a different "
                "mixed_precision_last_n."
            )

    def _mixed_precision_global_layer_ids(self, layer_group_id: int) -> List[int]:
        """Return the global layer ids of a layer group under mixed-precision KV.

        A mixed-precision high layer of global model layer L gets 2L + 1 and every other layer
        gets twice the id it has without mixed-precision KV, so the ids are collision-free and the
        same on every pipeline rank. Disaggregated transfer and KV cache sharing read these ids.
        """
        high = {
            int(high_layer): 2 * int(self.pp_layers[local]) + 1
            for local, high_layer in self.mixed_precision_high_layers.items()
        }
        layer_ids = self._layer_ids_by_group[layer_group_id]
        virtual = getattr(self, "_layer_attn_to_layer_id", None)
        if virtual:
            # The disaggregation extractor's encoding: model layer x attention types + attention type.
            num_types = max(member.value for member in type(next(iter(virtual))[1])) + 1
            own = {}
            for (model_layer, attn_type), layer_id in virtual.items():
                own.setdefault(int(layer_id), model_layer * num_types + attn_type.value)
        else:
            # By model layer, as the hybrid manager names them too (it has no FP4 MLA layout here).
            own = {local: int(model_layer) for local, model_layer in enumerate(self.pp_layers)}
        return [high[layer_id] if layer_id in high else 2 * own[layer_id] for layer_id in layer_ids]

    def _mixed_precision_model_layer_ids(self, layer_group_id: int) -> List[int]:
        """Return the model layer of each layer of a layer group under mixed-precision KV, in the
        order of ``_mixed_precision_global_layer_ids``; a high layer belongs to its layer's."""
        high = {
            int(high_layer): int(self.pp_layers[local])
            for local, high_layer in self.mixed_precision_high_layers.items()
        }
        virtual = getattr(self, "_layer_attn_to_layer_id", None)
        if virtual:
            own = {}
            for (model_layer, _), layer_id in virtual.items():
                own.setdefault(int(layer_id), int(model_layer))
        else:
            own = {local: int(model_layer) for local, model_layer in enumerate(self.pp_layers)}
        layer_ids = self._layer_ids_by_group[layer_group_id]
        return [high[layer_id] if layer_id in high else own[layer_id] for layer_id in layer_ids]

    def _get_mixed_precision_buffers(
        self, layer_offset: int, kv_layout: str, mixed_precision_pool: str
    ) -> torch.Tensor:
        """Return a zero-copy view of the low or high pool of a mixed-precision layer."""
        rows = self.tokens_per_block
        if mixed_precision_pool == "low":
            layer, dtype = layer_offset, torch.uint8
            width = (
                self.get_layer_bytes_per_token(layer_offset, Role.KEY)
                // self.num_kv_heads_per_layer[layer_offset]
            )
        else:
            layer = self.mixed_precision_high_layers[layer_offset]
            dtype = self.mixed_precision_high_dtype
            rows = self._mixed_precision_rows_per_page(layer_offset)
            width = self.head_dim_per_layer[layer_offset]
        address = self.impl.get_mem_pool_base_address(layer, Role.KEY, PageIndexMode.SHARED)
        shape = [
            self.impl.get_page_index_upper_bound(layer, Role.KEY) // self.kv_factor,
            self.kv_factor,
            rows,
            self.num_kv_heads_per_layer[layer_offset],
            width,
        ]
        if kv_layout == "HND":
            shape[2], shape[3] = shape[3], shape[2]
        return convert_to_torch_tensor(TensorWrapper(address, dtype, shape))

    def mixed_precision_page_table_key(self, layer_idx: int) -> tuple[tuple[int, int], ...]:
        """Return the page-table key of a mixed-precision layer.

        Args:
            layer_idx: Model layer id of a mixed-precision layer.

        Returns:
            The (layer group id, page-index scale) pair of the layer's mixed-precision low pool,
            then of its mixed-precision high pool. Layers with equal keys have identical page
            tables.
        """
        local = self.layer_offsets[layer_idx]
        return tuple(
            (
                int(self.impl.get_buffer_group_id(layer, Role.KEY)),
                int(self.impl.get_page_index_converter(layer, Role.KEY).scale),
            )
            for layer in (local, self.mixed_precision_high_layers[local])
        )

    def fill_mixed_precision_page_tables(
        self, request_ids: List[int], layer_idx: int, out: np.ndarray
    ) -> None:
        """Write the low (``out[0]``) and high (``out[1]``) page tables of a mixed-precision layer.

        ``out`` is ``(2, batch, pages)`` int32; entries past a request's blocks are left as they
        are. Each table is one gather from the zero-copy host page-index table.
        """
        local = self.layer_offsets[layer_idx]
        for role, layer in enumerate((local, self.mixed_precision_high_layers[local])):
            self._fill_page_table(layer, request_ids, out[role])

    def _fill_page_table(
        self, layer: int, request_ids: list[int], out: np.ndarray, role: DataRole = Role.KEY
    ) -> None:
        """Write the `(batch, pages)` page table of one manager layer into `out`."""
        pool_id = int(self.impl.get_buffer_group_id(layer, role))
        scale = int(self.impl.get_page_index_converter(layer, role).scale)
        # Gather the batch's rows from the core's zero-copy host table (not get_copy_index: its
        # buffer is shared with in-flight block-offset copies).
        rows = [self.index_mapper.get_index(req_id) * self.max_beam_width for req_id in request_ids]
        width = min(out.shape[1], self.host_kv_cache_block_offsets.shape[-1])
        base = self.host_kv_cache_block_offsets[pool_id, :, 0, :width].numpy()[rows]
        counts = np.array([self.kv_cache_map[req_id].num_blocks for req_id in request_ids])
        pages = np.where(base == BAD_PAGE_INDEX, BAD_PAGE_INDEX, base * scale // self.kv_factor)
        # Entries past a request's blocks are left as they are.
        np.copyto(out[:, :width], pages, where=np.arange(width) < counts[:, None])
        if (
            self._mixed_precision_low_prefix_len
            and layer in self.mixed_precision_high_layers.values()
        ):
            # Window pages of a request's low prefix hold nothing: those tokens read the history.
            block = self.tokens_per_block
            sinks = -(-self.first_n // block)
            for row, request_id in zip(out, request_ids):
                low_len = self._mixed_precision_low_prefix_len.get(request_id, 0)
                row[sinks : -(-low_len // block)] = BAD_PAGE_INDEX

    def get_mixed_precision_page_tables(
        self, request_ids: List[int], layer_idx: int
    ) -> tuple[list[list[int]], ...]:
        """Return the low and high page tables of a mixed-precision layer as lists."""
        counts = [self.kv_cache_map[req_id].num_blocks for req_id in request_ids]
        out = np.full((2, len(request_ids), max(counts, default=0)), BAD_PAGE_INDEX, dtype=np.int32)
        self.fill_mixed_precision_page_tables(request_ids, layer_idx, out)
        return tuple([row[:count].tolist() for row, count in zip(role, counts)] for role in out)

    def _get_typical_seq_len(self, kv_cache_config: KvCacheConfig) -> int | None:
        """Return the typical sequence length that sizes the pools when no ratio is given."""
        if kv_cache_config.avg_seq_len is not None or self.mixed_precision_low_dtype is None:
            return kv_cache_config.avg_seq_len
        # Without a typical step the backend sizes the pools for one 2048-token
        # request, which hands the mixed-precision high group a share it never uses.
        typical_seq_len = max(1, self.max_seq_len // 2)
        logger.warning_once(
            "kv_cache_config.avg_seq_len is not set; sizing the mixed-precision KV pools for "
            f"max_seq_len / 2 = {typical_seq_len} tokens. Set avg_seq_len to the workload's "
            "typical sequence length for an accurate split.",
            key="mixed_precision_avg_seq_len",
        )
        return typical_seq_len

    def _extra_buffers_per_layer(
        self, *, tokens_per_block: int
    ) -> Optional[dict[int, List[BufferConfig]]]:
        """Return per-local-layer extra BufferConfig entries to register
        alongside the standard K/V/NVFP4 scale buffers.

        Default implementation returns ``None``. Subclasses override this
        to register additional buffers — for example, MiniMax-M3 registers
        a sparse index-K buffer for each sparse local layer. Each
        ``BufferConfig.size`` is interpreted as bytes per block (i.e.,
        ``bytes_per_token * tokens_per_block``), matching the standard
        buffers built in :meth:`_build_base_config`. The block storage
        groups buffers by lifecycle and size with an opaque role key, so
        new roles do not require C++ changes.
        """
        return None

    def page_table_spec(self) -> PageTableSpec:
        """What this manager says of its pages that its runtime config and storage do not: how
        each role's bytes spread over ranks, which roles never move, are derived or are rebuilt
        per request, how its layers are named and how its KV data is quantized.

        The base manager lays out the roles it registers itself: K/V and their block scales
        split by KV head, head-major (HND), as the TRTLLM attention kernels write them, a K-only
        (MLA) cache holding one latent head, which every tensor rank holds whole; and index-K,
        which every tensor rank projects alike. A K-only cache given layers of K and V of their
        own (``layer_specs``), as a drafter's beside an MLA target's latent, splits each layer by
        its own KV heads instead, the latent one head (``page_table._kv_heads``). A manager
        registering other roles or laying these out otherwise returns its own, usually this one
        with some fields replaced (``dataclasses.replace``); a role that moves and that its spec
        does not lay out makes ``get_page_table`` fail rather than guess. Under mixed-precision
        KV it names the layers (``_mixed_precision_layer_ids``)."""
        if self.dkv is not None:
            raise ValueError("KV sharing cannot describe DKV page ownership")
        if self.independent_draft_layer_ids:
            raise ValueError("KV sharing cannot describe independent draft K/V pages")
        latent = self.kv_factor == 1 and all(
            int(layer.kv_factor) == 1 for layer in explicit_layer_specs(self).values()
        )
        head_split = ByHead(total=1) if latent else ByHead()
        return PageTableSpec(
            role_layouts={
                **{role: head_split for role in _HEAD_SPLIT_ROLES},
                Role.INDEX_KEY: Replicated(),
            },
            layer_ids=self._mixed_precision_layer_ids(),
            quant_mode={"FP8": "fp8", "NVFP4": "nvfp4"}.get(kv_dtype_name(self)),
        )

    def _mixed_precision_layer_ids(self) -> Optional[Dict[int, Tuple[int, int]]]:
        """Internal layer id -> (global layer id, model layer) under mixed-precision KV, as
        ``_mixed_precision_global_layer_ids`` and ``_mixed_precision_model_layer_ids`` name each
        layer group's layers: model layer ``L``'s high layer ``2 * L + 1`` and every other layer
        twice the id it has without, alike on every pipeline stage, whether it holds high layers
        or not; None without mixed-precision KV."""
        if getattr(self, "mixed_precision_low_dtype", None) is None:
            return None
        layer_ids: Dict[int, Tuple[int, int]] = {}
        for layer_group_id, layers in enumerate(self._layer_ids_by_group):
            names = zip(
                self._mixed_precision_global_layer_ids(layer_group_id),
                self._mixed_precision_model_layer_ids(layer_group_id),
            )
            for layer, (global_layer, model_layer) in zip(layers, names):
                layer_ids[int(layer)] = (int(global_layer), int(model_layer))
        return layer_ids

    def get_disagg_head_tp(self) -> tuple[int, int] | None:
        """Return the size and rank of the request group that owns draft heads."""
        return None

    def get_disagg_draft_layout(self) -> DisaggDraftLayout | None:
        """Describe standalone draft KV. Shared draft layers follow the target layout."""
        return None

    # Map a local draft layer and its ledger slots to physical page indices. Preserve holes.
    get_draft_page_indices: Callable[[int, list[int]], list[int]] | None = None

    def get_disagg_role_mapper_kinds(self) -> dict[DataRole, MapperKind]:
        """Map native cache roles to disaggregation mapper kinds.

        ``Role.ALL`` is the required fallback for roles without an explicit
        entry. The default is the head-major (HND) ``INDEXED`` layout written
        by the TRTLLM attention kernels — correct for V1 and standard V2
        managers. ``Role.INDEX_KEY`` defaults to ``REPLICATED``: every
        index-key side cache shipped so far (DSA indexer-K on V1, MiniMax M3
        on V2) computes its projection replicated across TP ranks, so the
        cache bytes are identical per rank; the entry is inert unless a
        subclass actually registers ``INDEX_KEY`` buffers via
        ``_extra_buffers_per_layer``. Model-specific managers may declare
        logical layouts without requiring the shared extractor to inspect
        private attributes or role names. MiniMax M3, for example, maps
        ordinary K/V to ``HND`` for its MSA backend and ``NHD`` for its
        Triton backend, while keeping index-key ``REPLICATED``.

        This declaration does not influence storage pooling: V2 storage
        coalesces buffers purely by ``(life_cycle, buffer size)``, so roles
        with different transfer semantics may share a pool slot when their
        per-block sizes coincide (e.g. MiniMax M3 at TP degrees where
        K == V == INDEX_KEY bytes per block). The disagg page-table builder
        splits each physical pool into one logical view per mapper kind, so
        transfer correctness never depends on the coalescing outcome.

        Pool memory is layout-agnostic; this declaration describes what the
        manager's paired attention backend actually writes. A static mapping
        is valid only for a fixed manager/backend pair. A manager whose backend
        selects the layout at runtime must derive the mapping from that
        backend's configuration.
        """
        return {Role.ALL: MapperKind.INDEXED, Role.INDEX_KEY: MapperKind.REPLICATED}

    def get_disagg_role_layouts(self) -> dict[DataRole, RoleLayout]:
        """Resharding geometry for roles whose mapper kind needs it.

        SECTIONED roles declare ``section_bytes``; INDEXED roles whose head
        count is not derivable from the attention topology declare
        ``bytes_per_head``. Attention K/V and replicated roles need none, so
        the base manager declares nothing. The page-table builder copies the
        layout onto the role's ``PoolView``.
        """
        return {}

    def get_disagg_ignored_roles(self) -> frozenset[DataRole]:
        """Return local-only buffer roles excluded from disaggregation.

        Specialized managers may register storage-only buffers to satisfy
        physical pool layout constraints. Such buffers remain part of local
        slot copies, but contain no model state that needs to be transferred
        between disaggregated workers.
        """
        return frozenset()

    def get_disagg_pool_view_partition(
        self, layer_id: LayerId, role: DataRole
    ) -> tuple[str, int] | None:
        """Keep different owners and KV-head counts in separate transfer views.

        Layers may share a physical pool when their buffers have equal byte
        sizes, even if their head counts differ within the same model.
        """
        layer_specs = getattr(self, "layer_specs", None)
        if layer_specs is None:
            # Virtual storage IDs may not index the model-layer head list.
            local_layer_id = int(layer_id)
            if hasattr(self, "_layer_attn_to_layer_id") or not (
                0 <= local_layer_id < len(self.num_kv_heads_per_layer)
            ):
                return None
            return KVCacheLayerOwner.TARGET.value, self.num_kv_heads_per_layer[local_layer_id]
        layer = layer_specs[int(layer_id)]
        return layer.owner.value, layer.num_kv_heads

    def get_request_state_slot(self, request_id: int, layer_group_id: int) -> int | None:
        """Return the active SSM state slot index for a request in a V2 layer group.

        Args:
            request_id: Request identifier in ``kv_cache_map``.
            layer_group_id: Index into ``self._layer_ids_by_group`` identifying the
                V2 life-cycle layer group.

        Returns:
            The non-negative SSM base block index for the request in that layer group,
            or ``None`` if the request is unknown or suspended, ``layer_group_id`` is out
            of range, or the layer group carries no SSM state slot.
        """
        target_group = int(layer_group_id)
        kv_cache = self.kv_cache_map.get(request_id)
        if kv_cache is None or not kv_cache.is_active:
            return None
        if not 0 <= target_group < len(self._layer_ids_by_group):
            return None
        slot = kv_cache.get_ssm_block_base_index(target_group)
        return int(slot) if slot >= 0 else None

    def get_layer_cache_spec(self, global_layer_id: int) -> KVCacheLayerSpec:
        """Return an explicitly supplied rank-local layer specification."""
        if self.layer_specs is None and not self._appended_draft_layer_specs:
            raise RuntimeError("this manager was not constructed with explicit layer specs")
        try:
            local_layer_id = self.layer_offsets[global_layer_id]
        except KeyError as error:
            raise KeyError(f"global layer {global_layer_id} is not local to this rank") from error
        layer = self._explicit_layer_spec(local_layer_id)
        if layer is None:
            raise RuntimeError(f"global layer {global_layer_id} has no explicit layer spec")
        return layer

    def get_layer_owner(self, global_layer_id: int) -> KVCacheLayerOwner:
        if self.layer_specs is not None:
            return self.get_layer_cache_spec(global_layer_id).owner
        local_layer_id = self.layer_offsets.get(global_layer_id)
        if local_layer_id in self._appended_draft_layer_specs:
            return KVCacheLayerOwner.DRAFT
        if global_layer_id in self._legacy_draft_layer_ids:
            return KVCacheLayerOwner.DRAFT
        if local_layer_id is None:
            raise KeyError(f"global layer {global_layer_id} is not local to this rank")
        return KVCacheLayerOwner.TARGET

    def get_layer_dtype(self, global_layer_id: int) -> DataType:
        if self.layer_specs is None:
            local_layer_id = self.layer_offsets.get(global_layer_id)
            if local_layer_id is None:
                raise KeyError(f"global layer {global_layer_id} is not local to this rank")
            appended = self._appended_draft_layer_specs.get(local_layer_id)
            return appended.dtype if appended is not None else self.dtype
        return self.get_layer_cache_spec(global_layer_id).dtype

    def get_layer_buffer_roles(self, global_layer_id: int) -> tuple[DataRole, ...]:
        if global_layer_id not in self.layer_offsets:
            raise KeyError(f"global layer {global_layer_id} is not local to this rank")
        return self._get_layer_roles_by_local_id(self.layer_offsets[global_layer_id])

    def get_layer_kv_factor(self, global_layer_id: int) -> int:
        if global_layer_id not in self.layer_offsets:
            raise KeyError(f"global layer {global_layer_id} is not local to this rank")
        return self._get_layer_kv_factor_by_local_id(self.layer_offsets[global_layer_id])

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        return tuple(
            layer_id
            for layer_id in self.pp_layers
            if self.get_layer_owner(layer_id) is KVCacheLayerOwner.TARGET
        )

    @property
    def draft_layer_ids(self) -> tuple[int, ...]:
        return tuple(
            layer_id
            for layer_id in self.pp_layers
            if self.get_layer_owner(layer_id) is KVCacheLayerOwner.DRAFT
        )

    def get_draft_kv_cache_view(self) -> Optional["KVCacheManagerV2"]:
        """Return this manager when explicit draft layers share its request timeline."""
        if self._appended_draft_layer_specs:
            return self
        if self.layer_specs is None or not self.draft_layer_ids:
            return None
        return self

    @property
    def draft_prompt_lookahead(self) -> int:
        """Prompt tokens the configured draft reads ahead, before reuse-backoff opt-outs."""
        return self._draft_prompt_lookahead

    @property
    def uses_device_page_table(self) -> bool:
        """Whether attention page tables are materialized through device staging."""
        return self._page_table_materializer.uses_device_staging

    @property
    def blocks_in_primary_pool(self) -> int:
        """
        Get the number of blocks in the primary pool.
        """
        return self.impl.get_page_index_upper_bound(0, Role.KEY)

    def wait_allocation_fences(
        self, request_ids: Iterable[int], *, wait_kind: Literal["result", "background"] = "result"
    ) -> None:
        """Block until the pages given to these requests are free of earlier GPU work.

        For writers no CUDA stream orders, such as the NIC. Caches the connector
        may write into are allocated on a side stream until their batch is
        reported, so waiting for them skips the execution stream. Any other
        request waits for the execution stream.

        Args:
            request_ids: Requests whose pages are about to be written.
            wait_kind: The host-completion kind of the wait: "result" on the
                executor's synchronous loads, "background" on a connector's
                load thread.
        """
        if self._fresh_page_fill is not None:
            # The diagnostic fill writes fresh pages on the stream, after the
            # allocation, and only the stream orders the NIC behind it.
            self._stream.synchronize()
            return
        events = []
        for request_id in request_ids:
            ready = self._allocation_ready.get(request_id)
            if ready is not None:
                events.append(ready[wait_kind])
            elif request_id in self.kv_cache_map:
                synchronize_stream(self._stream, wait_kind)
                return
        for ready in events:
            ready.synchronize()

    def _cache_stream(self, request_id: int) -> int:
        """The stream a request's cache is resumed on before its batch is reported."""
        if request_id in self._on_allocation_stream:
            return self._allocation_stream.cuda_stream
        return self._stream.cuda_stream

    def _place_on_allocation_stream(self, req: LlmRequest, kv_cache: _KVCache | None) -> None:
        """Allocate a connector-served context cache on the side stream.

        An active cache stays where it is, since moving it would make the side
        stream wait for the execution stream.
        """
        if kv_cache is not None and kv_cache.is_active:
            return
        if not self._connector_may_serve(req) or req.py_connector_allocation_reported:
            return
        if self._allocation_stream is None:
            self._allocation_stream = torch.cuda.Stream(device=self._stream.device)
        self._on_allocation_stream.add(req.py_request_id)

    def _adopt_allocation_stream(self, scheduled_batch: ScheduledRequests) -> None:
        """Move the batch's caches from the side stream to the execution stream.

        Setting an active cache's stream makes the new stream wait for the old
        one, so the forward pass stays ordered behind the allocation.
        """
        adopted = [
            req.py_request_id
            for req in scheduled_batch.context_requests
            if req.py_request_id in self._on_allocation_stream
        ]
        if not adopted:
            return
        # Loads wait for this point (wait_allocation_fences) while the allocation stream may still
        # wait on a forward in flight: the executor's own loads in a result wait, as the fallback's
        # stream wait is, and a connector's load thread in a background wait. Each waiting thread
        # sleeps or spins on the event as it decides, so one event serves both unless the mode
        # blocks the two kinds differently; then the background waits get their own event, recorded
        # at the same point.
        result = host_completion_event("result")
        result.record(self._allocation_stream)
        background = result
        if host_completion_policy()["background"] != host_completion_policy()["result"]:
            background = host_completion_event("background")
            background.record(self._allocation_stream)
        ready = {"result": result, "background": background}
        for request_id in adopted:
            self._on_allocation_stream.discard(request_id)
            self._allocation_ready[request_id] = ready
            kv_cache = self.kv_cache_map.get(request_id)
            if kv_cache is not None:
                kv_cache.cuda_stream = self._stream.cuda_stream

    def is_attention_layer(self, layer_idx: int) -> bool:
        """Return whether ``layer_idx`` uses attention KV cache storage."""
        layer_offset = self.layer_offsets[layer_idx]
        return isinstance(
            self.kv_cache_manager_py_config.layers[layer_offset], AttentionLayerConfig
        )

    def has_buffer(self, local_layer_idx: int, role: DataRole) -> bool:
        """Whether the local layer physically owns a buffer with this role."""
        return (int(local_layer_idx), role) in self._buffer_roles

    def get_buffers(
        self,
        layer_idx: int,
        kv_layout: str = "NHD",
        *,
        mixed_precision_pool: Literal["low", "high"] = "low",
    ) -> Optional[torch.Tensor]:
        """Return a zero-copy KV view; its slot dimension may be strided.

        None for a layer that owns no KEY buffer.
        """
        layer_offset = self.layer_offsets[layer_idx]
        if not self.has_buffer(layer_offset, Role.KEY):
            return None
        if layer_offset in self.mixed_precision_high_layers:
            return self._get_mixed_precision_buffers(layer_offset, kv_layout, mixed_precision_pool)
        addr_key = self.impl.get_mem_pool_base_address(layer_offset, Role.KEY, PageIndexMode.SHARED)
        layer_kv_factor = self._get_layer_kv_factor_by_local_id(layer_offset)
        if layer_kv_factor == 2:
            addr_value = self.impl.get_mem_pool_base_address(
                layer_offset, Role.VALUE, PageIndexMode.SHARED
            )
            page_size_key = self.impl.get_page_stride(layer_offset, Role.KEY)
            page_size_value = self.impl.get_page_stride(layer_offset, Role.VALUE)

            assert addr_key + page_size_value == addr_value and page_size_key == page_size_value

        assert kv_layout in ["NHD", "HND"], f"Unsupported kv_layout: {kv_layout}"

        element_per_container = 1
        dtype = self._get_layer_dtype_by_local_id(layer_offset)
        if dtype == DataType.NVFP4:
            element_per_container = 2
            dtype = torch.int8

        layer_head_dim = self.head_dim_per_layer[layer_offset]
        # A draft head can retain every token while the target stores one page per rank.
        plane_tokens = self.tokens_per_block
        if layer_offset in self.independent_draft_layer_ids:
            plane_tokens = self._ledger_tokens_per_block
        if kv_layout == "NHD":
            shape = [
                self.impl.get_page_index_upper_bound(layer_offset, Role.KEY) // layer_kv_factor,
                layer_kv_factor,
                plane_tokens,
                self.num_kv_heads_per_layer[layer_offset],
                layer_head_dim // element_per_container,
            ]
        else:
            shape = [
                self.impl.get_page_index_upper_bound(layer_offset, Role.KEY) // layer_kv_factor,
                layer_kv_factor,
                self.num_kv_heads_per_layer[layer_offset],
                plane_tokens,
                layer_head_dim // element_per_container,
            ]

        wrapper = TensorWrapper(addr_key, dtype, shape)
        scale = self.get_layer_page_index_scale(layer_idx)
        view_stride = self._get_cache_view_page_stride(scale, layer_kv_factor)
        if view_stride != layer_kv_factor:
            # A slot containing, for example, three buffers cannot be indexed
            # as contiguous K/V pairs. Expose only this layer's buffers with
            # the physical slot stride, indexed by raw slot IDs.
            converter = self.impl.get_page_index_converter(layer_offset, Role.KEY)
            page_upper = self.impl.get_page_index_upper_bound(layer_offset, Role.KEY)
            shape[0] = exact_div(page_upper + int(converter.layer_offset), scale)
            element_size = torch.empty(0, dtype=wrapper.dtype).element_size()
            page_elements = exact_div(
                self.impl.get_page_stride(layer_offset, Role.KEY), element_size
            )
            wrapper.shape = shape
            wrapper.strides = [
                view_stride * page_elements,
                page_elements,
                *[math.prod(shape[i + 1 :]) for i in range(2, len(shape))],
            ]
        return convert_to_torch_tensor(wrapper)

    def get_index_k_buffer(
        self,
        layer_idx: int,
        *,
        num_heads: int = 1,
        head_dim: int,
        dtype: Union[torch.dtype, "DataType", str] = torch.bfloat16,
        kv_layout: str = "NHD",
    ) -> Optional[torch.Tensor]:
        """Return a torch view over the V2-managed paged ``Role.INDEX_KEY``
        buffer for ``layer_idx``, or ``None`` when the layer has no
        INDEX_KEY buffer registered (e.g. dense layers in a sparse model,
        or non-local layers on the current PP rank).

        For ``kv_layout="NHD"``, the view has shape ``[num_pages,
        tokens_per_block, num_heads, head_dim]``. For ``kv_layout="HND"``,
        it has shape ``[num_pages, num_heads, tokens_per_block, head_dim]``.
        Sparse modeling code decomposes the per-token slot id used by the
        main paged K/V cache into ``(page, within_page)`` and indexes the
        token axis selected by ``kv_layout``.

        Because :class:`BufferConfig` only carries an opaque byte ``size``
        per block, the dtype and head shape are caller-side contracts.
        The caller must pass the same ``num_heads``, ``head_dim``, and
        ``dtype`` it used to compute the registered
        ``size = num_heads * head_dim * dtype_bytes * tokens_per_block``
        in ``_extra_buffers_per_layer``. The accessor validates
        ``num_heads * head_dim * dtype_bytes * tokens_per_block ==
        page_stride`` so a wiring mismatch fails loudly instead of
        returning a view with silently wrong stride.

        Follows the same ``TensorWrapper`` / ``convert_to_torch_tensor``
        pattern as :meth:`get_buffers`. The returned tensor is a
        zero-copy view over V2-managed pool memory and stays valid for
        the lifetime of the cache manager — writes through the view
        propagate to the pool, and successive calls return views over
        the same backing storage.
        """
        if kv_layout not in ("NHD", "HND"):
            raise ValueError(f"Unsupported kv_layout: {kv_layout}")
        if layer_idx not in self.layer_offsets:
            return None
        layer_offset = self.layer_offsets[layer_idx]
        try:
            addr = self.impl.get_mem_pool_base_address(layer_offset, Role.INDEX_KEY)
        except (KeyError, IndexError):
            # INDEX_KEY not registered for this layer (default V2 manager
            # registers only K/V/scale; sparse subclasses register
            # INDEX_KEY only on sparse layers via
            # ``_extra_buffers_per_layer``).
            #
            # The python backend raises ``KeyError`` from the missing dict
            # lookup; the C++ backend's ``getBufferAttr`` throws
            # ``std::out_of_range`` for an unknown buffer id, which nanobind
            # maps to ``IndexError``. Catch both so the "role not registered
            # -> None" contract holds on either backend.
            return None
        # INDEX_KEY is registered; the remaining lookups must succeed. Keep them
        # outside the try so genuine failures surface instead of returning None.
        page_stride = self.impl.get_page_stride(layer_offset, Role.INDEX_KEY)
        page_upper = self.impl.get_page_index_upper_bound(layer_offset, Role.INDEX_KEY)
        converter = self.impl.get_page_index_converter(layer_offset, Role.INDEX_KEY)

        if isinstance(dtype, DataType):
            torch_dtype = binding_to_torch_dtype(dtype)
        elif isinstance(dtype, str):
            torch_dtype = str_dtype_to_torch(dtype)
        else:
            torch_dtype = dtype

        elem_bytes = torch.tensor([], dtype=torch_dtype).element_size()
        expected_stride = num_heads * head_dim * elem_bytes * self.tokens_per_block
        assert page_stride == expected_stride, (
            f"INDEX_KEY page stride mismatch for layer {layer_idx}: "
            f"V2 reports page_stride={page_stride}, but the caller "
            f"supplied num_heads={num_heads} * head_dim={head_dim} * "
            f"elem_bytes={elem_bytes} * tokens_per_block="
            f"{self.tokens_per_block} = {expected_stride}. Re-check "
            f"the BufferConfig.size used to register Role.INDEX_KEY "
            f"in _extra_buffers_per_layer."
        )

        # Multi-layer coalescing: when INDEX_KEY shares the V2 storage
        # pool with K/V (production MiniMax-M3 at TP=8 makes K, V, and
        # INDEX_KEY all 256 bytes/token so V2 coalesces them by
        # ``(life_cycle_id, single_buffer_size)``), ``page_upper`` is
        # not the per-layer page count — it is the max page index from
        # this buffer's base in the coalesced pool. Decompose it into
        # ``num_slots = (page_upper + layer_offset_pages) // scale`` so
        # the per-layer view has the right shape. ``scale`` here is the
        # buffers-per-slot count; for a non-coalesced INDEX_KEY pool it
        # equals 1 and ``num_slots == page_upper``, matching the legacy
        # ``shape[0] == page_upper`` behavior.
        scale = int(converter.scale)
        layer_offset_pages = int(converter.layer_offset)
        num_slots_total = page_upper + layer_offset_pages
        assert num_slots_total % scale == 0, (
            f"V2 storage inconsistency for INDEX_KEY of layer "
            f"{layer_idx}: page_upper + layer_offset_pages = "
            f"{num_slots_total} is not divisible by scale = {scale}."
        )
        num_slots = num_slots_total // scale
        if kv_layout == "NHD":
            page_shape = [self.tokens_per_block, num_heads, head_dim]
        else:
            page_shape = [num_heads, self.tokens_per_block, head_dim]

        if scale == 1:
            # Non-coalesced INDEX_KEY pool: the per-buffer stride is
            # the entire page, so either layout is a contiguous view.
            shape = [page_upper, *page_shape]
            return convert_to_torch_tensor(TensorWrapper(addr, torch_dtype, shape))

        # Coalesced pool: include the buffers-per-slot dimension, then
        # slice ``[:, 0]`` to extract this layer's INDEX_KEY data while
        # preserving dim-0 stride = ``scale * page_stride`` bytes.
        full_slot_shape = [num_slots, scale, *page_shape]
        full_view = convert_to_torch_tensor(TensorWrapper(addr, torch_dtype, full_slot_shape))
        return full_view[:, 0]

    @property
    def fork_join_attn(self) -> bool:
        """Whether attention runs as a per-locality-domain fork-join."""
        return self._fork_join_attn

    @property
    def num_locality_domains(self) -> int:
        """Number of locality domains. Returns 1 for non-localized configurations."""
        # Test stand-ins build the manager without an impl, and a Mock impl answers
        # every attribute; read anything that is not an int as non-localized.
        value = getattr(getattr(self, "impl", None), "num_locality_domains", 1)
        return value if isinstance(value, int) else 1

    def pick_locality_domain(
        self,
        input_tokens: Sequence[int] | None = None,
        lora_task_id: int | None = None,
        cache_salt: str | None = None,
    ) -> int | None:
        """Locality domain placement for a newly-created request.

        A request goes to the domain holding most of its cached prefix's GPU
        pages when that match covers at least one block and the domain is not
        already carrying clearly more requests, live or placed, than the others.
        Prefixes are reused from any domain, so following one buys only locality
        and the allowed imbalance is small. Otherwise placement is round-robin
        over arrival order rather than by request id: ids that advance in even
        steps (a parent and its child per request, or round-robin disagg ids)
        would pin every request to one domain.
        """
        if self.num_locality_domains <= 1:
            return None
        if input_tokens is not None and self.enable_block_reuse:
            matches = self._prefix_match_per_domain(input_tokens, lora_task_id, cache_salt)
            best = max(range(self.num_locality_domains), key=matches.__getitem__)
            load = [
                live + pending
                for live, pending in zip(self._locality_domain_load, self._locality_domain_pending)
            ]
            if matches[best] >= self.tokens_per_block and load[best] - min(load) <= max(
                8, sum(load) // 16
            ):
                self._locality_domain_pending[best] += 1
                return best
        locality_domain_id = self._next_locality_domain
        self._next_locality_domain = (locality_domain_id + 1) % self.num_locality_domains
        self._locality_domain_pending[locality_domain_id] += 1
        return locality_domain_id

    def get_locality_domain(self, request_id: int) -> int:
        """Return the locality domain index assigned to an allocated request."""
        if self.num_locality_domains <= 1:
            return 0
        kv_cache = self.kv_cache_map.get(request_id)
        assert kv_cache is not None, (
            f"get_locality_domain: request {request_id} has no allocated KV cache "
            f"(num_locality_domains={self.num_locality_domains}, "
            f"kv_cache_map size={len(self.kv_cache_map)})"
        )
        locality_domain_id = getattr(kv_cache, "locality_domain_id", None)
        assert locality_domain_id is not None, (
            f"get_locality_domain: request {request_id} has no concrete locality_domain_id "
            f"(num_locality_domains={self.num_locality_domains}, "
            f"kv_cache_map size={len(self.kv_cache_map)})"
        )
        return locality_domain_id

    def _request_locality_domain_id(self, req: LlmRequest) -> int | None:
        """Return the request-owned locality domain id after validating the invariant."""
        locality_domain_id = getattr(req, "py_locality_domain_id", None)
        # The target manager places the request, and a separate draft manager can
        # resolve a different domain count on its own slot sizes and quota. The
        # draft sub-forward then runs unpartitioned, so the draft only needs a
        # valid, stable id of its own.
        # TODO: resolve one domain count for the target and draft managers at
        # initialization, then drop the is_draft cases here.
        if self.num_locality_domains <= 1:
            assert locality_domain_id is None or locality_domain_id == 0 or self.is_draft, (
                "Non-localized requests must not use a nonzero locality_domain_id"
            )
            return None
        if locality_domain_id is None and self.is_draft:
            locality_domain_id = req.py_request_id % self.num_locality_domains
        assert locality_domain_id is not None, (
            f"Request {req.py_request_id} must carry py_locality_domain_id "
            "before localized KV-cache placement"
        )
        assert 0 <= locality_domain_id < self.num_locality_domains, (
            f"locality_domain_id must be in [0, {self.num_locality_domains}), "
            f"got {locality_domain_id}"
        )
        return locality_domain_id

    def get_num_available_tokens(
        self, *, token_num_upper_bound: int, batch_size: int = 1, max_num_draft_tokens: int = 0
    ) -> int:
        """Clamp ``token_num_upper_bound`` to the allocatable token capacity.

        Unit note: under helix the backend runs on the ledger
        ``tokens_per_block``, so the returned capacity (like
        ``token_num_upper_bound`` and ``max_seq_len``) is in GLOBAL ledger
        tokens - the coordinate request lengths are expressed in. Callers
        that additionally bound the result by per-forward budgets (e.g.
        ``max_num_tokens``) stay consistent because a helix context forward
        replicates all tokens on every rank, so both bounds constrain the
        same request-length variable.
        """
        extra_tokens = self._kv_alloc_extra_tokens + max_num_draft_tokens
        # Token num upper bound is the maximum number of tokens that can be allocated in the kv cache manager.
        # We need to add extra tokens to the token num upper bound to account for the extra tokens.
        clamped = (
            self.impl.clamp_max_seq_len_for_mem(batch_size, token_num_upper_bound + extra_tokens)
            - extra_tokens
        )
        # clamp_max_seq_len_for_mem considers all tiers (GPU + host).  When
        # max_tokens is explicitly set, cap by GPU-only capacity so callers
        # (e.g. CUDA graph warmup) don't exceed the GPU pool.
        if self._gpu_max_tokens is not None:
            clamped = min(clamped, self._gpu_max_tokens - extra_tokens)
        scope = getattr(self, "_fhr_keep_cache_scope", None)
        if isinstance(scope, _ForwardHotReloadKeepCacheScope) and scope.armed:
            # Hot reload keeping the prefix cache: size remaining long warmup rows
            # to truly free slots first so add_longest_dummy_requests cannot sweep
            # cached prefixes. When short/long decode graph families are split,
            # allow only the bounded cold-LRU floor needed for the single longest
            # row to cross short_long_seq_len_threshold (or record the family as
            # skipped if even the rank-agreed reclaimable budget cannot fit it).
            open_dummies = len(set(getattr(self, "kv_cache_map", ())) - _RESERVED_REQUEST_IDS)
            remaining_reqs = max(int(batch_size) - open_dummies, 1)
            beam_width = max(int(getattr(self, "max_beam_width", 1) or 1), 1)
            # Reserve beam_width tail blocks per remaining row so beam_width > 1
            # stays within scope.admit()'s prompt_blocks + tail_blocks * beam_width bound.
            free_blocks = scope.available_free_blocks() // remaining_reqs - beam_width
            min_tokens = max(1 + max_num_draft_tokens, beam_width)
            target_tokens = max(free_blocks * self.tokens_per_block - extra_tokens, min_tokens)
            if (
                scope.long_seq_min_tokens > 0
                and token_num_upper_bound >= scope.long_seq_min_tokens
                and target_tokens < scope.long_seq_min_tokens
            ):
                long_cap = scope.long_seq_min_tokens + extra_tokens
                prompt_blocks = max(long_cap - 1, 0) // self.tokens_per_block
                tail_tokens = long_cap - prompt_blocks * self.tokens_per_block
                tail_blocks = (
                    (tail_tokens + self.tokens_per_block - 1) // self.tokens_per_block
                ) * beam_width
                long_row_blocks = prompt_blocks + tail_blocks
                if scope.available_blocks() >= long_row_blocks:
                    target_tokens = scope.long_seq_min_tokens
                else:
                    scope.skipped_long_graph_family = True
            clamped = min(clamped, target_tokens)
        return clamped

    def _gpu_slots_per_block(self) -> dict[int, int]:
        """Count independently allocated lifecycle slots in each GPU pool."""
        counts: dict[int, int] = defaultdict(int)
        for pool_id in self.impl.get_life_cycle_pool_group_indices(GPU_LEVEL):
            counts[int(pool_id)] += 1
        return dict(counts)

    def get_num_free_blocks(self) -> int:
        """Estimate warmup block capacity under the active hot-reload keep-cache budget."""
        blocks = self._get_num_free_blocks_unclamped()
        scope = getattr(self, "_fhr_keep_cache_scope", None)
        if isinstance(scope, _ForwardHotReloadKeepCacheScope) and scope.armed:
            blocks = min(blocks, scope.available_blocks())
        return blocks

    def _get_num_free_blocks_unclamped(self) -> int:
        """Estimate warmup block capacity when only permanent reservations remain.

        Explicit specs count independent one-block sequences across all required
        GPU pools. Longer sequences and resume limits are checked during allocation.
        """
        reserved = set(self.kv_cache_map) & _RESERVED_REQUEST_IDS
        assert not set(self.kv_cache_map) - reserved, (
            "get_num_free_blocks is only used when the kv cache manager is empty"
        )
        if self.layer_specs is not None:
            # Each lifecycle needs one slot per block. Coalesced layers share a
            # lifecycle, while separate lifecycles can compete for the same pool.
            slots_per_block = self._gpu_slots_per_block()

            # Available slots already exclude the guard's permanent reservation.
            stats = self._get_storage_statistics(GPU_LEVEL)
            return min(
                (
                    int(stats[pool_id].available) // slot_count
                    for pool_id, slot_count in slots_per_block.items()
                ),
                default=0,
            )

        # Legacy managers estimate primary-pool capacity from page indices.
        max_num_pages = max(
            [
                self.impl.get_page_index_upper_bound(layer_id, Role.KEY)
                for layer_id in typed_range(LayerId(self.num_local_layers))
                if self.has_buffer(layer_id, Role.KEY)
            ]
        )
        # Subtract the pages the reserved sequences hold, not the count of
        # sequences: the two only coincide while every reservation is a single
        # page (the guard is today). Summing ``num_blocks`` keeps this a page
        # count if a reservation ever spans more than one.
        reserved_pages = sum(int(self.kv_cache_map[req_id].num_blocks) for req_id in reserved)
        return max_num_pages // self.kv_factor - reserved_pages

    def commit_scheduled_kv_cache_stats(self, scheduled_batch: ScheduledRequests) -> None:
        if self.is_draft or (not self.enable_stats and not self._request_stats_enabled_ids):
            return
        dirty_req_ids = self.impl.get_dirty_stats_kv_cache_ids()
        for req in scheduled_batch.all_requests():
            if req.py_request_id in dirty_req_ids:
                kv_cache = self.kv_cache_map.get(req.py_request_id)
                if kv_cache is None:
                    continue
                request_stats = kv_cache.commit_pending_stats()
                if (
                    (self.enable_stats or req.return_perf_metrics)
                    and not req.is_dummy
                    and not request_stats.empty
                ):
                    req.update_kv_cache_perf_metrics(
                        request_stats.alloc_total_blocks,
                        request_stats.alloc_new_blocks,
                        request_stats.reused_blocks,
                        request_stats.missed_blocks,
                    )

    # ---- Scheduling API (called by KVCacheV2Scheduler) ----

    def is_request_active(self, request_id: int) -> bool:
        """Return True if *request_id* has a live, non-suspended KV cache."""
        kv_cache = self.kv_cache_map.get(request_id)
        return kv_cache is not None and kv_cache.is_active

    def _effective_draft_len(self, req: LlmRequest) -> int:
        """Draft token length to use for next-step KV capacity calculation.

        During the context-to-generation transition, ``py_draft_tokens`` is
        still empty when the scheduler asks for capacity. Prefer transferred
        context draft tokens; if there are none, reserve the generation
        worker's configured draft capacity before its first forward pass.
        """
        draft_len = get_draft_token_length(req)
        if (
            draft_len == 0
            and req.is_disagg_generation_transmission_complete
            and req.context_phase_params is not None
        ):
            ctx_draft_tokens = req.context_phase_params.draft_tokens
            if ctx_draft_tokens is not None:
                draft_len = len(ctx_draft_tokens)
            if not self.is_draft and not req.py_disable_speculative_decoding:
                # The GEN pads a CTX draft shorter than its own width (no draft,
                # or a CTX with a smaller max_draft_len) up to
                # max_total_draft_tokens, so reserve for the padded width.
                draft_len = max(draft_len, self.max_total_draft_tokens)
        return draft_len

    def _helix_local_len(self, global_len: int) -> int:
        """Tokens of the first ``global_len`` owned by this CP rank
        (continuation round-robin: page b lives on rank b %% cp).

        The rule itself lives in ``_torch.utils.helix_local_len`` so the host
        packing in model_engine and the tensor form in the attention metadata
        cannot drift from it.
        """
        return helix_local_len(
            global_len, self.tokens_per_block, self._helix_cp_size, self._helix_cp_rank
        )

    def _set_helix_rank_fields(self, req: LlmRequest) -> None:
        """Derive the per-rank helix fields from the global position.

        The decode-step index is manager-owned (committed in
        ``try_allocate_generation`` on successful resize) rather than derived
        from ``py_decoding_iter``: the sampler advances that counter after
        scheduling under the overlap loop, so a schedule-time read is one
        step behind and would repeat the first decode position, overwriting
        the first generated token's KV.

        The counter advances by one per successful allocation, so ``pos`` is
        exact only while each iteration commits exactly one token. Under
        speculation an iteration can commit ``1 + accepted`` tokens and this
        estimate falls behind, taking ``py_helix_is_inactive_rank`` and
        ``seqlen_this_rank_cp`` with it. That is tolerable today only because
        the speculative path never reads these fields: ``_helix_pack_extend``
        in model_engine rebuilds the global position from
        ``total_input_len_cp`` plus the rank-invariant generated count. A
        request that falls back to the plain generation loop mid-run (a step
        that yields no draft tokens) would read a stale value -- advancing the
        counter by the committed token count is the fix, and needs the
        acceptance count to be available at schedule time.
        """
        step = req.py_helix_decode_group_index + 1
        pos = req.total_input_len_cp + step - 1
        owner = (pos // self.tokens_per_block) % self._helix_cp_size
        active = owner == self._helix_cp_rank
        req.py_helix_is_inactive_rank = not active
        # Convention shared with model_engine: the active rank's seqlen
        # includes the in-flight token (past_seen = seqlen - 1 there).
        req.seqlen_this_rank_cp = self._helix_local_len(pos) + (1 if active else 0)

    def _required_gen_capacity(self, req: LlmRequest, current_capacity: int) -> int:
        """Compute generation KV cache capacity for a request.

        Grows *current_capacity* by 1 + draft tokens.
        """
        return current_capacity + BASE_GENERATION_TOKEN_COUNT + self._generation_draft_slots(req)

    def _generation_draft_slots(self, req: LlmRequest) -> int:
        """Physical draft width reserved for one iteration. Dynamic-tree draft pools
        reserve wider than target pools; each reclaims its own in ``update_resources``.
        """
        slots = self._effective_draft_len(req)
        if self.is_draft:
            slots = max(slots, self._kv_reserve_draft_tokens)
        return slots

    def _get_swa_life_cycles(self) -> list[tuple[int, int]]:
        """Unique ``(window_size, num_sink_blocks)`` pairs for all SWA layer groups."""
        if self._swa_life_cycles_cached is None:
            seen: set[tuple[int, int]] = set()
            result: list[tuple[int, int]] = []
            for lc in self._life_cycle_by_layer_group():
                if lc.window_size is not None:
                    key = (int(lc.window_size), int(lc.num_sink_blocks))
                    if key not in seen:
                        seen.add(key)
                        result.append(key)
            self._swa_life_cycles_cached = result
        return self._swa_life_cycles_cached

    def _next_swa_stale_history(self, history_length: int) -> int:
        """Exact next ``history_length`` at which any SWA life cycle's stale range advances.

        Mirrors native ``AttnLifeCycle::getStaleRange``: a block transitions from live
        to stale when ``(history + 1 - window) // tokens_per_block`` increments past
        ``num_sink_blocks``, i.e. at ``history == window - 1 + k * tokens_per_block``.
        """
        swa_lcs = self._get_swa_life_cycles()
        if not swa_lcs:
            return sys.maxsize
        tpb = self.tokens_per_block
        return min(
            max(
                w - 1 + ((history_length + 1 - w) // tpb + 1) * tpb,
                w - 1 + (sink_blocks + 1) * tpb,
            )
            for w, sink_blocks in swa_lcs
        )

    def _round_up_lazy_cap(self, logical_cap: int) -> int:
        target = pad_up(logical_cap, self.tokens_per_block)
        max_cap = (
            self._lazy_max_cap
            if self._lazy_max_cap is not None
            else self.max_seq_len + self._kv_alloc_extra_tokens
        )
        if target > max_cap:
            return max_cap if logical_cap <= max_cap else logical_cap
        return target

    def _can_defer_decode_resize(self) -> bool:
        if self._defer_decode_resize_flag is None:
            ineligible_reason: Optional[str] = None
            if type(self) is not KVCacheManagerV2 and not self._supports_defer_decode_resize:
                ineligible_reason = f"subclass {type(self).__name__}"
            elif self.kv_cache_type not in (CacheTypeCpp.SELF, CacheTypeCpp.SELFKONLY):
                ineligible_reason = f"kv_cache_type={self.kv_cache_type}"
            elif self.is_draft:
                ineligible_reason = "is_draft=True"
            elif self.enable_block_reuse:
                ineligible_reason = "enable_block_reuse=True"
            elif self._sharing is not None:
                ineligible_reason = "kv cache sharing enabled"
            elif self.has_cache_tier_below_gpu:
                ineligible_reason = "cold cache tier enabled (set host_cache_size=0)"
            elif self.kv_compression_manages_history:
                ineligible_reason = "kv_compression_manages_history=True"
            elif self._has_cp_helix:
                ineligible_reason = "helix context parallelism enabled"
            elif getattr(self, "dkv", None) is not None:
                ineligible_reason = "DKV enabled"
            elif self._fresh_page_fill is not None:
                ineligible_reason = "TRTLLM_KV_FRESH_PAGE_FILL enabled"
            elif self.max_beam_width != 1:
                ineligible_reason = f"max_beam_width={self.max_beam_width}"
            elif self.tokens_per_block <= 1:
                ineligible_reason = f"tokens_per_block={self.tokens_per_block}"
            elif self.kv_connector_manager is not None:
                ineligible_reason = "kv_connector_manager enabled"
            elif self._sparse_kv_offload is not None:
                ineligible_reason = "sparse KV offload enabled"
            elif self._enable_kv_pool_rebalance:
                ineligible_reason = "enable_kv_pool_rebalance=True"
            elif self.enable_swa_scratch_reuse:
                ineligible_reason = "enable_swa_scratch_reuse=True"
            self._defer_decode_resize_flag = ineligible_reason is None
            if self.mapping.rank == 0:
                if self._defer_decode_resize_flag:
                    logger.info(
                        f"KV cache manager v2: automatic deferred decode resize enabled "
                        f"(swa_life_cycles={self._get_swa_life_cycles()}, tpb={self.tokens_per_block})"
                    )
                else:
                    logger.debug(
                        f"KV cache manager v2: automatic deferred decode resize disabled "
                        f"({ineligible_reason})"
                    )
        return self._defer_decode_resize_flag

    def _disagg_prealloc_ineligible_reason(self) -> Optional[str]:
        if self.is_draft:
            return "is_draft=True"
        if self.enable_block_reuse:
            return "enable_block_reuse=True"
        if getattr(self.mapping, "pp_size", 1) > 1:
            return f"pipeline parallelism enabled (pp_size={self.mapping.pp_size})"
        if self._has_cp_helix:
            return "helix context parallelism enabled"
        if getattr(self, "dkv", None) is not None:
            return "DKV enabled"
        if self._sparse_kv_offload is not None:
            return "sparse KV offload enabled"
        if getattr(self, "enable_swa_scratch_reuse", False):
            return "enable_swa_scratch_reuse=True"
        if self.kv_compression_manages_history:
            return "kv_compression_manages_history=True"
        if type(self).prepare_disagg_gen_init is not KVCacheManagerV2.prepare_disagg_gen_init:
            return f"{type(self).__name__} overrides prepare_disagg_gen_init"
        if (
            type(self)._prepare_disagg_gen_init_cache
            is not KVCacheManagerV2._prepare_disagg_gen_init_cache
        ):
            return f"{type(self).__name__} overrides _prepare_disagg_gen_init_cache"
        return None

    def _get_disagg_prealloc_tokens(self) -> int:
        return self._disagg_prealloc_tokens_cached

    def _clear_deferred_tracking(self, request_id: int) -> None:
        if (
            not self._logical_cap
            and not self._cpp_cap
            and not self._deferred_hist_len
            and not self._next_swa_sync_hist
            and not self._disagg_prealloc_credit
            and not self._disagg_prealloc_inflight_used
            and not self._prealloc_floor_cpp
        ):
            return
        self._logical_cap.pop(request_id, None)
        self._cpp_cap.pop(request_id, None)
        self._prealloc_floor_cpp.pop(request_id, None)
        self._deferred_hist_len.pop(request_id, None)
        self._next_swa_sync_hist.pop(request_id, None)
        self._disagg_prealloc_credit.pop(request_id, None)
        self._disagg_prealloc_inflight_used.pop(request_id, None)

    def _flush_deferred_state(self, request_id: int, kv_cache: Optional[_KVCache]) -> None:
        if (
            not self._logical_cap
            and not self._cpp_cap
            and not self._deferred_hist_len
            and not self._next_swa_sync_hist
            and not self._disagg_prealloc_credit
            and not self._disagg_prealloc_inflight_used
            and not self._prealloc_floor_cpp
        ):
            return
        lcap = self._logical_cap.pop(request_id, None)
        ccap = self._cpp_cap.pop(request_id, None)
        self._prealloc_floor_cpp.pop(request_id, None)
        hist = self._deferred_hist_len.pop(request_id, None)
        self._next_swa_sync_hist.pop(request_id, None)
        credit = self._disagg_prealloc_credit.pop(request_id, 0)
        self._disagg_prealloc_inflight_used.pop(request_id, None)
        if (lcap is None or lcap == ccap) and hist is None and credit <= 0:
            return
        if kv_cache is not None and kv_cache.is_active:
            pre_cap = kv_cache.capacity
            min_cap = hist if hist is not None else kv_cache.history_length
            new_cap: Optional[int] = None
            if lcap is not None and lcap != ccap:
                if lcap >= pre_cap or not getattr(kv_cache, "has_scratch_slots", False):
                    new_cap = max(min_cap, lcap)
            elif credit > 0 and not getattr(kv_cache, "has_scratch_slots", False):
                trimmed = max(min_cap, pre_cap - credit)
                if trimmed < pre_cap:
                    new_cap = trimmed
            if (new_cap is not None or hist is not None) and not kv_cache.resize(new_cap, hist):
                raise RuntimeError(
                    f"Failed to flush deferred KV cache state for request {request_id} "
                    f"(capacity={new_cap}, history_length={hist})"
                )
            if kv_cache.capacity < pre_cap:
                self._after_shrink(request_id, kv_cache)

    def _cache_locality_domain_id(self, kv_cache: _KVCache) -> Optional[int]:
        if getattr(self, "num_locality_domains", 1) <= 1:
            return None
        return getattr(kv_cache, "locality_domain_id", None)

    def _reclaim_request_disagg_prealloc(
        self,
        request_id: int,
        *,
        locality_domain_id: Optional[int] = None,
        attempted: Optional[set[int]] = None,
    ) -> bool:
        """Release unused optional disagg preallocation blocks from one active cache."""
        tpb = self.tokens_per_block
        if request_id in self._disagg_prealloc_credit:
            credit = self._disagg_prealloc_credit.get(request_id, 0)
            if credit <= 0:
                self._disagg_prealloc_credit.pop(request_id, None)
                return False
            other_cache = self.kv_cache_map.get(request_id)
            if (
                other_cache is None
                or not other_cache.is_active
                or getattr(other_cache, "batch_row", None) is not None
                or getattr(other_cache, "has_scratch_slots", False)
            ):
                return False
            if (
                locality_domain_id is not None
                and getattr(other_cache, "locality_domain_id", None) != locality_domain_id
            ):
                return False
            cur_cap = other_cache.capacity
            hist = other_cache.history_length
            trimmed = max(hist, cur_cap - credit)
            if attempted is not None:
                attempted.add(request_id)
            if ceil_div(trimmed, tpb) >= ceil_div(cur_cap, tpb):
                return False
            if not other_cache.resize(trimmed):
                return False
            reclaimed = cur_cap - other_cache.capacity
            rem = credit - reclaimed
            if rem > 0:
                self._disagg_prealloc_credit[request_id] = rem
            else:
                self._disagg_prealloc_credit.pop(request_id, None)
            self._after_shrink(request_id, other_cache)
            return True
        if request_id in self._prealloc_floor_cpp:
            other_cache = self.kv_cache_map.get(request_id)
            lcap = self._logical_cap.get(request_id)
            ccap = self._cpp_cap.get(request_id)
            if other_cache is None or lcap is None or ccap is None:
                self._prealloc_floor_cpp.pop(request_id, None)
                return False
            if (
                not other_cache.is_active
                or getattr(other_cache, "batch_row", None) is not None
                or getattr(other_cache, "has_scratch_slots", False)
            ):
                return False
            if (
                locality_domain_id is not None
                and getattr(other_cache, "locality_domain_id", None) != locality_domain_id
            ):
                return False
            hist = max(other_cache.history_length, self._deferred_hist_len.get(request_id, 0))
            needed_cpp = max(hist, self._round_up_lazy_cap(lcap))
            if attempted is not None:
                attempted.add(request_id)
            if ceil_div(needed_cpp, tpb) >= ceil_div(ccap, tpb):
                self._prealloc_floor_cpp.pop(request_id, None)
                return False
            if not other_cache.resize(needed_cpp):
                return False
            self._cpp_cap[request_id] = other_cache.capacity
            self._prealloc_floor_cpp.pop(request_id, None)
            self._after_shrink(request_id, other_cache)
            return True
        return False

    def _reclaim_one_disagg_prealloc(
        self,
        *,
        exclude_request_id: Optional[int],
        locality_domain_id: Optional[int],
        attempted: set[int],
    ) -> bool:
        """Release unused optional disagg preallocation blocks from the newest eligible cache."""
        if self._disagg_prealloc_credit:
            for other_id in reversed(list(self._disagg_prealloc_credit)):
                if other_id == exclude_request_id or other_id in attempted:
                    continue
                if KVCacheManagerV2._reclaim_request_disagg_prealloc(
                    self,
                    other_id,
                    locality_domain_id=locality_domain_id,
                    attempted=attempted,
                ):
                    return True
        if self._prealloc_floor_cpp:
            for other_id in reversed(list(self._prealloc_floor_cpp)):
                if other_id == exclude_request_id or other_id in attempted:
                    continue
                if KVCacheManagerV2._reclaim_request_disagg_prealloc(
                    self,
                    other_id,
                    locality_domain_id=locality_domain_id,
                    attempted=attempted,
                ):
                    return True
        return False

    def _has_reclaimable_disagg_prealloc(self) -> bool:
        credit = getattr(self, "_disagg_prealloc_credit", None)
        floor = getattr(self, "_prealloc_floor_cpp", None)
        return (isinstance(credit, dict) and bool(credit)) or (
            isinstance(floor, dict) and bool(floor)
        )

    def _retry_after_reclaiming_disagg_prealloc(
        self,
        op: Callable[[], bool],
        *,
        exclude_request_id: Optional[int] = None,
        locality_domain_id: Optional[int] = None,
    ) -> bool:
        """Retry ``op`` after flushing deferred closes and releasing optional prealloc blocks."""
        if not KVCacheManagerV2._has_reclaimable_disagg_prealloc(self):
            return False
        deferred_closes = getattr(self, "_deferred_closes", None)
        if isinstance(deferred_closes, deque) and deferred_closes:
            self.flush_deferred_closes()
            if op():
                return True
        attempted: set[int] = set()
        while KVCacheManagerV2._reclaim_one_disagg_prealloc(
            self,
            exclude_request_id=exclude_request_id,
            locality_domain_id=locality_domain_id,
            attempted=attempted,
        ):
            if op():
                return True
        return False

    def _resize_with_prealloc_reclaim(
        self,
        request_id: int,
        kv_cache: _KVCache,
        capacity: Optional[int],
        history_length: Optional[int] = None,
    ) -> bool:
        """Resize ``kv_cache``, reclaiming optional disagg preallocation blocks on failure."""
        ok = (
            kv_cache.resize(capacity, history_length)
            if history_length is not None
            else kv_cache.resize(capacity)
        )
        if ok:
            return True
        if not KVCacheManagerV2._has_reclaimable_disagg_prealloc(self):
            return False
        return KVCacheManagerV2._retry_after_reclaiming_disagg_prealloc(
            self,
            lambda: (
                kv_cache.resize(capacity, history_length)
                if history_length is not None
                else kv_cache.resize(capacity)
            ),
            exclude_request_id=request_id,
            locality_domain_id=KVCacheManagerV2._cache_locality_domain_id(self, kv_cache),
        )

    def _resume_with_prealloc_reclaim(
        self,
        request_id: int,
        kv_cache: _KVCache,
        stream: int,
        optional_reuse_groups=None,
        *,
        optional_reuse_endpoints=None,
    ) -> bool:
        """Resume ``kv_cache``, reclaiming optional disagg preallocation blocks on failure."""
        if optional_reuse_groups is None and optional_reuse_endpoints is None:
            if kv_cache.resume(stream):
                return True
            if not KVCacheManagerV2._has_reclaimable_disagg_prealloc(self):
                return False
            return KVCacheManagerV2._retry_after_reclaiming_disagg_prealloc(
                self,
                lambda: kv_cache.resume(stream),
                exclude_request_id=request_id,
            )
        if kv_cache.resume(
            stream,
            optional_reuse_groups=optional_reuse_groups,
            optional_reuse_endpoints=optional_reuse_endpoints,
        ):
            return True
        if not KVCacheManagerV2._has_reclaimable_disagg_prealloc(self):
            return False
        return KVCacheManagerV2._retry_after_reclaiming_disagg_prealloc(
            self,
            lambda: kv_cache.resume(
                stream,
                optional_reuse_groups=optional_reuse_groups,
                optional_reuse_endpoints=optional_reuse_endpoints,
            ),
            exclude_request_id=request_id,
        )

    def _resize_lazy_cap(self, request_id: int, kv_cache: _KVCache, target_cpp: int) -> bool:
        """Resize a lazy-tracked cache to ``target_cpp``, fusing any pending deferred history."""
        cur_cpp = self._cpp_cap[request_id]
        dh_val = self._deferred_hist_len.get(request_id)
        if dh_val is not None and dh_val <= cur_cpp:
            if kv_cache.resize(target_cpp, dh_val):
                self._deferred_hist_len.pop(request_id, None)
                self._next_swa_sync_hist[request_id] = self._next_swa_stale_history(dh_val)
            else:
                # Under tight GPU-only capacity, a fused resize keeps newly stale SWA pages
                # held in backupHolders while allocating. Release stale pages at current
                # capacity first (requires no new slot), record the history update, and retry.
                if not kv_cache.resize(None, dh_val):
                    return False
                self._deferred_hist_len.pop(request_id, None)
                self._next_swa_sync_hist[request_id] = self._next_swa_stale_history(dh_val)
                if not KVCacheManagerV2._resize_with_prealloc_reclaim(
                    self, request_id, kv_cache, target_cpp
                ):
                    return False
        elif not KVCacheManagerV2._resize_with_prealloc_reclaim(
            self, request_id, kv_cache, target_cpp
        ):
            return False
        self._cpp_cap[request_id] = target_cpp
        return True

    def _push_disagg_inflight(self, request_id: int, used: int) -> None:
        prev = self._disagg_prealloc_inflight_used.get(request_id)
        if prev is None:
            self._disagg_prealloc_inflight_used[request_id] = used
        elif isinstance(prev, list):
            prev.append(used)
        else:
            self._disagg_prealloc_inflight_used[request_id] = [prev, used]

    def _pop_disagg_inflight(self, request_id: int, *, fifo: bool) -> int:
        val = self._disagg_prealloc_inflight_used.get(request_id)
        if val is None:
            return 0
        if isinstance(val, list):
            used = val.pop(0) if fifo else val.pop()
            if not val:
                del self._disagg_prealloc_inflight_used[request_id]
            return used
        del self._disagg_prealloc_inflight_used[request_id]
        return val

    def _split_growth_by_credit(self, request_id: int, amount: int) -> tuple[int, int]:
        """Return ``(used_credit, remaining_growth)`` without mutating state yet."""
        credit = self._disagg_prealloc_credit.get(request_id, 0)
        used = min(credit, amount)
        return used, amount - used

    def _commit_disagg_credit_usage(self, request_id: int, used: int, *, append_step: bool) -> None:
        if used > 0:
            rem = self._disagg_prealloc_credit[request_id] - used
            if rem > 0:
                self._disagg_prealloc_credit[request_id] = rem
            else:
                self._disagg_prealloc_credit.pop(request_id, None)
        if append_step:
            if used > 0 or request_id in self._disagg_prealloc_inflight_used:
                self._push_disagg_inflight(request_id, used)
        elif used > 0:
            val = self._disagg_prealloc_inflight_used.get(request_id)
            if isinstance(val, list):
                val[-1] += used
            elif val is not None:
                self._disagg_prealloc_inflight_used[request_id] = val + used

    def _record_gen_draft_slots(self, request_id: int, draft_slots: int) -> None:
        self._allocated_draft_lens[request_id] = draft_slots
        self._inflight_draft_lens.setdefault(request_id, []).append(draft_slots)

    def try_allocate_generation(self, req: LlmRequest) -> bool:
        """Try to allocate KV cache capacity for a generation step (1 + draft tokens).

        Resumes from suspended state if needed, then grows capacity (consuming
        disaggregated preallocation credit or rounding to block boundaries when
        SWA lazy sync is active). Returns True on success, False if allocation failed.
        """
        request_id = req.py_request_id
        kv_cache = self.kv_cache_map.get(request_id)
        if kv_cache is None:
            return False

        if self._can_defer_decode_resize():
            draft_slots = self._generation_draft_slots(req)
            prev_logical = self._logical_cap.get(request_id)
            if prev_logical is not None:
                new_logical = prev_logical + 1 + draft_slots
                pre_cpp = self._cpp_cap[request_id]
                if new_logical > pre_cpp:
                    target_cpp = self._round_up_lazy_cap(new_logical)
                    if not self._resize_lazy_cap(request_id, kv_cache, target_cpp):
                        return False
                    self._log_window_crossing(req, kv_cache, pre_cpp, target_cpp, "generation")
                self._logical_cap[request_id] = new_logical
                self._record_gen_draft_slots(request_id, draft_slots)
                return True
            if kv_cache.batch_row is None:
                if not kv_cache.is_active:
                    if not KVCacheManagerV2._resume_with_prealloc_reclaim(
                        self, request_id, kv_cache, self._stream.cuda_stream
                    ):
                        return False
                    self._restore_page_index_bufs(request_id, kv_cache)
                pre_capacity = kv_cache.capacity
                credit = self._disagg_prealloc_credit.pop(request_id, 0)
                new_logical = max(kv_cache.history_length, pre_capacity - credit) + 1 + draft_slots
                target_cpp = max(pre_capacity, self._round_up_lazy_cap(new_logical))
                if target_cpp != pre_capacity:
                    if not KVCacheManagerV2._resize_with_prealloc_reclaim(
                        self, request_id, kv_cache, target_cpp
                    ):
                        if credit > 0:
                            self._disagg_prealloc_credit[request_id] = credit
                        return False
                    self._log_window_crossing(req, kv_cache, pre_capacity, target_cpp, "generation")
                if credit > 0:
                    self._prealloc_floor_cpp[request_id] = pre_capacity
                self._logical_cap[request_id] = new_logical
                self._cpp_cap[request_id] = target_cpp
                self._next_swa_sync_hist[request_id] = self._next_swa_stale_history(
                    kv_cache.history_length
                )
                self._record_gen_draft_slots(request_id, draft_slots)
                return True

        if not kv_cache.is_active:
            if not KVCacheManagerV2._resume_with_prealloc_reclaim(
                self, request_id, kv_cache, self._stream.cuda_stream
            ):
                return False
            self._restore_page_index_bufs(request_id, kv_cache)

        if not self._ensure_generation_beam_width(req, kv_cache):
            return False

        retained = self._retained_generation_allocations.pop(request_id, None)
        if retained is not None:
            # The connector already holds these pages: reuse the skipped step's
            # allocation, growing it only if this retry drafts more tokens.
            draft_slots = max(retained, self._generation_draft_slots(req))
            extra_slots = draft_slots - retained
            if extra_slots > 0:
                if not KVCacheManagerV2._resize_with_prealloc_reclaim(
                    self, request_id, kv_cache, kv_cache.capacity + extra_slots
                ):
                    self._retained_generation_allocations[request_id] = retained
                    return False
                self._fill_fresh_kv_pages(request_id)
            self._record_gen_draft_slots(request_id, draft_slots)
            return True
        draft_slots = self._generation_draft_slots(req)
        self._allocated_draft_lens.pop(request_id, None)
        is_helix_req = self._has_cp_helix and not req.is_dummy_request
        if is_helix_req:
            self._set_helix_rank_fields(req)
        growth = 1 + draft_slots
        if self._disagg_prealloc_credit:
            credit = self._disagg_prealloc_credit.get(request_id, 0)
            if credit >= growth:
                rem = credit - growth
                if rem > 0:
                    self._disagg_prealloc_credit[request_id] = rem
                else:
                    del self._disagg_prealloc_credit[request_id]
                self._push_disagg_inflight(request_id, growth)
                if is_helix_req:
                    req.py_helix_decode_group_index += 1
                self._record_gen_draft_slots(request_id, draft_slots)
                return True
            used = credit
            delta = growth - used
        else:
            used, delta = 0, growth
        pre_capacity = kv_cache.capacity
        new_capacity = pre_capacity + delta
        if delta > 0 and not KVCacheManagerV2._resize_with_prealloc_reclaim(
            self, request_id, kv_cache, new_capacity
        ):
            return False
        if used > 0 or self._disagg_prealloc_inflight_used:
            self._commit_disagg_credit_usage(request_id, used, append_step=True)
        self._fill_fresh_kv_pages(request_id)
        self._log_window_crossing(req, kv_cache, pre_capacity, new_capacity, "generation")
        if is_helix_req:
            # Commit only on success so a same-pass retry recomputes the
            # same step instead of skipping one.
            req.py_helix_decode_group_index += 1
        self._record_gen_draft_slots(request_id, draft_slots)
        return True

    def reserve_generation_tokens(self, req: LlmRequest, extra_tokens: int) -> bool:
        """Extend the ordinary allocation for follow-up steps of a single-request batch."""
        request_id = req.py_request_id
        cache = self.kv_cache_map.get(request_id)
        if (
            extra_tokens <= 0
            or self.is_draft
            or self._has_cp_helix
            or self._sharing is not None
            or self.kv_compression_manages_history
            or self._keep_growth_block
            or cache is None
            or not cache.is_active
            or not self._inflight_draft_lens.get(request_id)
            or request_id in self._retained_generation_allocations
        ):
            return False
        capacity = cache.capacity
        try:
            if not cache.resize(capacity + extra_tokens):
                return False
            self._fill_fresh_kv_pages(request_id)
        except RuntimeError:
            try:
                if cache.capacity != capacity:
                    if not cache.resize(capacity):
                        raise RuntimeError("The cache rejected its previous capacity")
                    self._after_shrink(request_id, cache)
            except RuntimeError as error:
                raise AssertionError(
                    f"Could not restore multi-step KV capacity after reservation for request {request_id}"
                ) from error
            raise
        return True

    def release_generation_tokens(self, req: LlmRequest, unused_tokens: int) -> None:
        """Reclaim unused prefix slots for one request. update_resources handles the last step."""
        if unused_tokens == 0:
            return
        cache = self.kv_cache_map.get(req.py_request_id)
        if cache is None:
            return
        if unused_tokens < 0 or not cache.resize(cache.capacity - unused_tokens):
            raise RuntimeError(
                f"Failed to release {unused_tokens} of the generation graph's KV slots "
                f"for request {req.py_request_id}"
            )

        self._after_shrink(req.py_request_id, cache)

    def _undo_generation_step(self, req: LlmRequest) -> None:
        """Unwind per-step state a subclass keeps for `req`'s skipped generation step.

        Called first by both `revert_allocate_generation` and
        `keep_generation_allocation`. The base manager keeps none.
        """

    def keep_generation_allocation(self, req: LlmRequest) -> None:
        """Keep a published allocation for the next attempt of a skipped step.

        The connector counterpart of `revert_allocate_generation`: pages and
        connector save ownership stay intact. The skipped step leaves the
        in-flight queue until it is retried, so an older overlapping forward
        consumes only its own allocation.
        """
        self._undo_generation_step(req)
        request_id = req.py_request_id
        draft_slots = self._allocated_draft_lens.pop(request_id, None)
        if draft_slots is None:
            return
        self._retained_generation_allocations[request_id] = draft_slots
        inflight = self._inflight_draft_lens[request_id]
        retained_slots = inflight.pop()
        assert retained_slots == draft_slots
        if not inflight:
            del self._inflight_draft_lens[request_id]
        if self._disagg_prealloc_inflight_used:
            self._pop_disagg_inflight(request_id, fifo=False)

    def revert_allocate_generation(self, req: LlmRequest) -> None:
        """Undo the capacity growth from try_allocate_generation.

        When attention DP causes can_queue=False after scheduling, the
        forward pass is skipped but the scheduler already grew each
        generation request's KV cache capacity by 1 (+draft tokens).
        This method shrinks capacity back to undo that spurious growth
        so it does not accumulate across iterations and overflow the
        host page-index buffer.

        Keyed on ``_allocated_draft_lens``: no entry means no growth to give back.
        Recording the width keeps the paired target/draft reverts in step.
        """
        self._undo_generation_step(req)
        request_id = req.py_request_id
        draft_slots = self._allocated_draft_lens.pop(request_id, None)
        if draft_slots is None:
            return
        # The reverted allocation is the newest in-flight one.
        inflight = self._inflight_draft_lens.get(request_id)
        if inflight:
            inflight.pop()
            if not inflight:
                del self._inflight_draft_lens[request_id]
        kv_cache = self.kv_cache_map.get(request_id)
        if kv_cache is None or not kv_cache.is_active:
            return
        if self._has_cp_helix and not req.is_dummy_request and req.py_helix_decode_group_index > 0:
            # The forward pass for this step is skipped; give the step back.
            req.py_helix_decode_group_index -= 1
        if request_id in self._logical_cap:
            reverted_logical = self._logical_cap[request_id] - 1 - draft_slots
            if reverted_logical < 0:
                return
            self._logical_cap[request_id] = reverted_logical
            floor_cpp = self._prealloc_floor_cpp.get(request_id, 0)
            target_cpp = max(
                kv_cache.history_length, floor_cpp, self._round_up_lazy_cap(reverted_logical)
            )
            if target_cpp < self._cpp_cap[request_id]:
                if not kv_cache.resize(target_cpp):
                    raise RuntimeError(
                        f"Failed to revert KV cache capacity for request {request_id} to {target_cpp}"
                    )
                self._cpp_cap[request_id] = target_cpp
        else:
            used = (
                self._pop_disagg_inflight(request_id, fifo=False)
                if self._disagg_prealloc_inflight_used
                else 0
            )
            if used > 0:
                self._disagg_prealloc_credit[request_id] = (
                    self._disagg_prealloc_credit.get(request_id, 0) + used
                )
            shrink = 1 + draft_slots - used
            if shrink > 0:
                reverted_cap = kv_cache.capacity - shrink
                if reverted_cap < 0:
                    return
                if not kv_cache.resize(reverted_cap):
                    raise RuntimeError(
                        f"Failed to revert KV cache capacity for request "
                        f"{req.py_request_id} from {kv_cache.capacity} to "
                        f"{reverted_cap}"
                    )
        self._after_shrink(request_id, kv_cache)

    def drop_context_allocation(self, req: LlmRequest) -> None:
        """Release a context request's allocation and rewind it to run from the start.

        Used for a request skipped past a connector prefix whose pages could not
        be filled (`KvCacheConnectorWorker.reports_failed_loads`), and wherever
        the manager drops a context cache (for example `revert_allocate_context`).

        `free_resources` releases unstarted prefix loads, raises RuntimeError on
        a load still pending instead of risking a use-after-free, resets the
        request's connector state, and closes the cache uncommitted. Blocks reach
        the radix tree only in `try_commit_blocks`, so the unfilled range is never
        offered for reuse and the next admission queries the connector afresh.

        Args:
            req: The context request to restart.
        """
        self.free_resources(req)
        rewind_context_after_cache_drop(req, self.tokens_per_block)

    def _deduct_disagg_prealloc_credit(self, request_id: int, reclaimed: int) -> None:
        if reclaimed <= 0:
            return
        credit = self._disagg_prealloc_credit.get(request_id, 0)
        if credit > 0:
            rem = credit - reclaimed
            if rem > 0:
                self._disagg_prealloc_credit[request_id] = rem
            else:
                self._disagg_prealloc_credit.pop(request_id, None)
        self._disagg_prealloc_inflight_used.pop(request_id, None)

    def revert_allocate_context(self, req: LlmRequest) -> bool:
        """Undo this iteration's context resize. False means the cache was dropped,
        not shrunk (history outran pre-resize capacity); the caller drops any draft pool.

        Also releases an unconsumed first chunk's completion bound, for a context
        chunk dropped after scheduling or a disaggregated generation-init request
        that DisaggTransferCoordinator.revert_deferred_gen_init or the CP admission
        alignment did not admit.
        """
        self._release_unconsumed_context_reservation(req)
        if self._connector_reservations_enabled():
            if self.kv_connector_manager.get_prefix_reservation(req) is not None:
                self.drop_context_allocation(req)
                return False
        pre_cap = getattr(req, "py_ctx_pre_resize_cap", None)
        if pre_cap is None:
            return True
        req.py_ctx_pre_resize_cap = None
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        if kv_cache is None or not kv_cache.is_active:
            return True
        old_cap = kv_cache.capacity
        if pre_cap >= old_cap:
            return True
        if kv_cache.history_length > pre_cap:
            self.drop_context_allocation(req)
            return False
        history_length = min(kv_cache.history_length, pre_cap)
        if not kv_cache.resize(pre_cap, history_length):
            raise RuntimeError(
                f"Failed to revert KV cache capacity for context "
                f"request {req.py_request_id} from {old_cap} "
                f"to {pre_cap}"
            )
        self._deduct_disagg_prealloc_credit(req.py_request_id, old_cap - kv_cache.capacity)
        self._after_shrink(req.py_request_id, kv_cache)
        if pre_cap > 0:
            kv_cache.suspend()
        return True

    def revert_unexecuted_context_chunk(self, req: LlmRequest) -> None:
        """Give back the capacity of a scheduled chunk whose forward pass did not run.

        History and the request's cursor are unchanged, so the request is
        scheduled normally next iteration; with SWA scratch, a later resize then
        still finds capacity equal to history.
        """
        if self.is_draft:
            pre_cap = req.py_draft_ctx_pre_resize_cap
            req.py_draft_ctx_pre_resize_cap = None
        else:
            # An unconsumed first chunk must not hold completion headroom while
            # it waits for a retry; the retry reserves again.
            self._release_unconsumed_context_reservation(req)
            pre_cap = req.py_ctx_pre_resize_cap
            req.py_ctx_pre_resize_cap = None
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        if pre_cap is None or kv_cache is None or not kv_cache.is_active:
            return
        history = kv_cache.history_length
        capacity = max(pre_cap, history)
        old_cap = kv_cache.capacity
        if capacity >= old_cap:
            return
        if not kv_cache.resize(capacity, history):
            raise RuntimeError(
                f"Failed to revert KV cache capacity for context request "
                f"{req.py_request_id} from {old_cap} to {capacity}"
            )
        if not self.is_draft:
            self._deduct_disagg_prealloc_credit(req.py_request_id, old_cap - kv_cache.capacity)
        self._after_shrink(req.py_request_id, kv_cache)

    def keep_context_allocation(self, req: LlmRequest) -> None:
        """Keep a reported context allocation for the next attempt of a skipped step.

        The connector already holds its page IDs, and shrinking could free pages a
        retry then replaces unnoticed. `resize_context` never shrinks, so the retry
        reuses or extends this allocation.
        """
        if self.is_draft:
            req.py_draft_ctx_pre_resize_cap = None
        else:
            req.py_ctx_pre_resize_cap = None

    def _set_page_index_bufs(self, request_id: int, kv_cache: _KVCache) -> None:
        assert kv_cache.beam_width <= self.max_beam_width
        if kv_cache.batch_row is not None:
            # A member's page indices belong to its Batch row; binding a second buffer
            # would take the writes with it and strand that row at whatever it held when
            # the cache joined. Adapters that need separate host tables must snapshot
            # the Batch's rows before those tables are consumed.
            return
        index = self.index_mapper.get_index(request_id)
        for beam_idx in range(int(kv_cache.beam_width)):
            for pool_idx in range(self.num_pools):
                buffer: torch.Tensor = self.host_kv_cache_block_offsets[
                    pool_idx, index * self.max_beam_width + beam_idx, 0
                ]
                kv_cache.set_base_page_index_buf(
                    BeamIndex(beam_idx), pool_idx, memoryview(buffer.numpy())
                )

    def _ensure_generation_beam_width(self, req: LlmRequest, kv_cache: _KVCache) -> bool:
        target_beam_width = BeamIndex(req.py_beam_width)

        # Cross KV is produced once per encoder request and shared by every
        # decoder beam.  Its physical cache therefore stays at beam width 1;
        # only the page-table copy path expands beam 0 to max_copy_beam_width.
        if self.kv_cache_type == CacheTypeCpp.CROSS:
            assert 1 <= target_beam_width <= self.max_copy_beam_width
            assert kv_cache.beam_width == 1
            return True

        assert 1 <= target_beam_width <= self.max_beam_width
        if kv_cache.beam_width == target_beam_width:
            return True

        def _try_widen_beam() -> bool:
            try:
                kv_cache.beam_width = target_beam_width
            except OutOfPagesError:
                return False
            return True

        if not _try_widen_beam() and not KVCacheManagerV2._retry_after_reclaiming_disagg_prealloc(
            self,
            _try_widen_beam,
            locality_domain_id=KVCacheManagerV2._cache_locality_domain_id(self, kv_cache),
        ):
            return False

        self._set_page_index_bufs(req.py_request_id, kv_cache)
        return True

    def _restore_page_index_bufs(self, request_id: int, kv_cache: _KVCache) -> None:
        """Re-connect host page-index buffers after resume().

        suspend() clears the base_page_index_buf pointers (sets them to
        None) so the KV cache stops writing page indices to the host
        buffer.  After resume(), the KV cache has re-locked pages but
        copy_batch_block_offsets still reads from the host buffer, so we
        must re-connect the buffers to avoid stale/zero page indices that
        would cause illegal memory accesses during the forward pass.
        """
        self._set_page_index_bufs(request_id, kv_cache)

    def _resume_and_restore(
        self, req_id: int, kv_cache, optional_reuse_groups=None, *, optional_reuse_endpoints=None
    ) -> bool:
        """Resume a suspended KV cache and restore its page index buffers.

        Returns True if the cache is (or becomes) active, False on failure.
        """
        if kv_cache.is_active:
            return True
        stream = self._cache_stream(req_id)
        if not KVCacheManagerV2._resume_with_prealloc_reclaim(
            self,
            req_id,
            kv_cache,
            stream,
            optional_reuse_groups,
            optional_reuse_endpoints=optional_reuse_endpoints,
        ):
            return False
        self._restore_page_index_bufs(req_id, kv_cache)
        return True

    def _resume_context_cache(self, req: LlmRequest, kv_cache: _KVCache) -> bool:
        """Resume context pages; subclasses may select model-specific reuse groups."""
        if (
            self.mixed_precision_reuse == "strict"
            or not req.is_first_context_chunk
            or kv_cache.is_active
            # The first resume selects; a cache suspended before its first forward keeps that.
            or req.py_request_id in self._mixed_precision_low_prefix_len
        ):
            return self._resume_and_restore(req.py_request_id, kv_cache)
        # Sinks came with the prefix; a window is reused only when all of its pages are cached.
        windows = [kv_cache.reuse_status[group] for group in self._mixed_precision_high_groups]
        selected = [status.group_id for status in windows if status.complete]
        if not self._resume_and_restore(req.py_request_id, kv_cache, selected):
            return False
        # A missing window's fresh pages hold only what this request writes. Disaggregated
        # generation receives the window instead.
        missing = len(selected) < len(windows) and not req.is_disagg_generation_init_state
        self._mixed_precision_low_prefix_len[req.py_request_id] = (
            kv_cache.num_committed_tokens if missing else 0
        )
        return True

    @cached_property
    def _mixed_precision_high_groups(self) -> list[int]:
        """The buffer groups of the mixed-precision high layers' windows."""
        return sorted(
            {
                int(self.impl.get_buffer_group_id(layer, Role.KEY))
                for layer in self.mixed_precision_high_layers.values()
            }
        )

    def _mixed_precision_reuse_limit(
        self, req: LlmRequest, kv_cache: _KVCache, back_off: int = 0
    ) -> int | None:
        """For a prefix that came without its last-N window, the block boundary at least
        `back_off` tokens before its end to reuse it up to; else None."""
        if (
            self.mixed_precision_reuse == "strict"
            or req.is_disagg_generation_init_state
            or kv_cache.num_committed_tokens == 0
        ):
            return None
        if all(
            kv_cache.reuse_status[group].complete for group in self._mixed_precision_high_groups
        ):
            return None
        end = max(0, kv_cache.num_committed_tokens - back_off)
        limit = end // self.tokens_per_block * self.tokens_per_block
        return None if limit == kv_cache.num_committed_tokens else limit

    def _context_reuse_tokens(
        self, req: LlmRequest, reuse_limit: int | None = None
    ) -> Sequence[TokenIdExt]:
        """Radix-tree evidence for one context prefix. Raw prompt, so block hashes
        stay comparable with KV cache events, the cache-aware router and disagg peers.
        """
        all_tokens = self._reuse_token_source(req)
        # The target must recompute the last prompt token, but a one-model draft
        # also reads D prompt tokens ahead. Include those tokens as match evidence;
        # the core drops D before claiming in both reuse protocols.
        reuse_end = min(
            len(all_tokens),
            max(len(all_tokens) - 1, 0) + self.reuse_match_backoff,
        )
        if reuse_limit is not None:
            # ``reuse_limit`` caps the claimed depth, not the evidence. Retain
            # the D following tokens that prove the draft KV at that depth.
            evidence_limit = 0 if reuse_limit <= 0 else reuse_limit + self.reuse_match_backoff
            reuse_end = min(reuse_end, evidence_limit)
        return self._augment_tokens_for_block_reuse(all_tokens, req, end=reuse_end)

    @property
    def records_branch_snapshots(self) -> bool:
        """Whether lookups write SWA branch points, which need forced context chunking."""
        return self._record_branch_snapshots

    @property
    def chunks_at_snapshot_points(self) -> bool:
        """Whether contexts need FORCE_CHUNK so that block reuse can save the recurrent state at
        their snapshot points (`LlmRequest.expect_snapshot_points`): at a chunk end, or inside
        the forward on managers with in-forward snapshots. False for a manager of attention
        layers alone."""
        return False

    def _record_branch_snapshot_point(
        self, req: LlmRequest, kv_cache: _KVCache, num_lookup_tokens: Optional[int]
    ) -> None:
        """Plan a context chunk boundary where this request leaves the reuse tree.

        With commit_min_snapshot or SWA scratch reuse, only the SWA window at a
        chunk end reaches the radix tree, so a later request sharing this prompt
        up to the fork cannot reuse past an earlier chunk end. Ending a chunk at
        the fork commits the window there. Recurrent-state managers override this.
        """
        # A resumed cache (no fresh lookup) keeps the point its lookup wrote.
        if not self._record_branch_snapshots or req.is_dummy_request or num_lookup_tokens is None:
            return
        divergence = kv_cache._get_num_reusable_tokens_before_pruning()
        reused = kv_cache.num_committed_tokens
        point = _swa_branch_snapshot_point(
            divergence, num_lookup_tokens, reused, req.prompt_len, self._ledger_tokens_per_block
        )
        # A fresh lookup replaces the point of an earlier lookup of this request.
        # Points requested by waiting requests (request_prefix_snapshot) may
        # already be in the list, so they are merged back in.
        req.expect_snapshot_points = [] if point is None else [point]
        self._merge_waiter_snapshot_points(req)
        if point is not None:
            logger.debug(
                f"[KVCacheManagerV2] request {req.py_request_id} branch snapshot at {point} "
                f"(divergence={divergence}, reused={reused}, prompt_len={req.prompt_len})"
            )

    def _can_share_inflight_prefix(self) -> bool:
        """Whether a request can wait for another to make a shared prefix reusable.

        Without SWA layers whose window reaches the radix tree only at a context
        chunk end, every block a request computes is committed, at the latest
        when its context ends. Otherwise the request computing the prefix must
        end a chunk at the shared depth, which needs SWA branch snapshots.
        Decided at construction; see :meth:`request_prefix_snapshot`.
        """
        if not (self.enable_block_reuse and self._can_publish_block_reuse):
            return False
        if self._record_branch_snapshots:
            return True
        # Only the SWA window at a context chunk end reaches the radix tree: SWA
        # scratch reuse gives no other window real pages, and a policy other
        # than all_reusable commits the window at a prompt end only.
        swa_window_only_at_chunk_end = (
            self.enable_swa_scratch_reuse
            or self.block_reuse_policy != BlockReusePolicy.ALL_REUSABLE
        )
        return not (swa_window_only_at_chunk_end and self._has_windowed_layer_groups)

    def request_prefix_snapshot(self, owner: LlmRequest, num_tokens: int) -> bool:
        """Make the first ``num_tokens`` of ``owner``'s prompt reusable once computed.

        ``owner`` is a context request that has not finished its context; a
        request sharing that prefix waits for it (``PrefixWaitPlanner``). Only
        called when :attr:`can_share_inflight_prefix`. Where only the SWA window
        at a context chunk end reaches the radix tree (SWA branch snapshots, see
        :meth:`_record_branch_snapshot_point`), ``owner`` ends a chunk at the
        block-aligned depth. Returns False when that is no longer possible.
        """
        if not self._record_branch_snapshots:
            return True
        return self._add_waiter_snapshot_point(owner, num_tokens)

    def _add_waiter_snapshot_point(self, owner: LlmRequest, point: int) -> bool:
        """Add the block-aligned ``point`` to ``owner``'s snapshot points.

        The point is also kept apart from the request, so that whatever rewrites
        ``expect_snapshot_points`` later (a fresh lookup's branch point, or a
        recurrent-state manager's per-pass placement) merges it back in with
        :meth:`_merge_waiter_snapshot_points`. Returns False when the point is
        not inside ``owner``'s prompt or not past the context ``owner`` has
        computed or holds pages for: a chunk already allocated (an in-flight
        chunk, or one grown under SWA scratch reuse whose forward was skipped)
        cannot end at the point any more.
        """
        unit = self._ledger_tokens_per_block
        point = point // unit * unit
        allocated_end = owner.context_current_position
        kv_cache = self.kv_cache_map.get(owner.py_request_id)
        if kv_cache is not None:
            allocated_end = max(allocated_end, kv_cache.capacity - self._kv_alloc_extra_tokens)
        if not allocated_end < point < owner.prompt_len:
            return False
        if self._waiter_snapshot_points is None:
            self._waiter_snapshot_points = {}
        points = self._waiter_snapshot_points.setdefault(owner.py_request_id, set())
        if point not in points:
            points.add(point)
            self._inflight_prefix_points_requested_total += 1
        self._merge_waiter_snapshot_points(owner)
        return True

    def count_prefix_waits(self, num_waiting: int) -> None:
        """Count the context requests a scheduler pass keeps waiting for a prefix."""
        self._inflight_prefix_deferrals_total += num_waiting

    def _format_inflight_prefix_counters(self) -> str:
        return (
            f"inflight_prefix_deferrals={self._inflight_prefix_deferrals_total} "
            f"inflight_prefix_points_requested={self._inflight_prefix_points_requested_total} "
            f"inflight_prefix_points_taken={self._inflight_prefix_points_taken_total}"
        )

    def _merge_waiter_snapshot_points(self, request: LlmRequest) -> None:
        """Merge into ``request``'s snapshot points the waiters' points it has not passed yet."""
        points_by_id = self._waiter_snapshot_points
        points = points_by_id.get(request.py_request_id) if points_by_id else None
        if not points:
            return
        start = request.context_current_position
        points.difference_update([point for point in points if point <= start])
        if not points:
            del points_by_id[request.py_request_id]
            return
        request.expect_snapshot_points = sorted({*request.expect_snapshot_points, *points})

    def _skips_draft_reuse_backoff(self, spec_config, joint_kv_cache_reuse: bool) -> bool:
        """Whether a paired draft pool drops its one-token reuse-match backoff.

        The scheduler caps the target at the draft's claim, so on a snapshot-grid
        target the trim costs a whole interval. Dropping it reuses draft KV that
        may have been computed with a different next token, which can lower
        acceptance, so it requires ``TLLM_DRAFT_REUSE_SKIP_BACKOFF=1``. Relaxed
        acceptance does not reject a bad draft token, so it always keeps the trim.
        """
        return (
            self.is_draft
            and joint_kv_cache_reuse
            and self._drop_advisory_draft_lookahead
            and os.environ.get("TLLM_DRAFT_REUSE_SKIP_BACKOFF", "0") == "1"
            and not getattr(spec_config, "use_relaxed_acceptance_for_thinking", False)
        )

    def note_context_fork(self, req: LlmRequest, fork: int) -> None:
        """Hook for recurrent-state managers; the attention-only base ignores the hint."""

    def _context_priority_callback(self, req: LlmRequest) -> PagePriorityCallback | None:
        """Page priority callback for a context request's new cache; None keeps the default."""
        return None

    def probe_context_reuse(self, req: LlmRequest) -> int | None:
        """Reusable prefix depth for this pool, without claiming pages.

        The lookup includes this pool's prompt lookahead as evidence, and the core
        applies ``reuse_match_backoff`` in the same match. A paired caller takes
        the common usable depth. ``None``: nothing to probe -- reuse is off, or the
        request already holds a settled cache claim.
        """
        if not self.enable_block_reuse or req.py_request_id in self.kv_cache_map:
            return None
        return self.impl.probe_reuse(
            ReuseScope(lora_id=req.lora_task_id, salt=self._derive_reuse_salt(req.cache_salt)),
            self._context_reuse_tokens(req),
        )

    def probe_connector_prefix(self, req: LlmRequest, num_computed_tokens: int) -> int | None:
        """Tokens past ``num_computed_tokens`` the KV connector could load for ``req``.

        A side-effect-free estimate (`KvCacheConnectorManager.probe_num_matched_tokens`)
        for ranking queued requests: it records no offer and starts no transfer.
        ``None`` when the connector may not serve this request, its allocation was
        already reported, or the connector cannot tell without querying.
        """
        if not self._connector_may_serve(req) or req.py_connector_allocation_reported:
            return None
        return self.kv_connector_manager.probe_num_matched_tokens(req, num_computed_tokens)

    def connector_loads_prefix_async(self) -> Optional[bool]:
        """Whether the KV connector loads a served prefix off the forward pass, or None.

        Answered only under attention DP, where this rank's own connector scheduler
        answers its queries; elsewhere the leader answers by broadcast and the ranks
        could not read it without one. A connector scheduler that does not declare a
        boolean ``loads_async`` answers None, and so does a capacity-only connector.
        """
        connector = self.kv_connector_manager
        if connector is None or self.is_draft:
            return None
        if getattr(connector, "enable_attention_dp", False) is not True or (
            getattr(connector, "capacity_only", False) is True
        ):
            return None
        loads_async = getattr(getattr(connector, "scheduler", None), "loads_async", None)
        return loads_async if isinstance(loads_async, bool) else None

    def _retention_config_for_request(self, req: LlmRequest) -> KvCacheRetentionConfig | None:
        config = req.kv_cache_retention_config
        if config is None or not self._has_cp_helix:
            return config
        if not self.is_disagg:
            # Aggregated helix holds the full prompt on every rank, so the
            # ranges are already in global tokens, the ledger's units.
            return config
        # Retention ranges use rank-local physical tokens; native ordinals use CP super-blocks.
        prompt_blocks = (req.prompt_len + self.tokens_per_block - 1) // self.tokens_per_block
        prompt_end = prompt_blocks * self.tokens_per_block
        ranges = []
        for token_range in config.token_range_retention_configs:
            end = min(prompt_end, token_range.token_end or prompt_end)
            if token_range.token_start < end:
                ranges.append(
                    KvCacheRetentionConfig.TokenRangeRetentionConfig(
                        token_range.token_start * self._helix_cp_size,
                        end * self._helix_cp_size,
                        token_range.priority,
                        token_range.duration_ms,
                    )
                )
        # A short or empty rank can allocate a decode page within the final global prompt block.
        ranges.append(
            KvCacheRetentionConfig.TokenRangeRetentionConfig(
                prompt_end * self._helix_cp_size,
                None,
                config.decode_retention_priority,
                config.decode_duration_ms,
            )
        )
        return KvCacheRetentionConfig(
            ranges,
            decode_retention_priority=config.decode_retention_priority,
            decode_duration_ms=config.decode_duration_ms,
            transfer_mode=config.transfer_mode,
            directory=config.directory,
        )

    def prepare_context_cache(self, req: LlmRequest, reuse_limit: int | None = None) -> int | None:
        """Create/resume a context cache without touching request cursors. ``reuse_limit``
        caps the claimed depth while retaining its lookahead evidence; the returned
        match lets the scheduler check both pools agree.
        """
        if req.is_first_context_chunk:
            if self.conversation_manager is not None:
                self.conversation_manager.prepare_request(req)
            kv_cache = self.kv_cache_map.get(req.py_request_id)
            self._place_on_allocation_stream(req, kv_cache)
            # Stays None when the cache was resumed rather than freshly
            # matched, which is also the case where no branch point applies.
            num_lookup_tokens = None
            if kv_cache is None:
                if self.enable_block_reuse:
                    # Empty (not None) for a zero limit: lookup is off, but
                    # newly computed blocks may still be committed.
                    tokens = self._context_reuse_tokens(req, reuse_limit)
                else:
                    tokens = None
                # Taken from the augmented sequence rather than derived as
                # prompt_len - 1, because augmentation can change the length
                # for multimodal requests.
                num_lookup_tokens = len(tokens) if tokens is not None else None
                locality_domain_id = self._request_locality_domain_id(req)
                create = functools.partial(
                    self._create_kv_cache,
                    req.py_request_id,
                    req.lora_task_id,
                    cache_salt=req.cache_salt,
                    kv_cache_retention_config=self._retention_config_for_request(req),
                    is_dummy=req.is_dummy,
                    enable_request_stats=req.return_perf_metrics,
                    expected_prompt_length=self._expected_prompt_length(req),
                    custom_priority_callback=self._context_priority_callback(req),
                    locality_domain_id=locality_domain_id,
                )
                kv_cache = create(tokens)
                if kv_cache is None:
                    return None
                # Stop at a block boundary so the window pages after it hold only what this request
                # computes; a rematch pruned inside a block backs off to the block's start.
                # "recompute" stops N tokens earlier, and so does a disaggregated context request:
                # the window it sends must hold computed tokens, not empty pages. A paired draft
                # pool stops at the boundary only; the target backs off further, and the draft
                # then claims the target's depth.
                back_off = (
                    self.last_n
                    if (self.mixed_precision_reuse == "recompute" or req.is_context_only_request)
                    and not self.is_draft
                    else 0
                )
                while (
                    window_limit := self._mixed_precision_reuse_limit(req, kv_cache, back_off)
                ) is not None:
                    self._remove_kv_cache(req.py_request_id)
                    tokens = self._context_reuse_tokens(req, window_limit)
                    num_lookup_tokens = len(tokens)
                    kv_cache = create(tokens)
                    if kv_cache is None:
                        return None
                    back_off = 0
                if locality_domain_id is not None:
                    # Only localized placement has a domain to honor; the non-localized
                    # path leaves locality_domain_id None and has nothing to check.
                    assert getattr(kv_cache, "locality_domain_id", None) == locality_domain_id
                kv_cache.cuda_stream = self._cache_stream(req.py_request_id)

            if not self.enable_block_reuse:
                kv_cache.stop_committing()
            else:
                self._record_branch_snapshot_point(req, kv_cache, num_lookup_tokens)

            # The core stages the cached-token level attribution when it takes the reuse match and
            # commits it with the rest of this sequence's stats. Only the cases the core cannot see
            # are handled here.
            if self.is_estimating_kv_cache:
                # A sizing dry run is not user-visible reuse.
                kv_cache.drop_cached_token_attribution()
            elif req.is_disagg_generation_init_state:
                if self._disagg_transfer_overwrites_whole_cached_prefix() or (
                    os.getenv("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY") == "1"
                ):
                    kv_cache.drop_cached_token_attribution()
                else:
                    kv_cache.drop_partial_block_cached_token_attribution()

            if req.is_disagg_generation_init_state:
                # Disagg generation receives prompt KV from the context worker;
                # scratch blocks are only valid for local prefill chunks.
                kv_cache.enable_swa_scratch_reuse = False
            elif self._connector_may_serve(req):
                # Connector loads need persistent destination pages; scratch
                # slots are reserved for local prefill.
                kv_cache.enable_swa_scratch_reuse = False
            if not self._resume_context_cache(req, kv_cache):
                return None
            return kv_cache.num_committed_tokens

        # Subsequent chunk: cache must exist from first chunk. It may be
        # suspended (e.g. evicted between chunks), so resume it here.
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        assert kv_cache is not None, (
            f"KV cache missing for non-first context chunk, request {req.py_request_id}"
        )
        if not self._resume_context_cache(req, kv_cache):
            return None
        return kv_cache.num_committed_tokens

    def context_replay_tokens(self, req: LlmRequest) -> int | None:
        """Pending recovery rows fixed at resume; None keeps ordinary budgeting."""
        return None

    def context_reuse_claim_limit(self, req: LlmRequest) -> int | None:
        """Reuse-claim cap for ``req``, or None when uncapped.

        A request that asks for prompt logprobs must score every prompt token
        in a forward pass so the returned rows align with the prompt, so its
        lookup claim is capped to 0 while newly computed blocks remain
        committable for later requests. Plain ``return_context_logits``
        requests without ``prompt_logprobs`` keep normal prefix reuse.

        Otherwise, the cap leaves ``req`` its spec recompute tail. The claim is
        capped rather than the cursor rewound afterwards: a capped claim is a
        shorter match, so the core materializes every page the recompute needs
        (SWA life cycles onboard only the sink and live-window pages at the
        matched endpoint). The spec-tail check short-circuits before reading
        any other manager fields so partially constructed managers carrying
        only the class-level zero tail still work.

        A context-only (disaggregated) request is not capped for the spec
        recompute tail unless the drafter's layers share this manager: only
        then are its draft pages transferred with the target's; otherwise the
        generation worker's drafter starts from an empty context whatever the
        context server recomputes.
        """
        if _requests_prompt_logprobs(req) and getattr(req, "is_dummy", False) is not True:
            return 0
        if not self._spec_recompute_tail:
            return None
        if req.is_context_only_request and not self._shared_draft_block_width:
            return None
        return _spec_recompute_claim_limit(
            req,
            tail=self._spec_recompute_tail,
            tokens_per_block=self.tokens_per_block,
            is_draft=self.is_draft,
        )

    def prepare_context(self, req: LlmRequest) -> bool:
        """Create/resume the cache and expose local or reserved reuse before budgeting."""
        assert not req.is_disagg_generation_init_state, (
            f"req {req.py_request_id}: use prepare_disagg_gen_init"
        )
        reused = self.prepare_context_cache(req, self.context_reuse_claim_limit(req))
        if reused is None:
            return False
        # First chunk only: num_committed_tokens holds at the initial prefix
        # until context end, so reapplying later would rewind the cursor.
        if req.is_first_context_chunk and self.enable_block_reuse:
            _settle_context_cursor(req, reused, self.tokens_per_block)
        self._prepare_connector_prefix_reservation(req)
        return True

    def _disagg_transfer_overwrites_whole_cached_prefix(self) -> bool:
        """Whether an incoming P/D transfer overwrites the entire locally matched prefix.

        Attention-only caches keep their complete local blocks, so only the trailing partial block
        is overwritten. Recurrent-state managers override this.
        """
        return False

    def resize_context(self, req: LlmRequest, num_tokens: int) -> bool:
        """Resize KV cache to cover context_current_position + num_tokens.

        Return False on allocation failure. Unstarted connector reservations
        are released with their tentative allocations.
        """
        assert not req.is_disagg_generation_init_state, (
            f"req {req.py_request_id}: use prepare_disagg_gen_init"
        )
        if self._has_cp_helix and self.is_disagg and not req.is_dummy_request:
            raise ValueError(
                "resize_context is not available under disaggregated helix: "
                "requests hold only this rank's slice of the prompt, which "
                "would under-size the global ledger."
            )
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        if kv_cache is None:
            return False

        target = req.context_current_position + num_tokens + self._kv_alloc_extra_tokens
        capacity = max(kv_cache.capacity, target)
        pre_cap = kv_cache.capacity

        reservation = (
            self.kv_connector_manager.get_prefix_reservation(req)
            if self._connector_reservations_enabled()
            else None
        )
        history = reservation.end if reservation is not None else None
        success = KVCacheManagerV2._resize_with_prealloc_reclaim(
            self, req.py_request_id, kv_cache, capacity, history
        )
        if not success:
            logger.debug(
                f"[KVCacheManagerV2] request {req.py_request_id} failed to resize KV cache "
                f"from {pre_cap} to {capacity} tokens on the context path "
                f"(context_current_position={req.context_current_position}, "
                f"num_tokens={num_tokens})"
            )
            if reservation is not None:
                self.drop_context_allocation(req)
            elif req.is_first_context_chunk:
                kv_cache.suspend()
                self._release_unconsumed_context_reservation(req)
            return False
        self._fill_fresh_kv_pages(req.py_request_id)
        self._log_window_crossing(req, kv_cache, pre_cap, capacity, "context")
        req.py_ctx_pre_resize_cap = pre_cap if capacity > pre_cap else None
        return True

    def try_allocate_draft_context(self, req: LlmRequest, num_tokens: int) -> bool:
        """Resize a draft context cache during admission. Joint reuse shares one
        cursor; the draft manager owns only its radix tree and capacity.
        """
        assert self.is_draft
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        if kv_cache is None or not self._resume_and_restore(req.py_request_id, kv_cache):
            return False

        target = req.context_current_position + num_tokens + self._kv_alloc_extra_tokens
        pre_cap = kv_cache.capacity
        capacity = max(pre_cap, target)
        if not self._draft_pool_fixes:
            resized = kv_cache.resize(capacity)
        else:
            # Same committed-history hint as the unpaired path (_prepare_draft_resources).
            history = max(kv_cache.history_length, req.context_current_position)
            resized = _resize_draft_context(kv_cache, capacity, history)
        if not resized:
            return False
        req.py_draft_ctx_pre_resize_cap = pre_cap if target > pre_cap else None
        return True

    def _disagg_completion_reservation_blocker(self) -> str | None:
        """Return the first unmet reservation condition and its remedy."""
        requested = (
            self.enable_disagg_completion_reservation
            or gen_completion_reservation_default(self.gen_completion_reservation)
            or (
                self.kv_connector_manager is not None
                and self.kv_connector_manager.requires_completion_reservation
            )
        )
        if not requested:
            return "neither the configuration, the model nor the connector enables it"
        if self._reserves_completion:
            return (
                "GUARANTEED_NO_EVICT's completion ledger bounds every request this manager "
                "admits instead: max_seq_len is not lowered to fit a request's completion bound, "
                "and a request that cannot complete in the idle GPU capacity is rejected"
            )
        if not self.is_disagg:
            return "requires a disaggregated server"
        if self.is_draft:
            return "only the target cache reserves completion capacity"
        if self.can_evict:
            return (
                "a lower cache tier is provisioned; set host_cache_size=0 and disable the disk tier"
            )
        if self.max_beam_width != 1:
            return "requires max_beam_width=1"
        if self.mapping.pp_size != 1:
            return "requires pipeline parallelism size 1"
        windowed = False
        for layer in self.kv_cache_manager_py_config.layers:
            if not isinstance(layer, AttentionLayerConfig):
                return "recurrent layers are unsupported"
            if (
                layer.sliding_window_size is not None
                and layer.sliding_window_size < self.max_seq_len
            ):
                windowed = True
        if windowed:
            return "windowed layers, including mixed-precision tail layers, are unsupported"
        return None

    def _disagg_completion_reservation_applies(self) -> bool:
        """Whether all completion-reservation eligibility conditions hold."""
        return self._disagg_completion_reservation_blocker() is None

    def begin_completion_admission(self, active_requests: list[LlmRequest]) -> None:
        """Release the fairness gate when its waiting request left the scheduler."""
        if self._completion_waiter is not None and not any(
            req.py_request_id == self._completion_waiter and not req.is_finished
            for req in active_requests
        ):
            self._completion_waiter = None
            self._completion_waiter_seq = None

    def completion_admission_blocked(self, req: LlmRequest) -> bool:
        """Keep later newcomers behind a deferred request; admitted work still runs.

        Under GUARANTEED_NO_EVICT the oldest deferred request holds the gate, and
        only requests that arrived after it wait behind it.
        """
        if self._reserves_completion:
            return (
                self._completion_waiter is not None
                and self._completion_waiter != req.py_request_id
                and req.py_request_id not in self._completion_limits
                and (req.is_first_context_chunk or req.is_disagg_generation_init_state)
                and not req.is_dummy
                and req.py_arrival_seq > self._completion_waiter_seq
            )
        return (
            self._reserves_disagg_completion
            and self._completion_waiter is not None
            and self._completion_waiter != req.py_request_id
            and req.py_request_id not in self._disagg_completion_limits
            and (req.is_first_context_chunk or req.is_disagg_generation_init_state)
            and not req.is_dummy
        )

    def reserve_context_completion(self, req: LlmRequest) -> bool:
        """Bound a first context chunk before allocating its pages.

        A context-only request reserves its prompt, and at most the one decode
        step it can take before handing off its KV; other requests also reserve
        decode growth. A failed reservation holds later newcomers behind this
        request while admitted work continues and releases capacity. This
        applies to every request when completion reservation is enabled,
        independently of whether a connector offers an external prefix.

        Under GUARANTEED_NO_EVICT the bound is the ledger's (`_completion_limit`).

        Raises:
            CompletionCapacityError: The request can never fit.
        """
        if self._reserves_completion:
            return self._reserve_guaranteed_context_completion(req)
        if not self._reserves_disagg_completion or not req.is_first_context_chunk or req.is_dummy:
            return True
        if req.py_request_id in self._disagg_completion_limits:
            return True
        if self.completion_admission_blocked(req):
            return False
        self.validate_completion_capacity(req)
        prompt_len = self._completion_prompt_len(req)
        limit = (
            # It hands off its KV without decoding on this server, beyond the
            # one step `_context_only_completion_end` counts, so its bound
            # takes no generation lead.
            self._disagg_completion_limit(
                self._context_only_completion_end(req, prompt_len), grows=False
            )
            if req.is_context_only_request
            else self._disagg_generation_limit(req, prompt_len)
        )
        if not self._can_reserve_disagg_completion(req.py_request_id, limit):
            self._completion_waiter = req.py_request_id
            return False
        self._disagg_completion_limits[req.py_request_id] = limit
        if self._completion_waiter == req.py_request_id:
            self._completion_waiter = None
        return True

    def _reserve_guaranteed_context_completion(self, req: LlmRequest) -> bool:
        """`reserve_context_completion` under GUARANTEED_NO_EVICT."""
        if not req.is_first_context_chunk or req.is_dummy:
            return True
        if req.py_request_id in self._completion_limits:
            return True
        if self.completion_admission_blocked(req):
            return False
        self.validate_completion_capacity(req)
        limit = self._completion_blocks_required(req)
        if not self._can_reserve_completion(req.py_request_id, limit):
            self._wait_for_completion_headroom(req)
            return False
        self._completion_limits[req.py_request_id] = limit
        self._release_completion_waiter(req)
        return True

    def _release_unconsumed_context_reservation(self, req: LlmRequest) -> None:
        """Drop the bound of a first chunk or generation-init request nothing consumed.

        A generation-init request reusing a cached prefix has a nonzero cursor, so
        `is_first_context_chunk` alone would keep its bound after a revert.
        """
        if self._reserves_completion:
            if (
                req.py_request_id in self._completion_limits
                and req.is_first_context_chunk
                and not req.py_connector_allocation_reported
            ):
                del self._completion_limits[req.py_request_id]
            return
        if (
            self._reserves_disagg_completion
            and req.py_request_id in self._disagg_completion_limits
            and (req.is_first_context_chunk or req.is_disagg_generation_init_state)
            and not req.py_connector_allocation_reported
        ):
            del self._disagg_completion_limits[req.py_request_id]

    def _disagg_generation_limit(self, req: LlmRequest, prompt_len: int) -> int:
        """Completion bound of a disaggregated decode request, in ledger blocks.

        Never below what its first decode needs (`_completion_blocks_required`):
        a short output can end inside the headroom bound while the first step,
        grown by the drafts and extra KV tokens, needs another block, and two
        such requests could otherwise share the block neither can then grow into.
        """
        if self._ends_on_transferred_token(req) or not self._takes_decode_step(req):
            # It never decodes, so it takes no generation lead.
            return self._disagg_completion_limit(
                self._generation_required_end(req, prompt_len), grows=False
            )
        return max(
            self._disagg_completion_limit(self._generation_completion_end(req, prompt_len)),
            ceil_div(self._generation_required_end(req, prompt_len), self._ledger_tokens_per_block),
        )

    def set_first_token_close_out(self, enabled: bool) -> None:
        """Say whether the executor finishes a request its transferred first token ends.

        `PyExecutor._finish_gen_requests_ended_by_first_token` runs only with a
        cache transceiver and no connector that moves KV. Where it runs, a
        beam-one generation-only request limited to one new token is finished
        on the context server's token and never reaches a decode step.

        Args:
            enabled: Whether that close-out runs on this executor.
        """
        self._first_token_closes_out = enabled

    def _ends_on_transferred_token(self, req: LlmRequest) -> bool:
        """Whether `req` finishes on its transferred first token, before any decode.

        Its first token reaches `max_new_tokens`, so the close-out finishes it
        with LENGTH. That holds under Helix too: there the close-out leaves only
        the `max_seq_len` check to the decode steps, and the output limit counts
        the same one generated token on every CP rank. Other close-outs (an end
        or stop token, or `max_seq_len`) depend on the sampled token, so they
        are not predicted here and the decode stays charged.
        """
        return (
            self._first_token_closes_out
            and req.is_generation_only_request
            and req.max_new_tokens == 1
            and getattr(req, "py_beam_width", 1) == 1
        )

    def _generation_init_end(self, req: LlmRequest, prompt_len: int) -> int:
        """Tokens generation init resizes to: the prompt, carried drafts and extra KV tokens."""
        return (
            prompt_len
            + len(getattr(req, "py_draft_tokens", None) or ())
            + self._kv_alloc_extra_tokens
        )

    def _generation_required_end(self, req: LlmRequest, prompt_len: int) -> int:
        """Tokens a generation request must be able to reach; see `_completion_blocks_required`."""
        init_end = self._generation_init_end(req, prompt_len)
        if self._ends_on_transferred_token(req):
            return init_end
        completion_end = self._generation_completion_end(req, prompt_len)
        if not self._takes_decode_step(req):
            # Its final prefill samples its only token; it holds what prefill allocates.
            return max(completion_end, prompt_len + self._kv_alloc_extra_tokens)
        return max(
            completion_end,
            init_end + BASE_GENERATION_TOKEN_COUNT + self._completion_draft_tokens(req),
        )

    def _takes_decode_step(self, req: LlmRequest) -> bool:
        """Whether a non-context-only request runs a decode step after its first token.

        A full request samples its first token in its final prefill, so with
        one new token it decodes only where the executor can schedule a step
        past its final token (`_steps_past_final_token`). A generation-only
        request receives that token from the context server and takes a decode
        step unless the transferred-token close-out finishes it, which
        `_ends_on_transferred_token` covers.
        """
        return (
            req.max_new_tokens > 1
            or self._steps_past_final_token > 0
            or req.is_generation_only_request
        )

    def _generation_completion_end(self, req: LlmRequest, prompt_len: int) -> int:
        """Tokens a decode request reaches: capped at `max_seq_len`, but never below its prompt.

        Its last sampled token is never written to the cache, unless the
        executor can schedule a step past it (`_steps_past_final_token`), so a
        31-token prompt with two outputs holds 32 tokens, and 33 where such a
        step follows. A `max_seq_len`
        lowered below the prompt still leaves the prompt to allocate, so a
        bound short of it would admit a request whose generation-init resize
        can never fit.
        """
        written = prompt_len + req.max_new_tokens - 1 + self._steps_past_final_token
        return max(prompt_len, min(self.max_seq_len, written))

    def completion_capacity(self) -> int | None:
        """Idle ledger capacity excluding live padding allocations.

        The construction-time budget already excludes the guard page. Other
        dummy caches can be allocated or resized during warmup or lazily at
        runtime, and must not be promised to user requests; a padding cache
        counts the generation step it still takes. User allocations do not
        reduce this budget; admission accounts for them separately.

        Under GUARANTEED_NO_EVICT it also excludes the room kept for the
        attention DP pad dummy, whose own pages that room already covers.
        """
        if self._reserves_completion:
            if self._completion_capacity is None:
                return None
            dummy_blocks = sum(
                max(
                    self.kv_cache_map[request_id].num_blocks,
                    self._completion_dummy_limits.get(request_id, 0),
                )
                for request_id in self._completion_dummy_ids
                if request_id in self.kv_cache_map and request_id != ATTENTION_DP_DUMMY_REQUEST_ID
            )
            return max(
                0, self._completion_capacity - self._completion_adp_dummy_blocks - dummy_blocks
            )
        if self._disagg_completion_capacity is None:
            return None
        dummy_blocks = sum(
            max(
                self.kv_cache_map[request_id].num_blocks,
                self._completion_dummy_limits.get(request_id, 0),
            )
            for request_id in self._completion_dummy_ids
            if request_id in self.kv_cache_map
        )
        return max(0, self._disagg_completion_capacity - dummy_blocks)

    def _context_only_completion_end(self, req: LlmRequest, prompt_len: int) -> int:
        """Tokens a context-only request can allocate before it hands off its KV.

        Its prompt plus the speculative padding. The executor hands the KV off
        after the final prefill, so the rest of its output horizon is never
        reached here. Only a request with more than one new token, which a
        context-only request submitted through `GenerationExecutor` can keep
        (`LLM.generate_async` sets one), can also take one decode step, and
        only where the executor schedules a pass before the previous one's
        results are processed (`_schedules_before_results`): the final prefill
        leaves it in generation until its handoff. That step grows the cache by
        one token plus its draft slots, as a first decode does.
        """
        end = prompt_len + self._kv_alloc_extra_tokens
        if req.max_new_tokens > 1 and self._schedules_before_results:
            end += BASE_GENERATION_TOKEN_COUNT + self._completion_draft_tokens(req)
        return end

    def release_cancelled_completion_bound(self, req: LlmRequest) -> None:
        """Drop a cancelled receive's GUARANTEED_NO_EVICT bound; its prompt pages stay until retirement.

        Call it only once the cancellation is committed, which every rank sees in
        the same pass, so the ledger stays in step across ranks.
        """
        if self._reserves_completion:
            self._completion_limits.pop(req.py_request_id, None)
        if KVCacheManagerV2._has_reclaimable_disagg_prealloc(self):
            KVCacheManagerV2._reclaim_request_disagg_prealloc(self, req.py_request_id)

    def _completion_prompt_len(self, req: LlmRequest) -> int:
        """Prompt tokens a completion bound covers.

        Under helix CP `prompt_len` holds only this rank's strided slice, while
        `_ledger_tokens_per_block` is scaled by `cp_size`, so the ledger sizes
        off the full prompt in `total_input_len_cp`.
        """
        return req.total_input_len_cp if self._has_cp_helix else req.prompt_len

    def _completion_blocks_required(self, req: LlmRequest) -> int:
        """Ledger blocks `req` needs to complete, excluding headroom and tail-copy extras.

        A generation request also needs its first decode to fit, which a short
        output can exceed. Generation init resizes to the prompt plus the drafts
        the request carries and the extra KV tokens, and the first decode grows
        that capacity by one token plus its draft slots (`_required_gen_capacity`).
        Checking less would admit a request whose first decode can never be
        allocated, so it would retry instead of being rejected. See
        `_completion_draft_tokens` for the draft slots charged. A request the
        executor finishes on its transferred first token runs no decode, so
        only its generation init counts (`_ends_on_transferred_token`); nor
        does a full request whose final prefill samples its only token, where
        no step can follow it (`_takes_decode_step`).

        Under GUARANTEED_NO_EVICT a bound covers the request's completion end and
        its generation lead (`_completion_end`, `_completion_lead`).
        """
        if self._reserves_completion:
            return ceil_div(
                self._completion_end(req) + self._completion_lead(req),
                self._ledger_tokens_per_block,
            )
        prompt_len = self._completion_prompt_len(req)
        if req.is_context_only_request:
            end = self._context_only_completion_end(req, prompt_len)
        else:
            end = self._generation_required_end(req, prompt_len)
        return ceil_div(end, self._ledger_tokens_per_block)

    def _completion_draft_tokens(self, req: LlmRequest) -> int:
        """Draft slots a generation request's decode step can reserve.

        The drafts it carries always count. Unless speculation is off for it for
        good, the configured width counts too: a request admitted above a
        drafter's concurrency cutoff carries none, but `_prepare_draft_requests`
        widens it to `max_total_draft_tokens` once concurrency falls, and its
        decode step then needs that width. `py_disable_speculative_decoding`
        is never cleared once set, so a disabled request is charged only what it
        carries. This is the policy `_effective_draft_len` sizes the first step with.
        A draft manager reserves at least its own width, as
        `_generation_draft_slots` does.
        """
        draft_len = len(getattr(req, "py_draft_tokens", None) or ())
        if self.is_draft:
            draft_len = max(draft_len, self._kv_reserve_draft_tokens)
        elif not getattr(req, "py_disable_speculative_decoding", False):
            draft_len = max(draft_len, self.max_total_draft_tokens)
        return draft_len

    def validate_completion_capacity(self, req: LlmRequest) -> None:
        """Reject an impossible completion before it can become a waiter.

        Runs on arrival and again at admission, because retained padding allocations
        can shrink the idle capacity in between. Under GUARANTEED_NO_EVICT the
        executor checks a request on arrival through `get_request_kv_block_budget`.

        Raises:
            CompletionCapacityError: The request needs more blocks than are idle.
        """
        if not (self._reserves_completion or self._reserves_disagg_completion) or req.is_dummy:
            return
        capacity = self.completion_capacity()
        if capacity is None:
            return
        required = self._completion_blocks_required(req)
        if required > capacity and self._reserves_completion:
            raise CompletionCapacityError(
                f"Request {req.request_id} needs {required} KV cache blocks to complete "
                f"(prompt_len={self._completion_prompt_len(req)}, "
                f"max_new_tokens={req.max_new_tokens}), but at most {capacity} are idle "
                "beside the CUDA graph padding and attention DP dummy caches; reduce the "
                "prompt or output length, or increase the KV cache capacity"
            )
        if required > capacity:
            raise CompletionCapacityError(
                f"Request {req.request_id} requires {required} completion blocks, "
                f"but only {capacity} fit after retained padding allocations; "
                "reduce the prompt/output length or increase the KV cache capacity"
            )

    def _disagg_completion_limit(self, end: int, *, grows: bool = True) -> int:
        """Ledger blocks to reach `end`, plus the maximum generation lead if it `grows`.

        A request that `grows` is one whose decode steps can allocate ahead of
        `end`. A context-only request, whose `end` already counts the one step
        it can take before handing off, and one finished on its transferred
        first token or in its final prefill (`_takes_decode_step`) never do.
        """
        capacity = end + (self._generation_kv_capacity_headroom if grows else 0)
        blocks = (capacity + self._ledger_tokens_per_block - 1) // self._ledger_tokens_per_block
        # Matching can share a partial tail page. Reserve its private copy even
        # when growing that tail does not change the logical block count.
        bound = blocks + int(self.enable_block_reuse)
        # Headroom and a possible copy-on-write tail are conservative extras;
        # reserving more than the entire idle pool cannot improve isolation.
        idle_capacity = self.completion_capacity()
        return min(bound, idle_capacity) if idle_capacity is not None else bound

    def _can_reserve_disagg_completion(self, request_id: int, limit: int) -> bool:
        """Check every full-attention pool without allocating future KV pages.

        `available` is free plus evictable slots: it already excludes resident
        prompts, generation KV and outgoing transfers, and counts droppable
        reusable pages as free. Add only the unallocated part of each admitted
        request's bound, including incoming transfers and connector first chunks
        awaiting their restore.
        """
        candidate = self.kv_cache_map.get(request_id)
        needed = max(0, limit - (candidate.num_blocks if candidate is not None else 0))
        return self._completion_blocks_fit(
            needed + self._unallocated_completion_blocks(exclude_request_id=request_id)
        )

    def _unallocated_completion_blocks(self, exclude_request_id: int | None = None) -> int:
        """Ledger blocks that admitted bounds and live padding forwards may still allocate."""
        needed = 0
        bounds = (
            self._completion_limits if self._reserves_completion else self._disagg_completion_limits
        )
        for limits in (bounds, self._completion_dummy_limits):
            for req_id, req_limit in limits.items():
                if req_id == exclude_request_id:
                    continue
                kv_cache = self.kv_cache_map.get(req_id)
                assert kv_cache is not None, (
                    f"Completion reservation for request {req_id} outlived its KV cache"
                )
                needed += max(0, req_limit - kv_cache.num_blocks)
        return needed

    def _completion_blocks_fit(self, blocks: int) -> bool:
        """Whether every full-attention pool can still allocate `blocks` ledger blocks.

        Under GUARANTEED_NO_EVICT they must fit below the resume watermark.
        """
        if self._reserves_completion:
            return blocks <= self._completion_free_blocks()
        stats = self._get_storage_statistics(GPU_LEVEL)
        return all(
            blocks * count <= stats[pool_id].available
            for pool_id, count in self._disagg_completion_pool_counts.items()
        )

    def _reserve_padding_forward(self, req: LlmRequest, kv_cache: _KVCache, is_gen: bool) -> bool:
        """Bound a padding cache's forward so it leaves admitted bounds whole.

        Admitted requests reserve their completion growth without pages, so a
        padding cache allocated after them could take a page one of them still
        needs. Its pages, plus the generation step the scheduler adds to a
        generation dummy, must fit beside the unallocated part of every bound.
        Recording that step keeps later admissions from taking it.

        Under GUARANTEED_NO_EVICT the room kept for the attention DP pad dummy
        must fit too, and only that dummy, the one padding request the scheduler
        grows, is charged the added generation step. With no bound admitted
        there is nothing to protect, and every padding cache is admitted.

        Returns:
            False when the padding cache does not fit; the caller releases it.
        """
        if self._reserves_completion:
            limit = kv_cache.num_blocks
            if is_gen and req.py_request_id == ATTENTION_DP_DUMMY_REQUEST_ID:
                step_capacity = kv_cache.capacity + 1 + self._generation_draft_slots(req)
                limit = max(limit, ceil_div(step_capacity, self._ledger_tokens_per_block))
            self._completion_dummy_limits[req.py_request_id] = limit
            if not self._completion_limits:
                return True
            return self._completion_blocks_fit(
                self._unallocated_completion_blocks() + self._adp_dummy_room()
            )
        limit = kv_cache.num_blocks
        if is_gen:
            step_capacity = kv_cache.capacity + 1 + self._generation_draft_slots(req)
            limit = max(limit, ceil_div(step_capacity, self._ledger_tokens_per_block))
        self._completion_dummy_limits[req.py_request_id] = limit
        return self._completion_blocks_fit(self._unallocated_completion_blocks())

    def release_disagg_completion_reservation(self, req: LlmRequest) -> None:
        """Drop the completion bound of a cancelled receive; its prompt pages stay allocated.

        A cancelled generation request never decodes, so its unallocated headroom
        and unused optional preallocated blocks must not keep other requests out
        while its destination awaits retirement.
        """
        self._disagg_completion_limits.pop(req.py_request_id, None)
        if not self._reserves_completion and KVCacheManagerV2._has_reclaimable_disagg_prealloc(
            self
        ):
            KVCacheManagerV2._reclaim_request_disagg_prealloc(self, req.py_request_id)

    def remeasure_disagg_completion_cap(self) -> None:
        """Measure the completion cap again from the GPU pool as warmup left it.

        Warmup leaves pages held for the life of the process, such as those of
        the CUDA-graph padding dummies. The cap measured at construction counts
        them as free, so a request whose bound equals it would pass the arrival
        check and then be refused on every pass. Call this after warmup and
        before the first request is admitted, while every held page is retained.
        """
        if not self._clamps_to_completion_pool or self.is_estimating_kv_cache:
            return
        max_seq_len = self.max_seq_len
        self._clamp_max_seq_len_to_completion_pool()
        if self.max_seq_len < max_seq_len:
            # The executor and sampler keep the length they were built with, so
            # each arriving request is held to the clamped one instead
            # (``cap_to_clamped_max_seq_len``).
            self._disagg_max_seq_len_clamped_after_warmup = True

    def cap_to_clamped_max_seq_len(self, request: LlmRequest) -> None:
        """Hold an arriving request to the post-warmup ``max_seq_len``.

        When the post-warmup remeasure lowered ``max_seq_len``, the executor and
        sampler keep the length they were built with, and a request that generates
        here (generation-only, or context and generation) would decode past the
        clamped length into KV pages no bound covers. Lowering its
        ``max_new_tokens`` makes the sampler's length check finish it with
        ``FinishReason.LENGTH`` at the clamped length; a generation-only request's
        completion bound (``_disagg_generation_limit``) already ends there. The
        native limit is lowered with the Python one, so a request paused and
        replayed (``reset_for_recompute``), which re-reads it, keeps the cap. The
        prompt length is the full prompt's (under Helix, every CP rank holds a
        slice of it), as for the gen-init bound, so every rank decides alike. A
        no-op unless that remeasure clamped, and for context-only requests.

        Raises:
            ValueError: The prompt leaves no room for an output token within the
                clamped length.
        """
        if not self._disagg_max_seq_len_clamped_after_warmup or request.is_context_only_request:
            return
        prompt_len = request.total_input_len_cp if self._has_cp_helix else request.orig_prompt_len
        if prompt_len >= self.max_seq_len:
            raise ValueError(
                f"A prompt of {prompt_len} tokens leaves no room for an output token: "
                f"max_seq_len is {self.max_seq_len}, clamped after warmup so that a "
                "request's disaggregated completion reservation fits the free GPU KV pool "
                f"(prompt_len={prompt_len}, max_new_tokens={request.py_max_new_tokens})."
            )
        if prompt_len + request.py_max_new_tokens > self.max_seq_len:
            request.py_max_new_tokens = self.max_seq_len - prompt_len
            request.max_new_tokens = request.py_max_new_tokens

    def _clamp_max_seq_len_to_completion_pool(self) -> None:
        """Keep the decode completion bound within the free GPU pool.

        Runs at construction, on the empty pool, and again after warmup
        (``remeasure_disagg_completion_cap``), on the pool less the pages warmup
        retains. A request whose bound exceeds the free pool would be refused on every
        pass. The decode bound is capped by ``max_seq_len``, so clamping it here
        covers every request that may run to ``max_seq_len``. A prompt whose own
        bound still exceeds the free pool is rejected
        when it arrives (``get_request_kv_block_budget``). The page-table width
        keeps its startup value, which only over-covers the clamped length.
        """
        stats = self._get_storage_statistics(GPU_LEVEL)
        cap_blocks = min(
            int(stats[pool_id].available) // count
            for pool_id, count in self._disagg_completion_pool_counts.items()
        )
        self._disagg_completion_cap_blocks = cap_blocks
        longest = ceil_div(
            self.max_seq_len + self._generation_kv_capacity_headroom, self._ledger_tokens_per_block
        ) + int(self.enable_block_reuse)
        if longest <= cap_blocks:
            return
        max_end = (
            cap_blocks - int(self.enable_block_reuse)
        ) * self._ledger_tokens_per_block - self._generation_kv_capacity_headroom
        if max_end <= 0:
            raise ValueError(
                "The disaggregated completion reservation needs room for at least one "
                f"request: the GPU KV pool holds {cap_blocks} blocks of "
                f"{self._ledger_tokens_per_block} tokens, and the generation headroom is "
                f"{self._generation_kv_capacity_headroom} tokens."
            )
        logger.warning(
            f"KVCacheManagerV2: clamping max_seq_len from {self.max_seq_len} to {max_end}: "
            f"with the disagg completion reservation, a request's bound must fit the "
            f"free GPU KV pool ({cap_blocks} blocks)."
        )
        self.max_seq_len = int(max_end)
        self._lazy_max_cap = self.max_seq_len + self._kv_alloc_extra_tokens

    @property
    def reserves_completion(self) -> bool:
        """Whether this manager admits under GUARANTEED_NO_EVICT."""
        return self._reserves_completion

    def _completion_reservation_blocker(self) -> str | None:
        """Why this layout cannot reserve completion capacity, or None when it can."""
        if self.max_beam_width != 1:
            return "requires max_beam_width=1"
        if self.mapping.pp_size != 1:
            return "requires pipeline parallelism size 1"
        if self._kv_pool_rebalance:
            return "KV pool rebalancing resizes the pools the ledger is sized from"
        for layer in self.kv_cache_manager_py_config.layers:
            if not isinstance(layer, AttentionLayerConfig):
                return "recurrent layers are unsupported"
            # Covers the windowed lifecycles a manager adds of its own as well.
            if (
                layer.sliding_window_size is not None
                and layer.sliding_window_size < self.max_seq_len
            ):
                return "windowed layers are unsupported"
        return None

    def _wait_for_completion_headroom(self, req: LlmRequest) -> None:
        """Make `req` the waiter unless an older request already holds the gate."""
        if self._completion_waiter is None or req.py_arrival_seq < self._completion_waiter_seq:
            self._completion_waiter = req.py_request_id
            self._completion_waiter_seq = req.py_arrival_seq

    def _release_completion_waiter(self, req: LlmRequest) -> None:
        if self._completion_waiter == req.py_request_id:
            self._completion_waiter = None
            self._completion_waiter_seq = None

    def _completion_end(self, req: LlmRequest) -> int:
        """Tokens `req` allocates to complete.

        A context-only request allocates its prompt plus the speculative padding.
        A decoding request reaches its output, capped at the engine's sequence
        limit but never below its prompt.
        """
        prompt_len = self._completion_prompt_len(req)
        if req.is_context_only_request:
            return prompt_len + self._kv_alloc_extra_tokens
        return max(prompt_len, min(self._engine_max_seq_len, prompt_len + req.max_new_tokens))

    def _completion_lead(self, req: LlmRequest) -> int:
        """Tokens past the completion end that the allocator can still reach.

        Decoding reserves one generation step. With one-model speculative decoding,
        the overlap scheduler allocates the next step before it rewinds the current
        drafts. A generation-only request carries placeholder drafts from admission.
        """
        if req.is_context_only_request:
            return 0
        lead = self._generation_kv_capacity_headroom
        tokens_per_step = self._generation_kv_capacity_headroom - self._kv_alloc_extra_tokens
        if tokens_per_step > 1:
            if not self._disable_overlap_scheduler:
                lead += tokens_per_step
            if req.is_generation_only_request:
                lead += self.max_total_draft_tokens
        return lead

    def _adp_dummy_completion_blocks(self) -> int:
        """Ledger blocks the attention DP pad dummy reaches in the forward it pads.

        The executor builds it as a generation request of one step with its
        draft slots, and the scheduler adds one more step.
        """
        draft_tokens = self._generation_kv_capacity_headroom - self._kv_alloc_extra_tokens - 1
        prompt_tokens = max(1 + draft_tokens, 2 if self._has_cp_helix else 0)
        tokens = prompt_tokens + self._kv_alloc_extra_tokens + draft_tokens + 1 + draft_tokens
        return ceil_div(tokens, self._ledger_tokens_per_block)

    def _adp_dummy_room(self) -> int:
        """Ledger blocks admission keeps free for an attention DP pad dummy not yet built."""
        if ATTENTION_DP_DUMMY_REQUEST_ID in self._completion_dummy_limits:
            # A live dummy's pages and bound are already counted.
            return 0
        return self._completion_adp_dummy_blocks

    def _can_reserve_completion(self, request_id: int, limit: int) -> bool:
        """Whether `limit` fits beside every admitted bound, without allocating pages.

        `available` already excludes allocated pages and counts droppable reusable
        pages as free, so only the unallocated part of each bound is added.
        Resume replaces a shared tail with a private copy at the same block
        index. The cache already counts that copy in `num_blocks`.
        """
        candidate = self.kv_cache_map.get(request_id)
        needed = max(0, limit - (candidate.num_blocks if candidate is not None else 0))
        return self._completion_blocks_fit(
            needed
            + self._unallocated_completion_blocks(exclude_request_id=request_id)
            + self._adp_dummy_room()
        )

    def completion_shortfall(self, req: LlmRequest) -> str:
        """Describe the ledger for an allocation that failed inside its bound."""
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        return (
            f"bound={self._completion_limits.get(req.py_request_id)} blocks, "
            f"allocated={kv_cache.num_blocks if kv_cache is not None else 0} blocks, "
            f"free={max(0, self._completion_free_blocks())} blocks, "
            f"unallocated bounds={self._unallocated_completion_blocks()} blocks"
        )

    def _completion_free_blocks(self) -> int:
        """Ledger blocks every GPU pool can still allocate below the resume watermark.

        Negative when a pool is already above the watermark.
        """
        stats = self._get_storage_statistics(GPU_LEVEL)
        resume_slots = self._completion_resume_slots or {}
        return min(
            (
                (int(stats[pool_id].available) - resume_slots.get(pool_id, 0)) // count
                for pool_id, count in self._completion_pool_counts.items()
            ),
            default=0,
        )

    def prepare_disagg_gen_init(self, req: LlmRequest) -> bool:
        """Prepare KV cache for a disagg generation init request.

        Allocates capacity for the full prompt (+ draft) and sets
        ``kv_cache.history_length`` to ``prompt_len``. Returns True on
        success, False if preparation or resize failed (cache is suspended
        on resize failure), or if the completion bound does not fit beside
        the admitted requests (cache is freed, not suspended).

        With sparse KV cache offload and no cache tier below the GPU, the
        request is admitted only if the host history pool holds its history
        through its last output token, since no running request could give up
        host pages. With a tier below, it is admitted like any other, and the
        scheduler suspends a request when history slots run short. A request
        larger than the pool is rejected when it arrives either way; see
        ``get_request_kv_block_budget``.
        """
        if self.dkv is not None:
            raise ValueError("DKV only supports the context side of disaggregated serving")
        if self.completion_admission_blocked(req):
            if self._reserves_completion and req.py_request_id in self.kv_cache_map:
                # Its prefix match would pin pages the waiter needs.
                self.free_resources(req)
            return False
        reservations = self._host_history_reservations
        if reservations is None:
            return self._prepare_disagg_gen_init_cache(req)
        num_blocks = self._get_host_history_blocks(req)
        if not reservations.can_reserve(req.py_request_id, num_blocks):
            if num_blocks > reservations.capacity_blocks:
                logger.warning(
                    f"Request {req.py_request_id} needs {num_blocks} blocks of host history, "
                    f"more than the {reservations.capacity_blocks} the host history pool "
                    "holds; it cannot be admitted."
                )
            return False
        if not self._prepare_disagg_gen_init_cache(req):
            return False
        reservations.reserve(req.py_request_id, num_blocks)
        return True

    def _get_host_history_blocks(self, req: LlmRequest) -> int:
        """Return the host history pages ``req`` reaches by its last output token."""
        return ceil_div(
            req.prompt_len + max(0, req.max_new_tokens) + self._kv_alloc_extra_tokens,
            self.tokens_per_block,
        )

    def _prepare_disagg_gen_init_cache(self, req: LlmRequest) -> bool:
        """Allocate a disagg generation init request's cache; see ``prepare_disagg_gen_init``."""
        self.validate_completion_capacity(req)
        if (
            self._reserves_disagg_completion
            and not self.enable_block_reuse
            and req.py_request_id not in self.kv_cache_map
        ):
            # Without block reuse a fresh cache holds no block, so the bound is
            # exact before anything is created: a waiting request then costs no
            # create / free cycle per pass.
            limit = self._disagg_generation_limit(req, self._completion_prompt_len(req))
            if not self._can_reserve_disagg_completion(req.py_request_id, limit):
                self._completion_waiter = req.py_request_id
                return False
        reused = self.prepare_context_cache(req)
        if reused is None:
            self._release_failed_disagg_init(req)
            return False
        # Deliberately no claim cap here: a disagg generation-init request
        # receives its prompt KV from the context worker and never runs a
        # prefill forward on this engine, so there is no drafter hidden state
        # to recover. Spec decode on a disagg engine is guard-refused anyway
        # (disagg_dflash_error).
        if self.enable_block_reuse:
            _settle_context_cursor(req, reused, self.tokens_per_block)

        kv_cache = self.kv_cache_map.get(req.py_request_id)
        if kv_cache is None:
            return False

        # prompt_len is the full incoming prompt length, robust to block
        # reuse (which may leave a non-zero context_current_position).
        # Disaggregated helix requests carry the rank-local strided slice in
        # prompt_len; total_input_len_cp holds the full prompt under both
        # helix modes, so the global ledger sizes off it.
        remote_tail_start = getattr(req, "py_csa2_remote_tail_start", None)
        history_len = (
            remote_tail_start
            if remote_tail_start is not None
            else (req.total_input_len_cp if self._has_cp_helix else req.prompt_len)
        )
        prompt_len = self._completion_prompt_len(req)
        limit = None
        if self._reserves_completion:
            limit = self._completion_blocks_required(req)
            if not self._can_reserve_completion(req.py_request_id, limit):
                # No transfer has started; release a newly matched prefix too.
                self.free_resources(req)
                self._wait_for_completion_headroom(req)
                return False
        elif self._reserves_disagg_completion:
            limit = self._disagg_generation_limit(req, prompt_len)
            if not self._can_reserve_disagg_completion(req.py_request_id, limit):
                # No transfer has started. Release a newly matched prefix too:
                # suspension alone cannot reclaim uncommitted KV without a tier.
                # Rewind with it: `_settle_context_cursor` moved the cursor and
                # prepopulated length onto the prefix this frees.
                self.drop_context_allocation(req)
                self._completion_waiter = req.py_request_id
                return False
        base_target = prompt_len + get_draft_token_length(req) + self._kv_alloc_extra_tokens
        target = base_target
        prealloc_added = 0
        extra_tokens = self._get_disagg_prealloc_tokens()
        if extra_tokens > 0:
            ineligible_reason = self._disagg_prealloc_ineligible_reason()
            if ineligible_reason is not None:
                if not self._disagg_prealloc_warned:
                    self._disagg_prealloc_warned = True
                    if self.mapping.rank == 0:
                        logger.warning(
                            f"KV cache manager v2: disagg_gen_prealloc_tokens={extra_tokens} "
                            f"ignored on disaggregated generation worker ({ineligible_reason})"
                        )
                extra_tokens = 0
            else:
                # Prefill produces the first output token. The last output token ends
                # the request without another forward, leaving at most
                # max_new_tokens - 1 generation writes.
                extra_tokens = min(extra_tokens, max(0, req.max_new_tokens - 1))
            if extra_tokens > 0:
                max_cap = (
                    self._lazy_max_cap
                    if self._lazy_max_cap is not None
                    else self.max_seq_len + self._kv_alloc_extra_tokens
                )
                if limit is not None:
                    max_cap = min(max_cap, limit * self._ledger_tokens_per_block)
                target = max(base_target, min(max_cap, base_target + extra_tokens))
                prealloc_added = max(0, target - base_target)
        capacity = max(kv_cache.capacity, target)
        pre_cap = kv_cache.capacity

        success = kv_cache.resize(capacity, history_len)
        if not success and prealloc_added > 0:
            # Fall back to the exact base target under tight GPU memory so preallocation
            # never turns an admissible disagg request into an admission failure.
            prealloc_added = 0
            capacity = max(pre_cap, base_target)
            success = kv_cache.resize(capacity, history_len)
        if not success and KVCacheManagerV2._has_reclaimable_disagg_prealloc(self):
            success = KVCacheManagerV2._retry_after_reclaiming_disagg_prealloc(
                self,
                lambda: kv_cache.resize(capacity, history_len),
                exclude_request_id=req.py_request_id,
                locality_domain_id=KVCacheManagerV2._cache_locality_domain_id(self, kv_cache),
            )
        if not success:
            if self._release_failed_disagg_init(req):
                return False
            if req.is_first_context_chunk:
                kv_cache.suspend()
            return False
        if prealloc_added > 0:
            actual_credit = max(
                0, min(prealloc_added, kv_cache.capacity - max(pre_cap, base_target))
            )
            if actual_credit > 0:
                self._disagg_prealloc_credit[req.py_request_id] = actual_credit
        self._fill_fresh_kv_pages(req.py_request_id)
        self._log_window_crossing(req, kv_cache, pre_cap, capacity, "disagg_gen_init")
        req.py_ctx_pre_resize_cap = pre_cap if capacity > pre_cap else None
        if limit is not None:
            if self._reserves_completion:
                self._completion_limits[req.py_request_id] = limit
                self._release_completion_waiter(req)
            else:
                self._disagg_completion_limits[req.py_request_id] = limit
                if self._completion_waiter == req.py_request_id:
                    self._completion_waiter = None
        # RDMA cannot observe cache-stream ordering. Capture readiness here so
        # receive publication waits for admission's copies and recycled-slot
        # dependencies without waiting for later execution-stream work.
        ready = host_completion_event("result")
        ready.record(self._stream)
        self._disagg_receive_ready[req.py_request_id] = ready
        return True

    def _release_failed_disagg_init(self, req: LlmRequest) -> bool:
        """Free a failed disagg generation init's pages under a completion ledger.

        Without a cache tier below GPU a suspended cache cannot leave the GPU, so
        a generation-init request whose admission failed after matching a reused
        prefix (or after a partial resize) keeps those pages while it waits, out
        of every completion bound. Admitted generation requests then cannot grow
        and the V2 scheduler declares a deadlock. Freeing them lets the next
        attempt match again. Under the disaggregated completion reservation the
        request is also rewound, since `_settle_context_cursor` moved its cursor
        onto the prefix this frees. Under GUARANTEED_NO_EVICT, whose ledger
        counted those pages as free, the request also holds newer arrivals behind
        it, as a bound that does not fit does.

        Returns:
            True when a ledger applies: the cache was released, or the ledger
            holds the request back.
        """
        if self._reserves_completion:
            if req.py_request_id in self.kv_cache_map:
                self.free_resources(req)
            self._wait_for_completion_headroom(req)
            return True
        if not self._reserves_disagg_completion:
            return False
        if req.py_request_id in self.kv_cache_map:
            self.drop_context_allocation(req)
        return True

    def take_disagg_receive_ready(self, req: LlmRequest) -> torch.cuda.Event | None:
        """Hand over the readiness event recorded at ``req``'s disagg admission.

        The caller then owns the ordering guarantee: the receive destination
        may be published only after the event completes. ``prepare_resources``
        does not wait on a taken event.
        """
        return self._disagg_receive_ready.pop(req.py_request_id, None)

    def get_history_length_by_id(self, request_id: int) -> int | None:
        """Return the request's logical history_length (including any deferred SWA sync),
        or None if no cache exists.
        """
        kv_cache = self.kv_cache_map.get(request_id)
        if kv_cache is None:
            return None
        if self._deferred_hist_len:
            deferred = self._deferred_hist_len.get(request_id)
            if deferred is not None:
                return deferred
        return kv_cache.history_length

    def get_history_length(self, req: LlmRequest) -> int | None:
        """Return the request's logical history_length (including any deferred SWA sync),
        or None if no cache exists.

        Exposes the per-request SWA history watermark so callers
        (e.g., the disagg transceiver) can verify scheduler/cache contracts
        without reaching into ``kv_cache_map`` directly.
        """
        return self.get_history_length_by_id(req.py_request_id)

    def extend_capacity_for_tokens(self, request: LlmRequest) -> None:
        """Extend KV cache capacity for the CUDA-graph padding delta.

        ``try_allocate_generation`` allocated capacity for the schedule-reduced
        draft length.  After padding restores ``py_draft_tokens`` to the static
        max, we must extend by exactly the difference so that the subsequent
        rewind (which operates on the padded length) does not underflow.

        The delta is computed from ``_allocated_draft_lens`` (recorded by
        ``try_allocate_generation``) vs the current draft length (post-padding).
        """
        request_id = request.py_request_id
        allocated = self._allocated_draft_lens.get(request_id)
        if allocated is None:
            return
        current_draft_len = get_draft_token_length(request)
        delta = current_draft_len - allocated
        if delta <= 0:
            return
        kv_cache = self.kv_cache_map[request_id]
        if request_id in self._logical_cap:
            new_logical = self._logical_cap[request_id] + delta
            if new_logical > self._cpp_cap[request_id]:
                target_cpp = self._round_up_lazy_cap(new_logical)
                if not self._resize_lazy_cap(request_id, kv_cache, target_cpp):
                    raise ValueError(
                        f"Failed to extend capacity of KV cache for request "
                        f"{request_id} by {delta} tokens (target capacity {target_cpp})"
                    )
            self._logical_cap[request_id] = new_logical
        else:
            if self._disagg_prealloc_credit:
                used, rem_delta = self._split_growth_by_credit(request_id, delta)
            else:
                used, rem_delta = 0, delta
            if rem_delta > 0:
                new_capacity = kv_cache.capacity + rem_delta
                if not KVCacheManagerV2._resize_with_prealloc_reclaim(
                    self, request_id, kv_cache, new_capacity
                ):
                    raise ValueError(
                        f"Failed to extend capacity of KV cache for request "
                        f"{request_id} by {delta} tokens (target capacity {new_capacity})"
                    )
            if used > 0:
                self._commit_disagg_credit_usage(request_id, used, append_step=False)
        self._allocated_draft_lens[request_id] = current_draft_len
        # The padding widens the newest in-flight allocation.
        inflight = self._inflight_draft_lens.get(request_id)
        if inflight:
            inflight[-1] = current_draft_len

    def suspend_request(self, req: LlmRequest) -> None:
        """Suspend a request's KV cache, allowing pages to migrate to a secondary tier."""
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        if kv_cache is not None and kv_cache.is_active:
            self._flush_deferred_state(req.py_request_id, kv_cache)
            kv_cache.suspend()

    def resume_request(self, req: LlmRequest) -> bool:
        """Resume a previously-suspended KV cache for *req*.

        Returns True if the cache is (or becomes) active on GPU, False if
        resume was refused (e.g. GPU pressure above max_util_for_resume)
        or no cache exists for the request.
        """
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        if kv_cache is None:
            return False
        return self._resume_and_restore(req.py_request_id, kv_cache)

    # ---- preemption ----
    #
    # Suspension only unpins pages; the eviction controller then migrates them
    # one cache level down. With GPU as the last level a suspended page stays
    # `HELD`, which `CacheLevelManager.is_evictable` refuses to evict, so
    # suspension frees nothing and the scheduler has no way out of a full pool.
    #
    # Preemption is the fallback for that case. It gives the pages up instead
    # of parking them, which costs a re-prefill but always works.

    @property
    def has_cache_tier_below_gpu(self) -> bool:
        """True when a suspended page has somewhere to be evicted to; a failed remote level takes no more pages."""
        if len(self.impl.cache_tier_list) <= 1:
            return False
        return self._has_durable_tier_below_gpu or not self.impl.any_remote_level_failed

    @property
    def _has_durable_tier_below_gpu(self) -> bool:
        """True when a level below the GPU cannot retire at run time, as a remote level does when its donor dies."""
        return any(tier != CacheTier.REMOTE for tier in self.impl.cache_tier_list[1:])

    @property
    def can_evict(self) -> bool:
        """True when the configured tiers have a level below the GPU that has not failed."""
        return self._can_evict and not (
            self._only_remote_below_gpu and self.impl.any_remote_level_failed
        )

    @property
    def remote_donor(self) -> Optional["RemoteMemDonor"]:
        """This rank's donation (remote_cache_config.donor) while this manager owns it, else None."""
        return self._remote_donor

    @property
    def has_remote_cache_level(self) -> bool:
        """True when this manager has a remote cache level (remote_cache_config.level)."""
        return CacheTier.REMOTE in self.impl.cache_tier_list

    @property
    def any_remote_level_failed(self) -> bool:
        """Whether any remote cache level of this manager failed on this rank (a transfer or its donor did)."""
        return self.impl.any_remote_level_failed

    def has_evictable_gpu_pages(self) -> bool:
        """True when some GPU page can still be evicted to make room.

        Counts, across all pool groups, suspended pages still on GPU when a
        tier below exists, and reusable cached blocks. A failed allocation
        evicts nothing, so this can stay True with too few evictable pages to
        help. With a live tier below GPU, False means no suspended request has
        pages left on GPU. Every CP rank gets the same answer under aggregated
        Helix, since one ledger block is one page per rank and quotas are
        MIN-synced.
        """
        return any(stats.evictable > 0 for stats in self._get_storage_statistics(GPU_LEVEL))

    def has_pending_preemption(self) -> bool:
        """True while a deferred preemption is still waiting on a connector."""
        return bool(self._pending_preemption)

    def is_preemption_pending(self, req: LlmRequest) -> bool:
        """True while *req* is parked mid-preemption waiting on a connector.

        `preempt_request` parks the victim in the state the finish path uses,
        which `LlmRequest.isFinished` reports as finished. That keeps it out of
        the schedulable range, but a caller reading the state as "done
        generating", the response path in particular, has to ask here instead,
        since this request is going to run again.
        """
        return req.py_request_id in self._pending_preemption

    def preempt_request(self, req: LlmRequest) -> bool:
        """Give up *req*'s KV cache so its pages can be reclaimed.

        Unlike :meth:`suspend_request` this does not keep the pages. Closing
        the request's `_KVCache` returns its committed blocks to the radix tree
        as reusable prefix and leaves their pages `DROPPABLE`, which is
        evictable at every level unlike `HELD`, so the data stays resident and
        locally matchable until something else needs the space.

        The caller resets the request to context state, and it re-prefills
        whatever it can no longer match.

        Returns whether the pages were released. Pages a connector save is
        still reading out of are not released until that completes, since
        freeing them would let a later request overwrite the bytes mid-transfer
        and publish them under a valid hash. Callers must not count on the
        pages until :meth:`try_complete_preemption` has run.
        """
        # A capacity-only connector has no save to wait for, so the victim's
        # pages go back now, without the page index gather below.
        if (
            self.kv_connector_manager is None
            or self.is_draft
            or self.kv_connector_manager.capacity_only
        ):
            self._release_preempted(req)
            return True

        by_layer_group = self.get_page_indices_by_layer_group(req)
        cache_block_ids = by_layer_group[0] if len(by_layer_group) == 1 else []
        # The same handshake the finish path uses: the request lands in
        # DISAGG_CONTEXT_TRANS_IN_PROGRESS, out of the schedulable range, and
        # keeps holding its pages until every rank reports the save retired.
        if self.kv_connector_manager.request_finished(req, cache_block_ids, by_layer_group):
            self._pending_preemption[req.py_request_id] = req
            return False

        self._release_preempted(req)
        return True

    def try_complete_preemption(self, req: LlmRequest) -> bool:
        """Release pages for a request whose deferred preemption just cleared.

        Returns False when *req* was not awaiting preemption, which is how a
        caller tells a preempted request apart from an ordinary finished one in
        the connector's `get_finished` output.
        """
        if self._pending_preemption.pop(req.py_request_id, None) is None:
            return False
        self._release_preempted(req)
        return True

    def _release_preempted(self, req: LlmRequest) -> None:
        self.free_resources(req)
        # Ask the connector again on re-admission rather than reusing the
        # memoised offer, since the store now has more of this prefix than it
        # did when the request was first admitted.
        req.py_connector_prefix_start = None
        req.py_connector_prefix_end = None
        req.py_connector_load_async = False
        req.py_connector_delivered = False
        req.py_num_connector_matched_tokens = 0

    def admit_mirror(self, req: LlmRequest) -> bool:
        """Create *req*'s draft mirror if it has none, then resume it.

        A fresh ``_KVCache`` is born SUSPENDED, so its FIRST resume goes
        through the same ``max_util_for_resume`` gate as any later one and can
        be refused under pool pressure; "no mirror yet" is therefore not a
        nothing-to-do case. Returns False when the mirror cannot be created
        (IndexMapper saturated) or resumed, so the caller defers the request
        instead of forwarding it.
        """
        kv_cache = self._mirror_draft_kv_cache(req)
        if kv_cache is None:
            return False
        return self._resume_and_restore(req.py_request_id, kv_cache)

    # ---- prepare_resources ----

    def _life_cycle_by_layer_group(self) -> List[AttnLifeCycle]:
        """Attention life cycle per layer group.

        The layers listed in a group share its window and sinks, which is how
        the lifecycle identity groups buffers, so the first layer describes the
        group, including when buffer policies split a layer. A group
        with no window -- full attention, or a group whose layers carry no
        window at all -- yields an empty stale range.
        """
        if self._layer_group_life_cycles is None:
            layers = self.kv_cache_manager_py_config.layers
            self._layer_group_life_cycles = [
                AttnLifeCycle.make(
                    getattr(layer, "window_size", None),
                    getattr(layer, "num_sink_tokens", None),
                    self.tokens_per_block,
                )
                for layer in (layers[int(layer_ids[0])] for layer_ids in self._layer_ids_by_group)
            ]
        return self._layer_group_life_cycles

    def _stale_block_range(self, layer_group_id: int, history_length: int) -> Tuple[int, int]:
        """Block ordinals ``[start, end)`` that ``layer_group_id`` no longer reads.

        The cache's own life cycle decides this, so its readers and the allocator
        cannot drift: ``get_page_indices_by_layer_group`` masks these blocks in the
        page indices it gives a KV cache connector, and a staging lender's window
        checks read them through ``sharing._manager``. ``start`` is not 0 whenever
        attention sinks are configured: the first ``num_sink_tokens`` stay live
        however far below the window they fall, and masking them would hide from
        the connector pages attention still reads.
        """
        stale = self._life_cycle_by_layer_group()[layer_group_id].get_stale_range(
            history_length, self.tokens_per_block
        )
        # Read `beg`/`end` rather than unpacking: only the pure-Python
        # `HalfOpenRange` is a tuple subclass, the bound one is not.
        return stale.beg, stale.end

    def get_page_indices_by_layer_group(self, request: LlmRequest) -> List[List[int]]:
        """Page slot indices for ``request`` per layer group, by block ordinal.

        Indexed by layer group id, which is dense, and the outer length is always
        the layer group count -- a request whose cache has already been released
        reads back as one empty list per group. Callers route on that length, so
        shortening it to zero would send a released request to a callback the
        connector may not implement.

        Out-of-window blocks and blocks with no page both read back as
        ``BAD_PAGE_INDEX`` in place rather than shortening the list, so ordinals
        stay aligned to token ranges and an append-delta over successive calls
        stays valid.

        The out-of-window entries are masked from ``history_length`` rather than
        left to whatever page happens to still be attached, which the block
        reuse policy would otherwise decide -- a connector must not be handed a
        slot for a block the window has passed, and the sibling KV transfer path
        drops the same range before sending.
        """
        kv_cache = self.kv_cache_map.get(request.py_request_id)
        if kv_cache is None:
            return [[] for _ in range(len(self._layer_ids_by_group))]
        history_length = self.get_history_length(request)
        assert history_length is not None
        by_group: List[List[int]] = []
        for layer_group_id in range(len(self._layer_ids_by_group)):
            indices = list(kv_cache.get_aggregated_page_indices(layer_group_id, valid_only=False))
            stale_start, stale_end = self._stale_block_range(layer_group_id, history_length)
            for ordinal in range(stale_start, min(stale_end, len(indices))):
                indices[ordinal] = BAD_PAGE_INDEX
            by_group.append(indices)
        return by_group

    def disagg_receive_ready_done(self, request: LlmRequest) -> bool:
        """Whether the admission work on a gen-init request's pages is done (no wait)."""
        ready = self._disagg_receive_ready.get(request.py_request_id)
        return ready is None or ready.query()

    def wait_disagg_receive_ready(self, requests: Iterable[LlmRequest]) -> None:
        """Block until the admission work on these gen-init requests' pages is done."""
        for request in requests:
            ready = self._disagg_receive_ready.get(request.py_request_id)
            if ready is not None:
                ready.synchronize()
                del self._disagg_receive_ready[request.py_request_id]

    @nvtx_range("prepare_resources_kv_cache_manager_v2")
    def prepare_resources(self, scheduled_batch: ScheduledRequests):
        self.impl.refresh_retention()
        if self.is_draft:
            # Mirror the main manager. Under one-model spec decoding the
            # scheduler may already have created the context cache.
            self._prepare_draft_resources(scheduled_batch)
            return

        # KV pages are allocated in `KVCacheV2Scheduler`, so by this point every
        # scheduled request already has them and its page indices are readable.
        # That is what makes this the place to drive the connector.
        #
        # A capacity-only connector cannot reach those pages, so reporting them
        # would cost a page index gather per context request for nothing.
        if self.kv_connector_manager is not None and not self.kv_connector_manager.capacity_only:
            self._run_kv_connector_hooks(scheduled_batch)

    def _run_kv_connector_hooks(self, scheduled_batch: ScheduledRequests) -> None:
        """Serve final-batch queries for connectors without source reservations."""
        if self._connector_reservations_enabled():
            return
        served_any = False
        for request in scheduled_batch.context_requests:
            # An allocation is asked about and reported exactly once, and it
            # takes all three guards. The first two describe a fresh allocation
            # -- a request whose asynchronous load has completed re-enters on
            # its first chunk with the same pages and nothing left to load.
            # `should_add_sequence` only goes false once that load *completes*,
            # so a batch dropped between here and the forward pass brings every
            # context request back with both predicates still true; the memo is
            # what stops `update_state_after_alloc` reporting the same pages
            # twice.
            if not request.is_first_context_chunk:
                continue
            if not self.kv_connector_manager.should_add_sequence(request):
                continue
            if request.py_connector_allocation_reported:
                continue
            served_any |= self._apply_connector_matched_prefix(request)
            request.py_connector_allocation_reported = True
            # Both forms are offered; the manager picks the one this connector
            # implements. With several layer groups the flat list is empty,
            # because a page index is scoped to a group.
            by_group = self.get_page_indices_by_layer_group(request)
            flat = by_group[0] if len(by_group) == 1 else []
            self.kv_connector_manager.update_state_after_alloc(request, flat, by_group)

        if served_any:
            # A served prefix can carry a request past its last chunk boundary,
            # moving it between `context_requests_chunking` and
            # `context_requests_last_chunk`. `build_scheduler_output` walks
            # those two lists, so the split has to be rebuilt before it runs.
            scheduled_batch.reset_context_requests()

    def report_batch_to_connector(
        self, scheduled_batch: ScheduledRequests, *, finalize_prefix_reservations: bool = True
    ) -> None:
        """Report the batch to the KV connector.

        ``RequestData.num_scheduled_tokens`` describes the upcoming forward
        pass, so this may only run once every resource manager has. That is why
        ``ResourceManager.prepare_resources`` drives it rather than
        ``prepare_resources`` here, which also gives the disagg-generation-init
        mini-batch the same hook. Such mini-batches must pass
        ``finalize_prefix_reservations=False`` to preserve the compute batch's
        pending reservations.
        """
        if self.kv_connector_manager is not None and not self.is_draft:
            if finalize_prefix_reservations and self._connector_reservations_enabled():
                self._accept_connector_prefix_reservations(scheduled_batch)
            self._adopt_allocation_stream(scheduled_batch)
            self.kv_connector_manager.build_scheduler_output(scheduled_batch, self)

    # ---- KV connector prefix ----

    def _connector_reservations_enabled(self) -> bool:
        return (
            self.kv_connector_manager is not None
            and not self.is_draft
            and self.kv_connector_manager.prefix_reservations_enabled
        )

    def _prepare_connector_prefix_reservation(self, req: LlmRequest) -> None:
        """Reserve source KV and expose its prefix to the scheduler's token budget."""
        if (
            not self._connector_reservations_enabled()
            or not self._connector_may_serve(req)
            or not req.is_first_context_chunk
            or req.py_connector_allocation_reported
            or not self.kv_connector_manager.should_add_sequence(req)
        ):
            return
        local_end = self.kv_cache_map[req.py_request_id].num_committed_tokens
        reservation = self.kv_connector_manager.get_prefix_reservation(req)
        if reservation is None:
            reservation = self.kv_connector_manager.reserve_prefix(req, local_end)
            if reservation is None:
                return
            end = self._connector_safe_prefix_end(req, reservation.end)
        else:
            # A pending reservation's lookahead tail is already trimmed.
            end = reservation.end
        # Reservation transfers end at full blocks.
        end = end // self.tokens_per_block * self.tokens_per_block
        # A connector-served prefix starves a hidden-state drafter exactly like
        # local reuse does. Cap the reservation at the same claim limit, so
        # the recomputed tail stays local by construction; a full-re-prefill
        # tail (-1) caps to zero and releases the reservation below.
        limit = self.context_reuse_claim_limit(req)
        if limit is not None:
            end = min(end, limit)
        if end <= local_end:
            self.kv_connector_manager.release_prefix_reservation(req)
            return
        reservation = self.kv_connector_manager.trim_prefix_reservation(req, local_end, end)
        if reservation is not None:
            _settle_context_cursor(req, reservation.end, self.tokens_per_block)

    def release_unused_connector_reservations(self, accepted_request_ids: set[int]) -> None:
        """Release unstarted promises and tentative allocations excluded from the batch."""
        if not self._connector_reservations_enabled():
            return
        for req in self.kv_connector_manager.pending_prefix_requests():
            if req.request_id in accepted_request_ids:
                continue
            # Drop unfilled history even when capacity did not grow.
            self.drop_context_allocation(req)

    def _accept_connector_prefix_reservations(self, scheduled_batch: ScheduledRequests) -> None:
        requests = scheduled_batch.context_requests
        self.release_unused_connector_reservations({req.request_id for req in requests})
        for req in requests:
            if (
                not req.is_first_context_chunk
                or req.py_connector_allocation_reported
                or not self.kv_connector_manager.should_add_sequence(req)
            ):
                continue
            reservation = self.kv_connector_manager.get_prefix_reservation(req)
            by_group = self.get_page_indices_by_layer_group(req)
            flat = by_group[0] if len(by_group) == 1 else []
            if reservation is not None:
                kv_cache = self.kv_cache_map[req.py_request_id]
                allocation_valid = (
                    kv_cache.is_active
                    and kv_cache.history_length >= reservation.end
                    and req.context_current_position == reservation.end
                    and kv_cache.capacity >= reservation.end + req.context_chunk_size
                )
                if not allocation_valid:
                    raise RuntimeError(
                        f"Request {req.request_id} has no allocation for its reserved KV prefix"
                    )
                self.kv_connector_manager.accept_prefix_load(
                    req, reservation.start, reservation.end, by_group
                )
                self._record_connector_reuse(kv_cache, reservation.start, reservation.end)
                self._record_alignment_forfeit(req, kv_cache, reservation.start, reservation.end)
                req.py_served_prefix_end = reservation.end
            else:
                kv_cache = self.kv_cache_map[req.py_request_id]
                local_end = kv_cache.num_committed_tokens
                self._record_alignment_forfeit(req, kv_cache, local_end, local_end)
            self.kv_connector_manager.update_state_after_alloc(req, flat, by_group)
            req.py_connector_allocation_reported = True

    def begin_connector_admission_pass(self) -> None:
        """Start a scheduling pass: admission-time answers from earlier passes go stale."""
        self._connector_admission_epoch += 1

    def connector_admission_query_enabled(self) -> bool:
        """Whether the scheduler may ask the connector while it admits a request.

        Off without an admission-capable connector (see
        `KvCacheConnectorManager.admission_query_capable`, which is off under
        attention DP), on a draft manager, for a capacity-only role, and for a
        connector that reserves its prefix during admission instead.
        """
        return (
            self.kv_connector_manager is not None
            and not self.is_draft
            and self.kv_connector_manager.admission_query_capable
            and not self.kv_connector_manager.capacity_only
            and not self._connector_reservations_enabled()
        )

    def query_connector_at_admission(self, req: LlmRequest) -> bool:
        """Ask the connector while the scheduler admits `req`, and keep the answer.

        Called once the scheduler has sized and allocated `req`'s chunk, with
        the guards of `_run_kv_connector_hooks`. `_apply_connector_matched_prefix`
        uses the answer in this pass's `prepare_resources` instead of asking
        again. It first drops an answer from an earlier pass, so a request that
        the executor held or dropped gets a fresh answer.

        Args:
            req: The context request being admitted.

        Returns:
            Whether the runtime will park `req` for an asynchronous load, so
            the scheduler need not charge its chunk to the token budget.
        """
        req.py_connector_admission_offer = None
        if not self.connector_admission_query_enabled():
            return False
        if (
            not self._connector_may_serve(req)
            or not req.is_first_context_chunk
            or req.py_connector_allocation_reported
            or not self.kv_connector_manager.should_add_sequence(req)
        ):
            return False
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        if kv_cache is None:
            return False
        local_end = kv_cache.num_committed_tokens
        num_tokens, load_async = self.kv_connector_manager.query_num_new_matched_tokens(
            req, local_end
        )
        offer = ConnectorAdmissionOffer(
            self._connector_admission_epoch, local_end, num_tokens, load_async
        )
        req.py_connector_admission_offer = offer
        return offer.parks

    @cached_property
    def _has_windowed_layer_groups(self) -> bool:
        """Whether any layer group has a sliding window, mixed-precision tail groups included."""
        return any(
            getattr(layer, "sliding_window_size", None) for layer in self.impl.init_config.layers
        )

    def cover_admission_offer(self, req: LlmRequest) -> bool:
        """Grow the allocation to the window this pass's admission answer moves the chunk to.

        An offer that reaches past the scheduled chunk shifts the window and
        grows the allocation by the offer. Left to `prepare_resources`, that
        grow competes with every admission after this one in the pass; when it
        fails, `_reserve_connector_prefix` takes only the whole blocks the
        pages already hold and the rest of the offer is recomputed. Growing
        here books the pages before the requests behind it allocate. The offer
        is trimmed as `_apply_connector_matched_prefix` trims it, so this grow
        is the one `_reserve_connector_prefix` would make. Only the capacity
        moves: the history stays at the local match until
        `_reserve_connector_prefix` places the served prefix.

        Args:
            req: The context request just asked by `query_connector_at_admission`.

        Returns:
            False when the KV cache cannot cover the window. The scheduler
            admits the chunk anyway; `_reserve_connector_prefix` then retries
            the grow and otherwise takes only the whole blocks its pages hold.
            True when there is nothing to grow (no answer from this pass, a
            miss, a trimmed offer inside the chunk, a shift
            `_reserve_connector_prefix` would refuse anyway, SWA scratch reuse,
            or a sliding-window layer group) or the grow succeeded.
        """
        offer = req.py_connector_admission_offer
        if offer is None or offer.epoch != self._connector_admission_epoch:
            return True
        if self.enable_swa_scratch_reuse:
            # KVCacheV2Scheduler._pregrown_context_tokens reads the manager-level
            # flag and replays any capacity grown past the cursor exactly, even
            # for connector-servable caches whose per-cache scratch flag was
            # cleared. A grow left on a request dropped before
            # prepare_resources would come back as an offer+chunk-sized first
            # chunk charged at that size, or be released and re-admitted. Leave
            # the shift to prepare_resources, as without admission queries.
            return True
        if self._has_windowed_layer_groups:
            # The history cannot move before the connector commits, so a
            # sliding-window layer group would need a page per block of the
            # offer here, where `_resize_for_served_prefix` later needs only the
            # window. Leave the shift to prepare_resources.
            return True
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        if kv_cache is None:
            return True
        local_end = offer.local_end
        offered_end = self._servable_connector_end(req, local_end, offer.num_tokens)
        chunk_end = min(local_end + req.context_chunk_size, req.prompt_len)
        if offered_end <= local_end or offered_end < chunk_end:
            return True
        end = self._shifted_chunk_end(req, offered_end)
        if end <= offered_end:
            return True
        target = self._served_prefix_capacity(req, end)
        pre_cap = kv_cache.capacity
        if target <= pre_cap:
            return True
        grown = kv_cache.resize(target)
        if not grown:
            return False
        if req.py_ctx_pre_resize_cap is None:
            # As in `_resize_for_served_prefix`: a revert must undo this growth.
            req.py_ctx_pre_resize_cap = pre_cap
        return True

    def _connector_may_serve(self, req: LlmRequest) -> bool:
        """Whether the connector is allowed to serve a prefix for ``req``."""
        if self.kv_connector_manager is None or self.is_draft:
            return False
        if self.kv_connector_manager.capacity_only:
            # It can serve nothing, so both the reservation path and the
            # query-and-commit path would run over an empty offer.
            return False
        if req.is_dummy:
            # A dummy request has no prompt to serve.
            return False
        if req.is_generation_only_request:
            # The connector API rejects these outright; a disagg generation
            # server gets its prompt KV from the context worker.
            return False
        if _requests_prompt_logprobs(req):
            # A request asking for prompt logprobs must run the full prompt
            # forward rather than skipping over a connector-served prefix.
            return False
        return not req.is_disagg_generation_init_state

    def _connector_safe_prefix_end(self, req: LlmRequest, matched_end: int) -> int:
        """Trim a connector match ending at `matched_end` to the prefix it may serve.

        Backs off `reuse_match_backoff` tokens for the forward pass to recompute,
        keeps the final prompt token for logits, and rounds down to a full block
        when a backoff applies. A connector that drops the backoff
        (`drops_reuse_match_backoff`) leaves `reuse_match_backoff` at 0, so its
        offers are not trimmed.
        """
        end = min(matched_end - self.reuse_match_backoff, req.prompt_len - 1)
        if self.reuse_match_backoff:
            end = end // self.tokens_per_block * self.tokens_per_block
        return max(0, end)

    def _servable_connector_end(self, req: LlmRequest, local_end: int, num_tokens: int) -> int:
        """End of the prefix a connector offer of `num_tokens` past `local_end` may serve.

        Shared by `_apply_connector_matched_prefix` and `cover_admission_offer`,
        so the pages booked at admission match the window moved at prepare time.

        Args:
            req: The context request the connector answered for.
            local_end: Where the local match ends and the offer starts.
            num_tokens: The tokens the connector offered past `local_end`.

        Returns:
            The trimmed end; at most `local_end` when nothing can be served.
        """
        if req.py_connector_load_failed:
            # After a failed load the request computes locally, even if the
            # connector keeps offering tokens.
            num_tokens = 0
        end = self._connector_safe_prefix_end(req, local_end + num_tokens)
        # A connector-served prefix starves a hidden-state drafter like local
        # reuse does: leave the spec recompute tail to the forward pass.
        # Startup allows a KV connector with speculative decoding only in
        # speculative-prefill-only mode and for DSpark on a context_only server
        # (py_executor.py). Of these, only DSpark sets a recompute tail
        # (context_recompute_tail), so only it can cap an offer here today.
        limit = self.context_reuse_claim_limit(req)
        if limit is not None:
            end = min(end, max(limit, local_end))
        return end

    def _apply_connector_matched_prefix(self, req: LlmRequest) -> bool:
        """Ask the connector for a prefix and skip the runtime past what it takes.

        Returns whether the request's chunk was moved.

        The offer is clamped twice: to ``prompt_len - 1``, because the first
        generation step consumes the last prompt token's activations, and to
        what this iteration's pages can cover. Only the honoured amount is
        committed, so the connector is never told to write into a page that
        does not exist.
        """
        if not self._connector_may_serve(req) or req.py_connector_allocation_reported:
            return False
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        if kv_cache is None:
            return False

        local_end = kv_cache.num_committed_tokens
        offer = req.py_connector_admission_offer
        req.py_connector_admission_offer = None
        if offer is not None and offer.epoch == self._connector_admission_epoch:
            # The scheduler asked while it admitted `req` in this pass, and may
            # have booked pages for that answer. Asking again could return a
            # different offer.
            if offer.local_end != local_end:
                raise RuntimeError(
                    f"req {req.py_request_id}: admission-time connector answer was "
                    f"taken at {offer.local_end} but the cache is now at {local_end}"
                )
            num_tokens, load_async = offer.num_tokens, offer.load_async
        else:
            num_tokens, load_async = self.kv_connector_manager.query_num_new_matched_tokens(
                req, local_end
            )
        if req.py_connector_load_failed and load_async:
            # `_servable_connector_end` serves nothing after a failed load. A
            # transfer an asynchronous lookup started keeps its ownership until
            # it completes, though no prefix is used.
            logger.warning_once(
                "KV connector started another asynchronous load after a failed load; "
                "decline requests with py_connector_load_failed set to avoid delaying "
                "local recomputation",
                key="kv_connector_async_reload_after_failure",
            )
        offered_end = self._servable_connector_end(req, local_end, num_tokens)

        position = local_end
        if offered_end > local_end:
            fitted = self._reserve_connector_prefix(req, kv_cache, local_end, offered_end)
            if fitted is not None:
                position, chunk_size = fitted
                self._mark_connector_prefix_populated(req, position, chunk_size)

        # The honoured amount, not `num_tokens`: `build_scheduler_output`
        # reports `context_current_position - recorded` as the range computed
        # locally, so over-reporting points the connector at an offset it has
        # no page for.
        if position == local_end and load_async:
            logger.debug(
                "req %s: connector offered %d tokens asynchronously and none "
                "were honoured; the load is awaited and then discarded",
                req.py_request_id,
                num_tokens,
            )
        self.kv_connector_manager.commit_new_matched_tokens(req, position - local_end, load_async)
        self._record_connector_reuse(kv_cache, local_end, position)
        self._record_alignment_forfeit(req, kv_cache, local_end, position)
        return position > local_end

    def _record_alignment_forfeit(
        self, req: LlmRequest, kv_cache, local_end: int, served_end: int
    ) -> None:
        """Hold the local reuse block alignment gave up for `req` until its first forward.

        The forfeited tokens lie between the aligned match end and the unaligned
        one (`kv_cache._get_num_reusable_tokens_before_alignment()`). Those in
        `[local_end, served_end)` count as served; the rest as recomputed. The
        counts reach the stats only in `_settle_alignment_forfeit`, so an offer
        whose load fails, and the retry that recomputes it, count once.

        Args:
            req: The request being admitted.
            kv_cache: The request's cache.
            local_end: Where the local match ends and the connector's offer starts.
            served_end: Where the connector-served prefix ends; `local_end` if none.
        """
        alignment = self._connector_reuse_match_alignment()
        if alignment <= 1:
            return
        unaligned_end = kv_cache._get_num_reusable_tokens_before_alignment()
        aligned_end = unaligned_end // alignment * alignment
        forfeited = unaligned_end - aligned_end
        if forfeited <= 0:
            return
        served = max(0, min(served_end, unaligned_end) - max(local_end, aligned_end))
        if self._pending_alignment_forfeits is None:
            self._pending_alignment_forfeits = {}
        self._pending_alignment_forfeits[req.py_request_id] = (served, forfeited - served)

    def _settle_alignment_forfeit(self, req: LlmRequest) -> None:
        """Count `req`'s pending forfeit once a forward has run over its prefix."""
        if not self._pending_alignment_forfeits:
            return
        pending = self._pending_alignment_forfeits.pop(req.py_request_id, None)
        if pending is not None:
            self._alignment_forfeited_served_tokens += pending[0]
            self._alignment_forfeited_recomputed_tokens += pending[1]

    def _take_alignment_forfeit(self) -> tuple[int, int] | None:
        """Return and reset the (served, recomputed) forfeit counts; None without alignment."""
        if self._connector_reuse_match_alignment() <= 1:
            return None
        counts = (
            self._alignment_forfeited_served_tokens,
            self._alignment_forfeited_recomputed_tokens,
        )
        self._alignment_forfeited_served_tokens = 0
        self._alignment_forfeited_recomputed_tokens = 0
        return counts

    def _record_connector_reuse(self, kv_cache, start: int, end: int) -> None:
        """Book the prompt tokens a connector fills in ``[start, end)`` as cached.

        The scheduling pass allocated their blocks as misses and this batch's
        stats are not committed yet. The core rebooks the blocks they fill
        completely as reused; a block the forward pass still writes part of
        stays a miss.
        """
        if start < end:
            kv_cache.record_connector_reuse(start, end)

    def _reserve_connector_prefix(
        self, req: LlmRequest, kv_cache, local_end: int, offered_end: int
    ) -> Optional[Tuple[int, int]]:
        """Fit ``[local_end, offered_end)`` into this iteration's allocation.

        Returns ``(position, chunk_size)``, or None when nothing can be honoured
        while leaving the forward pass a token to compute. An offer inside the
        chunk the scheduler already sized only moves the chunk's start, so it
        allocates nothing and preserves the block alignment of a non-last
        chunk's end; an offer past it shifts the whole window and grows the
        allocation, which is why that arm needs a fallback.
        """
        tokens_per_block = self.tokens_per_block
        chunk_end = min(local_end + req.context_chunk_size, req.prompt_len)

        candidates = []
        if offered_end < chunk_end:
            candidates.append((offered_end, chunk_end))
        else:
            # `==` belongs here, not above: an offer that reaches the chunk end
            # exactly leaves the forward pass nothing to compute unless the
            # window moves. With an admission-time answer,
            # `cover_admission_offer` has normally grown the pages already.
            candidates.append((offered_end, self._shifted_chunk_end(req, offered_end)))
            # Fall back to the largest whole-block prefix the pages that already
            # exist can hold while still leaving a chunk to compute. Whole
            # blocks because that is the granularity a connector transfers in.
            capped = ((chunk_end - 1) // tokens_per_block) * tokens_per_block
            candidates.append((capped, chunk_end))

        for position, end in candidates:
            if position <= local_end or end <= position:
                continue
            if self._resize_for_served_prefix(req, kv_cache, position, end):
                return position, end - position
        return None

    def _shifted_chunk_end(self, req: LlmRequest, offered_end: int) -> int:
        """End of the scheduled chunk once a served prefix moves its start to `offered_end`."""
        prompt_len = req.prompt_len
        shifted_end = min(offered_end + req.context_chunk_size, prompt_len)
        if shifted_end < prompt_len:
            # A non-final chunk must end on a block boundary or the next chunk
            # fragments the cache.
            shifted_end = (shifted_end // self.tokens_per_block) * self.tokens_per_block
        return shifted_end

    def _served_prefix_capacity(self, req: LlmRequest, end: int) -> int:
        """The capacity covering `[0, end)` for a context chunk ending at `end`."""
        target = end + self._kv_alloc_extra_tokens
        if end >= req.prompt_len:
            target += get_draft_token_length(req)
        return target

    def _resize_for_served_prefix(self, req: LlmRequest, kv_cache, position: int, end: int) -> bool:
        """Cover ``[0, end)`` and set the history to ``position``, marking
        ``[0, position)`` as already valid, for KV served from outside the
        manager: a KV cache connector's load passes the served end, and a
        staging lender's fetch (``sharing._manager.grow``) passes the cache's
        history, or ``end`` when a layer group has a sliding window.

        ``position`` becomes the cache's ``history_length``, which is the sole
        input to the sliding-window stale-range computation -- passing the
        served end is what stops the prefix costing a page per block in a
        sliding-window layer group. When the capacity is unchanged the call
        cannot fail, since no new slot is requested.
        """
        target = self._served_prefix_capacity(req, end)
        pre_cap = kv_cache.capacity
        capacity = max(pre_cap, target)
        if not KVCacheManagerV2._resize_with_prealloc_reclaim(
            self, req.py_request_id, kv_cache, capacity, position
        ):
            logger.debug(
                "req %s: could not cover a served prefix through %d (capacity %d -> %d)",
                req.py_request_id,
                position,
                pre_cap,
                capacity,
            )
            return False
        if capacity > pre_cap and req.py_ctx_pre_resize_cap is None:
            # `resize_context` records the capacity to roll back to; when it
            # grew nothing there is no record, and this growth would then
            # survive a `revert_allocate_context`.
            req.py_ctx_pre_resize_cap = pre_cap
        return True

    def _mark_connector_prefix_populated(
        self, req: LlmRequest, position: int, chunk_size: int
    ) -> None:
        """Skip the request past ``position`` and give it ``chunk_size`` to compute.

        ``set_prepopulated_prompt_len`` has to run: ``is_first_context_chunk``
        is ``context_current_position == prepopulated_prompt_len`` and both must
        move together. Its own chunk arithmetic assumes the whole prompt is
        allocated and would push the chunk end past the reserved pages, so it is
        handed a chunk spanning to the end of the prompt -- where its flooring
        and block-alignment assertion are both skipped -- and the real chunk is
        assigned afterwards.
        """
        # `set_prepopulated_prompt_len` only advances when the length is
        # non-zero, and a served prefix always is: it is strictly above the
        # local match, which is never negative.
        assert position > 0, f"req {req.py_request_id}: served prefix ends at {position}"
        req.context_chunk_size = req.prompt_len - req.context_current_position
        req.set_prepopulated_prompt_len(position, self.tokens_per_block)
        req.context_chunk_size = chunk_size
        # The request can leave the batch from here -- parked for an asynchronous
        # load, or dropped with the whole batch -- and be settled again on the way
        # back. Carry the served end across that gap.
        req.py_served_prefix_end = position

    def _mirror_draft_kv_cache(self, req: LlmRequest):
        """The draft manager's entry for ``req``, created on first sight.

        Mirrors what the target manager does in ``_prepare_context_impl``:
        create when missing rather than fail, passing ``is_dummy`` through. The
        draft mirror never looks up block reuse (``tokens=None``) and never
        commits, so this cannot share the target's implementation.

        Reached from both the context and the generation loop, because not
        every generation request passed through context on this worker:
        attention DP injects its idle placeholder straight as a generation
        request when a rank has no real work (ATTENTION_DP_DUMMY_REQUEST_ID,
        see py_executor._adp_dummy_is_gen), and a disaggregated generation
        worker receives prompt KV rather than prefilling it.

        Returns None when the IndexMapper is saturated, which neither branch
        survives. copy_batch_block_offsets() runs later in the SAME iteration and
        feeds every id in the batch -- context ids included, IndexMapper::getCopyIndex
        -- to getIndex(), which TLLM_CHECKs on an unmapped id
        (kvCacheManagerV2Utils.cpp), so the caller's `continue` defers to nothing.

        Pre-existing, and left as is here; only the claim about it is corrected.
        """
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        if kv_cache is not None:
            return kv_cache
        kv_cache = self._create_kv_cache(
            req.py_request_id,
            req.lora_task_id,
            None,
            cache_salt=req.cache_salt,
            is_dummy=req.is_dummy,
            expected_prompt_length=req.prompt_len,
            kv_cache_retention_config=self._retention_config_for_request(req),
            locality_domain_id=self._request_locality_domain_id(req),
        )
        if kv_cache is None:
            return None
        kv_cache.stop_committing()
        return kv_cache

    def _draft_pool_diagnostic(self) -> str:
        """Draft-pool occupancy, for the resize-failure messages below.

        The draft manager mirrors the target's tokens but is sized from its own
        byte budget, and the capacity scheduler admits on the TARGET pool alone
        (`scheduler_v2` touches `draft_kv_cache_manager` only to suspend/free). A
        draft pool smaller in tokens than the target cannot backpressure -- it can
        only raise (see _mirror_resize_error), and the raise kills every rank.

        The first question is always how big the draft pool was and how full, so the
        message answers it rather than leaving post-hoc arithmetic over the split log.

        """
        # num_blocks counts block ordinals up to the capacity, including the
        # stale ones a sliding window left without a page, so these are logical
        # blocks, not pages held.
        capacity = sum(c.capacity for c in self.kv_cache_map.values())
        blocks = sum(int(c.num_blocks) for c in self.kv_cache_map.values())
        per_cache = ", ".join(
            f"{req_id}: capacity={c.capacity} history={c.history_length} "
            f"logical_blocks={c.num_blocks}"
            for req_id, c in self.kv_cache_map.items()
        )
        return (
            f" [draft pool: {len(self.kv_cache_map)} live caches, capacity {capacity} tokens "
            f"in {blocks} logical blocks ({per_cache}), "
            f"windows={self.max_attention_window_vec}, gpu_max_tokens={self._gpu_max_tokens}]"
        )

    def _prepare_draft_resources(self, scheduled_batch: ScheduledRequests):
        """Create/resize KV caches in the draft V2 manager for scheduled requests.

        The main V2 scheduler manages capacity in the primary KV cache
        manager. The draft manager mirrors scheduled requests so that its
        IndexMapper contains the correct request IDs. With block reuse, the
        scheduler pre-creates context caches to coordinate the reusable prefix.
        """
        # Draft mirrors follow target progress when sizing the cache.
        use_draft_view = False
        with request_context(use_draft_view, scheduled_batch):
            for req in scheduled_batch.context_requests:
                kv_cache = self._mirror_draft_kv_cache(req)
                if kv_cache is None:
                    # Pre-existing behaviour, kept deliberately: skipping does NOT buy a
                    # retry, because copy_batch_block_offsets() asserts on this id later in
                    # the same iteration. Saturation needs cancelled requests piling past
                    # the 2x slack, so this is a loud symptom, not a recoverable state.
                    logger.warning(
                        f"Draft KV cache mirror has no free IndexMapper slot for "
                        f"context request {req.py_request_id}; this iteration "
                        f"will fail in copy_batch_block_offsets."
                    )
                    continue
                if not self._resume_and_restore(req.py_request_id, kv_cache):
                    # Raise, deliberately, although this is only a transient
                    # pressure refusal: unlike the mirror-shortage skip above
                    # (no cache mapped, C++ asserts before anything reads it),
                    # this cache is still in kv_cache_map, so skipping would
                    # let the forward write through the inactive cache's stale
                    # page table -- silent corruption, seen when an earlier
                    # iteration deferred here. Safe deferral is an admission
                    # decision and belongs to the scheduler.
                    raise RuntimeError(
                        f"Failed to resume draft KV cache for request {req.py_request_id}"
                    )
                draft_len = get_draft_token_length(req) if req.is_last_context_chunk else 0
                capacity = (
                    req.context_current_position
                    + req.context_chunk_size
                    + draft_len
                    + self._kv_alloc_extra_tokens
                )
                # None keeps the cache's current history, as every drafter
                # that reads the draft request view (MTP, Eagle, two-engine)
                # needs: that view's position is not where its layers write.
                history = None
                if not self._mirror_uses_draft_view:
                    if req.is_disagg_generation_init_state:
                        # The transferred prompt KV is the target's only, so
                        # the mirror holds no drafter K/V below the prompt end.
                        # The mirror and the drafter share absolute positions:
                        # the drafter (DFlash/DSpark, the only separate draft
                        # pool a disaggregated worker keeps) seeds this
                        # request's slot at the prompt end and reads nothing
                        # below it (DFlashSpecMetadata.prepare). The whole
                        # prompt is therefore history, which a sliding window
                        # trims to its tail plus the generation headroom, and
                        # which update_resources keeps advancing absolutely.
                        history = max(
                            kv_cache.history_length,
                            req.context_current_position + req.context_chunk_size,
                        )
                    elif kv_cache.capacity >= req.context_current_position or self._is_dflash_draft:
                        # The chunk start is history for a mirror that already
                        # holds [0, chunk start): sliding-window layers keep
                        # pages only from history + 1 - window (AttnLifeCycle::
                        # getStaleRange), so the mirror holds its window plus
                        # the chunk in flight rather than the whole prompt so
                        # far. So it is for a DFlash/DSpark mirror first seen
                        # past position 0 (a prefix this worker did not
                        # compute): that drafter stores the chunk at its target
                        # position over a base hiding the prefix
                        # (DFlashWorker._ctx_store_start). Any other mirror
                        # first seen there keeps its history, i.e. pages from 0.
                        history = max(kv_cache.history_length, req.context_current_position)
                # With RuntimeHooks.draft_pool_fixes the stale window pages are
                # released before the chunk is allocated (see _resize_draft_context).
                if not (
                    _resize_draft_context(kv_cache, capacity, history)
                    if history is not None and self._draft_pool_fixes
                    else kv_cache.resize(capacity, history)
                ):
                    raise self._mirror_resize_error(req, "context", capacity)
                self._after_shrink(req.py_request_id, kv_cache)

            for req in scheduled_batch.generation_requests:
                # A paired pool's generation dummy has a fixed shape, and
                # add_dummy_requests reserves its full forward capacity in both
                # pools, even when it joins the batch after scheduler admission.
                # An unpaired pool is not handed to add_dummy_requests: the
                # mirror the scheduler admits for its dummy is empty and grows
                # below like any other.
                preallocated_dummy = (
                    self.enable_joint_kv_cache_reuse
                    and req.is_dummy_request
                    and req.py_request_id in self.kv_cache_map
                )
                kv_cache = self._mirror_draft_kv_cache(req)
                if kv_cache is None:
                    raise RuntimeError(
                        f"Draft KV cache mirror exhausted its IndexMapper on "
                        f"generation request {req.py_request_id}"
                    )
                if not self._resume_and_restore(req.py_request_id, kv_cache):
                    raise RuntimeError(
                        f"Failed to resume draft KV cache for request {req.py_request_id}"
                    )
                if not self._ensure_generation_beam_width(req, kv_cache):
                    raise RuntimeError(
                        f"Failed to expand draft KV cache beam width for request {req.py_request_id}"
                    )
                # A paired scheduler already grew both pools atomically; the
                # recorded width says so, so do not charge this step twice.
                if preallocated_dummy or req.py_request_id in self._allocated_draft_lens:
                    continue
                new_cap = self._required_gen_capacity(req, kv_cache.capacity)
                if not kv_cache.resize(new_cap):
                    raise self._mirror_resize_error(req, "generation", new_cap)

    def _mirror_resize_error(self, req: LlmRequest, phase: str, capacity: int) -> RuntimeError:
        """The error for a draft mirror that could not grow to ``capacity``.

        `KvCache.resize` leaves the cache as it was when the pool has no page to
        give, and the cache as it was cannot hold what the drafter writes next:
        the DFlash block decode appends the block's own K/V past the stored
        context through the mirror's block table, so a mirror that did not grow
        (a fresh one has no page at all) hands that write a table entry with no
        page behind it (``BAD_PAGE_INDEX`` on the python V2 backend, another
        request's block 0 on the cpp one). There is no per-request way to skip
        drafting, so the failure stays explicit. The message carries the pool
        diagnostic.
        """
        return RuntimeError(
            f"Draft KV cache {phase} resize failed for request {req.py_request_id}: "
            f"could not resize to {capacity} tokens{self._draft_pool_diagnostic()}"
        )

    def _reuse_token_source(self, req: LlmRequest) -> Sequence[int]:
        """Return a zero-copy beam-0 token view for block reuse."""
        return req.get_tokens_view(DEFAULT_BEAM_INDEX)

    def _augment_tokens_for_block_reuse(
        self, tokens: Sequence[int], req: LlmRequest, start: int = 0, end: int | None = None
    ) -> Sequence[TokenIdExt]:
        """Augment token sequence with multimodal content digests for block reuse.

        Multimodal placeholder tokens (e.g. image_token_id) share the same ID
        regardless of the underlying content. This method replaces each
        multimodal token region with TokenIdExt values produced by
        gen_multimodal_cache_key_tokens(), embedding the content digest
        (Blake3 hash) into the token sequence so that the radix tree can
        distinguish blocks belonging to different images/videos.

        When *start*/*end* are given, they define the chunk bounds; only
        `tokens[start:end]` is materialized and returned. This avoids
        re-augmenting the full prompt on every chunk during chunked prefill.

        Prompt-embedding positions are keyed by their row and placeholder id.

        For text-only requests this is a no-op.
        """
        if end is None:
            end = len(tokens)
        prompt_embeds = getattr(req, "py_prompt_embeds", None)
        tokens = _augment_multimodal_tokens(self.vocab_size, tokens, req, start, end)
        if prompt_embeds is None:
            return tokens
        lo, hi = prompt_embeds.chunk_rows(start, end)
        if lo == hi:
            # No supplied row in this slice.
            return tokens
        result = tokens.tolist() if hasattr(tokens, "tolist") else list(tokens)
        # A request's keys never change, and the scheduler probes the full prompt every pass.
        memo = getattr(req, "py_prompt_embeds_key_memo", None)
        if memo is None:
            memo = (prompt_embeds.positions.tolist(), [None] * prompt_embeds.num_rows)
            req.py_prompt_embeds_key_memo = memo
        return _augment_tokens_with_prompt_embeds(result, prompt_embeds, start, (lo, hi), memo)

    def _stats_window_size(self, window_size: Optional[int]) -> int:
        return self.max_seq_len if window_size is None else int(window_size)

    def _stats_life_cycle_window_size(self, life_cycle) -> Optional[int]:
        if not isinstance(life_cycle, AttnLifeCycle):
            return None
        return self._stats_window_size(life_cycle.window_size)

    def enable_gil_fast_path(self, enabled: bool = True) -> None:
        """Let this manager's short binding calls (reuse probes, resizes needing no new block,
        storage statistics) keep the GIL when its API lock is free (a model opt-in,
        RuntimeHooks.kv_cache_gil_fast_path; TRTLLM_KVCM2_DISABLE_GIL_FASTPATH=1 still wins)."""
        self.impl.set_gil_fast_path(bool(enabled))

    def _get_storage_statistics(self, cache_level: CacheLevel):
        return self.impl.get_storage_statistics(cache_level)

    def get_storage_statistics(self, cache_level: CacheLevel) -> list:
        """Per-pool-group storage statistics at ``cache_level``, as the storage reports them."""
        return self._get_storage_statistics(cache_level)

    def _cold_pool_group_membership(self) -> tuple[tuple[int, frozenset[int]], ...]:
        """Cached ``(cold pool group id, life cycle ids)`` pairs shared by all cold levels.

        Ordered by cold pool-group id. Cold levels number their pool groups independently of the hot
        level, so these ids are meaningful only within the cold view. KVCM uses one mapping for every
        cold level, and the grouping is fixed at construction, so it is queried from level 1 once.
        """
        if self._cold_pool_group_membership_cache is None:
            membership: tuple[tuple[int, frozenset[int]], ...] = ()
            if len(self.impl.cache_tier_list) > 1:
                grouped: dict[int, set[int]] = defaultdict(set)
                mapping = self.impl.get_life_cycle_pool_group_indices(CacheLevel(1))
                for life_cycle_id, pool_group_id in enumerate(mapping):
                    grouped[pool_group_id].add(life_cycle_id)
                membership = tuple(sorted((pg, frozenset(lcs)) for pg, lcs in grouped.items()))
            self._cold_pool_group_membership_cache = membership
        return self._cold_pool_group_membership_cache

    @staticmethod
    def _stats_slot_sizes(pool_group_stats: object) -> tuple[int, ...]:
        """Return slot sizes from either the native or pure-Python statistics object."""
        slot_sizes = getattr(pool_group_stats, "slot_sizes", None)
        if slot_sizes is None:
            slot_sizes = getattr(pool_group_stats, "slot_size")
        return tuple(slot_sizes)

    def _stats_cache_level_tier_names(self) -> List[str]:
        """Name the tier backing each configured cache level, in level order.

        Consumers pair these with the level-indexed counters so a metric can carry both the
        level and a readable tier name. Two GPU levels stay distinct entries that happen to
        share the name.
        """
        return [_CACHE_TIER_NAMES.get(tier, str(tier)) for tier in self.impl.cache_tier_list]

    def _stats_life_cycle_metadata(self) -> dict[int, tuple[int, Optional[int], str]]:
        # life cycle (== layer group) -> pool group is static structure exposed by
        # the public pool_group_descs API; no introspection needed.
        pool_groups_by_life_cycle = {
            int(variant.layer_group_id): int(pool_group.pool_group_index)
            for pool_group in self.impl.pool_group_descs
            for variant in pool_group.slot_desc.variants
        }

        metadata: dict[int, tuple[int, Optional[int], str]] = {}
        for life_cycle_id, layer_ids in enumerate(self._layer_ids_by_group):
            if not layer_ids:
                continue
            # Buffer policies can split a layer without changing its kind or window.
            layer = self.kv_cache_manager_py_config.layers[int(layer_ids[0])]
            is_attention = isinstance(layer, AttentionLayerConfig)
            metadata[life_cycle_id] = (
                int(pool_groups_by_life_cycle[life_cycle_id]),
                self._stats_window_size(layer.sliding_window_size) if is_attention else None,
                "attention" if is_attention else "ssm",
            )
        return metadata

    def _storage_pool_groups_by_window(self) -> dict[int, set[int]]:
        pool_groups_by_window: dict[int, set[int]] = defaultdict(set)
        for pool_group_id, window_size, _ in self._stats_life_cycle_metadata().values():
            if window_size is not None:
                pool_groups_by_window[window_size].add(pool_group_id)
        return pool_groups_by_window

    def _get_and_reset_iteration_peak_block_stats_by_level(self, num_cache_levels: int):
        """Peak block stats for every cache level, drained in one call.

        The core already tracks them as a single per-level record, so there is no reason to take
        that record apart one level at a time.
        """
        get_peak_stats = getattr(
            self.impl, "get_and_reset_iteration_peak_block_stats_by_level", None
        )
        if get_peak_stats is not None:
            return get_peak_stats()
        return [
            [
                PoolGroupPeakBlockStats(
                    available=stats.available,
                    unavailable=stats.total - stats.available,
                    evictable=stats.evictable,
                )
                for stats in self._get_storage_statistics(CacheLevel(level))
            ]
            for level in range(num_cache_levels)
        ]

    @staticmethod
    def _windows_by_pool_group(
        pool_groups_by_window: dict[int, set[int]],
    ) -> dict[int, tuple[int, ...]]:
        windows_by_pool_group: dict[int, set[int]] = defaultdict(set)
        for window_size, pool_group_ids in pool_groups_by_window.items():
            for pool_group_id in pool_group_ids:
                windows_by_pool_group[pool_group_id].add(window_size)
        return {
            pool_group_id: tuple(sorted(window_sizes))
            for pool_group_id, window_sizes in windows_by_pool_group.items()
        }

    @staticmethod
    def _filter_iteration_stats_delta(delta, field_names) -> KVCacheIterationStatsDelta:
        filtered = KVCacheIterationStatsDelta()
        for field_name in field_names:
            setattr(filtered, field_name, getattr(delta, field_name))
        return filtered

    @staticmethod
    def _add_iteration_stats_delta(
        bucket: dict[int, KVCacheIterationStatsDelta], key: int, delta: KVCacheIterationStatsDelta
    ) -> None:
        if delta.empty:
            return
        if key not in bucket:
            bucket[key] = delta.copy()
            return
        bucket[key].add(delta)

    @staticmethod
    def _iteration_cache_hit_rate(stats) -> float:
        total = stats.iter_reused_blocks + stats.iter_missed_blocks
        if stats.iter_reused_blocks == 0 or total == 0:
            return 0.0
        return stats.iter_reused_blocks / total

    @staticmethod
    def _apply_iteration_stats_delta(
        stats, delta, field_names=KV_CACHE_ITERATION_STATS_DELTA_FIELDS
    ) -> None:
        if delta is None:
            return
        for field_name in field_names:
            setattr(stats, field_name, getattr(delta, field_name))
        stats.iter_cache_hit_rate = KVCacheManagerV2._iteration_cache_hit_rate(stats)

    @staticmethod
    def _build_iteration_stats(
        pool_group_ids: Iterable[int],
        secondary_pool_group_ids: Sequence[tuple[int, ...]],
        primary_stats,
        secondary_stats_by_level,
        primary_peak_stats,
        secondary_peak_stats_by_level,
        delta,
        field_names=KV_CACHE_ITERATION_STATS_DELTA_FIELDS,
    ):
        """Aggregate block stats over ``pool_group_ids`` at the hot level and ``secondary_pool_group_ids``
        at each cold level.

        Hot and cold levels number their pool groups independently, so a cold level cannot be indexed
        with hot ids; ``secondary_pool_group_ids`` carries each cold level's own ids and must be
        parallel to ``secondary_stats_by_level``. Only the cold-pool-group view reports cold blocks, so
        the hot-keyed callers pass ``()`` here and leave the ``secondary_*`` fields at zero.
        """
        pool_group_ids = tuple(pool_group_ids)
        stats = KvCacheIterationStats()
        stats.primary_max_num_blocks = sum(
            primary_stats[pool_group_id].total for pool_group_id in pool_group_ids
        )
        stats.primary_free_num_blocks = sum(
            primary_stats[pool_group_id].available for pool_group_id in pool_group_ids
        )
        stats.primary_used_num_blocks = stats.primary_max_num_blocks - stats.primary_free_num_blocks
        stats.primary_evictable_num_blocks = sum(
            primary_stats[pool_group_id].evictable for pool_group_id in pool_group_ids
        )
        stats.primary_peak_free_num_blocks = sum(
            primary_peak_stats[pool_group_id].available for pool_group_id in pool_group_ids
        )
        stats.primary_peak_used_num_blocks = sum(
            primary_peak_stats[pool_group_id].unavailable for pool_group_id in pool_group_ids
        )
        stats.primary_peak_evictable_num_blocks = sum(
            primary_peak_stats[pool_group_id].evictable for pool_group_id in pool_group_ids
        )
        secondary_levels = tuple(zip(secondary_stats_by_level, secondary_pool_group_ids))
        secondary_peak_levels = tuple(zip(secondary_peak_stats_by_level, secondary_pool_group_ids))

        stats.secondary_max_num_blocks = sum(
            level_stats[pool_group_id].total
            for level_stats, level_pool_group_ids in secondary_levels
            for pool_group_id in level_pool_group_ids
        )
        stats.secondary_free_num_blocks = sum(
            level_stats[pool_group_id].available
            for level_stats, level_pool_group_ids in secondary_levels
            for pool_group_id in level_pool_group_ids
        )
        stats.secondary_used_num_blocks = (
            stats.secondary_max_num_blocks - stats.secondary_free_num_blocks
        )
        stats.secondary_evictable_num_blocks = sum(
            level_stats[pool_group_id].evictable
            for level_stats, level_pool_group_ids in secondary_levels
            for pool_group_id in level_pool_group_ids
        )
        stats.secondary_retained_copy_num_blocks = sum(
            level_stats[pool_group_id].retained_copies
            for level_stats, level_pool_group_ids in secondary_levels
            for pool_group_id in level_pool_group_ids
        )
        stats.secondary_peak_free_num_blocks = sum(
            peak_stats[pool_group_id].available
            for peak_stats, level_pool_group_ids in secondary_peak_levels
            for pool_group_id in level_pool_group_ids
        )
        stats.secondary_peak_used_num_blocks = sum(
            peak_stats[pool_group_id].unavailable
            for peak_stats, level_pool_group_ids in secondary_peak_levels
            for pool_group_id in level_pool_group_ids
        )
        stats.secondary_peak_evictable_num_blocks = sum(
            peak_stats[pool_group_id].evictable
            for peak_stats, level_pool_group_ids in secondary_peak_levels
            for pool_group_id in level_pool_group_ids
        )
        KVCacheManagerV2._apply_iteration_stats_delta(stats, delta, field_names)
        return stats

    def _collect_iteration_stats_deltas(
        self, raw_iteration_stats, life_cycle_metadata
    ) -> tuple[dict, dict, dict, dict]:
        reuse_deltas_by_window: dict[int, KVCacheIterationStatsDelta] = {}
        reuse_deltas_by_life_cycle: dict[int, KVCacheIterationStatsDelta] = {}
        pool_group_deltas_by_window: dict[int, KVCacheIterationStatsDelta] = {}
        pool_group_deltas: dict[int, KVCacheIterationStatsDelta] = {}

        for life_cycle_id, delta in raw_iteration_stats.items():
            pool_group_id, window_size, _ = life_cycle_metadata[int(life_cycle_id)]

            pool_group_delta = self._filter_iteration_stats_delta(
                delta, KV_CACHE_ITERATION_STATS_POOL_GROUP_FIELDS
            )
            self._add_iteration_stats_delta(pool_group_deltas, pool_group_id, pool_group_delta)
            if window_size is not None:
                self._add_iteration_stats_delta(
                    pool_group_deltas_by_window, window_size, pool_group_delta
                )

            reuse_delta = self._filter_iteration_stats_delta(
                delta, KV_CACHE_ITERATION_STATS_REUSE_FIELDS
            )
            if reuse_delta.empty:
                continue
            reuse_deltas_by_life_cycle[int(life_cycle_id)] = reuse_delta.copy()
            if window_size is not None:
                self._add_iteration_stats_delta(reuse_deltas_by_window, window_size, reuse_delta)

        return (
            reuse_deltas_by_window,
            reuse_deltas_by_life_cycle,
            pool_group_deltas_by_window,
            pool_group_deltas,
        )

    def _build_window_iteration_stats(
        self,
        window_size: int,
        pool_groups_by_window: dict[int, set[int]],
        windows_by_pool_group: dict[int, tuple[int, ...]],
        primary_stats,
        secondary_stats_by_level,
        primary_peak_stats,
        secondary_peak_stats_by_level,
        pool_group_delta,
        reuse_delta,
    ):
        pool_group_ids = tuple(
            pool_group_id
            for pool_group_id in pool_groups_by_window.get(window_size, set())
            if windows_by_pool_group.get(pool_group_id) == (window_size,)
        )
        stats = self._build_iteration_stats(
            pool_group_ids,
            (),
            primary_stats,
            secondary_stats_by_level,
            primary_peak_stats,
            secondary_peak_stats_by_level,
            pool_group_delta,
            KV_CACHE_ITERATION_STATS_POOL_GROUP_FIELDS,
        )
        self._apply_iteration_stats_delta(stats, reuse_delta, KV_CACHE_ITERATION_STATS_REUSE_FIELDS)
        return stats

    def _build_pool_group_iteration_stats(
        self,
        pool_group_id: int,
        windows_by_pool_group: dict[int, tuple[int, ...]],
        primary_stats,
        secondary_stats_by_level,
        primary_peak_stats,
        secondary_peak_stats_by_level,
        pool_group_delta,
    ) -> KVCacheV2PoolGroupIterationStats:
        primary_pool_group_stats = primary_stats[pool_group_id]
        return KVCacheV2PoolGroupIterationStats(
            pool_group_id=pool_group_id,
            slot_size=self._stats_slot_sizes(primary_pool_group_stats),
            window_sizes=windows_by_pool_group.get(pool_group_id, ()),
            stats=self._build_iteration_stats(
                (pool_group_id,),
                (),
                primary_stats,
                secondary_stats_by_level,
                primary_peak_stats,
                secondary_peak_stats_by_level,
                pool_group_delta,
                KV_CACHE_ITERATION_STATS_POOL_GROUP_FIELDS,
            ),
        )

    def _build_cold_pool_group_iteration_stats(
        self,
        life_cycle_metadata,
        primary_stats,
        secondary_stats_by_level,
        primary_peak_stats,
        secondary_peak_stats_by_level,
    ) -> dict[int, KVCacheV2PoolGroupIterationStats]:
        """Report every cold pool group in its own numbering, summed over all cold levels.

        The window and hot-pool-group views drop a cold group that spans several hot groups, since
        attributing it to any one of them would double count. This view has no such gap, so host and
        disk blocks are always accounted for somewhere.

        The returned ``pool_group_id`` is a *cold* pool-group index. It is unrelated to the hot index
        of the same name in the by-pool-group view, because hot and cold levels number their groups
        independently; ``window_sizes`` is the correlation key shared by both views.
        """
        # No cold tiers means nothing to report, and the pool-group mapping need not be queried.
        if not secondary_stats_by_level:
            return {}
        cold_members = self._cold_pool_group_membership()
        if not cold_members:
            return {}
        assert all(
            len(level_stats) == len(cold_members) for level_stats in secondary_stats_by_level
        )

        report: dict[int, KVCacheV2PoolGroupIterationStats] = {}
        for cold_pool_group_id, life_cycles in cold_members:
            level_ids = [(cold_pool_group_id,) for _ in secondary_stats_by_level]
            cold_stats = secondary_stats_by_level[0][cold_pool_group_id]
            window_sizes = {
                life_cycle_metadata[life_cycle_id][1]
                for life_cycle_id in life_cycles
                if life_cycle_metadata.get(life_cycle_id, (None, None, None))[1] is not None
            }
            report[cold_pool_group_id] = KVCacheV2PoolGroupIterationStats(
                pool_group_id=cold_pool_group_id,
                slot_size=self._stats_slot_sizes(cold_stats),
                window_sizes=tuple(sorted(window_sizes)),
                stats=self._build_iteration_stats(
                    (),
                    level_ids,
                    primary_stats,
                    secondary_stats_by_level,
                    primary_peak_stats,
                    secondary_peak_stats_by_level,
                    None,
                    KV_CACHE_ITERATION_STATS_POOL_GROUP_FIELDS,
                ),
            )
        return report

    def _build_attention_life_cycle_iteration_stats(
        self,
        life_cycle_id: int,
        life_cycle_metadata,
        primary_stats,
        secondary_stats_by_level,
        primary_peak_stats,
        secondary_peak_stats_by_level,
        reuse_delta,
        reused_blocks_by_level=None,
        connector_reused_blocks: int = 0,
    ) -> KVCacheV2LifeCycleIterationStats:
        pool_group_id, window_size, kind = life_cycle_metadata[life_cycle_id]
        assert kind == "attention"
        return KVCacheV2LifeCycleIterationStats(
            life_cycle_id=life_cycle_id,
            pool_group_id=pool_group_id,
            window_size=window_size,
            kind=kind,
            stats=self._build_iteration_stats(
                (),
                (),
                primary_stats,
                secondary_stats_by_level,
                primary_peak_stats,
                secondary_peak_stats_by_level,
                reuse_delta,
                KV_CACHE_ITERATION_STATS_REUSE_FIELDS,
            ),
            full_reused_blocks_by_level=(
                list(reused_blocks_by_level.full) if reused_blocks_by_level is not None else []
            ),
            partial_reused_blocks_by_level=(
                list(reused_blocks_by_level.partial) if reused_blocks_by_level is not None else []
            ),
            connector_reused_blocks=connector_reused_blocks,
        )

    @staticmethod
    def _build_ssm_life_cycle_iteration_stats(
        life_cycle_id: int,
        life_cycle_metadata,
        snapshot_delta,
    ) -> KVCacheV2SsmLifeCycleIterationStats:
        pool_group_id, window_size, kind = life_cycle_metadata[life_cycle_id]
        assert kind == "ssm"
        assert window_size is None
        return KVCacheV2SsmLifeCycleIterationStats(
            life_cycle_id=life_cycle_id,
            pool_group_id=pool_group_id,
            snapshot_stats=KVCacheV2SsmSnapshotIterationStats(
                iter_snapshot_lookups=snapshot_delta.iter_snapshot_lookups,
                iter_snapshot_hits=snapshot_delta.iter_snapshot_hits,
                iter_snapshot_misses=snapshot_delta.iter_snapshot_misses,
                iter_reused_tokens=snapshot_delta.iter_reused_tokens,
                iter_unreused_tokens=snapshot_delta.iter_unreused_tokens,
                iter_aligned_snapshot_hits=snapshot_delta.iter_aligned_snapshot_hits,
                iter_unaligned_snapshot_hits=snapshot_delta.iter_unaligned_snapshot_hits,
            ),
        )

    def host_slab_bytes(self) -> int:
        """Host bytes held by live page slabs in this process."""
        return live_slab_bytes()

    def take_page_table_stats(self) -> tuple[int, int, int, float]:
        """Return and reset the page-table conversions: reused, row updates, full builds, full ms."""
        return (0, 0, 0, 0.0)

    @staticmethod
    def _utilization(total: int, remaining: int) -> float | None:
        """Return ``1 - remaining / total``, or ``None`` for a pool without capacity."""
        return 1.0 - remaining / total if total else None

    def get_kv_cache_pool_utilization(self) -> dict[str, list[float | None] | None]:
        """Read per-pool-group utilization from CPU-side counters.

        Returns:
            ``"gpu"`` maps to ``1 - available / total`` per GPU pool group, where
            ``available`` counts free and evictable slots. ``"host"`` maps to the occupancy
            ``1 - free / total`` per host pool group, including evictable cached pages, or to
            ``None`` when there is no host tier. List positions are tier-local pool group ids;
            zero-capacity groups read ``None``. Disk tiers are not reported.
        """
        pool_utilization: dict[str, list[float | None] | None] = {
            "gpu": [
                self._utilization(stat.total, stat.available)
                for stat in self._get_storage_statistics(GPU_LEVEL)
            ],
            "host": None,
        }
        for level, tier in enumerate(self.impl.cache_tier_list):
            if tier == CacheTier.HOST_MEM:
                pool_utilization["host"] = [
                    self._utilization(stat.total, stat.free)
                    for stat in self._get_storage_statistics(CacheLevel(level))
                ]
        return pool_utilization

    def get_kv_cache_stats(self):
        kv_cache_stats = KvCacheStats()
        pool_group_stats = self._get_storage_statistics(GPU_LEVEL)
        max_num_blocks = sum(stat.total for stat in pool_group_stats)
        free_num_blocks = sum(stat.available for stat in pool_group_stats)
        committed_stats = self.impl.get_committed_stats()

        kv_cache_stats.max_num_blocks = max_num_blocks
        kv_cache_stats.free_num_blocks = free_num_blocks
        kv_cache_stats.used_num_blocks = max_num_blocks - free_num_blocks
        kv_cache_stats.tokens_per_block = self.tokens_per_block
        kv_cache_stats.alloc_total_blocks = committed_stats.alloc_total_blocks
        kv_cache_stats.alloc_new_blocks = committed_stats.alloc_new_blocks
        kv_cache_stats.reused_blocks = committed_stats.reused_blocks
        kv_cache_stats.missed_blocks = committed_stats.missed_blocks
        total = kv_cache_stats.reused_blocks + kv_cache_stats.missed_blocks
        kv_cache_stats.cache_hit_rate = (
            0.0
            if kv_cache_stats.reused_blocks == 0 or total == 0
            else kv_cache_stats.reused_blocks / total
        )
        kv_cache_stats.num_free_blocks_per_window_size = {
            window_size: sum(
                pool_group_stats[pool_group_id].available for pool_group_id in pool_group_ids
            )
            for window_size, pool_group_ids in self._storage_pool_groups_by_window().items()
        }
        # The memory estimate adds this back to the free memory it measured, so it
        # also counts the model-owned buffers reserved beside the pools.
        kv_cache_stats.allocated_bytes = self.impl.get_quota(GPU_LEVEL) + getattr(
            self, "_model_reserved_bytes", 0
        )

        return kv_cache_stats

    def get_primary_block_counts(self) -> tuple[int, int]:
        """Return used and total primary-tier blocks for routing-load sampling."""
        stats = self._get_storage_statistics(GPU_LEVEL)
        return (
            sum(pool.total - pool.available for pool in stats),
            sum(pool.total for pool in stats),
        )

    @staticmethod
    def _check_sparse_kv_offload_config(
        offload_config: SparseKvCacheOffloadConfig,
        kv_cache_config: KvCacheConfig,
        mapping: Mapping,
        *,
        spec_config: Optional["DecodingBaseConfig"],
    ) -> None:
        """Reject sparse KV cache offload settings any rank cannot honor.

        Host memory differs by node, so every rank calls this at the same point,
        and all of them raise when any rank cannot honor the settings.

        Raises:
            ValueError: KV pool rebalancing, speculative decoding or pipeline
                parallelism is enabled, or the host history size, with an explicit
                host cache tier, exceeds this rank's share of available host memory or
                the pinned-memory limit.
            RuntimeError: Another rank cannot honor the settings.
        """
        error: Optional[ValueError] = None
        host_history_size = offload_config.host_history_size
        if kv_cache_config.enable_kv_pool_rebalance:
            error = ValueError(
                "Sparse KV cache offload is incompatible with "
                "kv_cache_config.enable_kv_pool_rebalance=True: host-backed history pools "
                "take their pool group's slot count, so a rebalance would resize pinned host "
                "memory outside the host budget."
            )
        elif spec_config is not None:
            error = ValueError(
                "Sparse KV cache offload does not support speculative decoding: a sparse cache "
                "takes one input token per decode step. Remove speculative_config or disable "
                "sparse_attention_config.enable_kv_cache_offload."
            )
        elif mapping.pp_size > 1:
            error = ValueError(
                "Sparse KV cache offload does not support pipeline parallelism: its attention "
                "Batch seats one micro-batch's requests at a time, so each micro-batch's step "
                "would release the sparse caches of the others in flight. Set "
                "pipeline_parallel_size=1, or disable "
                "sparse_attention_config.enable_kv_cache_offload."
            )
        elif host_history_size is not None:
            limits = get_host_memory_limits(mapping)
            # An explicit host cache tier is pinned beside the offloaded history;
            # an automatic one is sized from what the history leaves.
            host_tier_size = max(0, kv_cache_config.host_cache_size or 0)
            pinned = (
                f"The KV cache offload host_history_size ({host_history_size / (1 << 30):.2f}GiB)"
            )
            if host_tier_size:
                pinned += (
                    f" plus kv_cache_config.host_cache_size ({host_tier_size / (1 << 30):.2f}GiB)"
                )
            if host_history_size + host_tier_size > limits.rank_share:
                error = ValueError(
                    f"{pinned} exceeds this rank's {limits.rank_share / (1 << 30):.2f}GiB share of "
                    f"available host memory ({limits.local_ranks} rank(s) on this node)."
                )
            elif host_history_size + host_tier_size > limits.memlock_limit:
                error = ValueError(
                    f"{pinned} exceeds the {limits.memlock_limit / (1 << 30):.2f}GiB "
                    "RLIMIT_MEMLOCK limit."
                )
        _raise_on_every_rank(error, mapping, "The sparse KV cache offload config check")

    def _setup_sparse_kv_offload(
        self, kv_cache_config: KvCacheConfig, max_seq_len: int, num_reserved_index_slots: int
    ) -> None:
        """Start host admission and report the capacity.

        A rank whose layers have no sparse buffers holds no host history. Every
        rank calls this at the same point. The manager keeps its host-backed pools
        within the host budget, or refuses to start, so they need no check here.

        Args:
            kv_cache_config: The KV cache configuration.
            max_seq_len: The longest request the executor accepts, before this
                manager clamps ``max_seq_len`` to what its pools hold.
            num_reserved_index_slots: Index slots reserved for persistent dummy
                requests, such as CUDA-graph padding.
        """
        host_pool_groups = self.get_host_backed_pool_groups()
        local_capacity_blocks = sys.maxsize
        if host_pool_groups:
            # Dummy requests hold history pages outside admission, so they are
            # kept out of what one request can be given.
            local_capacity_blocks = max(
                0,
                min(int(pool_group.num_slots) for pool_group in host_pool_groups)
                - self._get_dummy_history_blocks(num_reserved_index_slots),
            )
        # The executor rejects a request on arrival when its history can never
        # fit (get_request_kv_block_budget). Every rank must reject the same
        # requests, including a rank without sparse layers, or the ones that
        # admit alone wait in collectives the others never enter. So all of them
        # judge against the smallest pool.
        capacity_blocks = local_capacity_blocks
        if self.mapping.world_size > 1:
            capacity_blocks = Distributed.get(self.mapping).allreduce(
                capacity_blocks, op=ReduceOp.MIN
            )
        if capacity_blocks < sys.maxsize:
            self._host_history_capacity_blocks = capacity_blocks
            if not self.is_estimating_kv_cache:
                self._warn_if_host_history_rejects_requests(capacity_blocks, max_seq_len)
        if not host_pool_groups:
            return
        # With a level below the hot one, requests take history slots as they
        # decode, and the scheduler suspends one under pressure, demoting its
        # history. Without one, suspension frees nothing and a decode-only worker
        # cannot recompute, so admission reserves each request's history through
        # its last token instead. A remote level alone counts as none: it retires
        # when its donor dies, and admitted requests could then exhaust the slots.
        if not self._has_durable_tier_below_gpu:
            self._host_history_reservations = HostHistoryReservations(capacity_blocks)
        if not self.is_estimating_kv_cache:
            if self._host_tier_follows_history:
                self._grow_host_tier_into_unpinned_history()
            self._log_sparse_kv_offload_capacity(kv_cache_config)

    def _get_dummy_history_blocks(self, num_reserved_index_slots: int) -> int:
        """Return the history pages dummy requests may hold at once, outside admission.

        These are the CUDA-graph padding dummies, one per reserved index slot,
        an attention-DP dummy when attention DP is on, and the guard page when
        it is held. Each holds one token plus its draft and extra tokens.
        Offload rejects speculative decoding (``_check_sparse_kv_offload_config``),
        so padding uses one draft length and needs one dummy; the count relies
        on that.
        """
        num_dummies = (
            num_reserved_index_slots
            + int(self.mapping.enable_attention_dp)
            + int(_GUARD_PAGE_REQUEST_ID in self.kv_cache_map)
        )
        tokens_per_dummy = 1 + 2 * self.max_total_draft_tokens + self._kv_alloc_extra_tokens
        return num_dummies * ceil_div(tokens_per_dummy, self.tokens_per_block)

    def _warn_if_host_history_rejects_requests(
        self, capacity_blocks: int, max_seq_len: int
    ) -> None:
        """Warn when the smallest host history pool cannot hold a ``max_seq_len`` request.

        Requests of up to ``max_seq_len`` tokens reach the executor, which
        rejects on arrival those whose history does not fit.
        """
        needed_blocks = ceil_div(max_seq_len + self._kv_alloc_extra_tokens, self.tokens_per_block)
        if capacity_blocks >= needed_blocks:
            return
        max_request_tokens = capacity_blocks * self.tokens_per_block - self._kv_alloc_extra_tokens
        logger.warning(
            f"Sparse KV cache offload rejects requests whose prompt and max_tokens exceed "
            f"{max_request_tokens} tokens: the smallest host history pool has room for "
            f"{capacity_blocks} blocks of {self.tokens_per_block} tokens, and a request of "
            f"max_seq_len={max_seq_len} tokens needs {needed_blocks}. Raise "
            "sparse_attention_config.kv_cache_offload_config.host_history_size or the device KV "
            "cache budget, or lower max_seq_len."
        )

    def _warn_if_lower_tiers_cannot_take_history(self, cache_tiers: List[CacheTierConfig]) -> None:
        """Warn when the tiers below the GPU may be too small for suspension to free history.

        With a level below the hot one, admission does not reserve history, so
        pressure is relieved by suspending a request and demoting its history. A
        lower level smaller than one ``max_seq_len`` request's history may not
        take a victim whole. Running with no lower level is reported once the
        manager is built.
        """
        lower_tiers = cache_tiers[1:]
        if not lower_tiers:
            return
        largest = max(int(tier.quota) for tier in lower_tiers)
        if largest < self._host_history_floor_bytes:
            logger.warning(
                f"The largest cache tier below the GPU holds {largest / (1 << 20):.1f}MiB, less "
                f"than the {self._host_history_floor_bytes / (1 << 20):.1f}MiB of offloaded "
                "history one max_seq_len request can hold. Suspending a request under pressure "
                "may not free its history slots. Raise kv_cache_config.host_cache_size or "
                "kv_cache_config.disk_cache_size."
            )

    def _log_sparse_kv_offload_capacity(self, kv_cache_config: KvCacheConfig) -> None:
        """Log how many requests fit, which limit binds, and the batch size that fits."""
        config = self.kv_cache_manager_py_config
        num_tokens = self._get_sparse_offload_seq_len(kv_cache_config)
        host_bytes_per_request = sparse_history_bytes_per_block(config.layers) * ceil_div(
            num_tokens, self.tokens_per_block
        )
        capacity = solve_sparse_offload_capacity(
            num_tokens=num_tokens,
            max_batch_size=self.max_batch_size,
            # The device quota counts only device-backed pools.
            gpu_pool_bytes=self.impl.get_quota(GPU_LEVEL),
            host_pool_bytes=self._get_host_backed_pool_bytes(),
            host_budget_bytes=self._host_history_budget,
            gpu_bytes_per_request=self.get_request_device_bytes(num_tokens),
            fixed_gpu_bytes_per_request=self.get_request_device_bytes(0),
            host_bytes_per_request=host_bytes_per_request,
            arenas=sparse_arena_shapes(config.layers, tokens_per_block=config.tokens_per_block),
            num_leases=self.max_batch_size,
            batch_buffer_bytes=self._sparse_batch_buffer_bytes,
        )
        logger.info(capacity.describe())
        if capacity.fits < self.max_batch_size:
            logger.warning(
                f"Only {capacity.fits} of max_batch_size={self.max_batch_size} requests of "
                f"{num_tokens} tokens fit, limited by {capacity.limited_by} memory; the rest "
                "wait for capacity."
            )

    def get_request_device_bytes(self, num_tokens: int) -> int:
        """Return the device pool bytes one decoding request of ``num_tokens`` tokens holds.

        Excludes the request's sparse cache lease. With sparse KV cache offload,
        it must also leave out the history that lives in host memory, as the
        quota estimators do; a manager with its own estimators overrides this.
        """
        layer_sizes, attention_windows = self._get_runtime_cache_size_layer_components()
        _, size_per_token, size_per_request = _estimate_cache_size_components(
            layer_sizes,
            attention_windows,
            self.tokens_per_block,
            scratch=False,
            generation_capacity_headroom=self._generation_kv_capacity_headroom,
        )
        return int(num_tokens * size_per_token + size_per_request)

    def _get_host_backed_pool_bytes(self) -> int:
        """Return the bytes of the hot pools whose pages are pinned host memory.

        The native count includes how each pool rounds its size to the host grain,
        so it is what the host budget pays for.
        """
        medium = self.impl.sparse_backing_medium()
        return 0 if medium is None else int(self.impl.get_num_bytes(GPU_LEVEL, medium))

    def get_host_backed_pool_groups(self) -> list:
        """Return the hot pool groups that hold host-backed pools.

        A sparse buffer's pool is host memory mapped into the device address
        space. It shares its pool group, and so the group's slot count, with the
        device-backed pools of the same life cycle; each pool reports its medium.

        Returns:
            The ``PoolGroupDesc`` of each hot pool group with a host-backed pool.
        """
        return [
            pool_group
            for pool_group in self.impl.pool_group_descs
            if any(pool.storage_medium != CacheTier.GPU_MEM for pool in pool_group.pools)
        ]

    def flush_iteration_events(self):
        event_manager = self.event_manager
        if event_manager is not None:
            event_manager.flush_iteration_events()

    def get_latest_events(self, timeout_ms: Optional[float] = None):
        # Streaming publishing pushes events out-of-band; in that mode the event
        # manager's get_latest_events returns [], so the buffered pull path
        # degrades cleanly instead of raising. Snapshot event_manager once so a
        # concurrent shutdown cannot turn it into None between the check and use.
        event_manager = self.event_manager
        if event_manager is None:
            return []
        return event_manager.get_latest_events(timeout_ms)

    @property
    def streaming_kv_events_enabled(self) -> bool:
        return isinstance(self.event_manager, StreamingKVCacheEventManager)

    def get_iteration_stats(self):
        if not self.enable_stats:
            return None

        disk_prefetch_blocks = self.impl.get_and_reset_iteration_disk_prefetch_blocks()
        cached_tokens_by_level = self.impl.get_and_reset_iteration_cached_tokens_by_level()
        connector_cached_tokens = self.impl.get_and_reset_iteration_connector_cached_tokens()
        reused_blocks_by_level = self.impl.get_and_reset_iteration_reused_blocks_by_level()
        connector_reused_blocks = self.impl.get_and_reset_iteration_connector_reused_blocks()

        life_cycle_metadata = self._stats_life_cycle_metadata()
        pool_groups_by_window = self._storage_pool_groups_by_window()
        windows_by_pool_group = self._windows_by_pool_group(pool_groups_by_window)
        raw_iteration_stats = self.impl.get_and_reset_iteration_stats()
        raw_ssm_snapshot_iteration_stats = self.impl.get_and_reset_ssm_snapshot_iteration_stats()
        suspended_requests, resumed_requests = (
            self.impl.get_and_reset_iteration_suspend_resume_stats()
        )
        num_cache_levels = len(self.impl.cache_tier_list)
        peak_stats_by_level = self._get_and_reset_iteration_peak_block_stats_by_level(
            num_cache_levels
        )
        primary_peak_stats = peak_stats_by_level[GPU_LEVEL]
        secondary_peak_stats_by_level = list(peak_stats_by_level[GPU_LEVEL + 1 :])
        (
            reuse_deltas_by_window,
            reuse_deltas_by_life_cycle,
            pool_group_deltas_by_window,
            pool_group_deltas,
        ) = self._collect_iteration_stats_deltas(raw_iteration_stats, life_cycle_metadata)

        windows = set(pool_groups_by_window)
        windows.update(reuse_deltas_by_window)
        windows.update(pool_group_deltas_by_window)
        primary_stats = self._get_storage_statistics(GPU_LEVEL)
        secondary_stats_by_level = [
            self._get_storage_statistics(CacheLevel(level)) for level in range(1, num_cache_levels)
        ]

        stats_by_window = {
            window_size: self._build_window_iteration_stats(
                window_size,
                pool_groups_by_window,
                windows_by_pool_group,
                primary_stats,
                secondary_stats_by_level,
                primary_peak_stats,
                secondary_peak_stats_by_level,
                pool_group_deltas_by_window.get(window_size),
                reuse_deltas_by_window.get(window_size),
            )
            for window_size in sorted(windows)
        }

        all_pool_group_ids = set(range(len(primary_stats)))
        pool_group_ids = sorted(
            all_pool_group_ids | set(windows_by_pool_group) | set(pool_group_deltas)
        )
        stats_by_pool_group = {
            pool_group_id: self._build_pool_group_iteration_stats(
                pool_group_id,
                windows_by_pool_group,
                primary_stats,
                secondary_stats_by_level,
                primary_peak_stats,
                secondary_peak_stats_by_level,
                pool_group_deltas.get(pool_group_id),
            )
            for pool_group_id in pool_group_ids
        }

        stats_by_life_cycle = {
            life_cycle_id: self._build_attention_life_cycle_iteration_stats(
                life_cycle_id,
                life_cycle_metadata,
                primary_stats,
                secondary_stats_by_level,
                primary_peak_stats,
                secondary_peak_stats_by_level,
                reuse_delta,
                reused_blocks_by_level.get(life_cycle_id),
                connector_reused_blocks.get(life_cycle_id, 0),
            )
            for life_cycle_id, reuse_delta in sorted(reuse_deltas_by_life_cycle.items())
        }
        for life_cycle_id, snapshot_delta in sorted(raw_ssm_snapshot_iteration_stats.items()):
            assert int(life_cycle_id) not in stats_by_life_cycle
            stats_by_life_cycle[int(life_cycle_id)] = self._build_ssm_life_cycle_iteration_stats(
                int(life_cycle_id),
                life_cycle_metadata,
                snapshot_delta,
            )
        stats_by_life_cycle = dict(sorted(stats_by_life_cycle.items()))

        return KVCacheV2IterationStatsReport(
            stats_by_window,
            stats_by_pool_group,
            stats_by_life_cycle,
            self._build_cold_pool_group_iteration_stats(
                life_cycle_metadata,
                primary_stats,
                secondary_stats_by_level,
                primary_peak_stats,
                secondary_peak_stats_by_level,
            ),
            suspended_requests=suspended_requests,
            resumed_requests=resumed_requests,
            disk_prefetch_blocks=disk_prefetch_blocks,
            cached_tokens_by_level=list(cached_tokens_by_level),
            cache_level_tiers=self._stats_cache_level_tier_names(),
            num_conversations=(
                self.conversation_manager.num_conversations
                if self.conversation_manager is not None
                else None
            ),
            storage_stats=[
                {
                    "cacheLevel": level,
                    "poolGroupId": pool_group_id,
                    "slotSize": self._stats_slot_sizes(stats),
                    "totalNumBlocks": int(stats.total),
                    "freeNumBlocks": int(stats.free),
                    "evictableNumBlocks": int(stats.evictable),
                    **{
                        key: value
                        for key, attr in (
                            ("restoredBlocks", "restored_blocks"),
                            ("evictedBlocks", "evicted_blocks"),
                            ("capacityDroppedBlocks", "capacity_dropped_blocks"),
                            ("priorityDroppedBlocks", "priority_dropped_blocks"),
                        )
                        if (value := getattr(stats, attr, None)) is not None
                    },
                }
                for level, level_stats in enumerate([primary_stats, *secondary_stats_by_level])
                for pool_group_id, stats in enumerate(level_stats)
            ],
            connector_cached_tokens=(
                connector_cached_tokens if self._connector_reports_cached_tokens() else None
            ),
            alignment_forfeited_tokens=self._take_alignment_forfeit(),
        )

    def _connector_reports_cached_tokens(self) -> bool:
        """Whether a KV connector can serve prompt tokens, so its cache tier is reported."""
        return (
            self.kv_connector_manager is not None
            and not self.is_draft
            and not self.kv_connector_manager.capacity_only
        )

    def get_block_ids_per_seq(self, request_ids: List[int]) -> torch.Tensor:
        if self.layer_specs is not None:
            block_ids_per_seq = self.get_batch_cache_indices(request_ids, raw_indices=True)
            div_factor = 1
        else:
            block_ids_per_seq = self.get_batch_cache_indices(request_ids)
            div_factor = self.num_local_layers
            if self.kv_factor > 1 and self._index_scale_ints[0] % self.kv_factor != 0:
                div_factor = 1
        block_ids_per_seq_tensors = [
            torch.tensor(
                [i // div_factor if i != BAD_PAGE_INDEX else 0 for i in sublist],
                dtype=torch.int,
            )
            for sublist in block_ids_per_seq
        ]
        padded_tensor = torch.nn.utils.rnn.pad_sequence(
            block_ids_per_seq_tensors, batch_first=True, padding_value=0
        )
        return padded_tensor

    def add_dummy_requests(
        self,
        request_ids: List[int],
        # Note that token_nums should be past_kv_len + input_len (without
        # spec decoding). The draft tokens will be added in this function,
        # so we don't need to take care of it in the caller. When preparing
        # token_nums, we should not take the draft tokens into account, so
        # don't use the kv_cache_manager.max_seq_len, which includes both
        # extra tokens and draft tokens.
        token_nums: Optional[List[int]] = None,
        is_gen: bool = False,
        # Materialize the blocks backing the declared history instead of treating it as
        # already committed. Only meaningful together with is_gen.
        #
        # Set when the caller writes the history itself and needs those blocks backed,
        # instead of letting sliding-window pools keep only the last window_size.
        materialize_history: bool = False,
        max_num_draft_tokens: int = 0,
        kv_reserve_draft_tokens: Optional[int] = None,
        use_mrope: bool = False,
        max_beam_width: int = 1,
        encoder_output_lens: Optional[List[int]] = None,
        draft_kv_cache_manager: Optional["BaseResourceManager"] = None,
        capture_sampling_params: Optional[SamplingParams] = None,
        locality_domain_ids: Optional[List[int | None]] = None,
    ):
        """Create dummy requests with allocated target and optional draft KV caches.

        ``token_nums`` specifies history plus input length, excluding draft
        tokens; extra KV tokens are reserved internally. With ``is_gen=True``,
        requests enter generation state and
        reserve draft capacity. ``kv_reserve_draft_tokens`` overrides this
        reserve without changing the ``max_num_draft_tokens`` proposal length.
        ``materialize_history=True`` also backs the declared generation history
        with blocks instead of using the committed-history capacity hint.
        Under Helix, these lengths and capacities are global; generation requests
        expose rank-local prompt histories and a shared global token position.

        Returns:
            Requests in ``request_ids`` order, or ``None`` when cache creation,
            resume, resize, or beam expansion reports insufficient capacity.
            These failure returns release resources allocated by this call;
            unexpected exceptions propagate.

        The caller must release each returned request with ``free_resources``
        on this manager and the supplied draft manager when it is no longer
        needed, including when subsequent warmup or graph capture fails.
        """
        if locality_domain_ids is not None:
            assert len(locality_domain_ids) == len(request_ids), (
                "locality_domain_ids must have the same length as request_ids"
            )
        if draft_kv_cache_manager is self:
            draft_kv_cache_manager = None
        _kv_draft = (
            kv_reserve_draft_tokens if kv_reserve_draft_tokens is not None else max_num_draft_tokens
        )

        beam_width = max_beam_width
        keep_cache_scope = getattr(self, "_fhr_keep_cache_scope", None)
        if isinstance(
            keep_cache_scope, _ForwardHotReloadKeepCacheScope
        ) and not keep_cache_scope.admit(
            token_nums,
            len(request_ids),
            is_gen,
            max_num_draft_tokens,
            _kv_draft,
            beam_width,
        ):
            # Would exceed the bounded keep-cache slot budget: report insufficient capacity.
            return None
        requests = []

        def release_resources(
            current_request: LlmRequest, free_draft_resources: bool = False
        ) -> None:
            for req in requests:
                self.free_resources(req)
            self.free_resources(current_request)
            if draft_kv_cache_manager is not None:
                for req in requests:
                    draft_kv_cache_manager.free_resources(req)
                if free_draft_resources:
                    draft_kv_cache_manager.free_resources(current_request)

        for i, req_id in enumerate(request_ids):
            # exact choice of n can be ignored for dummy requests
            sampling_params = SamplingParams(
                n=beam_width,
                best_of=beam_width,
                use_beam_search=beam_width > 1,
                temperature=capture_sampling_params.temperature
                if capture_sampling_params is not None
                else None,
                top_k=capture_sampling_params.top_k
                if capture_sampling_params is not None
                else None,
                top_p=capture_sampling_params.top_p
                if capture_sampling_params is not None
                else None,
                min_p=capture_sampling_params.min_p
                if capture_sampling_params is not None
                else None,
            )
            # Here 1+max_num_draft_tokens is used to extend the prompt length to
            # a non-zero number to skip illegal memory access issue in MLA kernel
            # during warmup.
            token_num = token_nums[i] if token_nums is not None else 1 + max_num_draft_tokens
            if self._has_cp_helix and is_gen:
                # Keep one global history token before the generation input.
                token_num = max(token_num, 2)
            # token_num - 1 is the past history length in generation.
            history_hint = max(0, token_num - 1) if is_gen and not materialize_history else None
            encoder_output_len = encoder_output_lens[i] if encoder_output_lens is not None else None
            encoder_input_tokens = (
                [1] * encoder_output_len if encoder_output_len is not None else None
            )
            request_token_num = token_num
            if is_gen and self._has_cp_helix:
                # The ledger reserves global tokens; the decoder's token list
                # contains this rank's prompt history plus the generation input.
                request_token_num = self._helix_local_len(token_num - 1) + 1
            # Token 1 prevents NaN values during warmup in models such as DeepSeek.
            input_tokens = [1] * request_token_num
            request_locality_domain_id = None
            if locality_domain_ids is not None:
                request_locality_domain_id = locality_domain_ids[i]
            if request_locality_domain_id is None and self.num_locality_domains > 1:
                # Dummies are freed within the iteration, so they take no part in the placement load.
                request_locality_domain_id = self._next_locality_domain
                self._next_locality_domain = (
                    request_locality_domain_id + 1
                ) % self.num_locality_domains
            req = LlmRequest(
                request_id=req_id,
                max_new_tokens=1,
                input_tokens=input_tokens,
                sampling_config=sampling_params._get_sampling_config(),
                is_streaming=False,
                encoder_input_tokens=encoder_input_tokens,
                locality_domain_id=request_locality_domain_id,
                encoder_output_len=encoder_output_len,
            )
            req.is_dummy_request = True
            req.paged_kv_block_ids = []
            expected_prompt_length = token_num - 1 if is_gen else token_num
            # Dummy caches skip the prefix lookup and never commit, so they
            # neither claim nor publish real prefixes (see _create_kv_cache).
            kv_cache = self._create_kv_cache(
                req.py_request_id,
                req.lora_task_id,
                input_tokens,
                is_dummy=req.is_dummy,
                expected_prompt_length=expected_prompt_length,
                locality_domain_id=request_locality_domain_id,
            )
            # Saturated IndexMapper (e.g. disagg gen trans in progress)
            # returns None; retry next iter.
            if kv_cache is None:
                release_resources(req)
                return None
            assert kv_cache.num_committed_tokens == 0
            success = KVCacheManagerV2._resume_with_prealloc_reclaim(
                self, req.py_request_id, kv_cache, self._stream.cuda_stream
            )
            if not success:
                release_resources(req)
                return None
            dummy_capacity = token_num + self._kv_alloc_extra_tokens
            if is_gen and not materialize_history:
                kv_cache.enable_swa_scratch_reuse = False
            # Need to hint the committed history to activate stale-block
            # optimization and match the solver's pool budget.
            success = KVCacheManagerV2._resize_with_prealloc_reclaim(
                self, req.py_request_id, kv_cache, dummy_capacity, history_hint
            )
            if not success:
                release_resources(req)
                return None
            draft_kv_cache = None
            if draft_kv_cache_manager is not None:
                draft_locality_domain_id = draft_kv_cache_manager._request_locality_domain_id(req)
                draft_kv_cache = draft_kv_cache_manager._create_kv_cache(
                    req.py_request_id,
                    req.lora_task_id,
                    input_tokens,
                    is_dummy=req.is_dummy,
                    expected_prompt_length=expected_prompt_length,
                    locality_domain_id=draft_locality_domain_id,
                )
                if draft_kv_cache is None:
                    release_resources(req)
                    return None
                assert (
                    getattr(draft_kv_cache, "locality_domain_id", None) == draft_locality_domain_id
                )
                success = draft_kv_cache.resume(draft_kv_cache_manager._stream.cuda_stream)
                if not success:
                    release_resources(req, free_draft_resources=True)
                    return None
                # Same history hint as the target cache above: a sliding-window
                # draft pool then backs only the dummy's window, not its whole
                # length. The hint exceeds the window only for the
                # longest-length warmup dummies, which run before any request
                # holds a draft page.
                success = draft_kv_cache.resize(dummy_capacity, history_length=history_hint)
                if not success:
                    release_resources(req, free_draft_resources=True)
                    return None

            if is_gen:
                req.state = LlmRequestState.GENERATION_IN_PROGRESS
                req.prompt_len = token_num - 1
                req.py_prompt_len = req.prompt_len
                req.py_draft_tokens = [1] * max_num_draft_tokens
                if self._has_cp_helix:
                    # Match real Helix requests: every rank carries one
                    # generation input, but only its owner appends that input
                    # to the rank-local cache. Speculative packing derives the
                    # shared global position from these prompt/token counts.
                    req.total_input_len_cp = token_num - 1
                    req.prompt_len = request_token_num - 1
                    req.py_prompt_len = req.prompt_len
                    self._set_helix_rank_fields(req)
                    req.py_decoding_iter = 1
                if not self._ensure_generation_beam_width(req, kv_cache):
                    release_resources(req, free_draft_resources=draft_kv_cache is not None)
                    return None
                # token_num already includes the current generation input.
                new_capacity = kv_cache.capacity + _kv_draft
                success = KVCacheManagerV2._resize_with_prealloc_reclaim(
                    self, req.py_request_id, kv_cache, new_capacity, history_hint
                )
                if not success:
                    release_resources(req, free_draft_resources=draft_kv_cache is not None)
                    return None
                if draft_kv_cache is not None:
                    if not draft_kv_cache_manager._ensure_generation_beam_width(
                        req, draft_kv_cache
                    ):
                        release_resources(req, free_draft_resources=True)
                        return None
                    success = (
                        draft_kv_cache.resize(new_capacity, history_length=history_hint)
                        if draft_kv_cache_manager._draft_pool_fixes
                        else draft_kv_cache.resize(new_capacity)
                    )
                    if not success:
                        release_resources(req, free_draft_resources=True)
                        return None

            if (
                self._reserves_completion or self._reserves_disagg_completion
            ) and not self._reserve_padding_forward(req, kv_cache, is_gen):
                release_resources(req, free_draft_resources=draft_kv_cache is not None)
                return None

            if use_mrope:
                _populate_dummy_mrope_config(req, token_num, is_gen)
            requests.append(req)

        if keep_cache_scope is not None:
            for req in requests:
                keep_cache_scope.record_request(req)
        return requests

    def try_commit_blocks(self, request: LlmRequest) -> None:
        should_block_reuse = (
            self.enable_block_reuse
            and self._can_publish_block_reuse
            and not request.is_dummy_request
        )
        if not should_block_reuse:
            return

        kv_cache = self.kv_cache_map.get(request.py_request_id)
        if kv_cache is None:
            return

        commit_end = request.context_current_position
        if commit_end > kv_cache.num_committed_tokens:
            tokens = self._augment_tokens_for_block_reuse(
                self._reuse_token_source(request),
                request,
                start=kv_cache.num_committed_tokens,
                end=commit_end,
            )
            # TODO: On a disaggregated prefill server, pass is_end=True for
            # the last context chunk to improve performance.
            kv_cache.commit(tokens)
        keep_committing = self._can_commit_generation_blocks(request)
        if request.context_remaining_length == 0 and not keep_committing:
            kv_cache.stop_committing()

    def _can_commit_generation_blocks(self, request: LlmRequest) -> bool:
        """Whether decode KV remains a valid reusable logical prefix."""
        return (
            self.enable_block_reuse
            and self.block_reuse_policy == BlockReusePolicy.ALL_REUSABLE
            and not self.kv_compression_manages_history
            # The overlap loop can hand page IDs to an async connector save
            # before this update. Committing can rebase those pages, so keep
            # connector-managed caches prompt-only until save ordering supports it.
            and self.kv_connector_manager is None
            # The KV cache lender assumes only prompt blocks are committed.
            and self._sharing is None
            and not self.is_draft
            # Committed blocks keep only beam 0, but beams diverge in decode.
            and self.max_beam_width == 1
            and not request.is_dummy_request
            and not request.is_context_only_request
        )

    def try_commit_generation_blocks(self, request: LlmRequest) -> None:
        """Commit the stable KV prefix produced by generation forwards."""
        should_commit = (
            self._can_commit_generation_blocks(request)
            and request.state != LlmRequestState.CONTEXT_INIT
        )
        if not should_commit:
            return

        kv_cache = self.kv_cache_map.get(request.py_request_id)
        if kv_cache is None:
            return

        # The newest sampled token has no KV until the next forward pass.
        stable_token_count = request.max_beam_num_tokens - 1
        is_end = request.state == LlmRequestState.GENERATION_COMPLETE
        start = kv_cache.num_committed_tokens
        if stable_token_count > start:
            tokens = self._reuse_token_source(request)
            if start >= request.prompt_len:
                # Multimodal items live in the prompt, so generated text needs no digests.
                tokens = tokens[start:stable_token_count]
            else:
                # A generation-only request may still have an uncommitted prompt suffix.
                tokens = self._augment_tokens_for_block_reuse(
                    tokens, request, start=start, end=stable_token_count
                )
            kv_cache.commit(tokens, is_end=is_end)
        elif is_end:
            kv_cache.commit([], is_end=True)

    def release_index_slot(self, request_id: int) -> None:
        """Release IndexMapper slot early while keeping KV cache blocks allocated.

        After prefill completes on a context-only worker, the IndexMapper slot
        (used for host_kv_cache_block_offsets during model forward) is no longer
        needed.  Releasing it early allows new requests to be scheduled while
        the KV cache blocks are still being transferred via NIXL/UCX.
        """
        kv_cache = self.kv_cache_map.get(request_id)
        if self.is_draft and (kv_cache is None or request_id in self._early_freed_index_requests):
            # The draft mirror only holds a slot for requests it actually
            # mirrored, and the target may release the same request twice.
            return
        if kv_cache is not None:
            for beam_idx in range(int(kv_cache.beam_width)):
                for pool_idx in range(self.num_pools):
                    kv_cache.set_base_page_index_buf(BeamIndex(beam_idx), pool_idx, None)
        self.index_mapper.remove_sequence(request_id)
        self._early_freed_index_requests.add(request_id)

    def _remove_kv_cache(self, request_id: int) -> None:
        """Forget a sequence made by `_create_kv_cache`: drop it from the map,
        close it, clear its stats exclusion and free its index slot. Calling
        this again for the same id does nothing."""
        self._clear_deferred_tracking(request_id)
        kv_cache = self.kv_cache_map.pop(request_id, None)
        if kv_cache is None:
            self.impl.clear_stats_excluded(request_id)
            return
        kv_cache.discard_pending_stats()
        if self._sharing is not None:
            self._sharing._on_free(request_id, kv_cache)
        self._mixed_precision_low_prefix_len.pop(request_id, None)
        if self.num_locality_domains > 1:
            self._locality_domain_load[kv_cache.locality_domain_id] -= 1
        kv_cache.close()
        self.impl.clear_stats_excluded(request_id)
        if request_id in self._early_freed_index_requests:
            self._early_freed_index_requests.discard(request_id)
        else:
            self.index_mapper.remove_sequence(request_id)

    def _add_remote_level(self, remote_config: RemoteCacheConfig, cache_tiers: list) -> None:
        """Start this rank's donation, unless it was started before, and append the remote cache level to
        `cache_tiers`.

        Both happen once per rank, in the target manager; a draft manager only counts the
        donation in its automatic host tier."""
        if self.is_draft:
            return
        from .remote_donor import (
            check_remote_capacity,
            ensure_rendezvous_directory,
            nixl_ucx_backend_params,
            resolve_rendezvous_directory,
            resolve_ucx_devices,
            start_donation,
        )

        remote_dir = resolve_rendezvous_directory(remote_config.directory)
        ensure_rendezvous_directory(remote_dir)
        transport = remote_config.transport
        nixl = isinstance(transport, RemoteNixlTransportConfig)
        agent_backend_params = (
            nixl_ucx_backend_params(resolve_ucx_devices(transport.ucx_devices))
            if isinstance(transport, RemoteNixlTransportConfig)
            else {}
        )
        if isinstance(transport, RemoteNixlTransportConfig) and transport.num_workers is not None:
            agent_backend_params["num_workers"] = str(transport.num_workers)
        if remote_config.donor is not None and self._remote_donor is None:
            if _donor_skipped_for_rank(self.mapping, remote_config):
                logger.info(
                    f"KVCM2 remote donor: skipping donation on rank "
                    f"{self.mapping.rank} (not in donor.ranks="
                    f"{sorted(_donor_ranks(remote_config) or ())})"
                )
            else:
                # This rank's memory joins the pool before its own cache exists: clients wait for donors.
                self._remote_donor = start_donation(
                    remote_config,
                    torch.cuda.current_device(),
                    prefer_gpu_numa_node=self._donation_prefers_gpu_node,
                )
        level = remote_config.level
        if level is not None:
            if level.expected is not None:
                check_remote_capacity(
                    remote_dir,
                    level.expected.num_donors,
                    level.expected.claim_size,
                    transport=transport.kind,
                    timeout_s=level.donor_wait_timeout_s,
                    log=logger.info,
                )
            # The remote level goes below the host tier.
            cache_tiers.append(
                RemoteCacheTierConfig(
                    quota=level.size,
                    path=remote_dir,
                    wait_timeout_ms=math.ceil(level.donor_wait_timeout_s * 1000),
                    expected_donors=level.expected.num_donors if level.expected is not None else 0,
                    pool_ratio=list(level.pool_ratio or []),
                    # How pages move is declared apart from the memory.
                    transfer=RemoteTransferConfig(
                        transport=RemoteTransport[transport.kind.upper()],
                        # Fabric copies run on the stream and are not timed: the binding's default.
                        timeout_ms=math.ceil(transport.transfer_timeout_s * 1000)
                        if nixl
                        else RemoteTransferConfig().timeout_ms,
                        backend_params=agent_backend_params,
                    ),
                    num_io_threads=level.io_threads,
                    keep_copy_after_restore=level.keep_copy_after_restore,
                    write_through=level.write_through,
                    protected_copy_fraction=level.protected_copy_fraction,
                    staging_buffer_bytes=level.staging_buffer_size,
                )
            )
            logger.info(
                f"KV cache manager v2 remote cache quota set to "
                f"{level.size / (1 << 30):.2f}GiB via {remote_dir} ({transport.kind}, "
                f"io_threads={level.io_threads}, write_through={level.write_through}, "
                f"keep_copy_after_restore={level.keep_copy_after_restore}, "
                f"staging_buffer_size={level.staging_buffer_size})"
            )

    def _report_unstarted_donation(self, error: BaseException) -> None:
        """Leave the failure marker of this rank's planned donation now if it never started, before the init-status
        collective: peers waiting in check_remote_capacity for this donor then stop at once, instead of after
        donor_wait_timeout_s with no word of this error. A started donation reports through its donor."""
        if self._remote_donor is None:
            self._close_remote_donor(error)

    def _abandon_construction(self, error: BaseException) -> None:
        """Undo a construction that raised `error`: withdraw the donation with it, whose failure marker tells the
        peers counting on this donor to stop waiting, and shut the runtime down, which returns this rank's remote
        chunk claims now rather than at garbage collection. The caches construction opened (the guard page's) close
        first: the runtime's shutdown refuses while one is open."""
        self._close_remote_donor(error)
        impl = self.__dict__.get("impl")
        if impl is not None:
            for kv_cache in list(self.__dict__.get("kv_cache_map", {}).values()):
                try:
                    kv_cache.close()
                except Exception as close_error:  # noqa: BLE001 - `error` is the one to report
                    logger.warning(
                        f"KV cache manager v2: closing a cache after a failed construction failed: {close_error!r}"
                    )
            try:
                with _host_memory_release_scope():
                    impl.shutdown()  # a no-op when it is shut down already
                    _unregister_live_host_tier_quota(self)
            except Exception as shutdown_error:  # noqa: BLE001 - `error` is the one to report
                logger.warning(
                    f"KV cache manager v2: shutting down after a failed construction failed: {shutdown_error!r}"
                )

    def _close_remote_donor(self, error: Optional[BaseException] = None) -> None:
        """Withdraw this rank's donation: clients still holding its chunks fail their next transfer. With `error`, leave
        the donation's failure marker too, also for a donation that never started, so that peers stop waiting for it."""
        donor, self._remote_donor = self._remote_donor, None
        self._startup_remote_donor = None
        planned, self._planned_donation = self._planned_donation, None
        if donor is not None:
            donor.close(error)
        elif error is not None and planned is not None:
            from .remote_donor import publish_donation_failure

            publish_donation_failure(planned, error)

    def enable_deferred_close(self, enabled: bool) -> None:
        """Turn the deferred close of finished generation-only requests on or off
        (the overlap executor's switch). Turning it off runs any closes still pending."""
        if not enabled:
            self.flush_deferred_closes()
        self._defer_close_enabled = bool(enabled) and not self.is_draft

    def _defer_remove_kv_cache(self, request_id: int) -> bool:
        """`_remove_kv_cache` except for the close, which `flush_deferred_closes` runs later.

        The index slot is released now (detached first, so the close never writes a reused row);
        the pages are not. Returns False when there is nothing to defer."""
        kv_cache = self.kv_cache_map.get(request_id)
        if kv_cache is None:
            return False
        if request_id not in self._early_freed_index_requests:
            self.release_index_slot(request_id)
        # Nothing of the id is left to free, so a new request with the same id takes the normal path.
        self._early_freed_index_requests.discard(request_id)
        self.kv_cache_map.pop(request_id, None)
        kv_cache.discard_pending_stats()
        if isinstance(self._deferred_closes, tuple):
            self._deferred_closes = deque()
        self._deferred_closes.append((request_id, kv_cache))
        return True

    def flush_deferred_closes(self) -> bool:
        """Close the KvCaches `_defer_remove_kv_cache` left open, oldest first.

        Returns whether any was pending. A close that raises leaves the later ones queued; its own
        request is forgotten all the same.
        """
        if not self._deferred_closes:
            return False
        while self._deferred_closes:
            request_id, kv_cache = self._deferred_closes.popleft()
            try:
                if self._sharing is not None:
                    self._sharing._on_free(request_id, kv_cache)
                kv_cache.close()
            finally:
                self.impl.clear_stats_excluded(request_id)
        return True

    def free_resources(self, request: LlmRequest, pin_on_release: bool = False):
        keep_cache_scope = getattr(self, "_fhr_keep_cache_scope", None)
        if isinstance(keep_cache_scope, _ForwardHotReloadKeepCacheScope) and request.is_dummy:
            # Record the dummy's pages before they return to the free pool.
            keep_cache_scope.record_request(request)
        # A request awaiting preemption can still be cancelled or fail while
        # its saves drain, and a dead entry here would block every later
        # preemption through has_pending_preemption.
        self._pending_preemption.pop(request.py_request_id, None)
        # A request released before its first forward recomputes its prefix on
        # replay, which records its forfeit again.
        if self._pending_alignment_forfeits:
            self._pending_alignment_forfeits.pop(request.py_request_id, None)
        if self._reserves_completion:
            self._completion_limits.pop(request.py_request_id, None)
            self._completion_dummy_ids.discard(request.py_request_id)
            self._completion_dummy_limits.pop(request.py_request_id, None)
            # Only a request that leaves for good gives up the gate; one whose admission is rolled back this pass
            # keeps holding newer arrivals behind it.
            if request.is_finished:
                self._release_completion_waiter(request)
        if self.kv_connector_manager is not None and not self.is_draft:
            self.kv_connector_manager.release_unstarted_prefix_loads(request)
            if self.kv_connector_manager.has_pending_load(request):
                raise RuntimeError(
                    f"Cannot release KV cache while request {request.request_id} is loading"
                )
            self.kv_connector_manager.release_prefix_reservation(request)
        # Replay obtains fresh connector metadata for its new destination pages.
        request.py_connector_allocation_reported = False
        # An admission-time answer belongs to the allocation being released.
        request.py_connector_admission_offer = None
        # Same allocation, same lifetime. The pages the served position vouches
        # for are gone, so a replay recomputes from its own reuse match.
        request.py_served_prefix_end = 0
        if self.kv_connector_manager is not None and not self.is_draft:
            # The scheduler-output deltas are keyed to the allocation too. Left
            # behind, the replay lands in `cached_requests` carrying a block-id
            # delta against pages that no longer exist, and a connector that
            # walks only `new_requests` issues no load at all.
            self.kv_connector_manager.reset_request_state(request)
        if self.conversation_manager is not None:
            self.conversation_manager.finish_request(request)
        if self._waiter_snapshot_points is not None:
            self._waiter_snapshot_points.pop(request.py_request_id, None)
        self._allocated_draft_lens.pop(request.py_request_id, None)
        self._retained_generation_allocations.pop(request.py_request_id, None)
        if self._reserves_disagg_completion:
            self._disagg_completion_limits.pop(request.py_request_id, None)
            self._completion_dummy_ids.discard(request.py_request_id)
            self._completion_dummy_limits.pop(request.py_request_id, None)

        self._inflight_draft_lens.pop(request.py_request_id, None)
        self._clear_deferred_tracking(request.py_request_id)
        if self._keep_growth_block:
            self._kept_growth_slack.pop(request.py_request_id, None)
        self._request_stats_enabled_ids.discard(request.py_request_id)
        # The next owner of these pages fills them again; keeping the set would
        # both leak and let a recycled page skip its fill.
        self._fresh_pages_filled.pop(request.py_request_id, None)
        self._disagg_receive_ready.pop(request.py_request_id, None)
        self._on_allocation_stream.discard(request.py_request_id)
        self._allocation_ready.pop(request.py_request_id, None)
        # Dummies reuse request ids, so their closes stay immediate.
        if (
            self._defer_close_enabled
            and request.is_generation_only_request
            and not pin_on_release
            and not request.is_dummy
            # Host history reservations back admission; keep their release with the close.
            and self._host_history_reservations is None
            and request.py_request_id not in _RESERVED_REQUEST_IDS
            and self._defer_remove_kv_cache(request.py_request_id)
        ):
            return
        if self._host_history_reservations is not None:
            self._host_history_reservations.release(request.py_request_id)
        if self.num_locality_domains > 1 and request.py_request_id not in self.kv_cache_map:
            # Placed but terminated before it was ever scheduled.
            locality_domain_id = getattr(request, "py_locality_domain_id", None)
            if (
                locality_domain_id is not None
                and self._locality_domain_pending[locality_domain_id] > 0
            ):
                self._locality_domain_pending[locality_domain_id] -= 1
        self._remove_kv_cache(request.py_request_id)

    def _after_shrink(self, request_id: int, kv_cache: _KVCache) -> None:
        """Notify the lender and fresh-page tracker that ``kv_cache`` may have shrunk in place.

        Blocks past the shortened capacity lost their pages, so regrowth must treat them as fresh.
        Every in-place shrink the manager makes calls this right after it.
        """
        if self._sharing is not None:
            self._sharing._on_shrink(request_id, kv_cache)
        fresh_pages = getattr(self, "_fresh_pages_filled", None)
        if isinstance(fresh_pages, dict) and request_id in fresh_pages:
            state = fresh_pages[request_id]
            num_blocks = int(kv_cache.num_blocks)
            for pool_id, previous in list(state.items()):
                if previous.size > num_blocks:
                    state[pool_id] = previous[:num_blocks].copy()

    def get_layer_page_index_scale(self, layer_idx: int) -> int:
        """Page-index scale of this layer's KV buffer. Layers in one pool can
        have different scales (e.g. different head_dim), so per-layer callers
        must not use the pool-level scale."""
        return int(self.impl.get_page_index_scale(self.layer_offsets[layer_idx], Role.KEY))

    @staticmethod
    def _get_cache_view_page_stride(index_scale: int, kv_factor: int) -> int:
        """Physical buffer pages between rows of the KV tensor view.

        Contiguous K/V rows are usable only when every slot starts on a row
        boundary. Otherwise, rows span whole slots and use unscaled slot IDs.
        """
        return kv_factor if index_scale % kv_factor == 0 else index_scale

    def get_batch_cache_indices(
        self,
        request_ids: List[int],
        layer_idx: Optional[int] = None,
        num_blocks_per_seq: Optional[Sequence[int]] = None,
        *,
        raw_indices: bool = False,
    ) -> List[List[int]]:
        """Return indices into a layer's ``get_buffers()`` view.

        With explicit specs, omitting the layer selects pool 0's KEY
        representative. Callers accessing other layers must pass their IDs.

        Set raw_indices for slot-major views that need base slot IDs without
        page-index scaling or KV aggregation.
        """
        if layer_idx is None:
            pool_id = 0
            index_scale = 1 if raw_indices else None
            kv_factor = (
                self._get_layer_kv_factor_by_local_id(self._pool_layer_ids_by_role[(0, Role.KEY)])
                if self.layer_specs is not None
                else self.kv_factor
            )
        else:
            pool_id = self._get_layer_execution_group(self.layer_offsets[layer_idx])
            index_scale = 1 if raw_indices else self.get_layer_page_index_scale(layer_idx)
            kv_factor = self.get_layer_kv_factor(layer_idx)
        return self._get_batch_cache_indices_by_pool_id(
            request_ids,
            pool_id=pool_id,
            is_kv_aggregate=not raw_indices,
            num_blocks_per_seq=num_blocks_per_seq,
            index_scale=index_scale,
            kv_factor=kv_factor,
        )

    def _get_batch_cache_indices_by_pool_id(
        self,
        request_ids: List[int],
        *,
        pool_id: int = 0,
        is_kv_aggregate: bool = True,
        num_blocks_per_seq: Optional[Sequence[int]] = None,
        index_scale: Optional[int] = None,
        kv_factor: Optional[int] = None,
    ) -> List[List[int]]:
        if index_scale is None:
            index_scale = int(self.index_scales[pool_id])
        div_factor = (
            self._get_cache_view_page_stride(
                index_scale, self.kv_factor if kv_factor is None else kv_factor
            )
            if is_kv_aggregate
            else 1
        )
        res = []

        for req_idx, req_id in enumerate(request_ids):
            kv_cache = self.kv_cache_map[req_id]
            # Zero-copy page-index buffers are padded to max_blocks_per_seq.
            # Only convert blocks owned by this request; attention callers
            # discard the padded tail immediately.
            num_blocks = kv_cache.num_blocks
            if num_blocks_per_seq is not None:
                num_blocks = min(num_blocks, num_blocks_per_seq[req_idx])
            base_page_indices = kv_cache.get_base_page_indices(pool_id)[:num_blocks]
            res.append(
                [
                    base_page_index * index_scale // div_factor
                    if base_page_index != BAD_PAGE_INDEX
                    else BAD_PAGE_INDEX
                    for base_page_index in base_page_indices
                ]
            )

        return res

    def get_batch_cache_indices_flat(
        self,
        request_ids: List[int],
        num_blocks: List[int],
        layer_idx: Optional[int] = None,
    ) -> torch.Tensor:
        """Concatenated per-request block tables, trimmed to real widths.

        Equivalent to concatenating
        ``get_batch_cache_indices(request_ids, layer_idx)[i][:num_blocks[i]]``
        over all requests, but never materializes the padded-to-capacity
        per-request lists: the page indices are host data maintained in place
        by the KV cache, so only ``num_blocks[i]`` entries per request are
        gathered and a single vectorized transform runs over the result.

        Returns a CPU int32 tensor (pinned when supported) ready for an
        async H2D copy.
        """
        if layer_idx is None:
            pool_id = 0
            scale = self._index_scale_ints[pool_id]
            kv_factor = (
                self._get_layer_kv_factor_by_local_id(self._pool_layer_ids_by_role[(0, Role.KEY)])
                if self.layer_specs is not None
                else self.kv_factor
            )
        else:
            pool_id = self._get_layer_execution_group(self.layer_offsets[layer_idx])
            # Layers sharing a pool can still require different page-index
            # scales (e.g. Gemma4 sliding/global head_dim). Use the per-layer
            # scale so this flat block table matches get_batch_cache_indices()
            # and never feeds out-of-range page ids to FlashInfer.
            scale = self.get_layer_page_index_scale(layer_idx)
            kv_factor = self.get_layer_kv_factor(layer_idx)
        div_factor = self._get_cache_view_page_stride(scale, kv_factor)

        out_tensor = torch.empty(sum(num_blocks), dtype=torch.int32, pin_memory=prefer_pinned())
        out = out_tensor.numpy()
        offset = 0
        for req_id, n in zip(request_ids, num_blocks):
            out[offset : offset + n] = np.frombuffer(
                self.kv_cache_map[req_id].get_base_page_indices(pool_id),
                dtype=np.int32,
                count=n,
            )
            offset += n

        # One batched transform over the real widths; BAD_PAGE_INDEX entries
        # (e.g. evicted out-of-window SWA blocks) stay untouched, matching
        # get_batch_cache_indices.
        valid = out != BAD_PAGE_INDEX
        np.copyto(out, out * scale // div_factor, where=valid)
        return out_tensor

    def get_cache_bytes_per_token(self) -> int:
        if self.layer_specs is not None:
            return sum(layer.bytes_per_token() for layer in self.layer_specs)
        data_roles = [Role.KEY]
        if self.kv_cache_type != CacheTypeCpp.SELFKONLY:
            data_roles.append(Role.VALUE)
        if self.dtype == DataType.NVFP4:
            data_roles.append(Role.KEY_BLOCK_SCALE)
            if self.kv_cache_type != CacheTypeCpp.SELFKONLY:
                data_roles.append(Role.VALUE_BLOCK_SCALE)

        appended = self._appended_draft_layer_specs
        return sum(layer.bytes_per_token() for layer in appended.values()) + sum(
            self.get_layer_bytes_per_token(local_layer_idx=local_layer_idx, data_role=data_role)
            for local_layer_idx in range(self.num_local_layers)
            if local_layer_idx not in appended
            for data_role in data_roles
        )

    def get_layer_bytes_per_token(self, local_layer_idx: int, data_role: Role):
        layer = self._explicit_layer_spec(local_layer_idx)
        if layer is not None:
            if data_role == Role.ALL:
                return layer.bytes_per_token()
            return layer.bytes_per_token(data_role)

        # Size the pool for the low format unless the manager's own pool holds it or the
        # cold-page window keeps the history at the model's KV dtype.
        if (
            self._is_mixed_precision_layer(local_layer_idx)
            and not self._own_pool_is_mixed_precision_low
            and self.mixed_precision_low_dtype != self.mixed_precision_high_dtype
        ):
            return self._mixed_precision_layer_bytes_per_token(local_layer_idx, data_role)
        if self.dtype not in (
            DataType.FP8,
            DataType.HALF,
            DataType.BF16,
            DataType.FLOAT,
            DataType.NVFP4,
        ):
            raise ValueError(f"Cannot support {self.dtype} KV cache.")

        if data_role == Role.ALL:
            kv_factor = self.kv_factor
        elif data_role in [Role.KEY, Role.VALUE, Role.KEY_BLOCK_SCALE, Role.VALUE_BLOCK_SCALE]:
            if data_role in [Role.KEY_BLOCK_SCALE, Role.VALUE_BLOCK_SCALE]:
                assert self.dtype == DataType.NVFP4, (
                    "NVFP4 is the only supported dtype for block quant data roles"
                )
            if data_role == Role.VALUE:
                assert self.kv_cache_type != CacheTypeCpp.SELFKONLY, (
                    "VALUE data role is not supported for SELFKONLY cache type"
                )
            kv_factor = 1
        else:
            raise ValueError(f"Invalid data role: {data_role}")

        cache_size_per_token = (
            kv_factor
            * self.num_kv_heads_per_layer[local_layer_idx]
            * self.head_dim_per_layer[local_layer_idx]
        )

        cache_size_bytes_per_token = get_size_in_bytes(cache_size_per_token, self.dtype)

        if data_role in [Role.KEY, Role.VALUE]:
            return cache_size_bytes_per_token

        quant_size_per_token = 0

        if self.dtype == DataType.NVFP4:
            quant_size_per_token = self.calculate_scaling_factor_size_bytes(
                cache_size_per_token,
                quant_vector_size=16,
                scaling_factor_dtype=DataType.FP8,
            )

        if data_role in [Role.KEY_BLOCK_SCALE, Role.VALUE_BLOCK_SCALE]:
            return quant_size_per_token

        # Role.ALL combines both
        return cache_size_bytes_per_token + quant_size_per_token

    @staticmethod
    def calculate_scaling_factor_size_bytes(
        cache_size: int, quant_vector_size: int, scaling_factor_dtype: DataType
    ) -> int:
        assert cache_size % quant_vector_size == 0, (
            "NVFP4 cache size must be divisible by quant vector size"
        )
        return get_size_in_bytes(cache_size // quant_vector_size, scaling_factor_dtype)

    def _get_buffer_views_for_invalid_value_check(
        self, layer_idx: int, kv_layout: str = "NHD"
    ) -> list[torch.Tensor]:
        """Return contiguous tensor views covering the mapped KV pages to scan."""
        if self.num_locality_domains <= 1:
            return [self.get_buffers(layer_idx, kv_layout=kv_layout).flatten(0, 1)]

        layer_offset = self.layer_offsets[layer_idx]
        element_per_container = 1
        dtype = self.dtype
        if dtype == DataType.NVFP4:
            element_per_container = 2
            dtype = torch.int8

        views: list[torch.Tensor] = []
        for address, num_pages in self.impl.get_mapped_buffer_views(
            LayerId(layer_offset), Role.KEY
        ):
            if kv_layout == "NHD":
                shape = [
                    num_pages // self.kv_factor,
                    self.kv_factor,
                    self.tokens_per_block,
                    self.num_kv_heads_per_layer[layer_offset],
                    self.head_dim_per_layer[layer_offset] // element_per_container,
                ]
            else:
                shape = [
                    num_pages // self.kv_factor,
                    self.kv_factor,
                    self.num_kv_heads_per_layer[layer_offset],
                    self.tokens_per_block,
                    self.head_dim_per_layer[layer_offset] // element_per_container,
                ]
            views.append(
                convert_to_torch_tensor(TensorWrapper(int(address), dtype, shape)).flatten(0, 1)
            )
        return views

    def _iter_cache_buffers_for_invalid_check(self) -> Iterable[Tuple[int, torch.Tensor]]:
        # Host-backed sparse history is left out: nothing reads a row of it
        # before a transfer or a write-back fills it, and walking it would cross
        # PCIe for every page of the host budget.
        skip_sparse = self._sparse_kv_offload is not None
        pool_handled = set()
        for layer_id, layer_offset in self.layer_offsets.items():
            if skip_sparse and self.impl.is_sparse(LayerId(layer_offset), Role.KEY):
                continue
            if self.num_locality_domains > 1:
                pool_id = self.layer_to_pool_mapping_dict[layer_offset]
                if pool_id in pool_handled:
                    continue
                # Guard pages are indexed against the whole layer buffer, which does
                # not exist as one tensor once the pool is split, so yield no layer
                # key: restoring the guard into a per-domain view would write the
                # sentinel to the wrong page.
                for buffer in self._get_buffer_views_for_invalid_value_check(layer_id):
                    if buffer is None:
                        continue
                    yield None, buffer
                pool_handled.add(pool_id)
                continue
            buffer = self.get_buffers(layer_id)
            if buffer is None:
                continue
            if self.layer_specs is not None:
                # Inspect each explicit layer's own rows, without reading
                # another layer's bytes through the wrong dtype.
                scale = self.get_layer_page_index_scale(layer_id)
                view_stride = self._get_cache_view_page_stride(
                    scale, self.get_layer_kv_factor(layer_id)
                )
                yield layer_id, buffer[:: exact_div(scale, view_stride)]
                continue
            if buffer.stride(0) != math.prod(buffer.shape[1:]):
                # Slot-strided views cover only one layer, including legacy
                # layouts that coalesce extra buffers alongside K/V.
                yield layer_id, buffer
                continue
            pool_id = self._get_layer_execution_group(layer_offset)
            if pool_id in pool_handled:
                continue
            yield layer_id, buffer
            pool_handled.add(pool_id)

    def check_invalid_values_in_kv_cache(self, fill_with_zero: bool = False) -> bool:
        some_checks_unavailable = False
        has_invalid_values = torch.tensor(
            [False], dtype=torch.bool, device=torch.cuda.current_device()
        )

        for layer_id, buffer in self._iter_cache_buffers_for_invalid_check():
            if scan_kv_buffer_for_invalid_values(buffer, has_invalid_values):
                some_checks_unavailable = True
            if fill_with_zero:
                buffer.zero_()
                # warmup runs this with fill_with_zero=True to scrub the cache
                # before inference, but that must not wipe the guard-page
                # sentinel -- doing so would leave the startup warning claiming
                # a guard that no longer exists. Rewrite the guard page after
                # the zero. Explicit specs expose one view per layer here;
                # contiguous legacy views use a single representative.
                guard_page = self._guard_page_by_layer.get(layer_id)
                if guard_page is not None and self._guard_page_value is not None:
                    if self.layer_specs is not None:
                        scale = self.get_layer_page_index_scale(layer_id)
                        view_stride = self._get_cache_view_page_stride(
                            scale, self.get_layer_kv_factor(layer_id)
                        )
                        guard_page = exact_div(guard_page, exact_div(scale, view_stride))
                    _fill_kv_pages(buffer, [guard_page], self._guard_page_value)
        torch.cuda.synchronize()

        if some_checks_unavailable:
            logger.warning(
                "`torch.isnan` or `torch.isinf` is not implemented for current "
                "kv cache dtype, related checks are skipped"
            )
        return bool(has_invalid_values)

    @property
    def cold_page_encoding_fingerprint(self) -> Optional[str]:
        """Fingerprint of the encoding a `kv_cache_compression_config` codec gives cold pages.

        None when the manager keeps the lossless default codec, or when it is the estimation build,
        which builds no codec. A KV connector that stores pages outside the manager encodes them
        through `impl.encode_cold_pages` when this is set, and keys them by it.

        Also None, with a warning, for a codec that cannot fingerprint its encoding (no
        `cold_page_format_version`): such a store then holds raw pages, which every server reads
        the same way, rather than encoded pages a later release might decode differently.
        """
        provider = getattr(self, "_cold_page_codec_provider", None)
        if provider is None or self.is_estimating_kv_cache:
            return None
        fingerprint = getattr(provider, "cold_page_encoding_fingerprint", None)
        reason = f"{type(provider).__name__} provides no cold_page_encoding_fingerprint"
        if fingerprint is not None:
            try:
                return fingerprint()
            except NotImplementedError as exc:
                reason = str(exc)
        logger.warning_once(
            f"Pages a KV connector stores outside the cache stay unencoded: {reason}",
            key=f"cold-page-codec-unnamed-{type(provider).__name__}",
        )
        return None

    def shutdown(self):
        try:
            self._shutdown_caches()
        finally:
            # A construction that shuts down on an error withdraws the donation with that error itself
            # (_abandon_construction), so that its failure marker tells peers to stop waiting.
            if not self._guarding_construction:
                self._close_remote_donor()
        # Shut the streaming event manager down last so removals emitted during
        # cache / impl teardown (via the radix tree's own event-manager
        # reference) are still flushed before the publisher stops. Do not null
        # event_manager: get_latest_events/flush snapshot it and operate safely
        # on a closed manager, so there is no teardown-time None race.
        if isinstance(self.event_manager, StreamingKVCacheEventManager):
            self.event_manager.shutdown()

    def _shutdown_caches(self) -> None:
        # impl.shutdown() raises while any cache is open, deferred ones included.
        self.enable_deferred_close(False)
        # Before the caches close: a lender waiting on a lease has to be told to stop while
        # the caches it lent against are still alive.
        if self._sharing is not None:
            self._sharing._on_shutdown()
        for kv_cache in self.kv_cache_map.values():
            kv_cache.close()
        self.kv_cache_map.clear()
        if self._reserves_disagg_completion:
            self._disagg_completion_limits.clear()
            self._completion_dummy_ids.clear()
            self._completion_dummy_limits.clear()
            self._completion_waiter = None
        self._retained_generation_allocations.clear()
        if self._reserves_completion:
            self._completion_limits.clear()
            self._completion_dummy_ids.clear()
            self._completion_dummy_limits.clear()
            self._completion_waiter = None
            self._completion_waiter_seq = None
        self._logical_cap.clear()
        self._cpp_cap.clear()
        self._prealloc_floor_cpp.clear()
        self._next_swa_sync_hist.clear()
        self._deferred_hist_len.clear()
        self._disagg_prealloc_credit.clear()
        self._disagg_prealloc_inflight_used.clear()
        self._disagg_receive_ready.clear()
        self._on_allocation_stream.clear()
        self._allocation_ready.clear()
        self._request_stats_enabled_ids.clear()
        self._fresh_pages_filled.clear()
        # Drop the outstanding plans before the manager shuts down: discarding a handle applies
        # its plan, which mutates manager state.
        if self.conversation_manager is not None:
            self.conversation_manager.clear()
        if self._waiter_snapshot_points is not None:
            self._waiter_snapshot_points.clear()
        with _host_memory_release_scope():
            self.impl.shutdown()
            _unregister_live_host_tier_quota(self)
        if self._sharing is not None:
            # After the runtime's shutdown, which raises while any cache is open, in the map or not;
            # a poisoned runtime returns at once, and a close then does nothing.
            self._sharing._on_caches_closed()

    def get_max_resource_count(self) -> int:
        # TODO: implement this
        return 1

    def get_needed_resource_to_completion(self, request: LlmRequest) -> int:
        # TODO: implement this
        # context_token_count = request.orig_prompt_len
        # num_context_blocks = context_token_count // self.tokens_per_block
        # remaining_tokens = context_token_count + request.max_new_tokens - num_context_blocks * self.tokens_per_block
        # need_blocks = num_context_blocks + math.ceil(
        #     remaining_tokens / self.tokens_per_block)
        # return need_blocks
        return 0

    def kv_block_budget_applies(self) -> bool:
        # Offloaded sparse history, the disagg completion reservation and GUARANTEED_NO_EVICT have
        # request-level budgets.
        return (
            self._host_history_capacity_blocks is not None
            or self._disagg_completion_cap_blocks is not None
            or self._reserves_completion
        )

    def _disagg_completion_budget(self, request: LlmRequest) -> Optional[Tuple[int, int]]:
        """The completion bound ``request`` would reserve and the cap, in ledger blocks.

        A generation-only request reserves its decode bound. It is refused on every pass when it
        exceeds the cap, so such a request is rejected when it arrives instead.
        None when no reservation applies to ``request``.
        """
        cap_blocks = self._disagg_completion_cap_blocks
        if cap_blocks is None or not self._disagg_completion_pool_counts:
            return None
        prompt_len = request.orig_prompt_len
        if request.is_generation_only_request:
            end = max(prompt_len, min(self.max_seq_len, prompt_len + request.max_new_tokens))
        else:
            return None
        return self._disagg_completion_limit(end), cap_blocks

    def _guaranteed_completion_budget(self, request: LlmRequest) -> Optional[Tuple[int, int]]:
        """The budget under GUARANTEED_NO_EVICT: the host history budget when the request exceeds it, else the
        blocks the request needs to complete against the idle GPU capacity."""
        if self._host_history_capacity_blocks is not None:
            history_budget = (
                self._get_host_history_blocks(request),
                self._host_history_capacity_blocks,
            )
            if history_budget[0] > history_budget[1]:
                return history_budget
        capacity = self.completion_capacity()
        if capacity is None:
            return None
        return self._completion_blocks_required(request), capacity

    def get_request_kv_block_budget(self, request: LlmRequest) -> Optional[Tuple[int, int]]:
        """Return the blocks ``request`` needs to complete and the most it can be given.

        With sparse KV cache offload, a request must hold its history through
        its last output token in the history pool when it runs alone. Under
        GUARANTEED_NO_EVICT, its completion must fit the idle GPU capacity; see
        `completion_capacity`. One that needs more than the smallest rank holds
        would wait forever, so the executor rejects it when it arrives. With
        both, the host history budget is reported when the request exceeds it.
        Returns ``None`` with neither.
        """
        if self._reserves_completion:
            return self._guaranteed_completion_budget(request)
        # The disagg completion reservation's bound must fit the empty GPU pool too.
        completion_budget = self._disagg_completion_budget(request)
        if self._host_history_capacity_blocks is None:
            return completion_budget
        if completion_budget is not None and completion_budget[0] > completion_budget[1]:
            return completion_budget
        return self._get_host_history_blocks(request), self._host_history_capacity_blocks

    # TODO: refactor get_cache_size_per_token and get_cache_bytes_per_token to use the same logic
    @classmethod
    def get_cache_size_per_token(
        cls,
        model_config: ModelConfigPython,
        mapping: Mapping,
        num_layers: Optional[int] = None,
        *,
        tokens_per_block: int,
        kv_cache_config: Optional[KvCacheConfig] = None,
        max_seq_len: Optional[int] = None,
        max_batch_size: int = 0,
        max_num_tokens: int = 0,
        spec_config=None,
        is_draft: bool = False,
        layer_specs: Optional[Sequence[KVCacheLayerSpec]] = None,
        shared_draft_block_width: Optional[int] = None,
        gen_preemption_headroom: int = 0,
        draft_kv_reserve_guard: bool = False,
        draft_pool_fixes: bool = False,
        **kwargs,
    ):
        if layer_specs is not None:
            layer_sizes, attention_windows = _get_layer_spec_cache_size_components(
                layer_specs, max_seq_len=max_seq_len
            )
        else:
            layer_sizes, attention_windows = _get_static_cache_size_layer_components(
                model_config,
                mapping,
                num_layers=num_layers,
                max_seq_len=max_seq_len,
                kv_cache_config=kv_cache_config,
                is_external_draft=(
                    is_draft
                    and spec_config is not None
                    and spec_config.spec_dec_mode.is_external_drafter()
                ),
                draft_pool_fixes=draft_pool_fixes,
            )
        reuse_backoff_enabled = (
            kv_cache_config is not None
            and kv_cache_config.enable_block_reuse
            and cls._supports_reuse_match_backoff
        )
        if reuse_backoff_enabled:
            from tensorrt_llm._torch.speculative import draft_prompt_lookahead

            # Mirror the runtime W+D retention window before page rounding.
            backoff = draft_prompt_lookahead(spec_config) or 0
            attention_windows = _extend_swa_windows_for_reuse(
                attention_windows,
                backoff,
                max_seq_len,
            )
        attention_windows = _extend_swa_windows_for_reuse(
            attention_windows,
            _draft_slot_trail_tokens(
                spec_config, is_draft=is_draft, tokens_per_block=tokens_per_block
            ),
            max_seq_len,
        )
        _, generation_capacity_headroom = _get_generation_kv_capacity(
            spec_config,
            is_draft=is_draft,
            layer_specs=layer_specs,
            shared_draft_block_width=shared_draft_block_width,
            draft_kv_reserve_guard=draft_kv_reserve_guard,
        )
        (
            context_size_per_token,
            cache_size_per_token,
            swa_size_per_request,
        ) = _estimate_cache_size_components(
            layer_sizes,
            attention_windows,
            tokens_per_block,
            scratch=(
                kv_cache_config is not None
                and kv_cache_config.enable_swa_scratch_reuse
                and not is_draft
                and not any(spec.owner == KVCacheLayerOwner.DRAFT for spec in (layer_specs or ()))
            ),
            generation_capacity_headroom=generation_capacity_headroom,
            layer_specs=layer_specs,
        )
        # The affine slope covers all tokens; context additionally retains SWA
        # pages for the current token batch beyond the generation windows.
        resident_capacity = max_batch_size + gen_preemption_headroom
        fixed_cost = (
            swa_size_per_request * resident_capacity
            + (context_size_per_token - cache_size_per_token) * max_num_tokens
        )
        bytes_per_slot = _get_single_swa_pool_slot_bytes(
            layer_sizes, attention_windows, tokens_per_block
        )
        if is_draft and fixed_cost > 0:
            costs = [(fixed_cost, bytes_per_slot)]
            if layer_specs is not None:
                # Explicit lifecycles can have different slot counts. Normalize
                # each layer separately so pool rounding cannot hide a deficit.
                costs = []
                for layer, layer_size, window in zip(layer_specs, layer_sizes, attention_windows):
                    if window is None or window <= 0:
                        continue
                    _, retained_bytes = _estimate_swa_cache_size(
                        [layer_size],
                        [window],
                        tokens_per_block,
                        context=False,
                        scratch=False,
                        generation_capacity_headroom=generation_capacity_headroom,
                        layer_specs=[layer],
                    )
                    costs.append(
                        (
                            layer_size * max_num_tokens + retained_bytes * resident_capacity,
                            layer_size * tokens_per_block,
                        )
                    )
            # Without a config, all windows are full attention, so no SWA slot exists.
            assert kv_cache_config is not None
            # The affine intercept is the configured quota needed to preserve
            # the fixed usable capacity at V2's resume watermark. Keep the
            # allocator's page rounding inside the manager estimator rather
            # than extending the generic CacheCost model with pool geometry.
            resume_util = float(np.float32(kv_cache_config.max_util_for_resume))
            fixed_cost = sum(
                cost
                if slot_bytes is None
                else math.ceil(math.ceil(cost / slot_bytes) / resume_util) * slot_bytes
                for cost, slot_bytes in costs
            )
        return (
            cache_size_per_token,
            fixed_cost,
        )

    @classmethod
    def _get_per_request_layer_tokens(
        cls,
        model_config: ModelConfigPython,
        mapping: Mapping,
        num_layers: Optional[int] = None,
        *,
        tokens_per_block: int,
        kv_cache_config: Optional[KvCacheConfig] = None,
        max_seq_len: Optional[int] = None,
        spec_config=None,
        is_draft: bool = False,
        layer_specs: Optional[Sequence[KVCacheLayerSpec]] = None,
        shared_draft_block_width: Optional[int] = None,
        draft_kv_reserve_guard: bool = False,
        draft_pool_fixes: bool = False,
    ) -> Optional[tuple[List[tuple[int, int, int]], int]]:
        """Per-local-layer ``(layer_size, retained_tokens, intercept_tokens)``
        plus the block-rounded full-sequence token count.

        ``retained_tokens`` is the block-rounded token count one max-length
        request pins in this layer's pool: the full sequence for growing
        layers and every draft mirror (reserved at the request's full context
        length regardless of the drafter's own windows — resize with
        ``history = full token count`` is the cache's contract, see
        ``update_resources``), the retention window otherwise.
        ``intercept_tokens`` is the part of that retention the affine
        intercept of ``get_cache_size_per_token`` already reserves per request
        (its SWA fixed cost uses the same window accounting), so callers can
        separate intercept-funded retention from slope-funded growth.

        Returns ``None`` when no estimate is possible: unknown
        ``max_seq_len``, a hybrid recurrent/attention model whose attention
        layers are a strict subset of the hidden layers (the static component
        helper distributes the attention-only layer count over the full-model
        pp partition without a hybrid layer mask, so ``Mapping.pp_layers``
        rejects an explicit ``pp_partition`` and even divisions place the
        layers wrong; the hybrid managers' per-request recurrent-state spend
        is already carried as the affine intercept), or no local layers.
        """
        if max_seq_len is None or int(max_seq_len) <= 0:
            return None
        if layer_specs is None and num_layers is None:
            total_hidden_layers = getattr(model_config.pretrained_config, "num_hidden_layers", None)
            if (
                total_hidden_layers is not None
                and model_config.get_num_attention_layers() != total_hidden_layers
            ):
                return None
        max_seq_len = int(max_seq_len)
        tokens_per_block = int(tokens_per_block)
        if layer_specs is not None:
            layer_sizes, covered_windows = _get_layer_spec_cache_size_components(
                layer_specs, max_seq_len=max_seq_len
            )
        else:
            layer_sizes, covered_windows = _get_static_cache_size_layer_components(
                model_config,
                mapping,
                num_layers=num_layers,
                max_seq_len=max_seq_len,
                kv_cache_config=kv_cache_config,
                is_external_draft=(
                    is_draft
                    and spec_config is not None
                    and spec_config.spec_dec_mode.is_external_drafter()
                ),
                draft_pool_fixes=draft_pool_fixes,
            )
        if not layer_sizes:
            return None
        # ``covered_windows`` are the windows ``get_cache_size_per_token``
        # charges as fixed per-request retention in the affine intercept; keep
        # them in lockstep with its accounting (reuse backoff and the drafter's
        # trailing page included).
        if (
            kv_cache_config is not None
            and kv_cache_config.enable_block_reuse
            and cls._supports_reuse_match_backoff
        ):
            from tensorrt_llm._torch.speculative import draft_prompt_lookahead

            backoff = draft_prompt_lookahead(spec_config) or 0
            covered_windows = _extend_swa_windows_for_reuse(covered_windows, backoff, max_seq_len)
        covered_windows = _extend_swa_windows_for_reuse(
            covered_windows,
            _draft_slot_trail_tokens(
                spec_config, is_draft=is_draft, tokens_per_block=tokens_per_block
            ),
            max_seq_len,
        )
        if is_draft:
            # Draft mirrors are reserved at the request's full context length
            # (measured: a 41k-token context charges 41k tokens per mirror
            # against the draft pool), so the drafter's own windows do not
            # bound per-request retention.
            retained_windows = [None] * len(layer_sizes)
        elif layer_specs is None and all(window is None for window in covered_windows):
            # The static estimator only sees windows the config carries.
            # Runtime manager creation additionally derives per-layer windows
            # from ``layer_types`` (see
            # ``_derive_layer_type_attention_windows``); mirror that here so
            # callers weigh the retention the runtime will enforce. These
            # derived windows are NOT in the affine intercept (the config
            # carried none), so they stay out of ``intercept_tokens``.
            if num_layers is None:
                total_attention_layers = model_config.get_num_attention_layers()
                local_layer_ids, _ = get_pp_layers(total_attention_layers, mapping)
            else:
                local_layer_ids = list(range(max(num_layers, 1)))
            derived = _derive_request_windows_from_layer_types(
                model_config, local_layer_ids, max_seq_len
            )
            retained_windows = derived if derived is not None else list(covered_windows)
            if derived is not None and (
                kv_cache_config is not None
                and kv_cache_config.enable_block_reuse
                and cls._supports_reuse_match_backoff
            ):
                from tensorrt_llm._torch.speculative import draft_prompt_lookahead

                backoff = draft_prompt_lookahead(spec_config) or 0
                retained_windows = _extend_swa_windows_for_reuse(
                    retained_windows, backoff, max_seq_len
                )
        else:
            retained_windows = list(covered_windows)
        _, generation_capacity_headroom = _get_generation_kv_capacity(
            spec_config,
            is_draft=is_draft,
            layer_specs=layer_specs,
            shared_draft_block_width=shared_draft_block_width,
            draft_kv_reserve_guard=draft_kv_reserve_guard,
        )
        full_tokens = (
            math.ceil((max_seq_len + generation_capacity_headroom) / tokens_per_block)
            * tokens_per_block
        )

        def window_tokens(window_size: Optional[int], sink_tokens: int) -> int:
            if window_size is None or window_size <= 0 or window_size >= max_seq_len:
                return full_tokens
            # Match _estimate_swa_cache_size: the live interval holds
            # window_size + headroom - 1 tokens across all page offsets.
            window_blocks = (
                math.ceil((window_size + generation_capacity_headroom - 2) / tokens_per_block) + 1
            )
            sink_blocks = math.ceil(sink_tokens / tokens_per_block)
            return min((sink_blocks + window_blocks) * tokens_per_block, full_tokens)

        entries = []
        for layer_idx, (layer_size, retained_window, covered_window) in enumerate(
            zip(layer_sizes, retained_windows, covered_windows)
        ):
            sink_tokens = (layer_specs[layer_idx].num_sink_tokens or 0) if layer_specs else 0
            retained = window_tokens(retained_window, sink_tokens)
            covered = (
                window_tokens(covered_window, sink_tokens)
                if covered_window is not None and 0 < covered_window < max_seq_len
                else 0
            )
            entries.append((layer_size, retained, covered))
        return entries, full_tokens

    @classmethod
    def get_cache_bytes_per_request(
        cls,
        model_config: ModelConfigPython,
        mapping: Mapping,
        num_layers: Optional[int] = None,
        *,
        tokens_per_block: int,
        kv_cache_config: Optional[KvCacheConfig] = None,
        max_seq_len: Optional[int] = None,
        spec_config=None,
        is_draft: bool = False,
        layer_specs: Optional[Sequence[KVCacheLayerSpec]] = None,
        shared_draft_block_width: Optional[int] = None,
        draft_kv_reserve_guard: bool = False,
        draft_pool_fixes: bool = False,
        **kwargs,
    ) -> Optional[int]:
        """Slope-funded pool bytes ONE max-length request pins in this manager.

        ``KvCacheCreator`` uses this to weight the target/draft budget split by
        per-request spend instead of per-token cost. The split reserves both
        managers' affine intercepts up front, and the intercept already pays
        the SWA retention of ``max_batch_size`` requests, so the weight counts
        only the per-request spend the remaining (slope) budget funds:
        full-sequence growth plus any retention window the intercept does not
        carry (e.g. windows derived from ``layer_types`` when the config has
        none). Counting intercept-funded retention again would shrink the
        draft share while the surplus sits idle in the target pool.

        Returns ``None`` when the estimate would be proportional to the
        per-token slope anyway — no windowed layer bounds this manager's
        retention below ``max_seq_len`` — or when no estimate is possible
        (see ``_get_per_request_layer_tokens``), so the caller keeps the
        per-token split. Zero is a valid weight: a target whose entire
        retention is intercept-funded spends nothing per request from the
        slope budget. A draft manager always reports: its mirrors are
        reserved full-length regardless of the drafter's own windows.
        """
        layer_tokens = cls._get_per_request_layer_tokens(
            model_config,
            mapping,
            num_layers,
            tokens_per_block=tokens_per_block,
            kv_cache_config=kv_cache_config,
            max_seq_len=max_seq_len,
            spec_config=spec_config,
            is_draft=is_draft,
            layer_specs=layer_specs,
            shared_draft_block_width=shared_draft_block_width,
            draft_kv_reserve_guard=draft_kv_reserve_guard,
            draft_pool_fixes=draft_pool_fixes,
        )
        if layer_tokens is None:
            return None
        entries, full_tokens = layer_tokens
        if not is_draft and all(
            covered == 0 and retained == full_tokens for _, retained, covered in entries
        ):
            # No window (configured or derived) bounds retention below
            # max_seq_len: per-request spend is the per-token slope times
            # max_seq_len, so weighting by it changes nothing. Report that by
            # declining.
            return None
        return sum(
            layer_size * max(retained - covered, 0) for layer_size, retained, covered in entries
        )

    @classmethod
    def get_cache_quota_per_request(
        cls,
        model_config: ModelConfigPython,
        mapping: Mapping,
        num_layers: Optional[int] = None,
        *,
        tokens_per_block: int,
        kv_cache_config: Optional[KvCacheConfig] = None,
        max_seq_len: Optional[int] = None,
        spec_config=None,
        is_draft: bool = False,
        layer_specs: Optional[Sequence[KVCacheLayerSpec]] = None,
        shared_draft_block_width: Optional[int] = None,
        draft_kv_reserve_guard: bool = False,
        draft_pool_fixes: bool = False,
        **kwargs,
    ) -> Optional[int]:
        """Allocator quota ONE max-length request makes this manager insist on.

        When ``pool_ratio`` is unset and ``avg_seq_len`` is configured, pool
        sizing registers capacity constraints that become per-pool slot floors
        scaled by ``1 / max_util_for_resume`` and rounded up to the GPU
        allocation granularity (``StorageManager::computeSlotsFromConstraints``
        and ``cacheTierGranularity``). The allocator raises any smaller quota
        to that floor no matter what the budget split assigned, so the split
        must reserve at least this much for the manager. The estimate rounds
        per layer with the granularity implied by this one-request quota; the
        runtime rounds per pool buffer against the configured quota, which
        only differs once the quota is far above this floor.

        Returns ``None`` when the runtime builds no such constraints
        (``pool_ratio`` set or ``avg_seq_len`` unset) or when no per-request
        estimate is possible, in which case the split has nothing to reserve.
        """
        if (
            kv_cache_config is None
            or kv_cache_config.pool_ratio is not None
            or kv_cache_config.avg_seq_len is None
        ):
            return None
        layer_tokens = cls._get_per_request_layer_tokens(
            model_config,
            mapping,
            num_layers,
            tokens_per_block=tokens_per_block,
            kv_cache_config=kv_cache_config,
            max_seq_len=max_seq_len,
            spec_config=spec_config,
            is_draft=is_draft,
            layer_specs=layer_specs,
            shared_draft_block_width=shared_draft_block_width,
            draft_kv_reserve_guard=draft_kv_reserve_guard,
            draft_pool_fixes=draft_pool_fixes,
        )
        if layer_tokens is None:
            return None
        entries, _ = layer_tokens
        tokens_per_block = int(tokens_per_block)
        resume_util = float(np.float32(kv_cache_config.max_util_for_resume))
        layer_bytes = [
            math.ceil((retained // tokens_per_block) / resume_util) * tokens_per_block * layer_size
            for layer_size, retained, _ in entries
        ]
        granularity = _gpu_alloc_granularity(int(sum(layer_bytes)))
        quota = sum(math.ceil(bytes_ / granularity) * granularity for bytes_ in layer_bytes)
        return quota if quota > 0 else None

    def update_forward_resources(
        self, scheduled_batch: ScheduledRequests, *, wait_for_input_copy: Callable[[], None]
    ) -> None:
        """Update resources after a successful model forward has been enqueued.

        The caller's stream must wait for model execution before this hook.
        It runs outside CUDA graph capture, before CPU sampling-result processing
        and the next scheduling pass. Managers whose history depends on executed inputs
        can override it; ordinary caches update history after sampling.
        Overrides must call wait_for_input_copy before changing host page tables
        that the model's input preparation may still be copying to the device.
        """

    def update_context_resources(self, scheduled_batch: ScheduledRequests):
        """Update KV cache for context requests in the current batch.

        This is separated from update_resources (which handles generation
        requests only) because the overlap executor needs context KV cache
        updates to happen before next batch scheduling. Otherwise, the scheduler
        would under-estimate available KV cache for sliding-window attention
        layer. In non-overlap scheduler, you should call it together with
        update_resources().
        """
        for req in scheduled_batch.context_requests:
            if req.py_request_id not in self.kv_cache_map:
                continue
            self._settle_alignment_forfeit(req)
            kv_cache = self.kv_cache_map[req.py_request_id]
            # In the overlap scheduler, iteration N+1's eviction may
            # suspend a ctx request's KV cache while iteration N's
            # update still needs to process it. The request will be resumed by
            # the scheduler next iteration.
            if not kv_cache.is_active:
                continue
            if self.kv_cache_type == CacheTypeCpp.CROSS:
                # The first decoder context writes the entire encoder K/V,
                # independently of the decoder's context chunk boundaries.
                self._resize_context_history(req, kv_cache, req.encoder_output_len)
                kv_cache.enable_swa_scratch_reuse = False
                continue
            should_block_reuse = (
                self.enable_block_reuse
                and self._can_publish_block_reuse
                and not req.is_dummy_request
            )
            is_all_reusable = self.block_reuse_policy == BlockReusePolicy.ALL_REUSABLE
            # A chunk that ends at a branch point commits there. History has
            # advanced only to the point, so its SWA window is still held.
            is_branch_point = (
                self._commit_branch_snapshots
                and req.context_remaining_length > 0
                and req.context_current_position in req.expect_snapshot_points
            )
            should_advance_history = not should_block_reuse or not is_all_reusable
            should_commit = is_all_reusable or is_branch_point or req.context_remaining_length == 0

            if should_advance_history:
                self._resize_context_history(req, kv_cache, req.context_current_position)
            if should_commit:
                self.try_commit_blocks(req)
            if req.context_remaining_length == 0:
                if self.conversation_manager is not None:
                    self.conversation_manager.save_drop_plan(req, kv_cache)
                # Scratch blocks are only for prefill chunks. Disable them at
                # the context/generation boundary so generation uses normal KV
                # pages before the first generation allocation.
                kv_cache.enable_swa_scratch_reuse = False

    def _expected_prompt_length(self, req: LlmRequest) -> int:
        """Return the cached prompt length after which allocations count as generation."""
        return req.total_input_len_cp if self._has_cp_helix else req.prompt_len

    def _generation_history_length(self, req: LlmRequest) -> int | None:
        """Return the history length a generation update records, or None to keep it."""
        # Under helix, reuse advances history itself through commit(), and
        # under disaggregated helix max_beam_num_tokens mixes rank-local and
        # global counts.
        if self.kv_compression_manages_history or self._has_cp_helix:
            return None
        return req.max_beam_num_tokens - 1

    def _resize_context_history(self, req: LlmRequest, kv_cache, history_length: int) -> None:
        """Report completed context computation and reclaim stale KV pages, or raise."""
        if not kv_cache.resize(None, history_length, complete_optional_recovery=True):
            raise ValueError(
                "Failed to advance computed history of KV cache for request "
                f"{req.py_request_id} to {history_length} tokens at context update"
            )

    def update_resources(
        self,
        scheduled_batch: ScheduledRequests,
        attn_metadata: "AttentionMetadata" = None,
        kv_cache_dtype_byte_size: float = None,
    ):
        if self.kv_cache_type == CacheTypeCpp.CROSS:
            # Encoder K/V remains fixed throughout decoder generation.
            return
        if not self.is_draft:
            _update_kv_cache_draft_token_location(
                self,
                scheduled_batch,
                attn_metadata,
                kv_cache_dtype_byte_size,
                include_finished_requests=True,
            )
        # Context request KV cache updates are handled by
        # update_context_resources, called separately from the executor loop.
        # Batched path (native core): collect every per-request resize and issue
        # them through one nanobind call = one GIL hand-off + one API lock per
        # step instead of one per generation request.
        impl = getattr(self, "impl", None)
        resize_many = (
            getattr(impl, "resize_many", None) if isinstance(impl, KVCacheManagerPy) else None
        )
        batch_reqs: list[LlmRequest] = []
        batch_caches: list = []
        batch_caps: list = []
        batch_hists: list = []
        swa_lazy = self._can_defer_decode_resize()
        for req in scheduled_batch.generation_requests:
            rid = req.py_request_id
            kv_cache = self.kv_cache_map.get(rid)
            if kv_cache is None:
                continue
            # A terminated attention-DP dummy freed its caches in
            # _handle_responses; anything still mapped under the singleton
            # dummy id belongs to a newer dummy and must not be resized to
            # this one's history.
            # (Request fixtures in several tests omit the flag, hence getattr.)
            # The plain attribute first: the state is a native property read.
            if (
                getattr(req, "is_attention_dp_dummy", False)
                and req.state == LlmRequestState.GENERATION_COMPLETE
            ):
                continue
            # This update reconciles the oldest in-flight allocation (this
            # step's). Consume its width even when the resize below is
            # skipped, so the next update reads the next step's width.
            inflight = self._inflight_draft_lens.get(rid)
            step_draft_slots = inflight.pop(0) if inflight else None
            if inflight is not None and not inflight:
                del self._inflight_draft_lens[rid]
            step_prealloc_used = (
                self._pop_disagg_inflight(rid, fifo=True)
                if self._disagg_prealloc_inflight_used
                else 0
            )
            in_lazy = swa_lazy and rid in self._logical_cap
            # In the overlap scheduler, the scheduler for iteration N+1
            # may suspend a gen request's KV cache (via self-eviction or
            # victim eviction) while iteration N's update_resources still
            # needs to process it. Skip suspended caches — the request
            # will be resumed by the scheduler on the next iteration.
            if not kv_cache.is_active:
                if in_lazy:
                    self._clear_deferred_tracking(rid)
                continue
            accepted_draft_len = req.py_num_accepted_draft_tokens
            runtime_draft_len = req.py_rewind_len + accepted_draft_len
            if step_draft_slots is not None:
                # The width this step was allocated with. Under the overlap
                # scheduler _allocated_draft_lens already holds step N+1's
                # width; rewinding by that would free pages step N+1 is still
                # writing whenever the draft width grows between steps.
                allocated_draft_slots = step_draft_slots
            else:
                # No entry: this manager did not grow through the scheduler
                # (e.g. disagg), so fall back to _generation_draft_slots' width.
                allocated_draft_slots = self._allocated_draft_lens.get(
                    rid,
                    max(runtime_draft_len, self._kv_reserve_draft_tokens)
                    if self.is_draft
                    else runtime_draft_len,
                )
            # Reclaim every reserved slot that was not occupied by an accepted
            # draft token.
            rewind_len = max(allocated_draft_slots - accepted_draft_len, 0)
            is_terminal_or_ctx = req.state in (
                LlmRequestState.GENERATION_COMPLETE,
                LlmRequestState.CONTEXT_INIT,
            )
            history_length = self._generation_history_length(req)
            if in_lazy and history_length is None:
                self._flush_deferred_state(rid, kv_cache)
                in_lazy = False
            if in_lazy and history_length is not None:
                new_logical = self._logical_cap[rid] - rewind_len
                self._logical_cap[rid] = new_logical
                if not is_terminal_or_ctx:
                    cur_cpp = self._cpp_cap[rid]
                    floor_cpp = self._prealloc_floor_cpp.get(rid, 0)
                    if floor_cpp > 0 and new_logical >= floor_cpp:
                        self._prealloc_floor_cpp.pop(rid, None)
                        floor_cpp = 0
                    needed_cpp = max(
                        history_length, floor_cpp, self._round_up_lazy_cap(new_logical)
                    )
                    if self._keep_growth_block and needed_cpp < cur_cpp:
                        next_draft = self._allocated_draft_lens.get(rid, allocated_draft_slots)
                        if new_logical + 1 + next_draft > needed_cpp:
                            needed_cpp = min(cur_cpp, needed_cpp + self.tokens_per_block)
                    need_cap_shrink = needed_cpp < cur_cpp
                    need_hist_sync = history_length >= self._next_swa_sync_hist.get(rid, 0)
                    if not need_cap_shrink and not need_hist_sync:
                        self._deferred_hist_len[rid] = history_length
                        self._allocated_draft_lens.pop(rid, None)
                        continue
                    req_cap = needed_cpp if need_cap_shrink else None
                    if not kv_cache.resize(req_cap, history_length):
                        raise ValueError(
                            f"Failed to resize KV cache for request {rid} "
                            f"to capacity {req_cap} and history length {history_length}"
                        )
                    if need_cap_shrink:
                        self._cpp_cap[rid] = needed_cpp
                        self._after_shrink(rid, kv_cache)
                    self._next_swa_sync_hist[rid] = self._next_swa_stale_history(history_length)
                    self._deferred_hist_len.pop(rid, None)
                    self._allocated_draft_lens.pop(rid, None)
                    continue
                self._logical_cap.pop(rid, None)
                self._cpp_cap.pop(rid, None)
                self._prealloc_floor_cpp.pop(rid, None)
                self._deferred_hist_len.pop(rid, None)
                if req.state == LlmRequestState.GENERATION_COMPLETE:
                    self._next_swa_sync_hist.pop(rid, None)
                else:
                    self._next_swa_sync_hist[rid] = self._next_swa_stale_history(history_length)
                if not kv_cache.resize(None, history_length):
                    raise ValueError(
                        f"Failed to resize KV cache for request {rid} "
                        f"to capacity None and history length {history_length}"
                    )
                self._allocated_draft_lens.pop(rid, None)
                continue
            if is_terminal_or_ctx:
                new_capacity = None
            elif rewind_len > 0 and (rid in self._disagg_prealloc_credit or step_prealloc_used > 0):
                # Return speculative rewind slots back into the prealloc credit pool
                # instead of shrinking away preallocated blocks on every step.
                self._disagg_prealloc_credit[rid] = (
                    self._disagg_prealloc_credit.get(rid, 0) + rewind_len
                )
                new_capacity = None
            elif self._keep_growth_block and not self.kv_compression_manages_history:
                new_capacity = self._kept_generation_update(
                    rid, kv_cache.capacity, rewind_len, allocated_draft_slots
                )
            else:
                new_capacity = kv_cache.capacity - rewind_len
            batch_reqs.append(req)
            batch_caches.append(kv_cache)
            batch_caps.append(new_capacity)
            batch_hists.append(history_length)
        if batch_caches:
            fresh_pages = getattr(self, "_fresh_pages_filled", None)
            need_shrink_hook = self._sharing is not None or (
                isinstance(fresh_pages, dict) and bool(fresh_pages)
            )
            prev_caps = (
                [kv_cache.capacity for kv_cache in batch_caches] if need_shrink_hook else None
            )
            try:
                if resize_many is not None:
                    try:
                        results = resize_many(batch_caches, batch_caps, batch_hists)
                    except TypeError:
                        results = [
                            kv_cache.resize(cap, hist)
                            for kv_cache, cap, hist in zip(batch_caches, batch_caps, batch_hists)
                        ]
                else:
                    results = [
                        kv_cache.resize(cap, hist)
                        for kv_cache, cap, hist in zip(batch_caches, batch_caps, batch_hists)
                    ]
            except Exception:
                if prev_caps is not None:
                    for req, kv_cache, prev_cap in zip(batch_reqs, batch_caches, prev_caps):
                        if kv_cache.capacity < prev_cap:
                            self._after_shrink(req.py_request_id, kv_cache)
                raise
            first_failure: Optional[tuple[LlmRequest, Optional[int], Optional[int]]] = None
            for ok, req, kv_cache, cap, hist in zip(
                results, batch_reqs, batch_caches, batch_caps, batch_hists
            ):
                if not ok:
                    if first_failure is None:
                        first_failure = (req, cap, hist)
                    continue
                # Inline check: without a lender or fresh-page diagnostic this per-request hot path makes no extra call.
                if cap is not None and need_shrink_hook:
                    self._after_shrink(req.py_request_id, kv_cache)
                self._allocated_draft_lens.pop(req.py_request_id, None)
            for ok, req in zip(results, batch_reqs):
                if ok:
                    self.try_commit_generation_blocks(req)
            if first_failure is not None:
                req, cap, hist = first_failure
                raise ValueError(
                    f"Failed to resize KV cache for request {req.py_request_id} "
                    f"to capacity {cap} and history length "
                    f"{hist} tokens at generation update"
                )

    def keep_growth_blocks(self) -> None:
        """Keep a decoding request's growth block across a draft shrink (``_kept_generation_capacity``),
        except in a draft pool, under helix, under attention DP or under GUARANTEED_NO_EVICT, whose
        completion bounds do not count the kept slack. Call before any request runs."""
        self._keep_growth_block = (
            not self.is_draft
            and not self._has_cp_helix
            and not self.mapping.enable_attention_dp
            and not self._reserves_completion
        )

    def _kept_generation_update(
        self, request_id: int, capacity: int, rewind_len: int, draft_slots: int
    ) -> int:
        """The capacity a generation update shrinks to when it keeps its growth block (see
        ``_kept_generation_capacity``); records the slack it keeps, gives back the previous one."""
        rewind = rewind_len + self._kept_growth_slack.pop(request_id, 0)
        # The next growth takes the width of the latest allocation.
        growth = 1 + self._allocated_draft_lens.get(request_id, draft_slots)
        new_capacity = _kept_generation_capacity(capacity, rewind, growth, self.tokens_per_block)
        if new_capacity > capacity - rewind:
            self._kept_growth_slack[request_id] = new_capacity - (capacity - rewind)
        return new_capacity

    def can_fuse_block_offsets_copy(self, dst_tensor: Optional[torch.Tensor]) -> bool:
        """Allow a beam-one decode writer to replace a plain copy on the current stream.

        Keep writes that track destination contents in the manager. Recheck the
        layout and stream on each call because either can change between steps.
        """
        if (
            type(self).copy_batch_block_offsets is not KVCacheManagerV2.copy_batch_block_offsets
            or self.skip_unchanged_draft_block_offsets
            or self._use_per_layer_page_tables
            or self._page_table_materializer.uses_device_expansion
            or self.kv_cache_type == CacheTypeCpp.CROSS
        ):
            return False
        host = self.host_kv_cache_block_offsets
        return (
            dst_tensor is not None
            and dst_tensor.dtype == host.dtype == torch.int32
            and dst_tensor.dim() == host.dim() == 4
            and dst_tensor.is_contiguous()
            and host.is_contiguous()
            and dst_tensor.shape[0] == host.shape[0]
            and dst_tensor.shape[2] == host.shape[2] == 2
            and dst_tensor.shape[3] == host.shape[3]
            and host.shape[3] % 4 == 0
            and self._stream.cuda_stream == torch.cuda.current_stream().cuda_stream
        )

    def copy_batch_block_offsets(
        self,
        dst_tensor: torch.Tensor,
        request_ids: List[int],
        beam_width: int,
        num_contexts: int,
        num_seqs: int,
        max_blocks: Optional[int] = None,
    ):
        assert beam_width <= self.max_copy_beam_width

        # Cross KV is request-scoped: generation beams share the encoder K/V
        # written to beam 0. Self KV keeps one distinct source row per beam.
        copy_idx = self.index_mapper.get_copy_index(
            request_ids,
            num_contexts,
            beam_width,
            self.kv_cache_type == CacheTypeCpp.CROSS,
        )
        assert copy_idx.shape[0] == num_seqs

        # The guard compares the host rows the copy kernel below reads, so it
        # stays out of the per-layer and device-expansion paths.
        if (
            self.skip_unchanged_draft_block_offsets
            and not self._use_per_layer_page_tables
            and not self._page_table_materializer.uses_device_expansion
            and self._block_offsets_unchanged(dst_tensor, copy_idx, num_contexts)
        ):
            return

        if self._use_per_layer_page_tables:
            self._copy_batch_block_offsets_per_layer(
                dst_tensor, request_ids, copy_idx, num_contexts, num_seqs, max_blocks
            )
            return

        if self._page_table_materializer.uses_device_expansion:
            self._page_table_materializer.copy_block_offsets_to(dst_tensor, copy_idx)
        else:
            copy_batch_block_offsets_to_device(
                self.host_kv_cache_block_offsets,
                dst_tensor,
                copy_idx,
                self.index_scales,
                self.kv_offset,
                self._stream.cuda_stream,
            )

    def materialize_block_offsets_snapshot(
        self,
        dst_tensor: torch.Tensor,
        request_ids: List[int],
        *,
        host_staging: Optional[torch.Tensor] = None,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        """Materialize a stable snapshot for an asynchronous consumer.

        A caller that reuses ``host_staging`` must order that reuse after the
        prior asynchronous consumer has finished reading it.
        """
        if not self._page_table_materializer.uses_device_expansion:
            raise RuntimeError(
                "Block-offset snapshot materialization requires device expansion metadata"
            )
        num_blocks = dst_tensor.shape[-1]
        host_rows = self._page_table_materializer._prepare_host_rows(
            len(request_ids),
            num_blocks=num_blocks,
            out=host_staging,
        )
        self.index_mapper.gather_k_block_offsets(
            self.host_kv_cache_block_offsets,
            host_rows,
            request_ids,
            num_blocks,
        )
        self._page_table_materializer.copy_gathered_rows_to(
            dst_tensor,
            host_rows,
            stream=stream,
        )

    def _block_offsets_unchanged(
        self, dst_tensor: torch.Tensor, copy_idx: torch.Tensor, num_contexts: int
    ) -> bool:
        """Whether the copy into ``dst_tensor`` would write exactly what the previous copy into it wrote.

        copy_batch_block_offsets_to_device writes, for each copied row i, dst[:, i, 0/1, :] from field 0 of host
        row copy_idx[i] alone (the V entry is derived from the same page index) and the per-pool scales and offsets,
        which are fixed at construction. So the copy can be skipped when the destination view (storage, offset,
        shape, strides), the copied rows and those rows' field-0 page indices equal the last copy's into that
        storage: the device bytes are then already the ones the copy would write. Every write into these
        destinations goes through this method, and a copy into another view of the same storage replaces the
        record. The record holds the destination storage, so its address cannot be freed and reused by another
        tensor while the record exists. A step with context requests always copies (its rows are being filled). The
        compare is a single-threaded numpy compare of the copied rows only (a torch compare of the whole table costs
        tens of us on the host per step).
        """
        guard = self._block_offset_guard
        if guard is None:
            guard = self._block_offset_guard = {}
        storage_ref = dst_tensor.untyped_storage()
        storage = storage_ref.data_ptr()
        # A captured copy replays later, so the record cannot vouch for the device bytes: copy, and
        # leave no record behind.
        capturing = dst_tensor.is_cuda and torch.cuda.is_current_stream_capturing()
        if num_contexts != 0 or capturing:
            guard.pop(storage, None)
            if self._block_offset_images is not None:
                self._block_offset_images.pop(storage, None)
            return False
        rows = copy_idx.tolist()
        key = (
            dst_tensor.data_ptr(),
            tuple(dst_tensor.shape),
            tuple(dst_tensor.stride()),
            tuple(rows),
        )
        host = self._block_offset_host
        if host is None:
            host = self._block_offset_host = self.host_kv_cache_block_offsets.numpy()
        current = host[:, rows, 0, :]
        last = guard.get(storage)
        if last is not None and last[0] == key:
            changed = last[1] != current
            if not changed.any():
                return True
            if (
                self.patch_unchanged_draft_block_offsets
                and np.count_nonzero(changed) <= self.BLOCK_OFFSET_PATCH_MAX
                and self._patch_block_offsets(dst_tensor, storage, last[1], current, changed)
            ):
                guard[storage] = (key, current, storage_ref)
                self.block_offset_patches += 1
                return True
        guard[storage] = (key, current, storage_ref)
        if self._block_offset_images is not None:
            self._block_offset_images.pop(storage, None)
        return False

    def _block_offset_transform(self, values: np.ndarray, pools: np.ndarray) -> tuple:
        """The copy kernel's K / V entries for field-0 page indices ``values`` of pools ``pools`` (int32 arrays of one
        shape): K = 0 if v == BAD_PAGE_INDEX (-1) else index_scales[p] * v, V = 0 if v == -1 else K + kv_offset[p],
        in int32 with two's-complement wrap, as kvCacheManagerV2Utils.cu writes them."""
        scales = self.index_scales.numpy().astype(np.int32, copy=False)[pools]
        offsets = self.kv_offset.numpy().astype(np.int32, copy=False)[pools]
        bad = values == -1
        with np.errstate(over="ignore"):
            key_index = np.where(bad, np.int32(0), scales * values).astype(np.int32, copy=False)
            value_index = np.where(bad, np.int32(0), key_index + offsets).astype(
                np.int32, copy=False
            )
        return key_index, value_index

    def _patch_block_offsets(
        self,
        dst_tensor: torch.Tensor,
        storage: int,
        previous: np.ndarray,
        current: np.ndarray,
        changed: np.ndarray,
    ) -> bool:
        """Rewrite the copied rows of ``dst_tensor`` (field-0 page indices ``previous`` -> ``current``, ``changed``
        where they differ) as one host-to-device copy per pool; False (the caller launches the copy kernel) when it
        cannot.

        The rows' device image is kept on the host per destination storage: built once from ``previous`` with the copy
        kernel's int32 transform (_block_offset_transform) when the destination was last written by the kernel, then
        updated in only the changed entries, so the bytes it holds are the ones the kernel would write for
        ``current``. The image is staged into one of BLOCK_OFFSET_PATCH_SLOTS pinned slots, each reused only after its
        previous copy's event (one per slot, recorded again) completed, and copied over dst[p, :rows] on the manager's
        stream. Used only when the destination is contiguous and no capture is in progress.
        """
        if not dst_tensor.is_contiguous() or torch.cuda.is_current_stream_capturing():
            return False
        pools, rows, width = current.shape
        if (
            dst_tensor.dim() != 4
            or tuple(dst_tensor.shape[2:]) != (2, width)
            or dst_tensor.shape[1] < rows
        ):
            return False
        images = self._block_offset_images
        if images is None:
            images = self._block_offset_images = {}
        image = images.get(storage)
        if image is None or image.shape != (pools, rows, 2, width):
            image = np.empty((pools, rows, 2, width), dtype=np.int32)
            pool_ids = np.arange(pools, dtype=np.intp).reshape(pools, 1, 1)
            key_index, value_index = self._block_offset_transform(
                previous.astype(np.int32, copy=False), np.broadcast_to(pool_ids, previous.shape)
            )
            image[:, :, 0, :] = key_index
            image[:, :, 1, :] = value_index
            images[storage] = image
        pool, row, column = np.nonzero(changed)
        key_index, value_index = self._block_offset_transform(
            current[pool, row, column].astype(np.int32, copy=False), pool
        )
        image[pool, row, 0, column] = key_index
        image[pool, row, 1, column] = value_index
        ring = self._block_offset_patch_ring
        if ring is None:
            ring = self._block_offset_patch_ring = [None] * self.BLOCK_OFFSET_PATCH_SLOTS
        entry = ring[self.block_offset_patches % self.BLOCK_OFFSET_PATCH_SLOTS]
        if entry is None or entry.staging.shape != (pools, rows, 2, width):
            staging = torch.empty(
                (pools, rows, 2, width), dtype=torch.int32, pin_memory=prefer_pinned()
            )
            entry = _BlockOffsetPatch(staging, staging.numpy(), host_completion_event("fence"))
            ring[self.block_offset_patches % self.BLOCK_OFFSET_PATCH_SLOTS] = entry
        elif entry.pending:
            entry.event.synchronize()
        np.copyto(entry.image, image)
        stream = self._stream
        if stream == torch.cuda.current_stream():
            for p in range(pools):
                dst_tensor[p, :rows].copy_(entry.staging[p], non_blocking=True)
        else:
            with torch.cuda.stream(stream):
                for p in range(pools):
                    dst_tensor[p, :rows].copy_(entry.staging[p], non_blocking=True)
        entry.event.record(stream)
        entry.pending = True
        return True

    # Trailing blocks of a request that a decode step can change at an unchanged block count: a step appends at
    # most one block and the rewind of its rejected drafts frees at most one, so only the last block can come back
    # on another page; two cover any step of fewer than two blocks' tokens.
    _BLOCK_TABLE_KEY_TAIL_BLOCKS = 2

    def batch_block_table_key(self, request_ids: List[int]) -> Optional[tuple]:
        """Key of the rows ``copy_batch_block_offsets`` writes for ``request_ids``: equal keys mean an identical
        copy for a batch of fewer than two blocks' tokens per request and step. Per request: its block count and
        the page indices of its last blocks (beam 0). None where the device table is not a plain copy of the host
        table (per-layer page tables, sparse KV offload) or blocks can change otherwise (block or scratch reuse, a
        finite attention window freeing earlier blocks, other beams)."""
        if (
            self.enable_swa_scratch_reuse
            or self.enable_block_reuse
            or self.max_beam_width > 1
            or any(
                window is not None and window < self.max_seq_len
                for window in self.max_attention_window_vec
            )
            or self._use_per_layer_page_tables
            or self._sparse_kv_offload is not None
        ):
            return None
        host = self.host_kv_cache_block_offsets.numpy()
        keys = []
        for request_id in request_ids:
            kv_cache = self.kv_cache_map.get(request_id)
            if kv_cache is None:
                return None
            num_blocks = int(kv_cache.num_blocks)
            row = self.index_mapper.get_index(request_id) * self.max_beam_width
            first = max(0, num_blocks - self._BLOCK_TABLE_KEY_TAIL_BLOCKS)
            keys.append((num_blocks, host[:, row, 0, first:num_blocks].tobytes()))
        return tuple(keys)

    @staticmethod
    def _derive_reuse_salt(cache_salt: str | None) -> str | None:
        """Return the string namespace shared by creation, prefetch and probes."""
        return cache_salt

    def _create_kv_cache(
        self,
        request_id: int,
        lora_task_id: int | None,
        input_tokens: Sequence[TokenIdExt] | None,
        *,
        cache_salt: str | None = None,
        is_dummy: bool = False,
        enable_request_stats: bool = False,
        expected_prompt_length: int | None = None,
        kv_cache_retention_config: KvCacheRetentionConfig | None = None,
        custom_priority_callback: PagePriorityCallback | None = None,
        locality_domain_id: int | None = None,
        optional_reuse_max_backtrack: int = 0,
    ):
        """Create the cache of one request.

        ``custom_priority_callback`` sets the eviction priority of the pages
        this cache creates (see :meth:`_context_priority_callback`); the SWA
        endpoint priorities still decide the sliding-window attention pages.
        """
        assert request_id not in self.kv_cache_map, (
            f"KV cache for request {request_id} already exists"
        )
        if self.num_locality_domains > 1:
            assert locality_domain_id is not None, (
                "Localized KV cache managers require a concrete locality_domain_id"
            )
            assert 0 <= locality_domain_id < self.num_locality_domains, (
                f"locality_domain_id must be in [0, {self.num_locality_domains}), "
                f"got {locality_domain_id}"
            )
        else:
            assert locality_domain_id is None, (
                "Non-localized KV cache managers require locality_domain_id=None"
            )
        if self.index_mapper.num_free_slots() == 0:
            logger.warning(
                "No free IndexMapper slots for request %s "
                "(%d/%d slots in use, likely held by DISAGG_GENERATION_TRANS_IN_PROGRESS requests). "
                "Skipping KV cache creation; request will retry next iteration.",
                request_id,
                self.index_mapper.size(),
                self.index_mapper.size(),
            )
            return None
        # Synthetic requests must neither claim real prefixes nor publish reusable blocks.
        # Skipping the initial lookup avoids reserving any user-visible salt value.
        if is_dummy:
            if expected_prompt_length is None and input_tokens is not None:
                expected_prompt_length = len(input_tokens)
            input_tokens = None
        reuse_salt = self._derive_reuse_salt(cache_salt)
        enable_request_stats = enable_request_stats and not is_dummy and not self.is_draft
        priority_kwargs = {}
        if (
            self._swa_endpoint_rewind > 0
            and self.enable_block_reuse
            and self.block_reuse_policy == BlockReusePolicy.ALL_REUSABLE
            and not is_dummy
            and not self.is_draft
            and expected_prompt_length is not None
        ):
            priority_kwargs["custom_priority_callback"] = _swa_endpoint_priority(
                expected_prompt_length, self.tokens_per_block, self._swa_endpoint_rewind
            )
        if custom_priority_callback is not None and not is_dummy:
            swa_priority = priority_kwargs.get("custom_priority_callback")
            if swa_priority is None:
                priority_kwargs["custom_priority_callback"] = custom_priority_callback
            else:

                def priority(ordinal: int, life_cycle: object) -> int:
                    if isinstance(life_cycle, AttnLifeCycle):
                        return swa_priority(ordinal, life_cycle)
                    return custom_priority_callback(ordinal, life_cycle)

                priority_kwargs["custom_priority_callback"] = priority
        kv_cache = self.impl.create_kv_cache(
            ReuseScope(lora_id=lora_task_id, salt=reuse_salt),
            input_tokens,
            id=request_id,
            enable_request_stats=enable_request_stats,
            expected_prompt_length=expected_prompt_length,
            kv_cache_retention_config=kv_cache_retention_config,
            locality_domain_id=locality_domain_id,
            optional_reuse_max_backtrack=optional_reuse_max_backtrack,
            **priority_kwargs,
        )
        self.kv_cache_map[request_id] = kv_cache
        if locality_domain_id is not None:
            self._locality_domain_load[locality_domain_id] += 1
            if not is_dummy and self._locality_domain_pending[locality_domain_id] > 0:
                self._locality_domain_pending[locality_domain_id] -= 1
        if enable_request_stats and not self.enable_stats:
            self._request_stats_enabled_ids.add(request_id)
        if is_dummy:
            kv_cache.stop_committing()
            self.impl.mark_stats_excluded(request_id)
            kv_cache.discard_pending_stats()
            if (
                self._reserves_completion or self._reserves_disagg_completion
            ) and request_id != _GUARD_PAGE_REQUEST_ID:
                self._completion_dummy_ids.add(request_id)
        self.index_mapper.add_new_sequence(request_id)
        self._set_page_index_bufs(request_id, kv_cache)
        return kv_cache

    def probe_prefix_match_length(self, input_tokens, lora_task_id=None, cache_salt=None):
        """Probe the v2 KV cache radix tree for prefix match length.

        Returns the number of prefix tokens already cached on this rank,
        without acquiring page ownership. Mirrors the v1 ``KVCacheManager``
        adapter so ``KVCacheAwareADPRouter`` works on both KV cache backends.

        ``cache_salt`` (and ``lora_task_id``) must match the values used by
        ``_create_kv_cache``; the salt is derived from the ``cache_salt``
        string the same way, so the probe queries the same reuse namespace.
        Otherwise the router would see an incorrect match length.
        """
        if not self.enable_block_reuse:
            return 0
        if len(input_tokens) == 0:
            return 0
        reuse_salt = self._derive_reuse_salt(cache_salt)
        return self.impl.probe_reuse(
            ReuseScope(lora_id=lora_task_id, salt=reuse_salt),
            input_tokens,
        )

    def _prefix_match_per_domain(
        self, input_tokens, lora_task_id=None, cache_salt=None
    ) -> list[int]:
        """Cached prefix length of *input_tokens*, credited to each locality domain by its share of the
        matched prefix's GPU-resident pages."""
        if len(input_tokens) == 0:
            return [0] * self.num_locality_domains
        scope = ReuseScope(lora_id=lora_task_id, salt=self._derive_reuse_salt(cache_salt))
        matched = self.impl.probe_reuse(scope, input_tokens)
        resident = self.impl.probe_reuse_domains(scope, input_tokens)
        total = sum(resident)
        if matched == 0 or total == 0:
            return [0] * self.num_locality_domains
        return [matched * count // total for count in resident]

    def probe_first_new_block_key(self, req: LlmRequest) -> bytes | None:
        """Key of the first block whose pages *req* would commit, or None.

        The identity of the first block this request contributes to the radix
        tree. The scheduler uses it to defer duplicate requests that would
        otherwise recompute the same prefix in the same iteration.

        Read-only: no pages are acquired and nothing is inserted into the tree,
        so the result is advisory in exactly the same way ``probe_reuse`` is.

        Two things the caller depends on:

        * The key is derived from the *pruned* reuse length, i.e. the first
          block this request would **commit pages for** -- not the first block
          key absent from the tree. Under VSWA these differ: a sliding-window
          life cycle keeps its tree node when its page is released
          (``Block.clear_stale_blocks_after_page_unlink`` only removes the
          subtree for full attention / sink blocks), so a node may exist with no
          usable page. ``probe_reuse`` already accounts for window staleness via
          ``_prune_match`` / ``AttnLifeCycle.get_stale_range``, so variable
          window sizes need no extra guard here.
        * The token sequence has to be the one ``prepare_context_cache`` matches
          on, or the probe keys a different block than the request actually
          commits and the deduplication silently never fires. Both go through
          ``_context_reuse_tokens``, which owns the last-token exclusion and the
          draft lookahead that ``reuse_match_backoff`` adds as match evidence.

        Return None when reuse is off, the lookup has no tokens, or the
        request would contribute no full block. DKV also returns None.
        A rank-local key cannot decide which requests the group should defer.
        """
        if not self.enable_block_reuse or self.dkv is not None:
            return None
        tokens = self._context_reuse_tokens(req)
        # Length test rather than truthiness: on the C++ backend this is the
        # request's zero-copy int32 view, and an array has no truth value.
        if len(tokens) == 0:
            # A 1-token prompt marshals to an empty sequence: the last token is
            # excluded, so there is nothing to look up and nothing to contribute.
            return None
        scope = ReuseScope(lora_id=req.lora_task_id, salt=self._derive_reuse_salt(req.cache_salt))
        return self.impl.probe_first_new_block_key(scope, tokens)

    def prefetch_for_context_tokens(self, requests: list) -> bool:
        """Prefetch radix-tree blocks from a cold level (disk or remote) to the host for upcoming context requests.

        Returns True if all prefetches succeeded, False if any failed.
        """
        if not self.enable_block_reuse:
            return False
        if not self.can_evict:
            return True
        # Prefetch holds storage without claiming a request's retention interval.
        success = True
        for req in requests:
            tokens = self._context_reuse_tokens(req)
            # Use the same salt derivation as _create_kv_cache so the transient
            # cache hits the same radix-tree blocks.
            reuse_salt = self._derive_reuse_salt(req.cache_salt)
            try:
                prefetched = self.impl.prefetch_reuse(
                    ReuseScope(lora_id=req.lora_task_id, salt=reuse_salt), tokens, CACHE_LEVEL1
                )
            except RemoteMemError as error:
                # A failed remote level has retired; its pages drop from the tree, so the request recomputes them.
                logger.warning(f"prefetch for request {req.py_request_id} failed: {error}")
                success = False
                continue
            if not prefetched:
                logger.warning("prefetch failed for request %s", req.py_request_id)
                success = False
        return success

    def validate_sleep_config(self, mode: RestoreMode) -> None:
        """Reject unsupported ownership or backup tiers before memory dispatch.

        Limited backup capacity emits a warning. Retained pages must still pass
        the native capacity check after requests drain.

        Args:
            mode: The restore mode configured for the KV_CACHE tag.

        Raises:
            ValueError: Unsupported locality domains, an attached lender, or no backup tier.
        """
        if self.dkv is not None:
            raise ValueError("KV_CACHE sleep cannot preserve DKV peer mappings")
        if self.num_locality_domains > 1:
            raise ValueError(
                "KV_CACHE sleep with multiple locality domains is not supported. "
                "Exclude KV_CACHE or disable locality domains."
            )
        if self._sharing is not None:
            raise ValueError(
                "KV_CACHE sleep with an attached KV cache lender requires a lender "
                "sleep/wake lifecycle, which is not supported. Exclude KV_CACHE "
                "while a lender is attached."
            )
        if mode in (RestoreMode.NONE, RestoreMode.MEMSET):
            return
        tiers = self.impl.init_config.cache_tiers
        gpu_levels = [i for i, tier in enumerate(tiers) if isinstance(tier, GpuCacheTierConfig)]
        gpu_quota = sum(tiers[i].quota for i in gpu_levels)
        cold_tiers = tiers[gpu_levels[-1] + 1 :]
        if not any(
            isinstance(tier, (HostCacheTierConfig, DiskCacheTierConfig)) and tier.quota > 0
            for tier in cold_tiers
        ):
            raise ValueError(
                "KVCacheManagerV2 CPU/PINNED sleep requires a nonzero HOST or DISK "
                "cache tier below all GPU levels. Configure offload capacity or "
                "use NONE/MEMSET for KV_CACHE."
            )
        host_quota = max(
            (tier.quota for tier in cold_tiers if isinstance(tier, HostCacheTierConfig)),
            default=0,
        )
        if host_quota < gpu_quota:
            shortfall = gpu_quota - host_quota
            logger.warning_once(
                "KVCacheManagerV2 CPU/PINNED sleep has a host tier below all GPU levels smaller "
                "than the combined hot and cold GPU cache quota, so reusable pages may be dropped "
                "and the release fails if live pages of retained internal requests do not fit. "
                f"Combined GPU quota: {gpu_quota} bytes ({gpu_quota / (1 << 20):.2f} MiB); "
                f"largest eligible host tier: {host_quota} bytes ({host_quota / (1 << 20):.2f} MiB); "
                f"shortfall: {shortfall} bytes ({shortfall / (1 << 20):.2f} MiB). "
                "These are configured per-manager quotas, not current usage or a "
                "guaranteed host_cache_size requirement. Disk tiers and sparse backups "
                "are not included; the native held-page preflight remains authoritative.",
                # The logger's deduplication keys must not keep the manager alive.
                key=("kv_sleep_host_shortfall", weakref.ref(self), gpu_quota, host_quota),
            )

    def validate_memory_release(
        self, mode: RestoreMode, *, retiring_padding_ids: set[int] | None = None
    ) -> None:
        """Check held-page capacity and ownership after requests have drained.

        Args:
            mode: Configured KV restore policy.
            retiring_padding_ids: When called by the executor, the graph requests it
                will retire from this manager along with its diagnostic guard.

        Raises:
            ValueError: Configuration or native capacity preflight fails.
            RuntimeError: Native ownership or transition state is invalid.
        """
        self.validate_sleep_config(mode)
        discard = mode in (RestoreMode.NONE, RestoreMode.MEMSET)
        retiring = []
        if not discard and retiring_padding_ids is not None:
            retiring = [
                self.kv_cache_map[key]
                for key in sorted(retiring_padding_ids | {_GUARD_PAGE_REQUEST_ID})
                if key in self.kv_cache_map
            ]
        try:
            self.impl.validate_memory_release(discard=discard, retiring=retiring)
        except (OutOfPagesError, OutOfMemoryError, ResourceBusyError, MemoryError) as error:
            raise ValueError(f"KV memory release preflight failed: {error}") from error

    def release_memory(
        self, mode: RestoreMode, *, on_cleared: Optional[Callable[[], None]] = None
    ) -> None:
        """Release native backing after draining; repeat calls in the same mode are no-ops.

        Args:
            mode: Discard policy or best-effort preservation through cache tiers.
            on_cleared: Invalidate dependent state when native prefix validity changes.

        Raises:
            ValueError: Unsupported configuration or a different mode while asleep.
            RuntimeError: Discard would affect user caches or native release fails.
            MemoryReleaseAbortedError: Local execution recovered after a failed release;
                reuse_state_changed reports whether distributed reuse can differ.
            OutOfMemoryError: Allocation or offload fails without proven recovery.
            OutOfPagesError: Native page capacity is insufficient without proven recovery.
            ResourceBusyError: Native resources cannot be released safely.
            MemoryError: Host allocation fails without proven recovery.
        """
        if self._sleep_restore_mode is not None:
            if self._sleep_restore_mode != mode:
                raise ValueError("KV cache is already asleep with a different restore mode")
            return
        self.validate_sleep_config(mode)
        discard = mode in (RestoreMode.NONE, RestoreMode.MEMSET)
        if discard and any(
            not self.impl.is_stats_excluded(req_id) or cache.num_committed_tokens != 0
            for req_id, cache in self.kv_cache_map.items()
        ):
            raise RuntimeError(
                "Discarding KV cache memory requires all user requests to be drained"
            )
        for req_id in list(
            self._logical_cap.keys()
            | self._deferred_hist_len.keys()
            | self._disagg_prealloc_credit.keys()
        ):
            self._flush_deferred_state(req_id, self.kv_cache_map.get(req_id))
        reuse_version = self.impl.get_reuse_state_version()
        saved_host_quota = 0
        saved_sparse_host_quota = 0
        if discard:
            cfg = getattr(self, "kv_cache_manager_py_config", None)
            tiers = getattr(cfg, "cache_tiers", ()) if cfg is not None else ()
            if len(tiers) > 1 and isinstance(tiers[1], HostCacheTierConfig):
                saved_host_quota = int(self.impl.get_quota(CACHE_LEVEL1))
            if getattr(self, "_sparse_kv_offload", None) is not None:
                saved_sparse_host_quota = self._get_host_backed_pool_bytes()
        try:
            if discard:
                with _host_memory_release_scope():
                    self.impl.release_gpu_memory(discard=True)
            else:
                self.impl.release_gpu_memory(discard=False)
        except (
            OutOfPagesError,
            OutOfMemoryError,
            ResourceBusyError,
            RuntimeError,
            MemoryError,
        ) as error:
            if not self.impl.is_memory_ready():
                raise
            reuse_state_changed = self.impl.get_reuse_state_version() != reuse_version
            if reuse_state_changed:
                self._fresh_pages_filled.clear()
                self._clear_reuse_metadata(on_cleared)
            self._restore_memory_bindings()
            raise MemoryReleaseAbortedError(
                "KV memory release failed; execution state restored",
                reuse_state_changed=reuse_state_changed,
            ) from error
        else:
            self._sleep_restore_mode = mode
            if discard:
                # Discard sleep frees physical backing now, while native storage retains
                # saved quotas to re-materialize on wakeup. Keep the exact wake commitment
                # registered so concurrent host-budget admission cannot oversubscribe it.
                if (
                    saved_host_quota > 0
                    or saved_sparse_host_quota > 0
                    or self in _LIVE_HOST_TIER_QUOTAS
                ):
                    _register_live_host_tier_quota(
                        self,
                        saved_host_quota,
                        sparse_host_quota=saved_sparse_host_quota,
                    )
                self._fresh_pages_filled.clear()
                self._clear_reuse_metadata(on_cleared)
        finally:
            # Native release can emit events even when it fails. Publish them
            # while inference is paused, without starting a buffered ADP gather.
            event_manager = self.event_manager
            if isinstance(event_manager, StreamingKVCacheEventManager):
                dropped_batches = event_manager.dropped_batches
                try:
                    self.flush_iteration_events()
                except Exception as error:
                    # Event publication must not hide the native outcome used
                    # to decide whether earlier managers can roll back.
                    logger.error(
                        f"Could not publish streaming KV events after memory release: {error}"
                    )
                if event_manager.dropped_batches != dropped_batches:
                    # Event delivery is best-effort. It must not replace the
                    # release outcome that controls rollback of other managers.
                    logger.error("Could not enqueue streaming KV events after memory release")

    def _zero_pools_on_wakeup(self, mode: RestoreMode) -> bool:
        """Whether restored GPU pools are zeroed before surviving pages return to them."""
        # Fresh backing must not expose NaNs in masked attention tails or
        # uninitialized replay counters in retained internal SSM caches.
        return True

    def materialize_memory(self) -> None:
        """Restore pool backing and reconnect surviving requests to their cache pages."""
        mode = self._sleep_restore_mode
        if mode is None:
            return
        self.impl.materialize_gpu_memory(zero=self._zero_pools_on_wakeup(mode))
        self._restore_memory_bindings()
        if mode in (RestoreMode.NONE, RestoreMode.MEMSET):
            cfg = getattr(self, "kv_cache_manager_py_config", None)
            tiers = getattr(cfg, "cache_tiers", ()) if cfg is not None else ()
            host_q = (
                int(self.impl.get_quota(CACHE_LEVEL1))
                if len(tiers) > 1 and isinstance(tiers[1], HostCacheTierConfig)
                else 0
            )
            sparse_q = (
                self._get_host_backed_pool_bytes()
                if getattr(self, "_sparse_kv_offload", None) is not None
                else 0
            )
            if host_q > 0 or sparse_q > 0 or self in _LIVE_HOST_TIER_QUOTAS:
                _register_live_host_tier_quota(self, host_q, sparse_host_quota=sparse_q)
        self._sleep_restore_mode = None

    def _restore_memory_bindings(self) -> None:
        """Republish Python-owned indices after native cache/Batch restoration."""
        for req_id, cache in self.kv_cache_map.items():
            if cache.is_active and cache.batch_row is None:
                self._restore_page_index_bufs(req_id, cache)
        if _GUARD_PAGE_REQUEST_ID in self.kv_cache_map:
            self._guard_page_by_layer.clear()
            for candidate in self._iter_guard_candidate_buffers():
                key, buffer, pages = self._resolve_guard_candidate(candidate)
                page = next((int(p) for p in pages if p != BAD_PAGE_INDEX), None)
                if page is None or not 0 <= page < buffer.shape[0]:
                    continue
                if _fill_kv_pages(buffer, [page], self._guard_page_value):
                    self._guard_page_by_layer[key] = page
            if not self._guard_page_by_layer:
                raise RuntimeError("Could not restore the KV cache guard page after wakeup")
        self._stream.synchronize()

    def _clear_reuse_metadata(self, on_cleared: Optional[Callable[[], None]]) -> None:
        """Invalidate dependent state after native prefix validity can change."""
        if on_cleared is not None:
            on_cleared()
        if self.conversation_manager is not None:
            self.conversation_manager.clear()

    def forward_hot_reload_keep_cache_support(self) -> Optional[str]:
        """Return None when a hot reload can keep this manager's prefix cache, else why not."""
        if self.is_draft:
            return "draft KV cache manager"
        if self.num_locality_domains > 1:
            return "locality domains split the layer buffers"
        if self.mixed_precision_high_layers:
            return "mixed-precision high-pool layers"
        if self.enable_swa_scratch_reuse:
            return "SWA scratch reuse writes outside dummy pages"
        if self._sparse_kv_offload is not None:
            return "host-backed sparse KV pools"
        if self._sharing is not None:
            return "KV cache lending"
        if self.keeps_recurrent_state:
            return "recurrent-state pools"
        if self._fhr_keep_cache_scope is not None:
            return "a keep-cache scope is already active"
        return None

    def begin_forward_hot_reload_keep_cache(self) -> _ForwardHotReloadKeepCacheScope:
        """Start recording dummy pages; call before retiring graph padding dummies."""
        reason = self.forward_hot_reload_keep_cache_support()
        if reason is not None:
            raise RuntimeError(f"Cannot keep the prefix cache across hot reload: {reason}")
        # Same as reset_reuse_state's first step: no close stays pending across the reload.
        self.flush_deferred_closes()
        scope = _ForwardHotReloadKeepCacheScope(self)
        self._fhr_keep_cache_scope = scope
        return scope

    def arm_forward_hot_reload_keep_cache(
        self,
        allgather: Optional[Callable] = None,
        *,
        min_blocks: int = 0,
        long_seq_min_tokens: int = 0,
    ) -> None:
        """Fix the rank-agreed free and bounded reclaimable slot budgets right before warmup."""
        scope = self._fhr_keep_cache_scope
        if scope is None:
            raise RuntimeError("No forward hot reload keep-cache scope is active")
        scope.arm(allgather, min_blocks=min_blocks, long_seq_min_tokens=long_seq_min_tokens)

    def end_forward_hot_reload_keep_cache(self, finish: bool = True) -> Dict[str, object]:
        """Zero exactly the recorded dummy pages and close the scope.

        ``finish=False`` (a failed install) closes the scope without zeroing.
        """
        scope = self._fhr_keep_cache_scope
        if not finish:
            self._fhr_keep_cache_scope = None
            return {}
        if scope is None:
            raise RuntimeError("No forward hot reload keep-cache scope is active")
        try:
            return scope.finish()
        finally:
            self._fhr_keep_cache_scope = None

    def reset_reuse_state(
        self,
        *,
        on_cleared: Optional[Callable[[], None]] = None,
    ):
        # A deferred close commits its pages for reuse, which must not outlive the clear.
        self.flush_deferred_closes()
        try:
            self.impl.clear_reusable_blocks()
            self._clear_reuse_metadata(on_cleared)
            if self._sharing is not None:
                # Explicit reuse resets can follow a weight update. Old names
                # must not identify pages computed with the new weights.
                self._sharing._on_reset()
        finally:
            # The sidecar consumes the per-rank streaming publisher. Flush it
            # even while inference is paused, without starting a buffered ADP gather.
            if isinstance(self.event_manager, StreamingKVCacheEventManager):
                self.flush_iteration_events()
