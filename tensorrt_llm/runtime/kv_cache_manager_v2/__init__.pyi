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
import enum
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    ClassVar,
    Final,
    Iterable,
    Iterator,
    NamedTuple,
    NewType,
    Protocol,
    Sequence,
    Type,
    TypeAlias,
    Union,
)

# From _common.py
NDEBUG: Final[int]
DEFAULT_BEAM_INDEX: Final[BeamIndex]
BAD_PAGE_INDEX: Final[int]
GPU_LEVEL: Final[CacheLevel]
CACHE_LEVEL1: Final[CacheLevel]

class CorruptedError(Exception):
    """Raised by every public entry point once a broken invariant has been recorded."""

class CuError(Exception):
    """A CUDA driver call failed; carries the driver's own status code."""

    error_code: Any

class LogicError(Exception):
    """An operation violates the cache or batch's state and usage requirements."""

class OutOfMemoryError(Exception): ...
class OutOfPagesError(OutOfMemoryError): ...

def poison_reason() -> str | None:
    """First recorded invariant violation, or None. Never clears, so it is safe to poll."""

def take_poison() -> str | None:
    """Report the recorded violation and clear it, but only once no manager is alive."""

def num_live_managers() -> int:
    """Number of constructed, not-yet-destroyed managers."""

class CacheTier(enum.IntEnum):
    GPU_MEM = 0
    HOST_MEM = 1
    DISK = 2

class PageStatus(enum.Enum):
    LOCKED = enum.auto()
    HELD = enum.auto()
    DROPPABLE = enum.auto()

class PageIndexMode(enum.IntEnum):
    SHARED = 0
    PER_LAYER = 1

LifeCycleId = NewType("LifeCycleId", int)
LayerGroupId: TypeAlias = LifeCycleId

class AttnLifeCycle:
    """The attention life cycle, keyed by its window, sink-token shape, and sparsity."""

    @staticmethod
    def make(
        window_size: int | None,
        num_sink_tokens: int | None,
        tokens_per_block: int,
        is_sparse: bool = False,
    ) -> "AttnLifeCycle": ...
    @property
    def window_size(self) -> int | None: ...
    @property
    def num_sink_blocks(self) -> int: ...
    @property
    def is_sparse(self) -> bool: ...
    def get_stale_range(self, history_length: int, tokens_per_block: int) -> HalfOpenRange: ...

class SwaEndpointPriority:
    """The sliding-window endpoint page-priority rule evaluated in C++.

    Pass it as create_kv_cache's custom_priority_callback: no Python call per new page. Calling it gives the priority
    of a page.
    """

    def __init__(self, prompt_length: int, tokens_per_block: int, rewind_tokens: int) -> None: ...
    @property
    def prompt_length(self) -> int: ...
    @property
    def tokens_per_block(self) -> int: ...
    @property
    def rewind_tokens(self) -> int: ...
    def __call__(self, ordinal: int, life_cycle: object) -> int: ...

CacheLevel = NewType("CacheLevel", int)
TokenId = NewType("TokenId", int)
TokenIdExt = Union[TokenId, bytes]

class PlannedDropHandle:
    def drop(self) -> None: ...

class ChainDemoteHandle:
    """Weak references to one committed chain's full-attention pages.

    ``demote()`` marks the pages of the chain's subtree-closed, unheld blocks evict-first. Destruction and
    ``release()`` never touch pages.
    """

    def absorb(self, other: ChainDemoteHandle) -> None: ...
    def demote(self) -> tuple[int, int, int, int, int, int]:
        """Demote the chain's eligible blocks and invalidate the handle.

        Returns (plan_blocks, demoted_blocks, demoted_pages, demoted_pages_gpu, kept_shared_blocks,
        kept_held_blocks).
        """
    def release(self) -> None: ...
    @property
    def valid(self) -> bool: ...
    @property
    def num_refs(self) -> int: ...

class ReturnDestination:
    """The slots one return of a moved chain writes into, one per block ordinal.

    Owned by one thread at a time. Destroying an unconsumed destination quarantines its slots.
    """

    @property
    def level(self) -> int: ...
    @property
    def ordinals(self) -> list[int]: ...
    @property
    def num_slots(self) -> int: ...
    @property
    def from_reserve(self) -> bool: ...
    @property
    def base_page_indices(self) -> list[int]: ...
    def all_ready(self) -> bool: ...
    def num_pending_events(self) -> int: ...
    def wait_in_stream(self, cuda_stream: int) -> None: ...
    def slot_addresses(self, pool_index: int = 0) -> list[int]: ...

class ReturnSlotReserve:
    """Free GPU slots of the full-attention pool group set aside for returns of moved chains."""

    def refill(self) -> int: ...
    def take(
        self, ordinals: Sequence[int], require_ready: bool, prefer_runs: bool = False
    ) -> ReturnDestination | None: ...
    def give_back(self, dest: ReturnDestination) -> None: ...
    def quarantine(self, dest: ReturnDestination) -> None: ...
    def stats(self) -> dict[str, int]: ...
    @property
    def deficit(self) -> int: ...
    @property
    def target(self) -> int: ...
    @target.setter
    def target(self, value: int) -> None: ...
    @property
    def life_cycle(self) -> int: ...

class ChainAwayState(enum.Enum):
    PLANNED = 0
    AWAY = 1
    LANDED = 2
    DROPPED = 3
    RELEASED = 4

class ChainAwayHandle:
    """One committed chain whose full-attention pages may be released and later returned."""

    def away(
        self,
        min_ordinal: int = 0,
        end_ordinal: int = -1,
        reserve: ReturnSlotReserve | None = None,
        relax_partial_leaves: bool = True,
    ) -> dict[str, object]: ...
    def away_ordinals(self) -> list[int]: ...
    def prepare_return(self, level: int, ordinals: Sequence[int]) -> ReturnDestination | None: ...
    def land(
        self,
        dest: ReturnDestination,
        copy_stream: int | None = None,
        last_block_valid: int = -1,
        reserve: ReturnSlotReserve | None = None,
    ) -> dict[str, int]: ...
    def abandon(self) -> int: ...
    def touch(self, from_ordinal: int = 0, end_ordinal: int = -1) -> dict[str, int]: ...
    def plan_chain_demote(self, from_block: int) -> ChainDemoteHandle | None: ...
    def release(self) -> None: ...
    def away_token_count(self, ordinal: int) -> int: ...
    @property
    def state(self) -> ChainAwayState: ...
    @property
    def tag(self) -> int: ...
    @property
    def num_blocks(self) -> int: ...
    @property
    def first_away_ordinal(self) -> int: ...

class ReuseScope(NamedTuple):
    lora_id: int | None = None
    salt: int | None = None

SlidingWindowSize: TypeAlias = int | None
LayerId = NewType("LayerId", int)
CudaStream = NewType("CudaStream", int)
BeamIndex = NewType("BeamIndex", int)
MemAddress = NewType("MemAddress", int)
Priority = NewType("Priority", int)
PoolGroupIndex = NewType("PoolGroupIndex", int)
PoolIndex = NewType("PoolIndex", int)

# From _storage_manager.py
class StorageStatistics:
    """Independent per-pool storage counts returned by the manager."""

    @property
    def slot_sizes(self) -> list[int]: ...
    @property
    def total(self) -> int: ...
    @property
    def free(self) -> int: ...
    @property
    def evictable(self) -> int: ...
    @property
    def available(self) -> int: ...
    @property
    def unavailable(self) -> int: ...

# From _stats.py
@dataclass(slots=True)
class KVCacheStatsDelta:
    alloc_total_blocks: int = 0
    alloc_new_blocks: int = 0
    reused_blocks: int = 0
    missed_blocks: int = 0

@dataclass(slots=True)
class KVCacheIterationStatsDelta:
    iter_alloc_total_blocks: int = 0
    iter_alloc_new_blocks: int = 0
    iter_reused_blocks: int = 0
    iter_full_reused_blocks: int = 0
    iter_partial_reused_blocks: int = 0
    iter_missed_blocks: int = 0
    iter_gen_alloc_blocks: int = 0
    iter_onboard_blocks: int = 0
    iter_onboard_bytes: int = 0
    iter_offload_blocks: int = 0
    iter_offload_bytes: int = 0
    iter_intra_device_copy_blocks: int = 0
    iter_intra_device_copy_bytes: int = 0
    iter_host_dropped_blocks: int = 0
    iter_host_dropped_bytes: int = 0

@dataclass(slots=True)
class ReusedBlocksByLevel:
    """Reuse block counts split by the cache level the reused pages were resident on.

    Indices are CacheLevel values, so entry i is the i-th configured tier.
    """

    full: list[int]
    partial: list[int]

class SsmSnapshotIterationStatsDelta:
    iter_snapshot_lookups: int = 0
    iter_snapshot_hits: int = 0
    iter_snapshot_misses: int = 0
    iter_reused_tokens: int = 0
    iter_unreused_tokens: int = 0
    iter_aligned_snapshot_hits: int = 0
    iter_unaligned_snapshot_hits: int = 0
    @property
    def iter_snapshot_hit_rate(self) -> float: ...

@dataclass(slots=True, frozen=True)
class PoolGroupPeakBlockStats:
    available: int
    unavailable: int
    evictable: int

# From _config.py
DataRole = NewType("DataRole", str)

class CacheTierConfig(Protocol):
    quota: int
    @property
    def tier(self) -> CacheTier: ...
    def assert_valid(self) -> None: ...

@dataclass(slots=True)
class GpuCacheTierConfig:
    quota: int
    @property
    def tier(self) -> CacheTier: ...
    def assert_valid(self) -> None: ...

class RemoteHostTierConfig:
    """Host memory of another node, lent as fabric-handle chunks (see remote_host_tier.py)."""

    def __init__(
        self, fabric_handles: list[bytes], chunk_bytes: int, verify_nonce: int = 0
    ) -> None: ...
    @property
    def fabric_handles(self) -> list[bytes]: ...
    chunk_bytes: int
    verify_nonce: int
    @property
    def capacity(self) -> int: ...
    def assert_valid(self) -> None: ...

@dataclass(slots=True)
class HostCacheTierConfig:
    quota: int
    remote: RemoteHostTierConfig | None = None
    @property
    def is_remote(self) -> bool: ...
    @property
    def tier(self) -> CacheTier: ...
    def assert_valid(self) -> None: ...

@dataclass(slots=True)
class StoreTierConfig:
    """A last level whose slots are objects of an external store (see store_tier.py)."""

    label: str = "store"
    staging_bytes: int = 0

@dataclass(slots=True)
class DiskCacheTierConfig:
    quota: int
    path: str = ""
    store: StoreTierConfig | None = None
    @property
    def is_store(self) -> bool: ...
    @property
    def tier(self) -> CacheTier: ...
    def assert_valid(self) -> None: ...

@dataclass(slots=True)
class BufferConfig:
    role: DataRole
    size: int
    tokens_per_block_override: int | None = None
    is_sparse: bool = False
    coalescing_group: int = 0

@dataclass(slots=True)
class AttentionLayerConfig:
    layer_id: LayerId
    buffers: list[BufferConfig]
    sliding_window_size: int | None = None
    num_sink_tokens: int | None = None
    @property
    def window_size(self) -> int | None: ...

@dataclass(slots=True)
class SsmLayerConfig:
    layer_id: LayerId
    buffers: list[BufferConfig]

LayerConfig = AttentionLayerConfig | SsmLayerConfig

@dataclass(slots=True)
class KVCacheDesc:
    capacity: int
    history_length: int
    beam_width: int = 1
    prompt_length: int = 0

@dataclass(slots=True)
class BatchDesc:
    kv_caches: list[KVCacheDesc]
    system_prompt_length: int = 0

@dataclass(slots=True)
class SwaScratchReuseConfig:
    max_rewind_len: int = 0

@dataclass(slots=True)
class KVCacheManagerConfig:
    tokens_per_block: int
    cache_tiers: list[CacheTierConfig]
    layers: list[LayerConfig]
    max_util_for_resume: float = ...
    enable_partial_reuse: bool = True
    # Tokens trimmed off the tail of every prefix match; nonzero only for a pool
    # that also holds state reading that many tokens ahead of each position.
    reuse_match_backoff: int = 0
    constraints: list[BatchDesc] = ...
    typical_step: BatchDesc | None = None
    # One positive, normalized hot-tier byte-quota weight per layer group. Cold initialization preserves the implied
    # layer-group slot-count proportions.
    initial_pool_ratio: list[float] | None = None
    swa_scratch_reuse: SwaScratchReuseConfig | None = None
    commit_min_snapshot: bool = False
    enable_stats: bool = True
    text_only: bool = False
    enable_partial_commit: bool = True
    @property
    def enable_swa_scratch_reuse(self) -> bool: ...

# From _event_manager.py
EventBlockHash: TypeAlias = int | str
BlockHashLike: TypeAlias = bytes | EventBlockHash
BlockHashesLike: TypeAlias = BlockHashLike | Iterable[BlockHashLike]
EventTokenId: TypeAlias = int | str
MmKey: TypeAlias = tuple[bytes, int] | tuple[bytes, int, str | None]
AttentionDpGatherFn: TypeAlias = Callable[[list["KVCacheEvent"]], list[list["KVCacheEvent"]]]

@dataclass(slots=True, frozen=True)
class UniqueToken:
    token_id: EventTokenId
    token_extra_id: int = ...

@dataclass(slots=True, frozen=True)
class KVCacheCreatedData:
    num_blocks_per_cache_level: list[int]

@dataclass(slots=True, frozen=True)
class KVCacheStoredBlockData:
    block_hash: EventBlockHash
    tokens: list[UniqueToken]
    cache_level: int
    priority: int
    mm_keys: list[MmKey] = ...
    cache_salt: str | None = ...

@dataclass(slots=True, frozen=True)
class KVCacheStoredData:
    parent_hash: EventBlockHash | None
    blocks: list[KVCacheStoredBlockData]

@dataclass(slots=True, frozen=True)
class KVCacheRemovedData:
    block_hashes: list[EventBlockHash]

@dataclass(slots=True, frozen=True)
class KVCacheEventDiff:
    old_value: int
    new_value: int

@dataclass(slots=True, frozen=True)
class KVCacheUpdatedData:
    block_hash: EventBlockHash
    cache_level: KVCacheEventDiff | None
    priority: KVCacheEventDiff | None

@dataclass(slots=True, frozen=True)
class KVCacheEvent:
    event_id: int
    data: KVCacheCreatedData | KVCacheStoredData | KVCacheRemovedData | KVCacheUpdatedData
    window_size: int
    hash_algo: str | None = None
    attention_dp_rank: int | None = None
    layer_group_id: int | None = None

class StreamingBlockStoredData:
    @property
    def lora_id(self) -> int | None: ...
    @property
    def block_hashes(self) -> list[int]: ...
    @property
    def parent_block_hash(self) -> int | None: ...
    @property
    def token_ids(self) -> list[EventTokenId]: ...
    @property
    def mm_keys(self) -> list[list[MmKey]]: ...

class StreamingBlockRemovedData:
    @property
    def block_hashes(self) -> list[int]: ...

class StreamingEventStats:
    @property
    def stored_blocks(self) -> int: ...
    @property
    def removed_blocks(self) -> int: ...
    @property
    def partial_blocks_suppressed(self) -> int: ...
    @property
    def non_target_life_cycles_ignored(self) -> int: ...
    @property
    def dropped_events(self) -> int: ...

class StreamingEventSink:
    def __init__(
        self,
        max_entries: int = ...,
        mm_token_id_offset: int | None = None,
    ) -> None: ...
    def set_target_life_cycle(self, life_cycle_id: int) -> None: ...
    def drain_iteration_events(
        self,
    ) -> list[StreamingBlockStoredData | StreamingBlockRemovedData]: ...
    @property
    def stats(self) -> StreamingEventStats: ...

class KVCacheEventManager:
    def __init__(
        self,
        max_kv_event_entries: int,
        *,
        window_size: int = ...,
        attention_dp_rank: int | None = None,
        attention_dp_gather: AttentionDpGatherFn | None = None,
        hash_algo: str = ...,
        window_size_by_layer_group: dict[int, int] | None = None,
        mm_token_id_offset: int | None = None,
    ) -> None: ...
    def add_created_event(
        self,
        num_blocks_per_cache_level: Sequence[int],
        layer_group_ids: Sequence[int] | None = None,
    ) -> None: ...
    def set_layer_group_window_sizes(self, window_sizes: dict[int, int]) -> None: ...
    def add_stored_event(
        self,
        parent_hash: EventBlockHash | None,
        blocks: Sequence[KVCacheStoredBlockData],
        layer_group_id: int | None = None,
    ) -> None: ...
    def add_stored_block_event_from_block(self, block: Any) -> None: ...
    def add_stored_life_cycle_event_from_block(self, block: Any, life_cycle_id: int) -> None: ...
    def add_removed_event(self, block_hashes: BlockHashesLike) -> None: ...
    def add_removed_life_cycle_event(self, block_hash: bytes, life_cycle_id: int) -> None: ...
    def add_updated_event(
        self,
        block_hash: BlockHashLike,
        *,
        cache_level: KVCacheEventDiff | None = None,
        priority: KVCacheEventDiff | None = None,
        layer_group_id: int | None = None,
    ) -> None: ...
    def flush_iteration_events(self) -> None: ...
    def get_latest_events(self, timeout_ms: float | None = None) -> list[KVCacheEvent]: ...

# Native key builders, shared with the radix tree so routing hashes match the engine's.
def gen_multimodal_cache_key_tokens(
    id_offset: int,
    multi_modal_data_digest: bytes,
    num_tokens: int,
    token_offset: int = 0,
) -> list[TokenIdExt]: ...
def sequence_to_blockchain_keys(
    tokens_per_block: int,
    reuse_scope: ReuseScope,
    tokens: Sequence[TokenIdExt],
) -> Iterator[tuple[list[TokenIdExt], bytes]]: ...

# From _core/_kv_cache.py
class _Status(enum.Enum):
    ACTIVE = enum.auto()
    SUSPENDED = enum.auto()
    CLOSED = enum.auto()

KvCacheStatus: TypeAlias = _Status

IndexSeq = array.array[int] | memoryview[int]

class BatchDeviceArray:
    """DLPack view of int32 CUDA metadata; the view keeps its allocation alive.

    Treat these arrays as read-only. Convert with ``torch.from_dlpack(view)`` or
    another DLPack consumer, after publication. Holding a view does not pin KV pages.
    """

    def __dlpack_device__(self) -> tuple[int, int]: ...
    def __dlpack__(self, stream: int | None = None, **kwargs: object) -> object: ...

class Batch:
    """Stable request slots and raw GPU metadata across all layer groups.

    Membership is non-owning and exclusive. Closing/destroying a request removes
    it; closing/destroying the batch detaches live requests without closing them.
    Use the requests' owning thread. ``publish`` runs outside graph capture after
    mutations; ``wait_ready`` orders readers after upload and KV-copy completion.
    Call ``record_read`` after submitting reads (or graph replay), before mutating,
    suspending, removing, or closing requests. Device addresses remain stable.
    """

    def __init__(
        self, manager: KVCacheManager, max_rows: int, max_blocks: int, max_beam_width: int = 1
    ) -> None:
        """Allocate fixed device tables. Currently supports beam width 1."""
    @property
    def max_rows(self) -> int: ...
    @property
    def max_blocks(self) -> int: ...
    @property
    def max_beam_width(self) -> int: ...
    @property
    def num_layer_groups(self) -> int: ...
    @property
    def dirty_rows(self) -> list[int]: ...
    def add(self, kv_cache: _KVCache, row: int | None = None) -> int: ...
    def remove(self, kv_cache: _KVCache) -> None: ...
    def close(self) -> None: ...
    def publish(self, cuda_stream: CudaStream) -> list[int]:
        """Queue dirty rows and return their slots. Failures stay dirty; retry before reading."""
    def wait_ready(self, cuda_stream: CudaStream) -> None: ...
    def record_read(self, cuda_stream: CudaStream) -> None: ...
    def resize(
        self,
        capacities: list[int | None],
        history_lengths: list[int | None],
        cuda_stream: CudaStream,
    ) -> list[bool | None]:
        """Lists use stable row slots. Return per-request success (None for holes), then publish."""
    def page_table(self, layer_group_id: LayerGroupId) -> BatchDeviceArray:
        """Raw slot IDs, shape [max_rows, max_beam_width, max_blocks]; preserves BAD_PAGE_INDEX."""
    def num_blocks(self, layer_group_id: LayerGroupId) -> BatchDeviceArray:
        """Eligible history counts, shape [max_rows, max_beam_width]; zero for inactive/dense rows."""

class PageStorageSnapshot:
    """Copied host metadata for one layer group and beam; indices are raw mixed-tier slot IDs.

    ``BAD_PAGE_INDEX`` is preserved and has no cache level. Eligibility is zero for
    prefill, inactive requests and dense groups. Readiness events are retained internally;
    they do not pin storage. Use indices only while the request is active and the version
    matches. Submit reads on the request's stream, or call ``record_page_storage_read``
    after submission on another stream, before mutating or closing the request.
    """

    @property
    def version(self) -> int: ...
    @property
    def row(self) -> int | None: ...
    @property
    def base_page_indices(self) -> list[int]: ...
    @property
    def cache_levels(self) -> list[CacheLevel | None]: ...
    @property
    def eligible_history_blocks(self) -> int: ...
    def wait_ready(self, cuda_stream: CudaStream) -> None:
        """Queue copy-completion waits without blocking the CPU or uploading metadata."""

class _KVCache:
    Status: ClassVar[Type[_Status]]
    id: Any
    def __init__(
        self,
        manager: "KVCacheManager",
        reuse_scope: ReuseScope,
        reuse_match: Any | None,
        id: Any,
        custom_priority_callback: Callable[[int, Any], Priority],
        expected_prompt_length: int | None = None,
        text_only: bool | None = None,
        enable_request_stats: bool = False,
    ) -> None: ...
    def set_base_page_index_buf(
        self, beam_idx: BeamIndex, layer_group_id: LayerGroupId, buf: memoryview | None
    ) -> None: ...
    @property
    def manager(self) -> "KVCacheManager": ...
    @property
    def cuda_stream(self) -> CudaStream: ...
    @cuda_stream.setter
    def cuda_stream(self, cuda_stream: CudaStream) -> None: ...
    @property
    def num_blocks(self) -> int: ...
    def commit_pending_stats(self) -> KVCacheStatsDelta: ...
    def discard_pending_stats(self) -> None: ...
    def close(self) -> None: ...
    @property
    def beam_width(self) -> BeamIndex: ...
    @beam_width.setter
    def beam_width(self, beam_width: BeamIndex) -> None:
        """Expand before the first generation step, never during generation (C++ only).

        First resume the cache and materialize prompt storage (or prepare synthetic
        warmup state). Full prompt blocks are shared; the writable tail, including
        preallocated blocks, is copied using the boundary set by
        ``expected_prompt_length`` at cache creation.
        """
        ...
    def get_base_page_indices(
        self, layer_group_id: LayerGroupId, beam_id: BeamIndex = DEFAULT_BEAM_INDEX
    ) -> IndexSeq: ...
    def get_aggregated_page_indices(
        self,
        layer_group_id: LayerGroupId,
        beam_id: BeamIndex = DEFAULT_BEAM_INDEX,
        valid_only: bool = False,
    ) -> Iterator[int]: ...
    def resize(self, capacity: int | None, history_length: int | None = None) -> bool: ...
    def release_block_pages(self, layer_group_id: LayerGroupId, begin: int, end: int) -> int:
        """Release this active cache's pages of blocks [begin, end) of one attention layer group.

        A full-attention group's after their bytes were copied off the GPU, a window group's (after stop_committing(),
        no scratch slots in use) once nothing reads the window again. Base page indices become BAD; then only close it
        (after a window group's release, resize and resume raise).
        """
    @property
    def capacity(self) -> int: ...
    @capacity.setter
    def capacity(self, capacity: int) -> None: ...
    @property
    def history_length(self) -> int: ...
    @history_length.setter
    def history_length(self, history_length: int) -> None: ...
    def commit(
        self,
        accepted_input_tokens: Sequence[TokenIdExt],
        beam_search_indices: Sequence[int] | None = None,
        is_end: bool = False,
    ) -> None: ...
    @property
    def num_committed_tokens(self) -> int: ...
    @property
    def cached_tokens_by_level(self) -> list[int]: ...
    def _get_last_cached_token_level(self) -> int | None: ...
    @property
    def committed_tokens(self) -> list[TokenIdExt]: ...
    @property
    def reuse_scope(self) -> ReuseScope: ...
    def plan_committed_block_drop(self) -> PlannedDropHandle | None: ...
    def plan_committed_chain_demote(self, from_block: int) -> ChainDemoteHandle | None: ...
    def plan_committed_chain_away(self, tag: int) -> ChainAwayHandle | None: ...
    def stop_committing(self) -> None: ...
    @property
    def superseded_anchor_priority(self) -> int | None: ...
    def set_superseded_anchor_priority(self, priority: int | None) -> None: ...
    @property
    def num_demoted_anchor_pages(self) -> int: ...
    def suspend(self) -> None: ...
    def resume(
        self, cuda_stream: CudaStream | None = None, is_decoding: bool | None = None
    ) -> bool: ...
    def enter_decode(self) -> bool: ...
    @property
    def is_decoding(self) -> bool: ...
    @property
    def page_storage_version(self) -> int: ...
    @property
    def page_storage_dirty(self) -> bool: ...
    @property
    def page_storage_row(self) -> int | None: ...
    def bind_page_storage_row(self, row: int | None) -> None:
        """Bind a standalone consumer's row; Batch members must use Batch.add/remove."""
    def acknowledge_page_storage(self, version: int) -> bool:
        """Clear dirty state after all groups/beams use this same version, if it is still current."""
    def get_page_storage_snapshot(
        self, layer_group_id: LayerGroupId, beam_id: BeamIndex = DEFAULT_BEAM_INDEX
    ) -> PageStorageSnapshot:
        """Read the final state under the manager lock, including after a failed operation's rollback."""
    def record_page_storage_read(self, cuda_stream: CudaStream) -> None:
        """Join submitted reader work into the active request's stream before any cache mutation."""
    def prefetch(self, target: CacheLevel) -> bool: ...
    def get_scratch_desc(self, layer_group_id: LayerGroupId) -> ScratchDesc | None: ...
    @property
    def has_scratch_slots(self) -> bool: ...
    @property
    def enable_swa_scratch_reuse(self) -> bool: ...
    @enable_swa_scratch_reuse.setter
    def enable_swa_scratch_reuse(self, enable: bool) -> None: ...
    @property
    def text_only(self) -> bool: ...
    @text_only.setter
    def text_only(self, text_only: bool) -> None: ...
    def supports_index_mode(self, mode: PageIndexMode) -> bool: ...
    @property
    def status(self) -> _Status: ...
    @property
    def is_active(self) -> bool: ...
    @property
    def tokens_per_block(self) -> int: ...

@dataclass(slots=True, frozen=True)
class PoolDesc:
    pool_index: PoolIndex
    base_address: MemAddress
    slot_bytes: int

class BufferId(NamedTuple):
    layer_id: LayerId
    role: DataRole

@dataclass(slots=True, frozen=True)
class ExpandedBuffer:
    id: BufferId
    expansion: int  # expansion factor of page due to heterogeneous tokens_per_block

@dataclass(slots=True, frozen=True)
class AggregatedPageDesc:
    """The data you need would be in the following byte ranges.

    (base + stride * i + Range(0, size) for i in aggregated_page_indices)
    """

    base: MemAddress
    size: int
    stride: int
    layer_group_id: LayerGroupId
    buffers: Sequence[ExpandedBuffer]

@dataclass(slots=True, frozen=True)
class CoalescedBuffer:
    single_buffer_size: int
    buffer_ids: Sequence[BufferId]
    @property
    def size(self) -> int: ...
    @property
    def num_buffers(self) -> int: ...

@dataclass(slots=True, frozen=True)
class SlotDescVariant:
    coalesced_buffers: Sequence[CoalescedBuffer]
    @property
    def layer_group_id(self) -> LayerGroupId: ...
    @property
    def slot_size_list(self) -> Sequence[int]: ...

@dataclass(slots=True, frozen=True)
class SlotDesc:
    variants: Sequence[SlotDescVariant]
    @property
    def slot_size_list(self) -> Sequence[int]: ...

@dataclass(slots=True, frozen=True)
class PoolGroupDesc:
    pool_group_index: PoolGroupIndex
    num_slots: int
    slot_desc: SlotDesc
    pools: Sequence[PoolDesc]

# From _core/_kv_cache_manager.py
class HalfOpenRange:
    def __init__(self, beg: int, end: int) -> None: ...
    @property
    def beg(self) -> int: ...
    @property
    def end(self) -> int: ...
    def __bool__(self) -> bool: ...
    def __len__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

@dataclass(slots=True, frozen=True)
class ScratchDesc:
    range: HalfOpenRange
    slot_ids: Sequence[int]
    def __bool__(self) -> bool: ...

@dataclass(slots=True, frozen=True)
class PageIndexConverter:
    scale: int
    expansion: int
    layer_offset: int

    def __call__(
        self,
        base_indices: Sequence[int],
        index_mode: PageIndexMode | None = None,
        scratch: ScratchDesc | None = None,
    ) -> list[int]: ...

class IKvCacheColdPageCodec: ...

def create_default_kv_cache_cold_page_codec() -> IKvCacheColdPageCodec:
    """Create the default lossless cold-page codec.

    Passing ``cold_page_codec=None`` to ``KVCacheManager`` already selects this codec, so normal users do not need to
    call this factory. It is primarily provided to demonstrate how a native codec factory exposes an owning
    ``IKvCacheColdPageCodec`` object for transfer into ``KVCacheManager``. Any ``KVCacheManager`` construction attempt
    consumes an explicitly supplied codec, including an attempt that fails.
    """

class KVCacheManager:
    def __init__(
        self,
        config: KVCacheManagerConfig,
        event_manager: KVCacheEventManager | StreamingEventSink | None = None,
        cold_page_codec: IKvCacheColdPageCodec | None = None,
    ) -> None: ...
    def __del__(self) -> None: ...
    def shutdown(self) -> None: ...
    def clear_reusable_blocks(self) -> None: ...
    def drop_committed_blocks(
        self,
        reuse_scope: ReuseScope | None,
        input_tokens: Sequence[int],
        block_ranges: Sequence[int],
    ) -> dict[str, int]:
        """Drop the committed pages of blocks [beg, end) along a token path from the reuse tree.

        The blocks are pairs in ``block_ranges``, the path is the full-block token path of ``input_tokens``. Pages a
        request holds are kept.
        """
    def reprioritize_committed_blocks(
        self,
        reuse_scope: ReuseScope | None,
        input_tokens: Sequence[int],
        block_ranges: Sequence[int],
        priority: int,
    ) -> dict[str, int]:
        """Give the committed pages of blocks [beg, end) along the path ``priority``.

        Queued ones are requeued under it, held ones keep it for their release.
        """
    def borrow_external_pages(
        self, life_cycle: int, count: int, priority: int, floor: int, stream: int
    ) -> list[int]:
        """Lend ``count`` GPU slots of the pool group of ``life_cycle`` (HELD) as tags.

        Empty unless all fit in free slots plus pages queued below ``floor``.
        """
    def hold_external_pages(self, tags: Sequence[int]) -> list[bool]: ...
    def unhold_external_pages(self, tags: Sequence[int], priority: int, stream: int = 0) -> int: ...
    def release_external_pages(self, tags: Sequence[int], stream: int = 0) -> int: ...
    def take_revoked_external_pages(self) -> list[int]: ...
    def external_page_slot_ids(self, tags: Sequence[int]) -> list[int]: ...
    @property
    def num_external_pages(self) -> int: ...
    def num_evictable_pages_below(self, life_cycle: int, bound: int) -> int:
        """Pages of the pool group queued for eviction below priority `bound`.

        With the free slots, what a borrow at floor `bound` may take.
        """
    def external_page_generations(self, life_cycle: int) -> tuple[int, int]:
        """(host address, number of slots) of the pool group's generation words.

        One uint64 per slot, +1 whenever a lent slot is revoked or given back, before the slot is reused.
        """
    def is_sparse(self, layer_id: LayerId, data_role: DataRole) -> bool:
        """Whether the named buffer uses sparse attention. Rejects unknown buffers."""
    def get_mem_pool_base_address(
        self, layer_id: LayerId, data_role: DataRole, index_mode: PageIndexMode | None = None
    ) -> MemAddress: ...
    def get_page_stride(self, layer_id: LayerId, data_role: DataRole) -> int: ...
    def get_page_index_upper_bound(self, layer_id: LayerId, data_role: DataRole) -> int: ...
    def get_page_index_scale(self, layer_id: LayerId, data_role: DataRole) -> int: ...
    def get_page_index_converter(
        self, layer_id: LayerId, data_role: DataRole
    ) -> PageIndexConverter: ...
    def create_kv_cache(
        self,
        reuse_scope: ReuseScope | None = None,
        input_tokens: Sequence[TokenIdExt] | None = None,
        id: Any = None,
        custom_priority_callback: Callable[[int, Any], Priority] | SwaEndpointPriority = ...,
        expected_prompt_length: int | None = None,
        text_only: bool | None = None,
        enable_request_stats: bool = False,
    ) -> _KVCache:
        """Create a suspended cache with a prefill-to-generation boundary.

        On the C++ backend, ``expected_prompt_length`` also determines which full
        prompt blocks are shared by beams. Pass the actual full prompt length for
        beam search if ``input_tokens`` is absent or shortened for reuse matching.
        It defaults to the non-empty input length; without either value, the beam
        sharing boundary is zero and the statistics boundary is unset. When set,
        it also marks generation-phase allocation stats.
        """
        ...
    def probe_reuse(
        self,
        reuse_scope: ReuseScope | None = None,
        input_tokens: Sequence[TokenIdExt] | None = None,
    ) -> int: ...
    def probe_first_new_block_key(
        self,
        reuse_scope: ReuseScope | None = None,
        input_tokens: Sequence[TokenIdExt] | None = None,
    ) -> bytes | None: ...
    def probe_away(
        self,
        reuse_scope: ReuseScope | None = None,
        input_tokens: Sequence[TokenIdExt] | None = None,
    ) -> tuple[int, int, int, int]:
        """(real_tokens, virtual_tokens, first_away_ordinal, away_tag) of one match walk."""
    def create_return_slot_reserve(self, target_slots: int) -> ReturnSlotReserve | None: ...
    def resize(self, cache_level: CacheLevel, quota: int, best_efforts: bool = False) -> bool: ...
    def get_quota(self, cache_level: CacheLevel) -> int: ...
    def get_storage_statistics(self, cache_level: CacheLevel = ...) -> list[StorageStatistics]: ...
    def get_remote_host_tier_stats(self) -> dict[str, int]:
        """Remote host tier counters; level is -1 when no remote tier is configured."""
    def get_remote_host_address_ranges(self) -> list[tuple[int, int]]: ...
    def attach_store_level_io(self, table: int, owner: object) -> None:
        """Attach the store level's IO table (address of a TllmKvStoreLevelIoV1, storeLevelIo.h).

        ``owner`` is the object that keeps the table valid; the manager keeps it alive.

        Registers the host-level pools and the page staging buffer, then configures the store
        level's slot layout. Raises ValueError without a store level or when already attached;
        RuntimeError when the table refuses a step.
        """
    def detach_store_level_io(self, timeout_s: float = 120.0) -> None:
        """Drain the store IO and unregister every range; idempotent. Raises RuntimeError if ops remain."""
    def keep_free_bytes(self, level: int, bytes: int) -> int:
        """Evict LRU pages of `level` one level down until `bytes` are free; returns the slots evicted."""
    def get_store_level_stats(self) -> dict[str, int]:
        """Store level and IO table counters; level is -1 when no store level is configured."""
    def get_life_cycle_pool_group_indices(
        self, cache_level: CacheLevel = ...
    ) -> list[PoolGroupIndex]: ...
    def get_committed_stats(self) -> KVCacheStatsDelta: ...
    def get_and_reset_iteration_stats(self) -> dict[LifeCycleId, KVCacheIterationStatsDelta]: ...
    def get_and_reset_ssm_snapshot_iteration_stats(
        self,
    ) -> dict[LifeCycleId, SsmSnapshotIterationStatsDelta]: ...
    def record_request_suspended(self) -> None: ...
    def record_request_resumed(self) -> None: ...
    def get_and_reset_iteration_suspend_resume_stats(self) -> tuple[int, int]: ...
    def chain_demote_stats(self) -> tuple[int, int]:
        """Cumulative (destroyed_demoted_pages, undemoted_pages)."""
    def get_and_reset_iteration_disk_prefetch_blocks(self) -> int: ...
    def get_and_reset_iteration_cached_tokens_by_level(self) -> list[int]: ...
    def get_and_reset_iteration_reused_blocks_by_level(
        self,
    ) -> dict[LifeCycleId, ReusedBlocksByLevel]: ...
    def get_and_reset_iteration_peak_block_stats(
        self, cache_level: CacheLevel
    ) -> Sequence[PoolGroupPeakBlockStats]: ...
    def get_and_reset_iteration_peak_block_stats_by_level(
        self,
    ) -> Sequence[Sequence[PoolGroupPeakBlockStats]]: ...
    def mark_stats_dirty(self, kv_cache_id: int | None) -> None: ...
    def clear_stats_dirty(self, kv_cache_id: int | None) -> None: ...
    def get_dirty_stats_kv_cache_ids(self) -> set[int]: ...
    def mark_stats_excluded(self, kv_cache_id: int | None) -> None: ...
    def clear_stats_excluded(self, kv_cache_id: int | None) -> None: ...
    def is_stats_excluded(self, kv_cache_id: int | None) -> bool: ...
    @property
    def cache_tier_list(self) -> Sequence[CacheTier]: ...
    @property
    def tokens_per_block(self) -> int: ...
    @property
    def event_manager(self) -> Any | None: ...
    @property
    def init_config(self) -> KVCacheManagerConfig: ...
    @property
    def allow_seq_rebasing(self) -> bool: ...
    @property
    def enable_partial_match(self) -> bool: ...
    @property
    def enable_partial_commit(self) -> bool: ...
    def supports_index_mode(self, mode: PageIndexMode) -> bool | None: ...
    @property
    def num_layers(self) -> int: ...
    @property
    def layer_ids(self) -> Iterator[LayerId]: ...
    def get_layer_group_id(self, layer_id: LayerId) -> LayerGroupId: ...
    @property
    def layer_grouping(self) -> Sequence[Sequence[LayerId]]: ...
    @property
    def all_buffer_ids(self) -> Iterator[BufferId]: ...
    def get_aggregated_pages(self, buffers: Iterable[BufferId]) -> Iterator[AggregatedPageDesc]: ...
    @property
    def pool_group_descs(self) -> Sequence[PoolGroupDesc]: ...
    def clamp_max_seq_len_for_mem(self, batch_size: int, token_num_upper_bound: int) -> int: ...
    def adjust(self) -> None: ...
    @property
    def need_adjustment(self) -> bool: ...
    @property
    def commit_min_snapshot(self) -> bool: ...

def exact_div(x: int, y: int) -> int: ...
def typed_range(*args: int) -> range: ...
