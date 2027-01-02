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
    overload,
)

from tensorrt_llm.bindings.executor import KvCacheRetentionConfig

# From _common.py
NDEBUG: Final[int]
DEFAULT_BEAM_INDEX: Final[BeamIndex]
DEFAULT_COLD_TIER_OFFLOAD_MIN_PRIORITY: Final[int]
BAD_PAGE_INDEX: Final[int]
GPU_LEVEL: Final[CacheLevel]
CACHE_LEVEL1: Final[CacheLevel]

class CorruptedError(Exception):
    """Raised by every public entry point once a broken invariant has been recorded."""

class CuError(Exception):
    """A CUDA driver call failed; carries the driver's own status code."""

    error_code: Any

class OutOfMemoryError(Exception): ...

class HostOOMError(OutOfMemoryError):
    """The host tier could not be backed by physical memory."""

class DiskOOMError(OutOfMemoryError):
    """The disk tier's backing file could not be grown."""

class CuOOMError(OutOfMemoryError):
    """A CUDA allocation failed for want of device memory."""

class LogicError(Exception):
    """A caller broke a precondition the API states, such as seating a cache twice."""

class OutOfPagesError(Exception): ...
class ResourceBusyError(Exception): ...

class RemoteMemError(Exception):
    """A remote cache level failed a transfer or claim; its contents can no longer be trusted."""

class DiskIoError(Exception):
    """A disk tier read or write failed; KVCM2 detaches affected pages to prevent reuse."""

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
    REMOTE = 3

class DiskReadStatus(enum.Enum):
    PENDING = 0
    OK = 1
    FAILED = 2

class DiskIoStats:
    """Disk tier I/O counters since the previous drain, plus live gauges and last-call reserve shortfall.

    ``queue_depth`` and ``pending_write_bytes`` are live process-wide gauges.
    ``reserve_deferred_pages`` is the deferred shortfall from the last ``maintain_host_reserve()`` call.
    """
    def __init__(self) -> None: ...
    @property
    def read_bytes(self) -> int: ...
    @property
    def write_bytes(self) -> int: ...
    @property
    def required_write_bytes(self) -> int: ...
    @property
    def background_write_bytes(self) -> int: ...
    @property
    def read_ops(self) -> int: ...
    @property
    def write_ops(self) -> int: ...
    @property
    def read_errors(self) -> int: ...
    @property
    def write_errors(self) -> int: ...
    @property
    def busy_time_ns(self) -> int: ...
    @property
    def queue_depth(self) -> int: ...
    @property
    def pending_write_bytes(self) -> int: ...
    @property
    def reserve_evicted_pages(self) -> int: ...
    @property
    def reserve_deferred_pages(self) -> int: ...
    @property
    def failed_pages(self) -> int: ...

class RemoteTransport(enum.Enum):
    NIXL = 0
    FABRIC = 1

class PageStatus(enum.Enum):
    LOCKED = enum.auto()
    HELD = enum.auto()
    DROPPABLE = enum.auto()

class PageIndexMode(enum.IntEnum):
    SHARED = 0
    PER_LAYER = 1

LifeCycleId = NewType("LifeCycleId", int)
CacheGroupId: TypeAlias = LifeCycleId
LayerGroupId: TypeAlias = LifeCycleId

class AttnLifeCycle:
    """The attention life cycle, keyed by window, sink tokens, and reuse policy."""

    def __init__(
        self,
        window_size: int | None,
        num_sink_blocks: int,
        reuse_policy: ReusePolicy = ...,
    ) -> None: ...
    @staticmethod
    def make(
        window_size: int | None,
        num_sink_tokens: int | None,
        tokens_per_block: int,
        reuse_policy: ReusePolicy = ...,
    ) -> "AttnLifeCycle": ...
    @property
    def window_size(self) -> int | None: ...
    @property
    def num_sink_blocks(self) -> int: ...
    @property
    def reuse_policy(self) -> ReusePolicy: ...
    def get_stale_range(self, history_length: int, tokens_per_block: int) -> HalfOpenRange: ...

CacheLevel = NewType("CacheLevel", int)
TokenId = NewType("TokenId", int)

class MmItemContext:
    def __init__(
        self, digest: bytes, uuid: str | None = None, prompt_embed: bool = False
    ) -> None: ...
    @property
    def digest(self) -> bytes: ...
    @property
    def uuid(self) -> str | None: ...
    # Keys a prompt-embedding row: hashed like any digest, but KV cache events treat it as text.
    @property
    def prompt_embed(self) -> bool: ...

TokenIdExt = Union[TokenId, bytes, MmItemContext]

class PlannedDropHandle:
    def drop(self) -> None: ...

class ReuseScope:
    """Reuse identity; salt is also reported in stored-block events."""

    def __init__(
        self,
        lora_id: int | None = None,
        salt: str | None = None,
    ) -> None: ...
    @property
    def lora_id(self) -> int | None: ...
    @property
    def salt(self) -> str | None: ...
    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> int | str | None: ...
    def __iter__(self) -> Iterator[int | str | None]: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

SlidingWindowSize: TypeAlias = int | None
LayerId = NewType("LayerId", int)
CudaStream = NewType("CudaStream", int)
BeamIndex = NewType("BeamIndex", int)
MemAddress = NewType("MemAddress", int)
Priority = NewType("Priority", int)
PoolGroupIndex = NewType("PoolGroupIndex", int)
PoolIndex = NewType("PoolIndex", int)
BatchRow = NewType("BatchRow", int)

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
    def retained_copies(self) -> int: ...
    @property
    def available(self) -> int: ...
    @property
    def unavailable(self) -> int: ...
    @property
    def restored_blocks(self) -> int: ...
    @property
    def evicted_blocks(self) -> int: ...
    @property
    def capacity_dropped_blocks(self) -> int: ...
    @property
    def priority_dropped_blocks(self) -> int: ...

# From _stats.py
@dataclass(slots=True)
class KVCacheStatsDelta:
    alloc_total_blocks: int = 0
    alloc_new_blocks: int = 0
    reused_blocks: int = 0
    missed_blocks: int = 0
    def add(self, other: KVCacheStatsDelta) -> None: ...
    def subtract(self, other: KVCacheStatsDelta) -> None: ...
    def copy(self) -> KVCacheStatsDelta: ...
    def clear(self) -> None: ...
    @property
    def empty(self) -> bool: ...

_KV_CACHE_ITERATION_STATS_DELTA_FIELDS: tuple[str, ...]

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
    def add(self, other: KVCacheIterationStatsDelta) -> None: ...
    def subtract(self, other: KVCacheIterationStatsDelta) -> None: ...
    def copy(self) -> KVCacheIterationStatsDelta: ...
    def clear(self) -> None: ...
    @property
    def empty(self) -> bool: ...
    @property
    def iter_cache_hit_rate(self) -> float: ...

@dataclass(slots=True)
class ReusedBlocksByLevel:
    """Reuse block counts split by the cache level the reused pages were resident on.

    Indices are CacheLevel values, so entry i is the i-th configured tier.
    """

    full: list[int]
    partial: list[int]

@dataclass(slots=True)
class SsmSnapshotIterationStatsDelta:
    iter_snapshot_lookups: int = 0
    iter_snapshot_hits: int = 0
    iter_snapshot_misses: int = 0
    iter_reused_tokens: int = 0
    iter_unreused_tokens: int = 0
    iter_aligned_snapshot_hits: int = 0
    iter_unaligned_snapshot_hits: int = 0
    def add(self, other: SsmSnapshotIterationStatsDelta) -> None: ...
    def subtract(self, other: SsmSnapshotIterationStatsDelta) -> None: ...
    def copy(self) -> SsmSnapshotIterationStatsDelta: ...
    def clear(self) -> None: ...
    @property
    def empty(self) -> bool: ...
    @property
    def iter_snapshot_hit_rate(self) -> float: ...

@dataclass(slots=True, frozen=True)
class PoolGroupPeakBlockStats:
    available: int
    unavailable: int
    evictable: int

class DeviceArray(Protocol):
    """A dense array in GPU memory, borrowed for the duration of a call.

    Structural, not nominal: anything exporting the DLPack protocol over a CUDA buffer
    satisfies it, so a ``torch.Tensor`` is accepted without this package depending on
    torch. Callers may equally pass a CuPy, JAX or numba device array.

    Shape and dtype are stated per parameter rather than in the type, and are checked at
    the boundary. Contents are read or written on the caller's stream; the array must
    stay alive and unmodified until that work completes.
    """

    def __dlpack__(self, *, stream: int | None = ...) -> Any: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...

# From _config.py
DataRole = NewType("DataRole", str)

class CacheTierConfig(Protocol):
    quota: int
    @property
    def tier(self) -> CacheTier: ...
    def validate(self) -> None: ...

@dataclass(slots=True)
class GpuCacheTierConfig:
    quota: int
    enable_locality_domains: bool = False
    @property
    def tier(self) -> CacheTier: ...
    def validate(self) -> None: ...

@dataclass(slots=True)
class HostCacheTierConfig:
    quota: int
    max_quota: int | None = None
    # Deprecated: set KVCacheManagerConfig.host_mem_backing. False still makes the placement strict.
    allow_remote_numa_fallback: bool = True
    @property
    def tier(self) -> CacheTier: ...
    def validate(self) -> None: ...

@dataclass(slots=True)
class DiskCacheTierConfig:
    quota: int
    path: str
    num_io_threads: int = 0
    keep_copy_after_restore: bool = False
    write_through: bool = False
    protected_copy_fraction: float = 1.0
    direct_io: bool = False
    host_reserve_fraction: float = 0.0
    max_pending_write_bytes: int = 8 << 30
    unfenced_disk_io: bool = False
    @property
    def tier(self) -> CacheTier: ...
    def validate(self) -> None: ...

@dataclass(slots=True)
class RemoteTransferConfig:
    """How a remote tier's pages move, apart from the memory it declares."""

    transport: RemoteTransport = RemoteTransport.NIXL
    timeout_ms: int = ...  # how long one batch may take before the level fails
    backend_params: dict[str, str] = ...  # NIXL only: e.g. {"device_list": "mlx5_0"}

@dataclass(slots=True)
class RemoteCacheTierConfig:
    quota: int
    path: str  # the rendezvous directory
    wait_timeout_ms: int = ...
    expected_donors: int = 0  # 0: unknown
    pool_ratio: list[float] = ...  # empty: the hot level's split
    transfer: RemoteTransferConfig = ...
    num_io_threads: int = 0
    keep_copy_after_restore: bool = False
    write_through: bool = False
    protected_copy_fraction: float = 1.0
    staging_buffer_bytes: int = 0
    @property
    def tier(self) -> CacheTier: ...
    def validate(self) -> None: ...

@dataclass(slots=True, frozen=True)
class BufferConfig:
    """One buffer of a layer's KV cache.

    ``reuse_policy`` of ``None`` uses the layer's policy. Attention and SSM
    buffers can override the layer's policy; the buffer then belongs to the
    layer group for its effective policy and lifecycle properties while keeping
    its layer ID, so one layer can span several layer groups.

    ``is_sparse`` marks a buffer whose history is too large for device memory and is read
    through a per-request device cache rather than directly (see
    :meth:`KVCacheManager.is_sparse`).

    It changes the *medium* its pages are made of, not where they lock. Every buffer locks
    its pages at the hot level; a sparse buffer's hot pool is host-backed, device-mapped so
    a kernel can read it. Its pages are otherwise ordinary hot pages -- coalesced,
    addressed by page index, visible to the transceiver -- and the page-index table stays
    uniform. A sparse buffer places no requirement on the cold
    tiers, which may be host, disk, or absent.

    Backing is decided per pool, and a pool is uniformly sparse or uniformly dense because
    buffers group on ``(size, is_sparse)``, so one layer's buffers may land in both. A group
    holds whichever its buffers grouped into, and reports GPU memory either way. A pool
    group must hold at least one non-sparse pool, since slot counts are sized from device
    bytes; a wholly sparse pool group is refused by the ``KVCacheManager`` constructor.
    A wholly sparse layer is allowed when its group also contains dense buffers from
    another layer.

    The layer's :attr:`AttentionLayerConfig.sparse_cache` configures its fetch path,
    including selection width, cache capacity and unit size. Without it, sparse storage
    and locking still work, but the buffer has no GPU cache to read through.

    Device residency is a lease on the life cycle's arena owned by a :class:`Batch`.
    Each Batch row has one lease, held by its seated request. Both the unit being written
    and the selected history occupy cells in it. The selection is below the watermark;
    the units in flight are at or above it and cannot be evicted.

    A lease holds contiguous runs of buffer-sized cells, addressed by arithmetic from
    the buffer and entry index. :meth:`Batch.fetch_sparse_pages` fills selected units.
    ``sparse_unit_chunks``, the layer's ``sparse_cache.unit_tokens`` and the buffer's
    size determine where each unit's bytes are in a densely packed page.

    :meth:`Batch.flush_sparse_units` writes completed units back to their host pages
    before :meth:`_KVCache.resize` advances history or the request leaves its Batch.
    The flush leaves the cells cached; advancing history makes them evictable.

    Fixed at construction: the storage layout derived from it is built once.
    """

    role: DataRole
    size: int
    tokens_per_block_override: int | None = None
    is_sparse: bool = False
    coalescing_group: int = 0

    sparse_unit_chunks: int = 1
    """Pieces a selection unit is gathered from within *this buffer's* page.

    Per buffer, because it is this buffer's own dimension order:

    - **1** for a sequence-major page (``[token][head][dim]``), where a unit's tokens carry
      their heads with them and the whole unit is one contiguous range. Also 1 for any
      single-head page -- a compressed or pooled latent -- where the orders coincide.
    - **numHeads** for a head-major page (``[head][token][dim]``), where each head
      contributes its own run and a unit is that many strided pieces.

    Every sparse model in this repository today is one of the first two cases, so 1 is
    almost always right. The rest of the layout follows from this, the layer's
    ``sparse_cache.unit_tokens`` and the page being densely packed, so a padded page is not
    expressible.
    """
    reuse_policy: ReusePolicy | None = None

    sparse_write_back_granularity: int = 0
    """Contiguous token group copied by partial sparse writeback, or zero for whole units.

    A positive value declares that each chunk stores groups of this many tokens
    consecutively. Dirty token ranges round outward to group boundaries. Use one
    for token-major chunks and the swizzle group size for grouped scale buffers.
    """

@dataclass(slots=True)
class SparseCacheConfig:
    """One layer's sparse fetch path.

    Every sparse buffer of a layer shares one resolve, one resident set and one recency
    order. Within each Batch row's lease, metadata is laid out ``[selection][entry]``.
    Layers with the same ``selection_id`` share that metadata while keeping separate
    data cells; otherwise each layer has its own selection.

    Its presence is what configures the fetch path. A sparse buffer in a layer without it
    still gets sparse storage and locking; it simply has no GPU cache to read through.

    Layers sharing a life cycle must agree on every field except ``selection_id``, since
    they share one arena. Manager construction checks
    the rounded cache capacity and selection width against the resolve kernel's available
    shared memory on the current device.
    """

    @property
    def max_unit_ordinal(self) -> int:
        """Largest zero-based unit ordinal the sparse probe index supports.

        262,142, or 1,048,576 with ``wide_probe``.
        """
        ...

    num_selected_blocks: int
    """Units one query token selects for this layer.

    A request's selection row is this many positions for each query token it may feed a
    step; see :attr:`KVCacheManagerConfig.sparse_queries_per_request`.
    """

    max_cached_units: int
    """Cells one buffer gets in a request's GPU cache, counting both populations: the
    history it caches and every unit still in flight.

    Two to four times ``num_selected_blocks`` is the usual starting point: a cache only as
    wide as the selection retains nothing between steps, and retention of units not
    selected this step is where the hit rate comes from. It must exceed
    ``num_selected_blocks``, since equality would leave no cell for the unit being written.
    """

    unit_tokens: int
    """Original tokens one selection unit spans.

    A whole page is ``tokens_per_block``, which a caller wanting that states rather than
    omits -- there is no unit size that suits a layer which did not name one.

    Must divide ``tokens_per_block``; the quotient is how many units a page holds.
    Distinct from ``BufferConfig.tokens_per_block_override``, which reinterprets a buffer's
    page for *storage*: this names the sparse cache's granularity and nothing else, so
    pages, page indices and index spaces all keep the manager's ``tokens_per_block``.
    Setting both on one buffer is rejected.
    """

    selection_id: int | None = None
    """Layers whose selection is one selection, named so they can say so.

    A model running one indexer across several layers hands them all the same units every
    step. Naming that lets those layers share one resident set and one resolve, where
    otherwise each repeats the other's answer against its own copy of it.

    ``None`` means the layer selects for itself, and is read as the layer's own id -- so a
    layer that names nothing never shares, and an explicit id that names such a layer is
    rejected. Layers that do share must agree on every field except ``selection_id``.
    """

    include_partial_units: bool = False
    """Cache a growing block before its last token is written.

    On reservation, the block's host prefix is restored into its cell; each flush writes
    back only the tokens appended since the previous one, in the buffer's
    ``sparse_write_back_granularity`` groups. False for compressed units that are produced
    only when complete. Partial units
    require an independent selection per layer (``selection_id=None``).
    """

    wide_probe: bool = False
    """Use 8-byte probe-table positions, which raise ``max_unit_ordinal`` from 262,142 to
    1,048,576 at twice the probe table's shared memory per resolve. Set it only when
    ``max_seq_len // unit_tokens`` exceeds 262,142. Layers sharing a ``selection_id`` or a
    life cycle must agree."""

class ReusePolicy(enum.IntEnum):
    REQUIRED = 0
    PRIVATE = 1
    OPTIONAL = 2
    SINK_REQUIRED_ONLY = 3

@dataclass(slots=True)
class AttentionLayerConfig:
    """One attention layer's buffers and its history rules.

    Buffers with an effective OPTIONAL reuse policy require a sliding window.

    A sparse layer may also declare a sliding window, though the combination is unusual:
    sparsity already bounds how much history a step reads. Where both apply, the window
    bounds what is *selectable* as well as what is retained -- the indexer producing the
    selection applies the same window, so it never names a block the window has made stale.
    """

    layer_id: LayerId
    buffers: list[BufferConfig]
    sliding_window_size: int | None = None
    num_sink_tokens: int | None = None
    reuse_policy: ReusePolicy = ReusePolicy.REQUIRED

    sparse_cache: SparseCacheConfig | None = None
    """The sparse fetch path for this layer's sparse buffers, if it has one.

    Setting it on a layer with no sparse buffer to serve is rejected.
    """
    @property
    def window_size(self) -> int | None: ...

@dataclass(slots=True)
class SsmLayerConfig:
    """Recurrent buffers with a layer-level default reuse policy.

    A buffer's ``reuse_policy`` overrides the default for that buffer.
    OPTIONAL state is restored only when selected on first resume at the exact
    matched endpoint. The caller initializes or reconstructs all fresh state.
    """

    layer_id: LayerId
    buffers: list[BufferConfig]
    reuse_policy: ReusePolicy = ReusePolicy.REQUIRED

LayerConfig = AttentionLayerConfig | SsmLayerConfig

class RegionAllocationUnit(enum.IntEnum):
    # One slot per KV cache and beam, held for the cache's lifetime.
    REQUEST = 0
    # One page per token block. Not supported yet.
    TOKEN_BLOCK = 1

@dataclass(slots=True)
class RegionBuffer:
    """One buffer of a region; the layer id places it in the per-layer address space."""

    layer_id: LayerId
    buffer: BufferConfig

@dataclass(slots=True)
class RegionConfig:
    """Buffers that share a life cycle of the region's own, never merged with another one.

    Only REQUEST regions with the PRIVATE reuse policy are supported: one slot per living
    KV cache and beam, never published for reuse, returned when the cache closes. Each
    buffer sits on a layer that has an SsmLayerConfig and sets no reuse policy of its own.

    ``fixed_slot_count`` set gives the region a pool group of its own with exactly that many
    GPU slots, which ratio-based sizing (construction, resize(), adjust() and the tuner)
    leaves alone; a GPU quota too small to hold it is raised. None sizes it by ratio.
    """

    name: str
    buffers: list[RegionBuffer]
    allocation_unit: RegionAllocationUnit = RegionAllocationUnit.REQUEST
    reuse_policy: ReusePolicy = ReusePolicy.PRIVATE
    fixed_slot_count: int | None = None
    def validate(self) -> None: ...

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
class PoolRebalanceConfig:
    min_sampled_kv_caches: int = 2000
    cooldown_secs: float = 120.0
    target_ratio_update_interval: int = 100
    ratio_tolerance: float = 0.25
    moving_average_decay: float = 0.9999

# Host bytes held by live page slabs in this process.
def live_slab_bytes() -> int: ...

# The most entries one selection's cache may hold for its resolve to fit the current device's
# shared memory, and at most the entries the probe can name; 0 when no cache fits beside a row
# of selection_width selected and max_in_flight_units in-flight units. Asks the device, so a
# CUDA context must be current.
SPARSE_MAX_CACHE_ENTRIES: int
SPARSE_FLUSH_RANGE_FIELDS: int

def sparse_max_in_flight_units(max_in_flight_tokens: int, unit_tokens: int) -> int: ...
def sparse_resolve_max_cache_entries(
    selection_width: int, max_in_flight_units: int, wide_probe: bool
) -> int: ...

# How the manager backs the host cache tier's memory; the tier does not read it.
@dataclass(slots=True)
class HostMemBackingConfig:
    numa_node: int | None = None
    allow_remote_numa_fallback: bool = True
    def validate(self) -> None: ...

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
    pool_rebalance: PoolRebalanceConfig = ...
    cold_tier_offload_min_priority: int = DEFAULT_COLD_TIER_OFFLOAD_MIN_PRIORITY
    # Host bytes the GPU tier's host-backed pools may take, or None for unbounded. A sparse
    # buffer's pages are host memory, so the device quota does not pay for them and nothing
    # else bounds them: a slot spans every pool of its group, so their row count follows from
    # the device-backed pools the quota does size. This only lowers a slot count, and pool
    # groups holding such pools share it by the ratio that divides the device quota.
    #
    # Kept exactly, as is the feasibility floor ``constraints`` implies; the pool ratio is what
    # gives way between them. The two can only conflict if the floors alone exceed this
    # budget, which construction rejects.
    host_sparse_pool_quota: int | None = None
    # Regions, each with a life cycle of its own, numbered after every layer life cycle in
    # declaration order. A (layer, role) pair belongs to one layer config or one region.
    regions: list[RegionConfig] = ...
    host_mem_backing: HostMemBackingConfig = ...
    # Typical step that sizes the cold (host / disk) tiers' pool groups. None keeps the hot tier's
    # per-layer-group slot-count proportions at cold page sizes.
    cold_typical_step: BatchDesc | None = None
    # Rounds each match candidate down to a multiple of this; must divide
    # tokens_per_block. 1 keeps token-granular reuse.
    reuse_match_alignment: int = 1
    _batch_host_restores: bool = False
    # Tokens a request with a sparse fetch path may hold between ``history_length`` and
    # ``capacity``. Those tokens are in flight: a unit they complete has no host copy until
    # history passes it, so its GPU cache cell is pinned until then, and every layer's
    # ``sparse_cache`` must hold the units this many tokens span beside a full selection.
    #
    # One is a step that writes a single token per request and keeps it. A step that writes
    # several tokens and keeps a prefix of them needs the widest gap a request reaches
    # between one history advance and the next.
    sparse_max_in_flight_tokens: int = 1
    # Query tokens a request with a sparse fetch path may feed one step. A fetch takes one
    # selection row per request, this many selections of ``num_selected_blocks`` back to
    # back, and resolves the row as one list, so every unit the request's queries name is
    # resident together.
    #
    # A cache must hold one query's selection beside the in-flight units, not the whole row:
    # the queries of a request select overlapping history, and a unit they share takes one
    # cell. A row whose distinct units outnumber the cells the cache can give them cannot be
    # resolved, and the step that fetches it is fatal to the process. A cache of this many
    # selections beside the in-flight units holds every row.
    sparse_queries_per_request: int = 1
    @property
    def enable_swa_scratch_reuse(self) -> bool: ...

# From _event_manager.py
EventBlockHash: TypeAlias = int | str
BlockHashLike: TypeAlias = bytes | EventBlockHash
BlockHashesLike: TypeAlias = BlockHashLike | Iterable[BlockHashLike]
EventTokenId: TypeAlias = int | str
MmKey: TypeAlias = (
    tuple[bytes, int] | tuple[bytes, int, str | None] | tuple[bytes, int, str | None, bool]
)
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

class StreamingAllBlocksClearedData: ...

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
    ) -> list[
        StreamingBlockStoredData | StreamingBlockRemovedData | StreamingAllBlocksClearedData
    ]: ...
    @property
    def stats(self) -> StreamingEventStats: ...

class KVCacheEventManager:
    @staticmethod
    def _hash_cache_salt(salt: str) -> int: ...
    @staticmethod
    def _hash_block_key(
        tokens: Sequence[int],
        parent_hash: int = 0,
        lora_task_id: int | None = None,
        cache_salt_id: int | None = None,
    ) -> int: ...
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
    uuid: str | None = None,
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
    UNMATERIALIZED = enum.auto()

KvCacheStatus: TypeAlias = _Status

IndexSeq = array.array[int] | memoryview[int]

class ReuseGroupStatus:
    """Creation-time matches, narrowed to selected state at initial resume."""

    @property
    def group_id(self) -> LayerGroupId: ...
    @property
    def policy(self) -> ReusePolicy: ...
    # Latest available endpoint at creation; selected endpoint after resume.
    @property
    def endpoint(self) -> int: ...
    # Complete state at endpoint, independent of the REQUIRED prefix endpoint.
    @property
    def complete(self) -> bool: ...
    @property
    def coverage(self) -> Sequence[tuple[int, int]]: ...
    # Ascending half-open ranges of selectable token endpoints, independent of page alignment.
    # The required pages are protected until initial resume.
    @property
    def endpoint_ranges(self) -> Sequence[tuple[int, int]]: ...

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
        optional_reuse_max_backtrack: int = 0,
    ) -> None: ...
    def set_base_page_index_buf(
        self, beam_idx: BeamIndex, layer_group_id: LayerGroupId, buf: memoryview | None
    ) -> None:
        """Write page indices through ``buf`` instead of this cache's own storage.

        Raises while this cache belongs to a :class:`Batch`: membership already binds every
        layer group to a row of the batch's table, and a second buffer would take the writes
        with it, leaving that row holding whatever it held when the cache joined. Remove it
        from the batch first, or give the batch the buffer worth writing to.

        This holds for the batch too -- it ends the membership before handing the indices
        back, so nothing binds a seated member's buffer.
        """
    @property
    def manager(self) -> "KVCacheManager": ...
    @property
    def cuda_stream(self) -> CudaStream: ...
    @cuda_stream.setter
    def cuda_stream(self, cuda_stream: CudaStream) -> None: ...
    @property
    def num_blocks(self) -> int: ...
    @property
    def page_storage_version(self) -> int:
        """Changes whenever this cache's page indices, block count, beam width or history block change."""
    @property
    def batch_row(self) -> BatchRow | None:
        """Row this cache occupies in its :class:`Batch`, or ``None`` when it belongs to none.

        Also the answer to who owns its page index buffers: a member's are the batch's
        rows. Both :meth:`set_base_page_index_buf` and :meth:`suspend` reject a
        seated cache; remove it from the Batch before those operations.
        """
    def commit_pending_stats(self) -> KVCacheStatsDelta: ...
    def discard_pending_stats(self) -> None: ...
    def record_connector_reuse(self, token_begin: int, token_end: int) -> None: ...
    def drop_cached_token_attribution(self) -> None: ...
    def drop_partial_block_cached_token_attribution(self) -> None: ...
    def _get_num_reusable_tokens_before_hybrid_pruning(self) -> int: ...
    def _get_num_reusable_tokens_before_pruning(self) -> int: ...
    def _get_num_reusable_tokens_before_alignment(self) -> int: ...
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
    def get_page_priorities(
        self, layer_group_id: LayerGroupId, beam_index: BeamIndex = DEFAULT_BEAM_INDEX
    ) -> list[Priority]: ...
    def get_ssm_block_base_index(self, layer_group_id: int, beam_id: int = 0) -> int: ...
    def get_aggregated_page_indices(
        self,
        layer_group_id: LayerGroupId,
        beam_id: BeamIndex = DEFAULT_BEAM_INDEX,
        valid_only: bool = False,
    ) -> Iterator[int]: ...
    def resize(
        self,
        capacity: int | None = None,
        history_length: int | None = None,
        *,
        complete_optional_recovery: bool = False,
    ) -> bool:
        """Resize capacity and/or history, preserving OPTIONAL recovery by default.

        Set ``complete_optional_recovery`` only after submitting all recovery KV
        accesses on the cache stream through the resulting history length. This
        reclaims stale recovery pages even at unchanged history length. Returns
        False on page exhaustion, rolling back capacity, history, and recovery
        state together. ``commit`` also reports completed recovery.

        A member of a Batch row whose history the device advances may hold a count behind
        the device's, and a lower capacity is checked against this count only. Keep the
        capacity at or above the history the row's queued advances can reach; see
        :meth:`Batch.resize`.
        """
        ...
    @property
    def max_input_length(self) -> int | None:
        """Bound on ``capacity - history_length``: how far capacity may outrun the watermark.

        ``None`` unless a sparse buffer's fetch path is configured, since a bound on
        in-flight blocks describes nothing without a cache to hold them. :meth:`resize`
        rejects a gap wider than this.

        :attr:`KVCacheManagerConfig.sparse_max_in_flight_tokens`, and read-only. Every
        :attr:`SparseCacheConfig.max_cached_units` is checked at configuration to hold a full
        selection beside the units that many tokens span
        (:meth:`KVCacheManager.get_sparse_cache_max_in_flight_units`), so a gap within the
        bound always finds a cell for each unit in flight, however wide a cache is.
        """

    @property
    def capacity(self) -> int: ...
    @capacity.setter
    def capacity(self, capacity: int) -> None: ...
    @property
    def history_length(self) -> int: ...
    @history_length.setter
    def history_length(self, history_length: int) -> None:
        """Set history length; pending OPTIONAL recovery requires an explicit resize call."""
        ...
    def commit(
        self,
        accepted_input_tokens: Sequence[TokenIdExt],
        beam_search_indices: Sequence[int] | None = None,
        is_end: bool = False,
        ssm_from_pending: bool = False,
    ) -> None: ...
    def acquire_ssm_snapshot_slot(self) -> int | None: ...
    @property
    def pending_ssm_snapshot_slot(self) -> int | None: ...
    def release_ssm_snapshot_slot(self) -> None: ...
    @property
    def num_committed_blocks(self) -> int: ...
    @property
    def num_committed_tokens(self) -> int: ...
    @property
    def cached_tokens_by_level(self) -> list[int]: ...
    def _get_last_cached_token_level(self) -> int | None: ...
    @property
    def reuse_status(self) -> Sequence[ReuseGroupStatus]: ...
    @property
    def committed_tokens(self) -> list[TokenIdExt]: ...
    def _get_committed_prefix_key(self, num_tokens: int, /) -> bytes | None: ...
    def _get_committed_prefix_keys(self, token_counts: Sequence[int], /) -> list[bytes | None]: ...
    @property
    def reuse_scope(self) -> ReuseScope: ...
    @property
    def locality_domain_id(self) -> int | None: ...
    def plan_committed_block_drop(self) -> PlannedDropHandle | None: ...
    def stop_committing(self) -> None: ...
    def suspend(self) -> None:
        """Unlock this cache's pages and detach from its stream.

        Raises while it belongs to a :class:`Batch`: the unlocks write ``BAD_PAGE_INDEX``
        through the bound buffer, which is the batch's row, so doing it while seated would
        write a row a publish may still be reading. Remove it from the batch first.
        """

    def resume(
        self,
        cuda_stream: CudaStream | None = None,
        optional_reuse_groups: Sequence[LayerGroupId] | None = None,
        optional_reuse_endpoints: dict[LayerGroupId, int] | None = None,
    ) -> bool:
        """Lock this cache's pages at their required levels.

        Returns ``False`` when utilisation is too high or pages cannot be had. Raises while
        it belongs to a :class:`Batch`, for the same reason as :meth:`suspend` -- locking
        writes page indices through the batch's row. A member is resumed before it joins.

        Takes no sparse cache arena lease: that follows membership, so a request receiving
        its history costs the GPU cache nothing until it is seated.
        """
    def prefetch(self, target: CacheLevel) -> bool: ...
    def poll_disk_reads(self, wait: bool = False) -> DiskReadStatus:
        """Return FAILED on any failed page, PENDING while reads run, or OK when all finish.

        Returns FAILED immediately without waiting for other pending reads even when ``wait=True``.
        """
        ...
    def get_swa_scratch_range(self, layer_group_id: LayerGroupId) -> HalfOpenRange:
        """Block ordinal range this life cycle serves from scratch slots.

        Empty when none of its blocks do. Pulled per step rather than mirrored: it is two
        integers, and keeping it pulled is what stops a range and its slots from being
        updated at different moments.
        """

    def get_scratch_slots(self, layer_group_id: LayerGroupId) -> list[int]:
        """Page indices of this life cycle's scratch slots, in slot order."""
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
    # Per life cycle, which is where the scratch slots live. The one-argument form
    # collapses them, so one life cycle's scratch makes it answer False for every other.
    @overload
    def supports_index_mode(self, mode: PageIndexMode) -> bool: ...
    @overload
    def supports_index_mode(self, mode: PageIndexMode, layer_group_id: LayerGroupId) -> bool: ...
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
    mapped_ranges: list[tuple[int, int]]

    storage_medium: CacheTier
    """What this pool's pages actually are.

    The same as the owning group's tier, except for a sparse pool of the GPU tier: those
    are host-backed, and the group still reports ``GPU_MEM`` because its other pools are
    not. Ask per pool rather than per group wherever the medium of an address decides
    something -- registering it for a disaggregated transfer, or choosing a copy
    implementation -- since a group is not uniform in this.
    """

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
class PageIndexConverter:
    scale: int
    expansion: int
    layer_offset: int
    scratch_pages_per_block: int

    def __call__(
        self,
        base_indices: Sequence[int],
        index_mode: PageIndexMode | None = None,
        scratch_range: HalfOpenRange | None = None,
        scratch_slots: Sequence[int] = (),
    ) -> list[int]: ...

class IKvCacheColdPageCodec: ...

def create_default_kv_cache_cold_page_codec() -> IKvCacheColdPageCodec:
    """Create the default lossless cold-page codec.

    Passing ``cold_page_codec=None`` to ``KVCacheManager`` already selects this codec, so normal users do not need to
    call this factory. It is primarily provided to demonstrate how a native codec factory exposes an owning
    ``IKvCacheColdPageCodec`` object for transfer into ``KVCacheManager``. Any ``KVCacheManager`` construction attempt
    consumes an explicitly supplied codec, including an attempt that fails.
    """

class IndexTableSpec:
    """Buffers a consumer must address from one table, under one base pointer.

    States a kernel's requirement, not a preference: some attention ops take a single block
    table covering K and V rather than one each. Order defines the table's buffer dimension,
    so a kernel reads buffer ``i`` of this spec at entry ``i``.

    Every buffer must share a life cycle and a page-index scale, since no one table can
    serve buffers whose converted indices differ. A spec spanning either is refused when
    the ``Batch`` is constructed.
    """

    def __init__(self, buffers: Sequence[BufferId]) -> None: ...
    @property
    def buffers(self) -> list[BufferId]: ...

class Batch:
    """The ``_KVCache`` objects stepped together, and their device-side mirror.

    Owns the batch row order and every per-row device array the sparse path reads: a page
    table per layer group, the eligible-block counts, and the staging buffers behind
    them. Every such array is indexed by row, and each must agree on which row a request
    occupies, so the order lives here rather than being re-established per call.

    Rows are slots rather than positions in a compacted list: removing a member leaves a
    hole for reuse instead of shifting later rows, keeping array shapes and addresses
    stable across steps, which is what CUDA graph capture requires.

    Membership is exclusive -- a ``_KVCache`` belongs to at most one ``Batch``.

    :meth:`publish` restages every row. Mutating a member directly therefore costs a
    republish rather than producing a stale table; refreshing only the rows whose locks
    changed is a planned refinement, and a cost rather than a correctness question.
    """

    def __init__(
        self,
        manager: KVCacheManager,
        stream: CudaStream,
        index_tables: Sequence[IndexTableSpec],
        max_batch_size: int | None = None,
        max_blocks_per_seq: int | None = None,
        mode: PageIndexMode | None = None,
        max_total_input_tokens: int | None = None,
    ) -> None:
        """Bound the device arrays, whose shape must not change between steps.

        ``index_tables`` names what a consumer needs addressable together, and is
        required: ``[]`` is how a caller that converts no indices says so, which is a
        choice about what the consumer reads rather than an absence the batch could fill
        in.

        ``max_total_input_tokens`` is the tokens one step may ingest across every row. It
        sizes the write-back's work list: a row advancing ``t`` tokens crosses at most
        ``t / unit_tokens + 1`` units, so the batch crosses at most
        ``max_total_input_tokens / unit_tokens + max_batch_size`` of them. Left unset it
        assumes a decode step, where a row's history crosses only units that were in flight.

        ``stream`` is the stream every member runs on. A batch owns it rather than taking
        one per call: a member's own work and the batch's transfers have to be ordered
        against each other, and two streams would leave that to the caller. Joining binds
        the member to it, and a member cannot be moved off it.

        Neither can be grown later, so neither is inferred: left unset each derives from
        the manager's ``constraints``, which fails when none were declared. A pool-sizing
        hint is a default, never a substitute for a batch bound.

        The batch stages the host page indices itself; :meth:`coalesced_page_table` exposes
        them for a consumer that needs the same numbers. One buffer with one writer is what
        keeps a member's binding alive for the whole decode, and which side allocates it
        never mattered to that.

        ``mode`` applies to every life cycle. Left unset, each takes the smaller table:
        ``SHARED`` where :meth:`KVCacheManager.supports_index_mode` reports it always
        available, ``PER_LAYER`` otherwise.

        Set, it **overrides** that answer rather than being checked against it, so
        ``SHARED`` may be named where the manager returns ``None``. The manager answers for
        every request a life cycle could carry, so a sliding window leaves it undecided;
        naming ``SHARED`` is the narrower claim that no member of *this* batch will hold
        scratch slots there. A decode-only batch is the case it exists for: scratch covers
        the blocks a prefill chunk adds, and a one-token request adds none. That is what
        lets prefill and decode run as two batches over one manager with SWA scratch
        enabled, the decode one still taking ``SHARED`` for the sliding life cycles -- where
        the saving is worth having, since that batch holds the most rows.

        The claim is validated rather than trusted. Every :meth:`publish` checks each member
        against its own :meth:`_KVCache.supports_index_mode` and raises if one holds scratch
        after all -- mid-step, with the batch already built around the smaller table. Seat
        only members that keep the claim.

        It is fixed here because a converted table's shape is baked into a captured graph,
        so it cannot follow a member's scratch state, which varies per step.
        """

    def add_kv_cache(self, kv_cache: _KVCache, row: BatchRow | None = None) -> BatchRow:
        """Seat a cache in ``row``, or in the lowest free row when it is ``None``.

        Returns the row. Raises if the row is taken or out of range, if the batch is full,
        if the cache already belongs to a batch, if it has not been resumed, or if its beam
        width exceeds one -- only beam 0 is mirrored, so a wider request would have every
        beam read beam 0's pages.

        Takes the sparse cache arena lease, because membership is what being stepped means:
        a resumed request that is not seated cannot fetch, and a disaggregated one receives
        its whole history into host pages without touching the cache. The arena has one
        lease per Batch row, so a free row always has a free lease and this cannot fail
        for want of one.

        So seat a request only once it is ready to be stepped: one still receiving its
        disaggregated history, or sitting a step out, costs the arena nothing while it stays
        out, which is why the arena is sized for the rows rather than for every request the
        scheduler admits. Nothing checks it -- an early seat shows up as arena pressure.
        """

    def remove_kv_cache(self, kv_cache: _KVCache) -> _KVCache:
        """Free the cache's row, leaving a hole for reuse, and return the cache.

        The batch held a reference while the cache was seated; this hands it back, so a
        caller that kept only the batch still gets the cache. Raises when it is not a
        member.

        Returns the arena lease, which **discards whatever the GPU cache held**: a lease
        comes back with every entry free, so a unit whose only copy was in a cell can no
        longer be addressed. Call :meth:`flush_sparse_units` first for anything worth
        keeping; a member whose history is not the one that wrote back to is refused. A row
        the device advances keeps no such record and has nothing left to write back, so its
        member may leave whatever its own history is (:meth:`advance_sparse_history`). A
        batch is meant to persist across steps -- churning membership per step cold-starts
        every request's cache.
        """

    def remove_row(self, row: BatchRow) -> _KVCache | None:
        """The same, by the row :meth:`add_kv_cache` returned.

        ``None`` when nothing is seated there, so a caller sweeping rows need not ask twice
        about each one.
        """

    def move(self, dst_row: BatchRow, src_row: BatchRow) -> None:
        """Move the member at ``src_row`` to the empty ``dst_row``, leaving ``src_row`` free.

        Membership does not lapse: the sparse cache lease, its contents and the stream
        binding all survive, which is what separates this from :meth:`remove_row` followed
        by :meth:`add_kv_cache` -- that pair hands the lease back with every entry free. It
        also writes each life cycle's index-table row once instead of twice.

        Raises when either row is out of range, ``src_row`` holds nothing, or ``dst_row`` is
        occupied. Moving a row whose history the device advances is not supported yet and
        raises too. Waits for the previous staging upload. Device tables keep their addresses
        and reach the new row on the next ``publish``, so a step may resize, move and publish
        once rather than publishing per operation.
        """

    @property
    def num_index_tables(self) -> int: ...
    def index_table(self, table_id: int) -> list[IndexTableSpec]:
        """Every request this table satisfies.

        A request's buffer order is its own mapping into the buffer dimension, so the first
        buffer of each sits at entry zero. Requests whose converted indices coincide are
        merged onto one table, which is how a quantised layer's data and block scales come
        to share one.
        """

    def index_table_id(self, spec: IndexTableSpec) -> int:
        """Which table serves this spec, which must be one the ``Batch`` was built with.

        The query to prefer: a caller that asked for a table by naming its buffers gets it
        back without going through a buffer, and equivalent specs resolve to the same id --
        a layer's data and its block scales name one table between them. The spec's buffers
        occupy entries ``[0, len(spec.buffers))`` in its own order, so an entry needs no
        separate lookup.

        Specs may not overlap, so a buffer belongs to exactly one. Read a subset of a table
        by slicing it rather than by declaring the subset as a spec of its own.
        """

    def pool_spec_for(self, spec: IndexTableSpec) -> tuple[MemAddress, int]:
        """``(base, page_stride)`` for this spec's converted indices.

        A page index ``p`` of this spec addresses ``base + p * page_stride``.

        Keyed by the spec because the base is. Specs whose converted entries coincide are
        merged onto one table, and reading that one set of entries through different bases
        is what keeps a quantised layer's data and its block scales apart -- so a table has
        as many bases as it serves specs, and only the spec picks one. The spec's buffers
        share a page stride, which is what lets one base address them all.
        """

    def converted_index_table(self, table_id: int) -> DeviceArray:
        """``int32[max_batch, entries, max_blocks_per_seq]`` converted indices for one table.

        A row carries every entry before the next row starts, which is the shape an
        attention kernel takes a key and value page list in. One entry's plane is therefore
        strided rather than contiguous: ``table[:, entry, :]``.

        A DLPack array over memory the ``Batch`` owns; it keeps the ``Batch`` alive for as
        long as the array exists. A buffer reads the entry its position in the spec gives
        it: a spec's buffers occupy entries ``[0, len(spec.buffers))`` in the spec's own
        order, so a caller holding the spec needs no further lookup.

        The address is stable for the ``Batch``'s lifetime, so a captured graph may bake it.
        """

    def index_mode(self, layer_group_id: LayerGroupId) -> PageIndexMode:
        """Page index mode of one life cycle, as chosen at construction.

        Left unset at construction, each life cycle takes the smaller table: ``SHARED``
        where the manager reports it always available, ``PER_LAYER`` otherwise. Fixed here
        because a converted table's shape is baked into a captured graph, so it cannot
        follow a member's scratch state.
        """

    def row_of(self, kv_cache: _KVCache) -> BatchRow | None:
        """Row of a member, or ``None`` when it is not seated."""

    def __getitem__(self, row: BatchRow) -> _KVCache | None:
        """The member seated in ``row``, or ``None`` when that row is free.

        The inverse of :meth:`row_of`. Raises ``IndexError`` when ``row`` is beyond
        ``max_batch_size``, so ``None`` always means an empty row rather than a bad index.
        """

    @property
    def num_kv_caches(self) -> int:
        """Members seated, which is the rows occupied.

        Also the leases held: seating takes one from every life cycle's arena and leaving
        returns it, so the free leases are the arena's capacity less this.
        """

    def peek_hit_miss_counter(self) -> tuple[int, int]:
        """Cumulative ``(hits, misses)`` in selection units, since build or the last reset.

        A hit is a selected unit the GPU cache already held; a miss is one the fetch had to
        copy from its host page. Both count selection entries, so a unit several entries
        name, as the query tokens of one request may, is a hit or a miss for each of them
        though it is copied once. Padded selection entries and in-flight units are neither,
        so they appear in neither figure -- which is why the pair comes from the resolve
        rather than from a count the caller could keep itself.

        Reads on a temporary stream and synchronises only that, so the pair may be a few
        launches stale. That does not move a ratio; synchronise the device first if an exact
        pair matters.
        """

    def peek_copied_slices(self) -> int: ...
    def reset_hit_miss_counter(self) -> None:
        """Zero the cumulative pair, enqueued on the Batch's stream."""

    def peek_sparse_cache_peak_use(self, layer_id: LayerId) -> tuple[int, int]:
        """``(peak, cells)`` for the layer's sparse cache, since build or the last reset.

        ``peak`` is the most cells one request had in use after a fetch: the cells holding
        units its row named, the cells pinned in flight and the cells its misses took.
        ``cells`` is what the cache has. A row needing more than ``cells`` cannot be
        resolved and is fatal to the process, so the gap between the two is the room the
        fetches so far have left. A cache narrower than
        :attr:`KVCacheManagerConfig.sparse_queries_per_request` selections is judged by
        it, since whether a row fits there depends on how far the request's queries
        overlap.

        Shared by the layers of one layer group, whose caches are one size. ``(0, 0)`` when
        the layer has no sparse fetch path. Reads the way :meth:`peek_hit_miss_counter`
        does, so the peak may be a few launches stale.
        """

    def reset_sparse_cache_peak_use(self) -> None:
        """Zero every layer group's peak, enqueued on the Batch's stream."""

    @property
    def sparse_arena_bytes(self) -> int:
        """Device backing required outside the cache tiers' quota, rounded per sparse arena.

        Zero without sparse offload. Unchanged during sleep; not a current residency measurement.
        """

    @property
    def is_contiguous(self) -> bool:
        """Whether the occupied rows are exactly ``[0, num_kv_caches)``.

        A batch does not require it: removing a member leaves its row free and the next
        join takes the lowest free one, so a hole is legal and transient. An engine that
        maps rows onto its own request slots usually does require it, and asking here beats
        keeping a mirror of the membership to check against.
        """

    @property
    def cuda_stream(self) -> CudaStream:
        """The stream this batch and every member run on.

        Assigning moves the batch and every member onto the new stream, which first waits
        on what the old one has queued, so no explicit synchronization is needed. A member
        cannot be moved on its own: its own setter refuses while it is in a batch.
        """

    @cuda_stream.setter
    def cuda_stream(self, cuda_stream: CudaStream) -> None: ...
    @property
    def max_batch_size(self) -> int: ...
    def get_sparse_cache_base_address(self, layer_id: LayerId, data_role: DataRole) -> MemAddress:
        """Base of the sparse cache arena backing this buffer. Raises if it has no fetch path.

        The arena is this Batch's: it is sized by :attr:`max_batch_size`, one lease per
        row, so the address is meaningful only for caches seated here.

        The indices from :meth:`fetch_sparse_pages` and :meth:`prepare_sparse_write_indices`
        are relative to this base. The arena holds the GPU-resident units that model kernels
        read and write.

        Distinct from :meth:`KVCacheManager.get_mem_pool_base_address`, which names this
        buffer's *pages* for every buffer alike -- what the transceiver and the KV transfer
        path address.
        That meaning does not change when a buffer is sparse; the arena is a second
        allocation, so it gets a second accessor rather than overloading the first.

        Role-dependent: the arena mirrors the life cycle's hot pool group, so buffers of
        different sizes -- data and its block scales, say -- sit in regions of their own, and
        an index is relative to the region of the buffer it was fetched for. Buffers sharing
        a pool share a region, and the index already carries which of them it belongs to.
        """
    @property
    def max_blocks_per_seq(self) -> int: ...
    def resize(
        self,
        capacities: Sequence[int | None],
        history_lengths: Sequence[int | None],
    ) -> list[int]:
        """Resize every member, then publish once.

        One result per row, in row order, ``0`` for a free row: a member rolls back on its
        own, so a batch can partially fail. A table published after a partial failure
        describes the post-rollback state.

        Rejects, before touching any member, a history length that falls or that outruns
        the capacity its row already had -- capacity granted by this call makes room for
        tokens written *after* it, so history can only cover tokens whose space was already
        there. A request arriving with a whole prompt as history is the one shape that
        excludes, so seed it before it joins.

        A row whose growth fails still takes its history advance, which needs no slots and
        is what lets the units below it be written back; its result stays ``0``, since the
        row is not at the state that was asked for.

        For a row whose history the device advances (:meth:`history_on_device`), the
        member's count -- all a lower capacity is checked against -- may be behind the
        device's. Keep such a row's capacity at or above the history its queued advances can
        reach: below it, the next resolve finds the row's in-flight span negative and stops
        the device. Handing back only the capacity a step did not use, once its count is
        taken up, stays above it.
        """

    def flush_sparse_units(self, new_history_lengths: Sequence[int]) -> None:
        """Write back the units each row's watermark is about to pass.

        One entry per row, giving the history you are about to set; a row may repeat its
        current history, which asks for nothing. **Call this before advancing history, not
        after**: a block must be in its host page before it can be selected, and
        :meth:`_KVCache.resize` refuses a history this has not covered.

        Only flush a history that is final -- one the row is going to take up. A history
        past the row's capacity is refused: those units were never written, so they have
        no cell to write back from.

        Bounded by what was in flight, not by how far history travels, so a resumed request
        moving history across a whole prompt writes back nothing -- its units reached their
        host pages directly rather than through a cell. The bound is aggregate: the units
        crossed, summed over rows, must fit the per-layer write-back list, which is sized
        from ``max_total_input_tokens``. One prefilling row may therefore use the budget
        several decoding rows leave unspent, and a batch that exceeds it is refused before
        any work is issued.

        Reads the index table as of the last :meth:`publish`, which covers the blocks in
        range because they were allocated by an earlier step.

        A row whose history the device advances -- see :meth:`advance_sparse_history` --
        may only repeat its current history here.
        """

    def advance_sparse_history(
        self,
        advances: DeviceArray,  # int32[rows]
        batch_rows: DeviceArray | None = None,  # int32[rows]
    ) -> None:
        """Advance each row's history by a token count held on the device.

        For a step that writes several tokens per request and keeps a prefix of them, where
        the step itself produces the count kept. The host then knows neither the new history
        nor the units it passes when the step ends, and waiting to read them would hold the
        next step back. This is :meth:`flush_sparse_units` and the history advance in one,
        both taken from the device, enqueued on the batch's stream behind the step.

        ``advances`` is in row order: the tokens each row keeps, zero for a row that keeps
        none or holds no member. Order the batch's stream after whatever produces it. An
        advance that is negative or passes the row's published capacity stops the device.

        With ``batch_rows``, advances are in forward order. The device int32 map names every
        published member exactly once, excluding padding. Both arrays have the same length.
        A row the map names twice, or one the last :meth:`publish` left free, stops the
        device.

        From this call on the device holds the row's history and the member's own count
        follows it:

        - :meth:`publish` leaves the row's history alone. Every member must have been
          published before the call, which raises for one that has not, and for a member
          the last :meth:`publish` carried that has left since: the device takes its row
          for a member until the next :meth:`publish`.
        - The member's ``resize`` may raise its history with no :meth:`flush_sparse_units`
          for it. That is how the host takes the count up once it has read it. Nothing
          compares it with the device's, so give both the same number.
        - :meth:`remove_kv_cache` does not hold the member's history to a write-back
          record, which the row no longer keeps: what the device advanced past is already in
          its host pages, whether or not the host has taken the count up. A row is seeded
          from its member's own history, so a member takes the count up before it is seated
          again.
        - :meth:`move` refuses the row.

        Raises when the manager has no sparse cache, and when a life cycle with a fetch path
        sets ``include_partial_units``, even for a one-token advance: only
        :meth:`flush_sparse_units` writes back a growing unit, so such a cache advances with
        :meth:`flush_sparse_units` and :meth:`_KVCache.resize`.

        A write-back that fails to launch after the advance is queued poisons the manager: the
        device has taken the count by then, so the rows' histories pass units no copy reaches,
        and neither a removal nor a repeated advance could tell that from a completed one.
        """

    def history_on_device(self, row: BatchRow) -> bool:
        """Whether the device has advanced this row's history since its member was seated.

        The member's own count may then be behind the history the device holds.
        """

    def prepare_sparse_write_indices(
        self,
        buffers: Sequence[BufferId],
        out: DeviceArray,  # int32[batch, len(buffers), max in-flight units]
        stream: CudaStream | None = None,
    ) -> None:
        """Give every in-flight unit of each request a cell, and report where to write it.

        The units between the two watermarks are the ones the model is producing. They
        have no complete host copy yet -- a unit reaches its page only when
        :meth:`_KVCache.resize` carries the watermark past it -- so by default the call
        assigns cells and leaves their bytes to the model; reading one before the model
        writes it yields whatever the cell last held. With
        ``SparseCacheConfig.include_partial_units=True``, a newly reserved partial block
        restores its host prefix before the write index is returned. A block already
        resident keeps its live writes.

        Separate from :meth:`fetch_sparse_pages` because the orders differ. A fetch needs
        the selection, which the indexer produces from the previous layer's output; a write
        needs only the watermarks. So this can run first, which is the order the model
        requires, and it needs no top-k.

        Idempotent while the reservation holds. The resolve probes residency before taking
        a victim, so a later call -- including the one inside :meth:`fetch_sparse_pages` --
        finds a unit's entry and reuses it rather than assigning a second. An entry is
        pinned from the call that assigns it until history passes its unit, whether or not
        capacity still covers the unit in between. So no fetch can evict it, a unit that
        capacity drops and later covers again is reported at the same cell, and later
        fetches see it as a hit and never copy over the model's writes.

        The Batch's published rows own the arena leases; each seated cache uses its row's
        lease until it leaves the Batch.

        Args:
            buffers: exactly one layer's sparse buffers, in the cache's order -- the same
                rule and the same order as :meth:`fetch_sparse_pages`.
            out: int32 ``[batch.max_batch_size, len(buffers), units]``, where ``units`` is
                :meth:`KVCacheManager.get_sparse_cache_max_in_flight_units` for the layer.
                ``out[b][s][i]`` is the index of the cell of unit ``history_units + i``, and
                ``BAD_PAGE_INDEX`` where the row holds no reservation or that unit is not
                below ``capacity_units``. ``s`` is the buffer's output slice from
                :meth:`sparse_out_slots`, the same assignment a fetch uses: buffers that
                share a slice are written once, and unused slices are left untouched.
                A row per request, not per query token: the entries follow the request's
                watermarks, which :meth:`_KVCache.resize` keeps within
                :attr:`_KVCache.max_input_length` tokens of each other.

                ``BAD_PAGE_INDEX`` is an ordinary outcome, not an error. A unit is in flight
                only once it is whole by default: with ``SparseCacheConfig.unit_tokens`` of 4, that is one
                step in four, which is also the only step on which a ratio-4 compressor has
                produced anything to write. With one token per unit or with
                ``include_partial_units=True`` it is every step.
            stream: the CUDA stream to enqueue on.

        Indices are in the same expanded index space :meth:`fetch_sparse_pages` produces
        and relative to the same base -- :meth:`get_sparse_cache_base_address` for that
        buffer, **not** :meth:`get_mem_pool_base_address`. The latter names the buffer's
        host-backed *pages*; the cells live in a separate GPU arena.

        Call it after publication and before the model's KV writes, ordering the two
        through the stream. Regenerate the output whenever a watermark or a reservation
        changes, and keep it unmodified until its consumers are done. Complete the writes
        before :meth:`flush_sparse_units` writes a finished unit back to its host page,
        then advance history through :meth:`_KVCache.resize`.

        Device-driven and stream-ordered, with static shapes, so a CUDA graph can capture
        it.


        Order it after batch publication and before consumers, on the same stream or
        through events across streams. The call reads no device values on the host, and
        with fixed batch and output shapes it is CUDA-graph-capturable.

        The entry is shared by all of the layer's sparse buffers, but each buffer's index
        is relative to its own :meth:`get_sparse_cache_base_address`, including when data
        and scales sit in different pools. The indices carry request and buffer placement;
        they are neither request-local cache-entry numbers nor byte addresses.
        """
    def fetch_sparse_pages(
        self,
        buffers: Sequence[BufferId],
        selected: DeviceArray,  # int32[batch, queries * topk]
        out: DeviceArray,  # int32[batch, len(buffers), queries * topk]
        stream: CudaStream | None = None,
    ) -> None:
        """Resolve a batch's selections against each buffer's per-request history cache.

        Device-driven and stream-ordered throughout: the selection is read from device
        memory, so the host neither inspects it nor decides anything, and the call
        enqueues onto ``stream`` and returns. Order it against the selection kernel by
        sharing a stream, or across streams with an event. Every shape is static across
        steps, so the call is capturable in a CUDA graph.

        ``stream`` defaults to the batch's own, which is the only correct choice while
        layers are fetched in order, since a layer's selection comes from the one before
        it. Name a stream only to run ahead of that -- a model that fetches several layers
        early can do so on its own -- and then order it against the batch's stream
        yourself: the resolve's scratch and counters are batch state the step clears on
        that stream.

        Each captured resolve clears its fetch count on replay, including after an eager
        resolve of the same selection. Order both operations on the batch stream or with
        stream events.

        ``buffers`` must be exactly one layer's sparse buffers, in the order
        :meth:`get_mem_pool_base_address` numbers them. One layer, not one layer group:
        a layer's selection is normally computed from the previous layer's output, so a
        step's selections are not all known at its start, and giving each layer its own
        call lets the first layer's copies start as early as possible.

        The whole layer, not a subset, because the resolve marks entries resident on
        behalf of every buffer at once: filling only some would leave the rest stale while
        the metadata claimed otherwise.

        **Only for a layer whose selection is its own.** A model running one indexer
        across several layers hands them all the same units, and those layers name one
        ``selection_id`` and share a resident set. Their selection is known for all of
        them at once, so they resolve it once -- with
        :meth:`resolve_sparse_selection` -- and then fetch a layer at a time with
        :meth:`fetch_resolved_pages`. Calling this per layer instead would have the
        second resolve read the first's admissions as hits, issue no copies, and leave
        the second layer's cells unfilled; it raises rather than doing that.

        ``selected`` holds selection-unit ordinals, ``-1`` where a position carries none. A
        row is ``topk`` positions for each of the
        :attr:`KVCacheManagerConfig.sparse_queries_per_request` query tokens a request may
        feed the step, laid back to back, so its width is the same for every request. A
        unit several positions of a row name is made resident once, and each of them reads
        the same index. The page table and the per-request count of eligible blocks come
        from ``batch``, whose row order ``selected`` and ``out`` both inherit.

        Eligible means below the history watermark: a block at or above it holds input
        tokens whose host page has not been written back yet, so selecting it would read
        stale bytes. Not a memory-safety problem -- the page table is uniform, so the
        ordinal resolves to a real page of the same request -- but a wrong answer. The call
        cannot detect an ineligible ordinal, so naming only eligible ones is the selector's
        responsibility.

        Each selected unit is looked up in the owning request's cache for that layer.
        A hit is reused in place; a miss is copied from the locked host page into a slot
        taken from the free list, evicting least-recently-used when it is empty.
        The Batch row's lease guarantees room for one query's selection beside the
        in-flight units. A row carrying several queries' selections fits when its distinct
        units fit that room; a fetch of one that does not stops the device, and the process
        cannot continue. :meth:`peek_sparse_cache_peak_use` reports how close the fetches
        so far have come. Eviction is local to this selection's resident set; it cannot evict another
        selection's entries. Layers sharing a ``selection_id`` use the split resolve/fetch
        calls described above and keep their cells in matching slots.

        Copies leave the host page authoritative rather than moving it, so evicting a
        fetched cell moves no data. The copies are a snapshot, which is sound only because a
        block below the watermark is already written back and immutable. A cell holding an
        in-flight block is the one exception, and is never an eviction candidate.

        The in-flight units are reserved internally but are not appended to ``out``. Use
        :meth:`prepare_sparse_write_indices` before the model's KV writes to obtain their
        per-buffer physical write indices independently of the selection.

        ``out`` is **compact**: entry ``[b][s][k]`` is the cache index holding
        ``selected[b][k]``, and ``BAD_PAGE_INDEX`` where that slot carries no selection.
        Padding stays where the selection put it rather than being packed out, so slot
        ``k`` of ``out`` and slot ``k`` of ``selected`` describe the same unit.

        ``s`` is the buffer's *output slice*, from :meth:`sparse_out_slots` -- not its
        position in ``buffers``. Buffers whose arena indices coincide resolve to one
        slice, so a slice may serve several buffers and the slices no buffer maps to are
        left untouched. Read a buffer's row at its slice; ``out``'s second extent stays
        ``len(buffers)`` so the shape is independent of how the buffers happen to merge.

        Compact, in the selection's own order, rather than a table indexed by unit
        ordinal, because that is the shape sparse attention kernels take: a token-sparse
        kernel is handed the index list in place of its page table and reads one unit per
        slot, and a block-sparse kernel takes the list beside a page table it still uses.
        None indexes a table by ordinal, so producing one would only oblige the caller to
        compact it again.

        The buffer dimension is a dimension rather than a separate array per buffer
        because attention kernels commonly want one tensor covering K and V. It cannot be
        dropped: a layer's buffers share the resolve, but not their cells. A lease gives
        each buffer its own contiguous run of cells, so one selection resolves to a
        different index per buffer, and each needs its own row.

        Indices are in the expanded index space :class:`PageIndexConverter` produces, and
        are relative to :meth:`get_sparse_cache_base_address` for the buffer they were
        fetched for -- **not** to :meth:`get_mem_pool_base_address`, and not to a cache
        level. The pool names the buffer's pages, which for a sparse life cycle are host
        memory; the cells a kernel reads live in a separate GPU arena, with a region per
        pool. Pairing these indices with the pool base reads the wrong allocation.

        The selection is per layer, not per KV head: every head of a layer shares one
        resident set. Algorithms that let different KV heads select different units are
        therefore not expressible against this cache.

        **Decode only.** ``selected`` carries one row per batch row, so a request
        contributes one row per call. The query tokens it feeds a decode step -- the
        sampled token and any draft tokens -- pack their selections into that row,
        ``topk`` positions each, rather than taking rows of their own. Sparse attention
        kernels index their selection by *query token*, and read query ``q`` of a request
        at positions ``[q * topk, (q + 1) * topk)`` of its row in ``selected`` and ``out``.

        The restriction is not just the row count. The resolve makes the selected units
        resident in the request's cache, which holds ``max_cached_units``; residency is a
        property of the request, not of a query token. A prefill chunk of N query tokens
        each choosing their own units has a union of up to N times the selection width, so
        the reservation could no longer cover a call, and a unit evicted for a later query
        token would invalidate an index already returned for an earlier one. Widening this
        to one row per token would make that reachable rather than fix it.

        Serving prefill from a host-resident history is an open design question; see
        SPARSE_ATTENTION_DESIGN.md.
        """

    def resolve_sparse_selection(
        self,
        buffers: Sequence[BufferId],
        selected: DeviceArray,  # int32[batch, queries * topk]
        stream: CudaStream | None = None,
    ) -> None:
        """Resolve one selection, admitting what it names and listing what to copy.

        The first half of :meth:`fetch_sparse_pages`, split out for the layers that share
        a ``selection_id``: they resolve once between them and then fetch a layer at a
        time with :meth:`fetch_resolved_pages`.

        ``buffers`` names any one member layer in full. The residency and the miss list
        belong to the selection rather than to the layer that happened to name it, so
        which member is passed makes no difference -- but it must still be a whole
        layer's sparse buffers, as :meth:`fetch_sparse_pages` requires.

        The miss list and per-slot cell mapping this leaves behind are read by every
        :meth:`fetch_resolved_pages` that follows, and they belong to the life cycle rather
        than to the selection: the next resolve of *any* selection in the same life cycle
        overwrites them. Fetch every member layer before resolving another selection there,
        or those fetches copy the later selection's units. Both run on ``stream``, so that
        ordering is the caller's only across streams.
        """

    def fetch_resolved_pages(
        self,
        buffers: Sequence[BufferId],
        selected: DeviceArray,  # int32[batch, queries * topk]
        out: DeviceArray,  # int32[batch, len(buffers), queries * topk]
        stream: CudaStream | None = None,
    ) -> None:
        """Copy one layer's share of a resolved selection, and write its indices.

        The second half of :meth:`fetch_sparse_pages`. ``selected`` must be the array the
        matching :meth:`resolve_sparse_selection` read, since the indices written are
        those units'; ``out`` is exactly as :meth:`fetch_sparse_pages` describes it, for
        this layer's buffers alone.

        Every layer of the selection copies the same units, each into its own cells: the
        entry index is shared, the bytes behind it are not.
        """

    def sparse_out_slots(self, buffers: Sequence[BufferId]) -> list[int]:
        """Which slice of ``out`` each buffer's indices land in.

        ``buffers`` is one layer's sparse buffers, as :meth:`fetch_sparse_pages` takes
        them, and the result is parallel to it: entry ``i`` is the second-dimension index
        to read ``buffers[i]`` at in the ``out`` of :meth:`fetch_sparse_pages`, and in the
        ``out`` of :meth:`prepare_sparse_write_indices`. Both use the same assignment.

        Buffers that resolve a selection to the same arena index share a slice, so the
        copy runs once and the kernel reads one row for both. Mirrored pools do this --
        equal width gives equal indices, as for a K and a V of the same shape, or a key
        and a value scale -- and the slots then repeat, e.g. ``[0, 1, 0, 1]``. Buffers of
        unequal width keep slices of their own, so a scale shared by K and V together
        yields ``[0, 1, 2]``.

        Slices are numbered by first use, so the distinct slices are ``0`` upwards and
        ``max(slots) + 1`` of the ``len(buffers)`` rows carry data. The rest are left
        untouched rather than packed out, keeping ``out``'s shape independent of the
        merge.

        The grouping follows the index table spec the batch was built with, so two
        buffers merge only where the caller asked for one table over both. It is fixed
        for the batch's lifetime: ask once and keep the answer.
        """

    def flushed_history(self, row: BatchRow) -> int:
        """The history a row has been written back to by :meth:`flush_sparse_units`.

        A row that has never needed a flush reads its own history, so a caller may always
        compare against it. It says nothing of a row the device advances.
        """

    def publish(self) -> None:
        """Copy the staged rows to the device, enqueuing on the batch's stream.

        The staged page indices are slot ids as stored -- unscaled, with
        ``BAD_PAGE_INDEX`` preserved rather than folded to a safe slot, since only the
        sentinel separates an absent block from slot zero. Publishing also converts them
        into the index tables declared at construction, which is what a sparse fetch and
        write-back read: there the buffer's own offset within its page is already in the
        value, so an entry counts whole buffers from its table's base.

        The page table is copied, not read in place: the snapshot is the whole point, since
        the host has to be free to write the next step's rows long before the kernels
        reading this step's have retired.

        Two stages. The host-to-device fill runs on an upload stream of the batch's own,
        so it overlaps the previous step -- the host enqueues this while that step's
        forward is still executing. The batch's stream then carries one linear
        device-to-device copy into the tables the fetch reads, and the conversion. Everything
        expensive is in the first stage, and only the second waits for anything.

        Raises if a member holds scratch slots in a life cycle this batch gave ``SHARED``:
        its layers no longer share one set of converted indices, so the single table the
        batch was built around cannot serve them. Where ``mode`` was derived that means the
        phases were mixed after construction fixed it; where ``SHARED`` was named, this is
        the check that holds the caller to the claim.

        Raises if the previous publish has not been waited on. This call stages the
        watermarks and views itself, so it would be writing into the same hazard it is
        meant to close. It refuses rather than waiting because a wait here covers only its
        own write: a member mutated before the call has already raced by then, and waiting
        would hide that. :meth:`resize` publishes, so republishing after one needs
        :meth:`wait_published` in between.

        **The second stage must be ordered after the kernels that read the previous
        publish.** Those live in a captured graph, so the tables cannot be double-buffered
        out of the hazard -- the capture baked their addresses, which is why the staging
        sits upstream of them instead. Issuing this on the stream the graph replays on is
        what provides that ordering today. A torn publish is not a stale answer: the cache views
        carry pointers, so it can pair one request's residency with another's lease.
        """

    def wait_published(self) -> None:
        """Block until the last :meth:`publish` has finished reading the staging rows.

        The copy is asynchronous and reads pinned memory, so it is still in flight when
        :meth:`publish` returns. Every later host write to a member's page indices -- a
        resize, a commit, a beam fork, an SWA recycle -- must be separated from it by this
        call, or that write races the copy and publishes a torn table.

        :meth:`resize` already does it, which is why driving a batched step through that
        rather than through the members is the sanctioned path. For the operations with no
        ``Batch`` equivalent the simple rule is to call this once at the top of a step: it
        is idempotent and free once the copy has landed.
        """

    def coalesced_page_table(self, layer_group_id: LayerGroupId) -> DeviceArray:
        """``int32[max_batch, max_blocks_per_seq]`` coalesced page indices, on the host.

        A read-only DLPack array over the pinned staging the members write into, which a
        consumer needing these numbers reads instead of keeping a buffer of its own. It keeps
        the ``Batch`` alive for as long as the array exists.

        Read-only because the entries belong to the members, written through their page
        locks: a write here would race a publish already reading the same memory, and would
        be lost anyway, since ``resize`` rewrites only the entries it changes.

        An entry names a coalesced slot, which may hold several buffers; a converted index
        names one buffer inside one. See :meth:`converted_index_table`.
        """

    def history_lengths(self) -> DeviceArray:
        """``int32[max_batch]`` per-row history length, in tokens.

        Published by the same transfer as the page tables, because it bounds which entries
        of a row are valid: pairing one step's table with another step's lengths would read
        past the end of a row that may since have been reused.

        The counts a consumer wants are all derived from this and :meth:`capacities`:
        ``num_blocks`` is ``history_length // tokens_per_block``, while the sparse resolve
        works in units and divides by ``unit_tokens`` instead. Publishing the source rather
        than the three derived counts keeps one truth.

        A free row reads zero -- a request with nothing eligible. A row's entry is its
        member's own count as of the last publish, until :meth:`advance_sparse_history`
        advances it: from then on the entry is the device's, moved by each advance and left
        alone by a publish.
        """

    def capacities(self) -> DeviceArray:
        """``int32[max_batch]`` per-row capacity, in tokens. See :meth:`history_lengths`."""

class KVCacheManager:
    @property
    def enable_swa_scratch_reuse(self) -> bool: ...
    def __init__(
        self,
        config: KVCacheManagerConfig,
        event_manager: KVCacheEventManager | StreamingEventSink | None = None,
        cold_page_codec: IKvCacheColdPageCodec | None = None,
    ) -> None: ...
    def __del__(self) -> None: ...
    def shutdown(self) -> None: ...
    def clear_reusable_blocks(self) -> None:
        """Invalidate every reusable block; open KV caches keep their active pages and stop committing.

        Does not free pool backing.
        """
        ...
    def resize_many(
        self,
        caches: Sequence[_KVCache],
        capacities: Sequence[int | None],
        history_lengths: Sequence[int | None],
    ) -> list[bool]: ...
    def get_ssm_block_base_indices(
        self,
        caches: Sequence[_KVCache],
        layer_group_id: int,
        out: Any,
    ) -> None: ...
    def release_gpu_memory(self, discard: bool = False) -> None:
        """Release native backing after owner-thread and GPU work is quiescent.

        Args:
            discard: Drop KV contents and HOST backing as well as GPU backing.
                Only stats-excluded, uncommitted internal caches may survive.
                Otherwise preserve held pages through configured cold tiers;
                reusable pages are best effort.

        Repeating the same released mode is a no-op. Changing that mode raises
        RuntimeError. Capacity or allocation failure may require recovery; check
        is_memory_ready before reusing resources. A recovered release need not
        preserve the prior reuse epoch. No remote registration fencing is provided.
        """
        ...
    def validate_memory_release(
        self, discard: bool = False, retiring: Sequence[_KVCache] = ()
    ) -> None:
        """Check ownership and held-page capacity without suspending caches.

        Only pages exclusively owned by the specified retiring internal caches are discounted.
        This does not reserve capacity or guarantee later allocations succeed.
        Requires quiescent owners. Raises OutOfPagesError for insufficient cold
        capacity and RuntimeError for invalid ownership or a pending transition.
        """
        ...
    def is_memory_ready(self) -> bool:
        """Whether native backing and bindings are active, not serving readiness."""
        ...
    def get_reuse_state_version(self) -> int:
        """Reuse epoch; advances on reset and before preserve-mode sleep eviction."""
        ...
    def materialize_gpu_memory(self, zero: bool = False) -> None:
        """Rebuild backing and graph-visible bindings while admission stays closed.

        Args:
            zero: Initialize fresh GPU backing before restoring preserved pages.

        Active memory is a no-op. A retry must keep the same zero mode. Slot
        indices may change even though reserved virtual addresses remain stable.
        Allocation failures propagate; this call establishes no distributed
        serving or external-registration validity.
        """
        ...
    def get_mem_pool_base_address(
        self, layer_id: LayerId, data_role: DataRole, index_mode: PageIndexMode | None = None
    ) -> MemAddress: ...
    def get_sparse_cache_max_units(self, layer_id: LayerId) -> int:
        """Cells a request's cache holds per buffer of this layer, in selection units.

        Counts both populations -- the history it caches and everything in flight -- so the
        lease follows from this alone. What it holds above the selection width and
        :meth:`get_sparse_cache_max_in_flight_units` is retention. Zero when the layer has
        no sparse fetch path.
        """

    def get_sparse_cache_max_in_flight_units(self, layer_id: LayerId) -> int:
        """Units of this layer a request can have in flight.

        What :attr:`KVCacheManagerConfig.sparse_max_in_flight_tokens` can span: both
        watermarks round down to units, so it is that many tokens divided by the layer's
        ``unit_tokens``, rounded up. A layer with ``include_partial_units`` rounds capacity
        up instead and is accepted only with one token in flight, which spans one unit.
        It is the last extent of
        :meth:`Batch.prepare_sparse_write_indices`' output. Zero when the layer has no
        sparse fetch path.
        """

    def get_sparse_cache_units_per_page(self, layer_id: LayerId) -> int:
        """Selection units one page of this layer's buffers holds; one when a unit is a page.

        Distinct from :attr:`PageIndexConverter.expansion`, which is how much a buffer's page
        *index space* is stretched by ``tokens_per_block_override``. A sparse buffer does not
        stretch its index space -- that stays 1 -- while this counts the sparse cache's own
        granularity, set by the layer's ``sparse_cache.unit_tokens``.
        """

    def get_num_bytes(self, level: int, medium: CacheTier) -> int:
        """Bytes this level holds in pools whose pages are ``medium``.

        A level's quota pays only for its own tier, so bytes of a second medium are drawn
        from no quota and appear in no other total a caller can read -- :meth:`get_quota`
        excludes them. Report them separately when accounting for what a deployment pins.

        Pair this with :meth:`sparse_backing_medium` to count what sparse buffers hold. A
        sparse pool's row count follows from the device-backed pools of its group, since a
        slot spans every pool, so that figure moves only when the hot level is resized.
        """

    def sparse_backing_medium(self) -> CacheTier | None:
        """The medium a sparse buffer's pages are, or ``None`` when none is sparse.

        The hot level's second medium: host memory the GPU reads through a device mapping,
        which is what sparse loading pulls into the per-request GPU cache.
        """

    def get_sparse_cache_buffer_count(self, layer_id: LayerId) -> int:
        """Sparse buffers of this layer's life cycle, one per ``(layer, role)``.

        Each has its own cells, so a lease is this many runs of
        :meth:`get_sparse_cache_max_units` cells.
        """

    def is_sparse(self, layer_id: LayerId, data_role: DataRole) -> bool:
        """Whether this buffer was declared ``BufferConfig.is_sparse``.

        Every buffer locks its pages at the hot level, sparse or not, so
        :meth:`_KVCache.get_base_page_indices` reports one level's numbering throughout.
        What a sparse buffer changes is the *medium*: its pages are host memory,
        device-mapped, in a pool of their own beside the layer's device-backed ones.

        That level is not what a caller addresses to read a unit resolved by
        :meth:`fetch_sparse_pages`. Those live in the request's lease on the life cycle's
        cache arena, which is a separate allocation reached through
        :meth:`get_sparse_cache_base_address`.
        """

    def get_page_stride(self, layer_id: LayerId, data_role: DataRole) -> int: ...
    def sparse_index_table_specs(self) -> list[IndexTableSpec]:
        """The index table specs every sparse life cycle needs, one per (layer, pool) run.

        A :class:`Batch` still has to be given these: it refuses a sparse buffer it was told
        nothing about, because a fetch with no converted indices would read the wrong pages
        rather than fail. Their shape is not a choice -- a copy walks one run per launch
        from one base pointer, so the run is the request -- so this saves re-deriving the
        pool layout to restate it.
        """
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
        custom_priority_callback: Callable[[int, Any], Priority] = ...,
        expected_prompt_length: int | None = None,
        text_only: bool | None = None,
        enable_request_stats: bool = False,
        kv_cache_retention_config: KvCacheRetentionConfig | None = None,
        locality_domain_id: int | None = None,
        optional_reuse_max_backtrack: int = 0,
    ) -> _KVCache:
        """Create a suspended cache with a prefill-to-generation boundary.

        On the C++ backend, ``expected_prompt_length`` also determines which full
        prompt blocks are shared by beams. Pass the actual full prompt length for
        beam search if ``input_tokens`` is absent or shortened for reuse matching.
        It defaults to the non-empty input length; without either value, the beam
        sharing boundary is zero and the statistics boundary is unset. When set,
        it also marks generation-phase allocation stats.

        ``optional_reuse_max_backtrack`` bounds selectable OPTIONAL endpoints to
        [max(1, P - max_backtrack), P], where P is the REQUIRED match. Only their
        lookback pages are held until initial resume. Defaults to zero (P only).
        """
        ...
    def refresh_retention(self) -> None: ...
    def prefetch_reuse(
        self, reuse_scope: ReuseScope, input_tokens: Sequence[TokenIdExt], target: CacheLevel
    ) -> bool:
        """Prefetch matched storage while preserving request retention policies and deadlines."""
    def start_prefetch_reuse(
        self, reuse_scope: ReuseScope, input_tokens: Sequence[TokenIdExt], target: CacheLevel
    ) -> tuple[_KVCache | None, int]:
        """Start an async prefetch on an isPrefetch=True cache and return (cache, disk_blocks_migrated)."""
    def probe_reuse(
        self,
        reuse_scope: ReuseScope | None = None,
        input_tokens: Sequence[TokenIdExt] | None = None,
    ) -> int: ...
    def probe_reuse_domains(
        self, reuse_scope: ReuseScope, input_tokens: Sequence[TokenIdExt]
    ) -> list[int]:
        """GPU-resident pages of the reuse match for input_tokens, counted per locality domain."""
    def probe_first_new_block_key(
        self,
        reuse_scope: ReuseScope | None = None,
        input_tokens: Sequence[TokenIdExt] | None = None,
    ) -> bytes | None: ...
    def has_disk_resident_prefix(
        self,
        reuse_scope: ReuseScope | None = None,
        input_tokens: Sequence[TokenIdExt] | None = None,
    ) -> bool: ...
    def resize(
        self,
        cache_level: CacheLevel,
        quota: int,
        best_efforts: bool = False,
        min_batch_constraints: Sequence[BatchDesc] = ...,
    ) -> bool:
        """Resize ``cache_level`` toward ``quota`` bytes.

        When ``best_efforts`` is False, all KvCaches must be SUSPENDED and ``quota`` is quantized
        (rounded up for one locality domain, down per domain when localized). When ``best_efforts``
        is True, ACTIVE KvCaches are allowed without relocating HELD/LOCKED pages, and ``quota`` is
        rounded down to the allocation granularity (keeping the target at or below the request and
        giving repeated unaligned calls the same target, without making the shrink reach that target
        or making a repeat a no-op). Per locality domain, each call splits that domain's equal share
        of the request by the domain's current pool-group ratio, with floors (min-slot constraints
        and any optional hot-level ``min_batch_constraints``, computed like
        ``KVCacheManagerConfig.constraints`` divided by ``max_util_for_resume``) taken off the top.
        Tail DROPPABLE pages are discarded by slot position regardless of retention priority without
        offloading (erasing any retained disk copies). A group that cannot shrink to its share (a
        HELD/LOCKED tail slot, a live host registration, or a committed chain spanning another
        level, pool group, or domain or having descendants below the cut) keeps the excess for that
        call without another group or domain taking it over; a repeated call re-splits by the new
        ratio and cuts again down to floors. Host-backed pools shrink only at existing CUDA
        registration chunk boundaries. Expanding zeroes newly exposed
        GPU slots; partial restores scale saved pre-shrink targets proportionally, falling back to
        pool-group order on OOM or pinned-tail overshoot. Must not run while pool memory is exported
        or registered for transfers; lockstep TP ranks must reconcile rank-local outcomes. Returns
        True if the level reached ``quota`` or made progress toward it.
        """
    def get_quota(self, cache_level: CacheLevel) -> int: ...
    def get_storage_statistics(self, cache_level: CacheLevel = ...) -> list[StorageStatistics]: ...
    def set_gil_fast_path(self, enabled: bool) -> None: ...
    @property
    def gil_fast_path(self) -> bool: ...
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
    def get_and_reset_iteration_disk_prefetch_blocks(self) -> int: ...
    def maintain_host_reserve(self) -> int:
        """Settle finished disk transfers and refill the host reserve; return moved host pages."""
        ...
    def get_and_reset_disk_io_stats(self, include_pool_stats: bool = True) -> DiskIoStats: ...
    def get_and_reset_iteration_cached_tokens_by_level(self) -> list[int]: ...
    def get_and_reset_iteration_connector_cached_tokens(self) -> int: ...
    def get_and_reset_iteration_reused_blocks_by_level(
        self,
    ) -> dict[LifeCycleId, ReusedBlocksByLevel]: ...
    def get_and_reset_iteration_connector_reused_blocks(self) -> dict[LifeCycleId, int]: ...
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
    def any_remote_level_failed(self) -> bool:
        """Whether any remote level failed on this rank (a transfer, or its donor went away). Lock-free."""
        ...
    @property
    def disk_failure_count(self) -> int:
        """Monotonic count of disk I/O failures observed by this manager. Lock-free."""
        ...
    @property
    def tokens_per_block(self) -> int: ...
    @property
    def num_locality_domains(self) -> int: ...
    def get_mapped_buffer_views(
        self, layer_id: LayerId, role: DataRole
    ) -> list[tuple[MemAddress, int]]: ...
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
    def supports_index_mode(
        self, mode: PageIndexMode, layer_group_id: LayerGroupId | None = None
    ) -> bool | None:
        """``None`` means it depends on the request.

        Given a layer group the answer is definitive for every life cycle that cannot hold
        scratch slots -- anything without a sliding window -- which the collapsing form
        cannot express. Configuration only, so it never varies with what a request is doing.
        """

    def max_scratch_slots(self, max_blocks_per_seq: int) -> int:
        """The most scratch slots one request can need, over every life cycle and buffer.

        Given the widest page table a row will get; zero where nothing can hold scratch.

        Sizes scratch staging. A caller that stages scratch slots itself asks this rather
        than deriving it: which blocks can be stale turns on the window, the sinks and the
        rewind margin, and a second copy of that reasoning is a second thing to keep right.
        """

    @property
    def num_layers(self) -> int: ...
    @property
    def layer_ids(self) -> Iterator[LayerId]: ...
    # Deprecated: use get_buffer_group_id. Raises RuntimeError for a split layer.
    def get_layer_group_id(self, layer_id: LayerId) -> LayerGroupId: ...
    def get_buffer_group_id(self, layer_id: LayerId, role: DataRole) -> CacheGroupId: ...
    # Raises IndexError for a name no region declares.
    def get_region_group_id(self, name: str) -> CacheGroupId: ...
    # Deprecated: use buffer_grouping. Raises RuntimeError if any layer is split.
    @property
    def layer_grouping(self) -> Sequence[Sequence[LayerId]]: ...
    @property
    def buffer_grouping(self) -> Sequence[Sequence[BufferId]]:
        """Buffer membership indexed by CacheGroupId."""
        ...
    @property
    def all_buffer_ids(self) -> Iterator[BufferId]: ...
    def get_aggregated_pages(self, buffers: Iterable[BufferId]) -> Iterator[AggregatedPageDesc]: ...
    @property
    def pool_group_descs(self) -> Sequence[PoolGroupDesc]: ...
    def host_drop_ring(self, ring_bytes: int) -> tuple[int, int, int, bool]:
        """Set up the pinned ring the last host-memory level copies its drops into.

        Returns `(address, slot_bytes, num_slots, kernel_copy)`. The ring holds as many slots as
        fit in `ring_bytes`, but never fewer than 16: `host_drop_ring(0)`, or any size under 16
        slots, still allocates 16, so the ring can exceed `ring_bytes`. From then on each dropped
        committed page is copied into a free slot on a dedicated stream, and the consumer gets it
        from `drain_host_drops()`. A page that finds no free slot is dropped without a hand-off
        and counted in `ring_full`.

        Copies use the batched page-copy kernel where the device offers it, and a host-callback
        copy otherwise; `kernel_copy` says which one runs. A repeated call must pass the same
        `ring_bytes` and returns the same ring. Must not be called from inside a manager
        callback.

        At `shutdown()` the ring closes: `drain_host_drops()` returns nothing more, records not
        yet drained move from `handed` to `ring_full`, and shutdown waits up to 5 s for every
        drained slot to be released. If some are still held, the ring is leaked rather than
        freed under a reader. Releasing a drained slot after that is a no-op, so a consumer
        should release what it holds and stop draining before shutting the manager down.
        """
        ...
    def drain_host_drops(self, max_records: int = 4096) -> list[tuple[bytes, int, int, int, int]]:
        """Ring records whose copies completed, oldest first: `(key, life_cycle, num_tokens, slot, bytes)`.

        Slot `slot` of the ring holds the page's `bytes` bytes until it is released.
        `max_records` is a soft cap: a batch is never split, so one call may return more. Runs on
        any thread, without the manager's lock, and never waits for it. Empty once the ring is
        closed or the manager is poisoned.
        """
        ...
    def release_host_drop_slots(self, slots: Sequence[int]) -> None:
        """Return drained ring slots once their contents are consumed.

        Each slot must have come from `drain_host_drops()` and is released once; otherwise the
        call raises and releases none of `slots`. Once the ring is closed, drained slots are
        released and anything else is ignored. Runs without the manager's lock.
        """
        ...
    def host_drop_stats(self) -> dict[str, int]:
        """Cumulative hand-off counters, in pages. Lock-free.

        Keys: `handed`, `ring_full` and `errors`.
        """
        ...
    def cold_page_bytes(self, layer_group_id: int) -> int:
        """Bytes of one page of the layer group as the cold-page codec encodes it; 0 if unknown."""
        ...
    def cold_page_index_location(self, layer_group_id: int) -> int:
        """Where the codec reads page-index pairs: 0 host memory, 1 device memory, -1 unknown."""
        ...
    def encode_cold_pages(
        self,
        layer_group_id: int,
        dst_base: int,
        page_indices: int,
        num_pages: int,
        cuda_stream: int,
    ) -> bool:
        """Encode hot pages with the cold-page codec into caller-owned memory.

        ``page_indices`` addresses ``num_pages`` int32 ``(dst, src)`` pairs in the memory
        ``cold_page_index_location`` names: ``src`` is a hot page slot, ``dst`` a slot at
        ``dst_base``, ``cold_page_bytes`` wide. Lock-free (takes no API lock and touches no cache
        level). Caller contract: serialize calls (codec is not reentrant), use only while the
        manager has no cold tier of its own and never after ``shutdown()``, keep device index
        arrays alive until ``cuda_stream`` completes, and pass only in-range indices (out-of-range
        indices are undefined behavior).
        """
        ...
    def decode_cold_pages(
        self,
        layer_group_id: int,
        src_base: int,
        page_indices: int,
        num_pages: int,
        cuda_stream: int,
    ) -> bool:
        """Decode pages at ``src_base`` (``src`` slots) into hot page slots (``dst``).

        Shares the same lock-free caller contract as ``encode_cold_pages``.
        """
        ...
    def clamp_max_seq_len_for_mem(self, batch_size: int, token_num_upper_bound: int) -> int: ...
    def adjust(self) -> None: ...
    @property
    def need_adjustment(self) -> bool: ...
    @property
    def commit_min_snapshot(self) -> bool: ...

def exact_div(x: int, y: int) -> int: ...
def typed_range(*args: int) -> range: ...
