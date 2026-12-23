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
import bisect
import contextlib
import hashlib
import inspect
import math
import os
import socket
import sys
import threading
import time
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field, replace
from enum import IntEnum
from functools import cached_property
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
    TypeVar,
    Union,
)

import numpy as np
import torch
import triton
import triton.language as tl
from strenum import StrEnum

from tensorrt_llm._torch import adp_groups
from tensorrt_llm._torch.disaggregation.pp_dflash_context import pp_dflash_context_enabled
from tensorrt_llm._torch.disaggregation.resource.page import MapperKind, RoleLayout
from tensorrt_llm._torch.distributed.communicator import Distributed, ReduceOp
from tensorrt_llm._torch.utils import helix_local_len, maybe_compile
from tensorrt_llm._utils import (
    TensorWrapper,
    binding_to_torch_dtype,
    convert_to_torch_tensor,
    get_size_in_bytes,
    is_device_integrated,
    mpi_rank,
    nvtx_range,
    prefer_pinned,
    str_dtype_to_torch,
)
from tensorrt_llm.bindings.internal.batch_manager import KvCacheIterationStats, KvCacheStats
from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
    IndexMapper,
    copy_batch_block_offsets_to_device,
)
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, KVEventsConfig
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_hash import get_effective_kv_cache_event_hash_algo
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    _KV_CACHE_ITERATION_STATS_DELTA_FIELDS,
    BAD_PAGE_INDEX,
    CACHE_LEVEL1,
    DEFAULT_BEAM_INDEX,
    GPU_LEVEL,
    AttentionLayerConfig,
    AttnLifeCycle,
    Batch,
    BatchDesc,
    BeamIndex,
    BufferConfig,
    CacheLevel,
    CacheTier,
    CacheTierConfig,
    CuError,
    DataRole,
    DiskCacheTierConfig,
    GpuCacheTierConfig,
    HostCacheTierConfig,
    KVCacheDesc,
    KVCacheEventManager,
    KVCacheIterationStatsDelta,
    LayerId,
    OutOfPagesError,
    PageIndexMode,
    PlannedDropHandle,
    PoolGroupPeakBlockStats,
    ReuseScope,
    SsmLayerConfig,
    SwaEndpointPriority,
    SwaScratchReuseConfig,
    TokenIdExt,
    _cpp_introspection,
    _introspection,
    _KVCache,
    exact_div,
    gen_multimodal_cache_key_tokens,
    typed_range,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import CorruptedError as KVCacheCorruptedError
from tensorrt_llm.runtime.kv_cache_manager_v2 import KVCacheManager as KVCacheManagerPy
from tensorrt_llm.runtime.kv_cache_manager_v2 import KVCacheManagerConfig as KVCacheManagerConfigPy
from tensorrt_llm.runtime.kv_cache_manager_v2 import LogicError as KVCacheLogicError
from tensorrt_llm.runtime.kv_cache_manager_v2 import OutOfMemoryError as KVCacheOutOfMemoryError
from tensorrt_llm.sampling_params import SamplingParams

from ...disaggregation.pp_context_server import pp_context_server_environ
from ...disaggregation.pp_dflash_context import PP_STAGE_KV_BALANCE_ENV, pp_stage_kv_balance_enabled
from ..config_utils import get_layer_attention_window, uses_vswa_kv_cache_layout
from ..connectors.kv_cache_connector import KvCacheConnectorManager
from ..disagg_gen_prefetch import resolve_disagg_gen_prefetch_requests
from ..kv_cache_events import StreamingKVCacheEventManager, validate_streaming_support
from ..kv_cache_stats import (
    KVCacheV2IterationStatsReport,
    KVCacheV2LifeCycleIterationStats,
    KVCacheV2PoolGroupIterationStats,
    KVCacheV2SsmLifeCycleIterationStats,
    KVCacheV2SsmSnapshotIterationStats,
)
from ..llm_request import (
    LlmRequest,
    LlmRequestState,
    get_draft_token_length,
    rewind_context_after_cache_drop,
)
from ..pp_stage_agree import (
    pp_adopt_leader_schedule_enabled,
    pp_swa_stage_keep_quota_enabled,
    reserved_depth,
)
from ..resource_manager import (
    BaseResourceManager,
    CacheTypeCpp,
    DataType,
    ModelConfigCpp,
    ModelConfigPython,
    _clamp_max_attention_window_vec,
    _populate_dummy_mrope_config,
    _project_max_attention_window_vec,
    get_pp_layers,
    request_context,
)
from ..scheduler import ScheduledRequests
from . import host_tier_memory, kvcm_call_timing, pp_stage_host_balance, remote_host_tier
from .disagg_gen_fit_gate import FIT_GATE_ENV as DISAGG_GEN_FIT_GATE_ENV
from .disagg_gen_fit_gate import DisaggGenFitGate
from .disagg_gen_fit_gate import parse_fit_gate as parse_disagg_gen_fit_gate
from .disagg_gen_fit_gate import reserve_of as disagg_gen_fit_gate_reserve
from .draft_context_window import HELD_KEYS_ENV as DRAFT_CONTEXT_HELD_KEYS_ENV
from .draft_context_window import (
    DraftContextWindowGuard,
    draft_context_held_keys_enabled,
    unvouched_import_blocks,
)
from .longchain_protect import ISL_ENV as LONGCHAIN_PROTECT_ISL_ENV
from .longchain_protect import LongChainProtector
from .longchain_protect import parse_config as parse_longchain_protect_config
from .subagent_idle_drop import IDLE_S_ENV as SUBAGENT_IDLE_DROP_S_ENV
from .subagent_idle_drop import SubagentIdleDropTracker
from .subagent_idle_drop import chain_key as subagent_idle_drop_chain_key
from .subagent_idle_drop import parse_max_refs as parse_subagent_idle_drop_max_refs
from .subagent_idle_drop import parse_triggers as parse_subagent_idle_drop_triggers
from .swa_stale_endpoint import KEEP_ENV as SWA_STALE_ENDPOINT_KEEP_ENV
from .swa_stale_endpoint import SwaStaleEndpointTracker
from .swa_stale_endpoint import parse_keep as parse_swa_stale_endpoint_keep
from .swa_stale_endpoint import parse_max_nodes as parse_swa_stale_endpoint_max_nodes
from .swa_stale_endpoint import scope_seed as swa_stale_endpoint_scope_seed

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
    from tensorrt_llm.llmapi.llm_args import DecodingBaseConfig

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
}

# Turns the Mooncake store tier on (store_tier.TIER_ENV). Read here so that the off path never
# imports the store module.
STORE_TIER_ENV = "TLLM_KV_STORE_TIER"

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


def _keeps_all_swa_stage_quota(
    pp_size: int, local_max_tokens: float, environ: Optional[Dict[str, str]] = None
) -> bool:
    """Whether this rank skips the cross-rank capacity clamp of its quota.

    Opt-in (``TLLM_PP_SWA_STAGE_KEEP_QUOTA=1``, implied by the PP leader-batch
    adoption knobs; ``pp_stage_agree.pp_swa_stage_keep_quota_enabled``): a
    pipeline stage whose own layers are all sliding-window (infinite local
    token capacity) has no token capacity to sync. Converting another stage's
    token capacity back to a quota yields just its fixed cost, sized for
    max_batch_size resident windows and one chunk, while pipeline parallelism
    keeps up to pp_size micro-batches of requests resident, so the clamp
    starves the stage and its scheduler pass refuses admissions the first stage
    made. With the knob such a stage keeps its quota, as every rank does when
    all ranks are sliding-window. Unset, it is clamped.
    """
    return math.isinf(local_max_tokens) and pp_swa_stage_keep_quota_enabled(pp_size, environ)


def _pp_follower_keeps_device_quota(
    pp_size: int, pp_rank: int, environ: Optional[Dict[str, str]] = None
) -> bool:
    """Whether this pipeline stage keeps a device quota above the synced token capacity.

    Opt-in (``TRTLLM_PP_STAGE_KV_BALANCE=1``, default off). The cross-rank
    clamp converts the smallest stage's token capacity back to a quota on every
    rank so that every stage's scheduler pass admits the same batch. Once the
    non-first stages run the first stage's batch
    (``pp_stage_agree.pp_adopt_leader_schedule_enabled``), only the first stage
    decides what runs; a later stage whose pool holds more tokens than the first
    stage's never refuses what the first stage admitted, and its surplus pages
    keep reusable blocks on the device instead of on the host. The first stage
    is still clamped, so it never admits more than the smallest stage can hold.
    Requested without the adoption, the clamp stays on every rank.
    """
    environ = os.environ if environ is None else environ
    if not pp_stage_kv_balance_enabled(environ):
        return False
    if pp_size <= 1 or pp_rank == 0:
        return False
    if not pp_adopt_leader_schedule_enabled(pp_size, environ):
        logger.warning(
            f"{PP_STAGE_KV_BALANCE_ENV}=1 keeps no device quota: the non-first pipeline "
            "stages must run the first stage's batch (TLLM_PP_ADOPT_LEADER_SCHEDULE=1 or "
            "TLLM_PP_STAGE_AGREE=1)"
        )
        return False
    return True


def _pp_stage_device_quota(
    quota: int,
    synced_quota: int,
    pp_size: int,
    pp_rank: int,
    environ: Optional[Dict[str, str]] = None,
) -> int:
    """This rank's device quota after the cross-rank token-capacity sync.

    ``synced_quota`` is the smallest stage's token capacity converted back to a
    quota on this rank. The quota never grows. It is lowered to ``synced_quota``
    unless this stage keeps its own (``_pp_follower_keeps_device_quota``).
    """
    if synced_quota < quota and _pp_follower_keeps_device_quota(pp_size, pp_rank, environ):
        return quota
    return min(quota, synced_quota)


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
    kernel, so it is filled through a same-size ``uint8`` view with the value's
    own FP8 bit pattern (0 -> 0x00, NaN -> 0x7F). Any other dtype whose
    ``index_fill_`` raises ``NotImplementedError`` is skipped and the caller told so.

    One ``index_fill_`` per layer rather than one per page: a 4k-token prompt
    is 128 pages on each of ~60 layers, and a fill per page there costs more in
    launch overhead than the writes themselves.
    """
    if not pages:
        return True
    index = torch.as_tensor(list(pages), dtype=torch.long, device=buffer.device)
    try:
        if buffer.dtype.is_floating_point and buffer.element_size() == 1:
            bits = int(
                torch.tensor([value], dtype=torch.float32).to(buffer.dtype).view(torch.uint8)[0]
            )
            buffer.view(torch.uint8).index_fill_(0, index, bits)
        elif buffer.dtype.is_floating_point:
            buffer.index_fill_(0, index, value)
        else:
            buffer.index_fill_(0, index, 0 if value == 0.0 else 0x7F)
    except NotImplementedError:
        return False
    return True


def _mask_stale_ordinals(indices: List[int], stale_start: int, stale_end: int) -> None:
    """Mask ``range(stale_start, min(stale_end, len(indices)))`` to ``BAD_PAGE_INDEX`` in place.

    One slice assignment instead of one store per ordinal: a long sliding-window
    request has thousands of stale ordinals, and this runs for every scheduled
    request on every pass a KV connector is attached. The result is the loop's,
    element for element. A negative ``stale_start`` (which the loop would read as
    counting from the end) keeps the loop, so even that edge is unchanged.
    """
    stop = min(stale_end, len(indices))
    if 0 <= stale_start < stop:
        indices[stale_start:stop] = [BAD_PAGE_INDEX] * (stop - stale_start)
    elif stale_start < 0:
        for ordinal in range(stale_start, stop):
            indices[ordinal] = BAD_PAGE_INDEX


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
    # No reuse_policy field: this branch's KV bindings predate main's per-layer
    # AttentionReusePolicy (#19727), so every layer has the default (REQUIRED) reuse.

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


#: ``BufferConfig`` coalescing groups of explicit layer specs. Buffers of one life cycle
#: coalesce into one pool when their group and size match; group 0 is every buffer not
#: named here.
NVFP4_DATA_COALESCING_GROUP = 1
NVFP4_SCALE_COALESCING_GROUP = 2
#: A drafter's FP8 layers in the target's manager. Their buffers can be exactly the size of
#: the target's FP8 buffers; in one pool, a transfer view would mix the two KV-head counts.
FP8_DRAFT_COALESCING_GROUP = 3


def _layer_buffer_coalescing_group(layer: "KVCacheLayerSpec", role: DataRole) -> int:
    """The coalescing group of ``layer``'s ``role`` buffer.

    NVFP4 data and block scales keep their own groups. A draft-owned FP8 layer
    (``TRTLLM_DFLASH_FP8_DRAFT_KV``) gets the draft group, so its K/V stay in a
    pool of their own beside the target's, as BF16 draft layers do by size.
    """
    if layer.dtype == DataType.NVFP4:
        if role in (Role.KEY_BLOCK_SCALE, Role.VALUE_BLOCK_SCALE):
            return NVFP4_SCALE_COALESCING_GROUP
        return NVFP4_DATA_COALESCING_GROUP
    if layer.owner == KVCacheLayerOwner.DRAFT and layer.dtype == DataType.FP8:
        return FP8_DRAFT_COALESCING_GROUP
    return 0


def _coalescing_group_kwargs(group: int) -> dict[str, int]:
    """``BufferConfig`` kwargs for a buffer's coalescing group.

    Group 0 is the bindings' default (coalesce by size alone), so the field is
    passed only for a nonzero group: NVFP4 layers and draft-owned FP8 layers
    (``_layer_buffer_coalescing_group``). Bindings without
    ``BufferConfig.coalescing_group`` cannot build those layouts and raise.
    """
    if group == 0:
        return {}
    if not hasattr(BufferConfig, "coalescing_group"):
        raise NotImplementedError(
            f"KV coalescing group {group} (NVFP4 or FP8 draft KV layers) needs "
            "BufferConfig.coalescing_group, which these KV cache bindings do not have"
        )
    return {"coalescing_group": group}


class _SwaBranchCell:
    """Branch point of one request, set after its reuse match (see _SwaEndpointRetirer)."""

    __slots__ = ("point",)

    def __init__(self) -> None:
        self.point: Optional[int] = None


#: Opt-in (default off), bitwise: the SWA endpoint page priority (`_swa_endpoint_priority`) evaluated by the bindings'
#: native `SwaEndpointPriority` instead of a Python closure the C++ manager calls, with the GIL, for every new page.
#: Same formula and the same fork / branch / session-lease cells, so the same priority for every page.
NATIVE_SWA_PRIORITY_ENV = "TRTLLM_KV_NATIVE_SWA_PRIORITY"
#: Opt-in (default off), diagnostic: count the Python priority callbacks and time their bodies, and print a
#: `KVCM2_PRIO` line every 30 s per process (with the caches created on either path).
PRIO_CB_STATS_ENV = "TRTLLM_KV_PRIO_CB_STATS"
PRIO_STATS_PERIOD_S = 30.0


def _native_swa_priority_class():
    """The bindings' `SwaEndpointPriority`, or None when these bindings predate it."""
    from tensorrt_llm.bindings.internal.batch_manager import kv_cache_manager_v2 as _kvcm2_cpp

    return getattr(_kvcm2_cpp, "SwaEndpointPriority", None)


class _NativeForkCell(list):
    """`fork_point` for the native policy: `cell[0] = depth` also sets the native object's fork point."""

    def __init__(self, native) -> None:
        super().__init__([0])
        self._native = native

    def __setitem__(self, index, value) -> None:
        super().__setitem__(index, value)
        if index == 0:
            self._native.fork_point = int(value)


class _NativeBranchCell(_SwaBranchCell):
    """`branch` for the native policy: setting `point` also sets the native object's branch point."""

    __slots__ = ("_native",)

    def __init__(self, native) -> None:
        object.__setattr__(self, "_native", native)
        super().__init__()

    def __setattr__(self, name, value) -> None:
        object.__setattr__(self, name, value)
        if name == "point":
            self._native.branch_point = -1 if value is None else int(value)  # -1 = None


class _PrioStats:
    """`PRIO_CB_STATS_ENV` / `NATIVE_SWA_PRIORITY_ENV`: per-process counters and their 30-s line."""

    def __init__(self) -> None:
        self.calls = 0
        self.body_ns = 0
        self.caches_python = 0
        self.caches_native = 0
        self.window_start = time.monotonic()
        self.started = False
        self.native_logged = False

    def counted(self, fn):
        perf = time.perf_counter_ns

        def counted_priority(ordinal: int, life_cycle: object) -> int:
            t0 = perf()
            try:
                return fn(ordinal, life_cycle)
            finally:
                self.calls += 1
                self.body_ns += perf() - t0

        return counted_priority

    def summary(self, tag: str) -> str:
        window = time.monotonic() - self.window_start
        line = (
            f"KVCM2_PRIO {tag} window_s={window:.1f} calls={self.calls} body_ms={self.body_ns / 1e6:.2f} "
            f"caches_python={self.caches_python} caches_native={self.caches_native}"
        )
        self.calls = self.body_ns = self.caches_python = self.caches_native = 0
        self.window_start = time.monotonic()
        return line

    def start(self, tag: str) -> None:
        if self.started:
            return
        self.started = True

        def report() -> None:
            while True:
                time.sleep(PRIO_STATS_PERIOD_S)
                logger.info(self.summary(tag))

        import threading

        threading.Thread(target=report, name="kvcm2-prio-stats", daemon=True).start()


_PRIO_STATS = _PrioStats()

#: Opt-in (default 0), exact: the KV connector's per-step page report reads each request's published page rows
#: (`get_base_page_indices`, a zero-copy view) instead of building its whole page table in Python every step.
#: 1: `get_page_indices_by_layer_group` (masked) is answered from the rows, and the connector asks only for the
#: blocks it has not reported yet (`get_page_indices_by_layer_group_from`); a group whose rows publish no slot at a
#: live ordinal is answered from the full query. 2: verify -- answer from the rows and from the full query, count
#: differences, return the full query's answer. A KV_PAGE_DELTA line (first call, every PAGE_DELTA_REPORT_EVERY
#: calls, every mismatch) counts calls, groups, fallbacks and mismatches per process.
PAGE_DELTA_ENV = "TRTLLM_KV_CONNECTOR_PAGE_DELTA"
_PAGE_DELTA_MODE = int(os.environ.get(PAGE_DELTA_ENV, "0") or "0")
PAGE_DELTA_REPORT_EVERY = 2000
_PAGE_DELTA_COUNTS = [0, 0, 0, 0]  # calls, groups, fallbacks, mismatches


def _full_page_table(manager, kv_cache, mask_stale: bool = True) -> List[List[int]]:
    """The page table of ``kv_cache`` per layer group from the full query, the stale range masked when ``mask_stale``
    (see `KVCacheManagerV2.get_page_indices_by_layer_group_for_id`). Needs only ``manager.impl.layer_grouping`` and,
    when masking, ``manager._stale_block_range``."""
    history_length = kv_cache.history_length
    by_group: List[List[int]] = []
    for layer_group_id in range(len(manager.impl.layer_grouping)):
        indices = list(kv_cache.get_aggregated_page_indices(layer_group_id, valid_only=False))
        if mask_stale:
            stale_start, stale_end = manager._stale_block_range(layer_group_id, history_length)
            _mask_stale_ordinals(indices, stale_start, stale_end)
        by_group.append(indices)
    return by_group


def _start(starts: Sequence[int], layer_group_id: int) -> int:
    """The first unreported ordinal of a layer group: ``starts[layer_group_id]``, 0 past the end of ``starts``."""
    return int(starts[layer_group_id]) if layer_group_id < len(starts) else 0


def _page_delta_count(groups: int, fallbacks: int, mismatches: int) -> None:
    counts = _PAGE_DELTA_COUNTS
    counts[0] += 1
    counts[1] += groups
    counts[2] += fallbacks
    counts[3] += mismatches
    if counts[0] == 1 or counts[0] % PAGE_DELTA_REPORT_EVERY == 0 or mismatches:
        line = (
            f"KV_PAGE_DELTA mode={_PAGE_DELTA_MODE} calls={counts[0]} groups={counts[1]} fallbacks={counts[2]} "
            f"mismatches={counts[3]} pid={os.getpid()}"
        )
        (logger.error if mismatches else logger.info)(line)


# isinstance() target for the C++ rule (an empty tuple matches nothing when the library predates it).
_SwaEndpointPriorityType = SwaEndpointPriority if SwaEndpointPriority is not None else ()


def _swa_endpoint_priority(
    prompt_length: int,
    tokens_per_block: int,
    rewind_tokens: int,
    fork_point: Optional[List[int]] = None,
    branch: Optional[_SwaBranchCell] = None,
) -> Callable[[int, object], int]:
    """Assign page priorities around a fixed reusable prompt endpoint.

    ``prompt_length`` excludes the final prompt token that is recomputed.
    The callback applies to newly created pages; reused pages keep their priority.
    Intermediate pages remain reusable until evicted. ``branch``, once its point
    is set, also gives endpoint priority to the window ending where the request
    left the reuse tree, so a sibling leaving at the same point reuses up to it.

    ``fork_point`` (opt-in, TRTLLM_KV_SWA_FORK_ANCHOR=1) is a one-element cell
    the caller fills right after the KV cache is created, before any page is
    allocated: the depth at which this prompt's raw token match against the
    radix tree ended although the match was pruned shorter (no sliding-window
    pages resident there). That depth is a divergence point another request
    already shares (e.g. sibling sub-agents of one parent). The window pages
    ending there get the endpoint priority too, so the next request that
    diverges at the same point finds them. Eviction order only: matching and
    the attention math are unchanged.
    """

    def priority(ordinal: int, life_cycle: object) -> int:
        if not isinstance(life_cycle, AttnLifeCycle) or life_cycle.window_size is None:
            return 35
        first_protected_token = max(0, prompt_length - rewind_tokens - life_cycle.window_size)
        block_start = ordinal * tokens_per_block
        block_end = block_start + tokens_per_block
        if ordinal < life_cycle.num_sink_blocks or (
            block_start < prompt_length and block_end > first_protected_token
        ):
            return 70
        if fork_point is not None and fork_point[0] > 0:
            fork = fork_point[0]
            if block_start < fork and block_end > max(
                0, fork - life_cycle.window_size - tokens_per_block
            ):
                return 70
        return 0

    if branch is None:
        return priority

    def priority_with_branch(ordinal: int, life_cycle: object) -> int:
        value = priority(ordinal, life_cycle)
        point = branch.point
        # 0: a sliding-window page outside the prompt endpoint's range.
        if value == 0 and point is not None:
            block_start = ordinal * tokens_per_block
            if (
                block_start < point
                and block_start + tokens_per_block > point - life_cycle.window_size
            ):
                return 70
        return value

    return priority_with_branch


def _swa_fork_anchor_enabled() -> bool:
    return os.environ.get("TRTLLM_KV_SWA_FORK_ANCHOR", "0") == "1"


def _swa_demote_anchors_enabled() -> bool:
    return os.environ.get("TRTLLM_KV_SWA_DEMOTE_ANCHORS", "0") == "1"


def _swa_demote_priority() -> int:
    """Eviction priority of a superseded sliding-window anchor page.

    Above the intermediate window pages (0) and below the endpoint windows (70)
    and the full-attention pages (35) of _swa_endpoint_priority.
    """
    prio = int(os.environ.get("TRTLLM_KV_SWA_DEMOTE_PRIORITY", "1"))
    if not 0 <= prio < 35:
        raise ValueError(f"TRTLLM_KV_SWA_DEMOTE_PRIORITY must be in [0, 35), got {prio}")
    return prio


def _request_conversation_id(request: LlmRequest) -> Optional[str]:
    if request.is_dummy_request:
        return None
    conversation_params = request.py_conversation_params
    if conversation_params is None:
        return None
    conversation_id = conversation_params.conversation_id.strip()
    return conversation_id or None


@dataclass(slots=True)
class _ConversationState:
    current_request_id: Optional[int] = None
    planned_drop_handles: deque[PlannedDropHandle] = field(default_factory=deque)


class ConversationManager:
    """Track the current request and drop plan for each conversation."""

    def __init__(self, max_num_turns: int) -> None:
        self._max_num_turns = max_num_turns
        self._conversation_states: Dict[str, _ConversationState] = {}

    def save_drop_plan(self, request: LlmRequest, kv_cache: _KVCache) -> None:
        """Save a completed context's drop plan and apply the preceding plan on success."""
        request_id = request.py_request_id
        conversation_id = _request_conversation_id(request)
        if conversation_id is None:
            return

        state = self._conversation_states[conversation_id]
        if state.current_request_id != request_id:
            return

        drop_handle = kv_cache.plan_committed_block_drop()
        if drop_handle is None:
            logger.warning(
                f"Committed blocks for request {request_id} in conversation "
                f"{conversation_id} have been dropped."
            )
        else:
            state.planned_drop_handles.append(drop_handle)
            if len(state.planned_drop_handles) > self._max_num_turns:
                state.planned_drop_handles.popleft().drop()

        self.finish_request(request)

    def prepare_request(self, request: LlmRequest) -> None:
        """Register a context request unless its conversation has another active one."""
        conversation_id = _request_conversation_id(request)
        if conversation_id is None:
            return
        request_id = request.py_request_id
        state = self._conversation_states.setdefault(conversation_id, _ConversationState())
        current_request_id = state.current_request_id
        if current_request_id is not None and current_request_id != request_id:
            logger.warning(
                f"Conversation {conversation_id} already has current request "
                f"{current_request_id}. Request {request_id} will ignore "
                "conversation params."
            )
            return

        state.current_request_id = request_id

    def finish_request(self, request: LlmRequest) -> None:
        """Clear a request as active while preserving any saved drop plan."""
        conversation_id = _request_conversation_id(request)
        if conversation_id is None:
            return
        state = self._conversation_states.get(conversation_id)
        if state is None or state.current_request_id != request.py_request_id:
            return

        state.current_request_id = None
        if not state.planned_drop_handles:
            self._conversation_states.pop(conversation_id)

    def clear(self) -> None:
        """Clear state after reusable KV-cache blocks have been cleared."""
        self._conversation_states.clear()


# Session lease on a disaggregated context server. Off unless
# TRTLLM_KV_SESSION_LEASE=N (N > 0). After a context-only request's KV transfer completes, its cache stays
# ACTIVE (pages locked, no IndexMapper slot) under its conversation id, for at most N conversations per
# manager. The conversation's next turn takes the cache over when its prompt starts with the leased tokens:
# no radix walk, no per-page lock at admission and no per-page unlock at release; only the new tail is
# allocated and committed. Leases close oldest first above TRTLLM_KV_SESSION_LEASE_MAX_UTIL GPU pool
# utilization (default 0.8), and a failed allocation closes leases and retries, so a lease never refuses a
# request.
_SESSION_LEASE_ENV = "TRTLLM_KV_SESSION_LEASE"
_SESSION_LEASE_UTIL_ENV = "TRTLLM_KV_SESSION_LEASE_MAX_UTIL"
# Additions (default off):
# - TRTLLM_KV_SESSION_LEASE_CONNECTOR=1: allow the lease with a KV connector attached (the Mooncake store). The takeover
#   happens in prepare_context before the connector reservation, so the store is asked only for blocks past the leased
#   depth; a request the connector still held for its async saves (DISAGG_CONTEXT_TRANS_IN_PROGRESS when it is freed)
#   may be leased, since it is freed only after its saves landed. The adopted request carries
#   `py_lease_adopted_tokens` (the leased depth), which the Mooncake scheduler and workers read
#   (TRTLLM_KV_SESSION_LEASE_SKIP_STORE_LOOKUP).
# - TRTLLM_KV_SESSION_LEASE_AGG_SINGLE_TOKEN=1 (ctx ruler only): also lease an aggregated request that ends with its
#   prompt (max_new_tokens == 1); its cache holds exactly the prompt, as a context-only request's does.
_SESSION_LEASE_CONNECTOR_ENV = "TRTLLM_KV_SESSION_LEASE_CONNECTOR"
_SESSION_LEASE_AGG_SINGLE_ENV = "TRTLLM_KV_SESSION_LEASE_AGG_SINGLE_TOKEN"
# - TRTLLM_KV_SESSION_LEASE_GAP_LOG=1 (diagnostic): per conversation, the time from putting its lease to its next
#   admission, binned by what happened to the lease meanwhile (adopted / shed by the cap or the utilization guard /
#   closed by a divergence or a newer turn / mismatch at admission) plus admissions with no lease ever put (first). The
#   histogram is logged with the lease counters. Read-only: no lease decision depends on it.
_SESSION_LEASE_GAP_LOG_ENV = "TRTLLM_KV_SESSION_LEASE_GAP_LOG"
_GAP_EDGES_S = (1, 2, 5, 10, 20, 40, 80, 160)
# - TRTLLM_KV_SESSION_LEASE_GATE_WAITING_OFF=K_off (> 0; unset = no gate): load-adaptive lease. Once per scheduling step
#   the executor reports its active and waiting (active minus scheduled) request counts. After W consecutive steps with
#   waiting >= K_off (or, with an active ratio R > 0, active >= R * max_batch_size) the gate closes: no new lease is
#   put,
#   and existing leases close oldest first, at most M per step. After W consecutive steps with waiting <= K_on and
#   active below the ratio it opens again; steps in between hold the state. A lease that still exists is adopted
#   either way, and the utilization guard (TRTLLM_KV_SESSION_LEASE_MAX_UTIL) stays. The counts come from the scheduler,
#   which sees the same requests on every tensor-parallel rank, and the window is counted in steps, so every rank
#   (and the draft manager) takes the same decisions. Knobs: _GATE_WAITING_ON (K_on, default K_off // 2),
#   _GATE_WINDOW_STEPS (W, default 64), _GATE_SHED_PER_STEP (M, default 4), _GATE_ACTIVE_RATIO (R, default 0 = off).
_SESSION_LEASE_GATE_OFF_ENV = "TRTLLM_KV_SESSION_LEASE_GATE_WAITING_OFF"
_SESSION_LEASE_GATE_ON_ENV = "TRTLLM_KV_SESSION_LEASE_GATE_WAITING_ON"
_SESSION_LEASE_GATE_WINDOW_ENV = "TRTLLM_KV_SESSION_LEASE_GATE_WINDOW_STEPS"
_SESSION_LEASE_GATE_SHED_ENV = "TRTLLM_KV_SESSION_LEASE_GATE_SHED_PER_STEP"
_SESSION_LEASE_GATE_RATIO_ENV = "TRTLLM_KV_SESSION_LEASE_GATE_ACTIVE_RATIO"


class _LeaseLoadGate:
    """Step-counted hysteresis on the scheduler's waiting / active request counts (rank-symmetric inputs only)."""

    def __init__(self, waiting_off, waiting_on, window, shed_per_step, active_ratio):
        if waiting_off <= 0 or waiting_on < 0 or waiting_on >= waiting_off:
            raise ValueError(
                f"session lease gate: need 0 <= {_SESSION_LEASE_GATE_ON_ENV} ({waiting_on}) < "
                f"{_SESSION_LEASE_GATE_OFF_ENV} ({waiting_off})"
            )
        if window < 1 or shed_per_step < 1 or not 0.0 <= active_ratio <= 1.0:
            raise ValueError(
                f"session lease gate: need {_SESSION_LEASE_GATE_WINDOW_ENV} >= 1 ({window}), "
                f"{_SESSION_LEASE_GATE_SHED_ENV} >= 1 ({shed_per_step}), "
                f"0 <= {_SESSION_LEASE_GATE_RATIO_ENV} <= 1 ({active_ratio})"
            )
        self.waiting_off = waiting_off
        self.waiting_on = waiting_on
        self.window = window
        self.shed_per_step = shed_per_step
        self.active_ratio = active_ratio
        self.open = True
        self.steps = 0
        self.transitions = 0
        self._hot = 0  # consecutive steps over the close thresholds
        self._cold = 0  # consecutive steps under the open thresholds

    def step(self, active, waiting, max_requests) -> bool:
        """Account one scheduling step; return whether the gate changed state."""
        self.steps += 1
        busy = self.active_ratio > 0 and active >= self.active_ratio * max_requests
        if waiting >= self.waiting_off or busy:
            self._hot += 1
            self._cold = 0
        elif waiting <= self.waiting_on:
            self._cold += 1
            self._hot = 0
        else:
            self._hot = self._cold = 0
        if self.open and self._hot >= self.window:
            self.open = False
        elif not self.open and self._cold >= self.window:
            self.open = True
        else:
            return False
        self._hot = self._cold = 0
        self.transitions += 1
        return True

    def describe(self) -> str:
        return (
            f"gate {'open' if self.open else 'closed'} after {self.transitions} transitions in {self.steps} steps "
            f"(close at waiting >= {self.waiting_off}"
            + (f" or active >= {self.active_ratio} x max batch" if self.active_ratio > 0 else "")
            + f", open at waiting <= {self.waiting_on}, {self.window} steps, shed <= {self.shed_per_step}/step)"
        )


def _lease_gate_from_env() -> Optional[_LeaseLoadGate]:
    off = int(os.environ.get(_SESSION_LEASE_GATE_OFF_ENV, "0") or 0)
    if off <= 0:
        return None
    return _LeaseLoadGate(
        off,
        int(os.environ.get(_SESSION_LEASE_GATE_ON_ENV, str(off // 2))),
        int(os.environ.get(_SESSION_LEASE_GATE_WINDOW_ENV, "64")),
        int(os.environ.get(_SESSION_LEASE_GATE_SHED_ENV, "4")),
        float(os.environ.get(_SESSION_LEASE_GATE_RATIO_ENV, "0")),
    )


class _SessionLeases:
    """Leased context caches by conversation id, oldest first.

    Every decision depends only on rank-symmetric state (request tokens, conversation ids,
    pool utilization, call order), so all tensor-parallel ranks agree without a collective.
    """

    _MAX_TRACKED = 1 << 16

    def __init__(
        self,
        cap,
        max_util,
        utilization,
        close,
        tokens_per_block,
        role,
        connector=False,
        agg_single=False,
        gate=None,
    ):
        self.cap = cap
        self.gate = gate  # Optional[_LeaseLoadGate] (TRTLLM_KV_SESSION_LEASE_GATE_WAITING_OFF)
        self.connector = connector
        self.agg_single = agg_single
        lease_states = {LlmRequestState.DISAGG_CONTEXT_COMPLETE}
        if connector:
            lease_states.add(LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS)
        if agg_single:
            lease_states.add(LlmRequestState.GENERATION_COMPLETE)
        self._lease_states = frozenset(lease_states)
        self.max_util = max_util
        self._utilization = utilization  # () -> GPU utilization per pool group
        self._close = close  # (request_id, kv_cache) -> None
        self._tokens_per_block = tokens_per_block
        self.role = role
        # conversation id -> (request id, kv cache, leased prompt prefix, priority-callback cell,
        # reuse scope as (lora id, cache salt))
        self._leases = OrderedDict()
        self._seq = 0
        self._newest = {}  # conversation id -> admission number of its newest admitted request
        self._admitted = {}  # request id -> (conversation id, admission number)
        self.counters = dict.fromkeys(
            (
                "admitted",
                "adopted",
                "no_lease",
                "mismatch",
                "mismatch_tail",
                "leased",
                "stale",
                "shed",
            ),
            0,
        )
        if gate is not None:
            self.counters.update(gated=0, gate_shed=0)
        # TRTLLM_KV_SESSION_LEASE_GAP_LOG: conversation id -> (time the lease was put, what ended it or "held").
        self._gap_log = os.environ.get(_SESSION_LEASE_GAP_LOG_ENV, "0") == "1"
        self._put_at: Dict[str, list] = {}
        self._gaps: Dict[str, List[int]] = {}
        self._gap_first = 0

    def _gap_note_end(self, key, how) -> None:
        mark = self._put_at.get(key)
        if mark is not None and mark[1] == "held":
            mark[1] = how

    def _gap_note_admit(self, key, matched) -> None:
        mark = self._put_at.pop(key, None)
        if mark is None:
            self._gap_first += 1
            return
        how = "adopted" if matched else ("mismatch" if mark[1] == "held" else mark[1])
        gap = time.monotonic() - mark[0]
        hist = self._gaps.setdefault(how, [0] * (len(_GAP_EDGES_S) + 1))
        hist[bisect.bisect_right(_GAP_EDGES_S, gap)] += 1

    def gap_summary(self) -> str:
        edges = ",".join(f"<{e}" for e in _GAP_EDGES_S) + f",>={_GAP_EDGES_S[-1]}"
        return (
            f"return gap s [{edges}]: "
            + "; ".join(f"{k} {v}" for k, v in sorted(self._gaps.items()))
            + f"; first (no lease ever put) {self._gap_first}"
        )

    def _matches(self, entry, req, tokens) -> bool:
        prefix = entry[2]
        # Same reuse scope as the radix match keys on, and at least one new token: the cursor
        # must stay below the prompt length.
        return (
            entry[4] == (req.lora_task_id, req.cache_salt)
            and len(prefix) < len(tokens)
            and np.array_equal(tokens[: len(prefix)], prefix)
        )

    def peek(self, req, tokens) -> Optional[int]:
        """Depth the next admission of *req* would take over, or None. No side effects."""
        entry = self._leases.get(_request_conversation_id(req))
        return len(entry[2]) if entry is not None and self._matches(entry, req, tokens) else None

    def admit(self, req, tokens):
        """Register a first-chunk admission of *req*; return the lease it takes over, or None."""
        self.shed()
        key = _request_conversation_id(req)
        # Context-only requests only: anything else keeps the unpatched commit path.
        if key is None or not self._eligible(req):
            return None
        if len(self._admitted) > self._MAX_TRACKED or len(self._newest) > self._MAX_TRACKED:
            self._admitted.clear()  # requests freed on paths that never release (bounded memory)
            self._newest.clear()
        self._seq += 1
        self._newest[key] = self._seq
        self._admitted[req.py_request_id] = (key, self._seq)
        self.counters["admitted"] += 1
        entry = self._leases.pop(key, None)
        if self._gap_log:
            self._gap_note_admit(key, entry is not None and self._matches(entry, req, tokens))
        if entry is None:
            self.counters["no_lease"] += 1
        elif self._matches(entry, req, tokens):
            self.counters["adopted"] += 1
        else:
            self.counters["mismatch"] += 1
            prefix = entry[2]
            n = min(len(prefix), len(tokens))
            diff = np.flatnonzero(np.asarray(tokens[:n]) != prefix[:n])
            if len(prefix) - (int(diff[0]) if diff.size else n) <= 64:
                self.counters["mismatch_tail"] += 1
            self._close(entry[0], entry[1])
            entry = None
        admitted, adopted = self.counters["admitted"], self.counters["adopted"]
        first_adoptions = entry is not None and adopted in (1, 10, 100)
        if admitted in (1, 100, 1000) or admitted % 5000 == 0 or first_adoptions:
            util = max(self._utilization(), default=0.0)
            c = self.counters
            logger.info(
                f"KVCacheManagerV2 session lease ({self.role}): adopted={c['adopted']} "
                f"admitted={c['admitted']} {c}; holding "
                f"{len(self._leases)} of cap {self.cap}; GPU pool utilization {util:.3f}"
                + (f"; {self.gap_summary()}" if self._gap_log else "")
                + (f"; {self.gate.describe()}" if self.gate is not None else "")
            )
        return entry

    def note_load(self, active, waiting, max_requests) -> None:
        """One scheduling step's active / waiting request counts (load-adaptive gate)."""
        gate = self.gate
        if gate.step(active, waiting, max_requests) and (
            gate.transitions <= 16 or gate.transitions % 64 == 0
        ):
            logger.info(
                f"KVCacheManagerV2 session lease ({self.role}): {gate.describe()}; waiting {waiting}, active "
                f"{active}; holding {len(self._leases)}; {self.counters}"
            )
        if not gate.open:
            for _ in range(gate.shed_per_step):
                if not self.close_oldest("gate_shed"):
                    break

    def _eligible(self, req) -> bool:
        """Context-only requests; with agg_single also aggregated requests that end with their prompt."""
        if req.is_context_only_request is True:
            return True
        return (
            self.agg_single
            and not getattr(req, "is_generation_only_request", False)
            and int(getattr(req, "max_new_tokens", 0) or 0) == 1
        )

    def registered(self, req) -> bool:
        return req.py_request_id in self._admitted

    def can_lease(self, req, kv_cache, num_committed_tokens) -> bool:
        """Whether finished request *req*'s cache may be leased; forgets its admission either way."""
        admitted = self._admitted.pop(req.py_request_id, None)
        if admitted is None:
            return False
        depth = req.prompt_len // self._tokens_per_block * self._tokens_per_block
        if (
            req.state not in self._lease_states
            or req.context_remaining_length != 0
            or req.multimodal_hashes is not None
            or not kv_cache.is_active
            or depth == 0
            or (num_committed_tokens is not None and num_committed_tokens != depth)
        ):
            return False
        if self._newest.get(admitted[0]) != admitted[1]:
            # A later turn of this conversation was admitted first; it holds the newer history.
            self.counters["stale"] += 1
            return False
        if self.gate is not None and not self.gate.open:
            self.counters["gated"] += 1
            return False
        return True

    def put(self, req, kv_cache, tokens, cell) -> None:
        """Lease *kv_cache* under *req*'s conversation id (after can_lease)."""
        # Whole blocks only: the partial last block stays uncommitted, so a next turn that differs
        # inside it (the chat template's generation prompt) still takes the cache over.
        depth = req.prompt_len // self._tokens_per_block * self._tokens_per_block
        key = _request_conversation_id(req)
        old = self._leases.pop(key, None)
        if old is not None:
            self._close(old[0], old[1])
        if self._gap_log:
            if len(self._put_at) > self._MAX_TRACKED:
                self._put_at.clear()
            self._put_at[key] = [time.monotonic(), "held"]
        self._leases[key] = (
            req.py_request_id,
            kv_cache,
            np.array(tokens[:depth], dtype=np.int32),
            cell,
            (req.lora_task_id, req.cache_salt),
        )
        self.counters["leased"] += 1
        self.shed()

    def close_oldest(self, why="shed") -> bool:
        if not self._leases:
            return False
        key, entry = self._leases.popitem(last=False)
        self._close(entry[0], entry[1])
        self.counters[why] += 1
        if self._gap_log:
            self._gap_note_end(key, why)
        return True

    def shed(self) -> None:
        while self._leases and (
            len(self._leases) > self.cap or max(self._utilization(), default=0.0) > self.max_util
        ):
            self.close_oldest()

    def close_all(self) -> None:
        while self._leases:
            _, entry = self._leases.popitem(last=False)
            self._close(entry[0], entry[1])
        self._newest.clear()
        self._admitted.clear()


#: TRTLLM_KV_CLOSE_ASYNC (default off). A finished request's cache release (KVCacheManagerV2.free_resources) costs
#: milliseconds of executor-thread CPU per completion on a context server, part of it the native KvCache.close()
#: (linear in the released pages), which the binding runs without the GIL.
#:   "1" = EXACT: free_resources hands the cache's stats discard and close() to one daemon thread (_AsyncCloser) and
#:       returns. Every other call into the manager (every method of this instance, installed as an instance-level
#:       barrier) first waits for the queued closes and then runs their Python follow-up (SWA-demote accounting, stats
#:       exclusion, IndexMapper slot) in finish order, so the pool, the radix tree and the slots change in exactly the
#:       synchronous order; only the executor's non-KV Python between a release and its next KV call (response
#:       handling, request fetch and broadcast) overlaps the close. A lease (TRTLLM_KV_SESSION_LEASE) or a deferred
#:       close (TRTLLM_KV_DEFER_CLOSE armed) takes the synchronous path after settling the queue.
#:   "2" = ORDER-ONLY sub-knob: "1" plus, with TRTLLM_KV_DEFER_CLOSE=1, flush_deferred_closes() (right after each
#:       forward launch) hands its closes to the same thread instead of closing inline, so they overlap the next
#:       non-KV stretch too; exact relative to DEFER_CLOSE, which itself is order-only.
#: Target-model managers only. Refused (stays off, logged) when caches may carry a Python priority callback (SWA
#: endpoint priority without TRTLLM_KV_NATIVE_SWA_PRIORITY=1): the closer must never need the GIL inside close().
#: The closer thread makes the constructing thread's CUDA device current before its first close (the native close
#: records the cache's release event on the cache's stream and needs that context).
#: Receipts: `KV_CLOSE_ASYNC on (...)` at construction, `KV_CLOSE_ASYNC ... submitted= ... hidden=` every 60 s.
CLOSE_ASYNC_ENV = "TRTLLM_KV_CLOSE_ASYNC"
CLOSE_ASYNC_REPORT_S = 60.0
#: Seconds a settle waits for the closer before it reports a stuck close and raises (a close takes milliseconds).
CLOSE_ASYNC_STUCK_S = 120.0
#: Methods that never settle: the release path itself (a release queues behind the previous ones; the closer keeps
#: their order) and the settle machinery.
_CLOSE_ASYNC_UNBARRIERED = frozenset(
    {"free_resources", "_free_cache_async", "_close_async_settle", "_close_kv_cache"}
)


class _AsyncCloser:
    """TRTLLM_KV_CLOSE_ASYNC: one daemon thread closing released caches in release (FIFO) order.

    ``submit`` never blocks. ``join`` (owner thread) waits for every submitted close and returns the closed items in
    release order for the owner's Python follow-up; a close that raised is re-raised there. ``wait_idle`` (any other
    thread) only waits. The thread runs nothing but the native calls, which release the GIL.
    """

    def __init__(self, tag: str, start: bool = True, device: Optional[int] = None):
        self.tag = tag
        # The CUDA device whose context the native close needs current on this thread (it records the cache's
        # release event on the cache's stream): the constructing (executor) thread's device.
        self.device = device
        self.owner: Optional[int] = None  # threading.get_ident() of the releasing (executor) thread
        self._cv = threading.Condition()
        self._queue: deque = deque()
        self._closed: list = []
        self._busy = 0
        self._error: Optional[BaseException] = None
        self._stop = False
        self._last_report = time.monotonic()
        self.stats = {
            "submitted": 0,
            "closed": 0,
            "joins": 0,
            "joins_waited": 0,
            "wait_s": 0.0,
            "close_s": 0.0,
            "max_queue": 0,
            "foreign_waits": 0,
        }
        self.waited_by: Dict[str, int] = {}
        self._thread = None
        if start:
            self._thread = threading.Thread(
                target=self._loop, name="trtllm-kv-close-async", daemon=True
            )
            self._thread.start()

    def pending(self) -> bool:
        return self._busy > 0 or bool(self._closed)

    def submit(self, request_id: int, kv_cache, follow: str, discard_stats: bool = True) -> None:
        """Queue one release; ``follow`` is the owner's IndexMapper step after the close: remove / early / done."""
        with self._cv:
            if self._stop:
                raise RuntimeError(f"{CLOSE_ASYNC_ENV}: submit after stop")
            self._queue.append((request_id, kv_cache, follow, discard_stats))
            self._busy += 1
            self.stats["submitted"] += 1
            if self._busy > self.stats["max_queue"]:
                self.stats["max_queue"] = self._busy
            self._cv.notify_all()

    def _close_item(self, kv_cache, discard_stats: bool) -> None:
        if discard_stats:
            kv_cache.discard_pending_stats()
        kv_cache.close()

    def run_one(self) -> bool:
        """Close the oldest queued cache (the thread's step; tests drive it directly). False when nothing is queued."""
        with self._cv:
            if not self._queue:
                return False
            item = self._queue[0]
        t0 = time.perf_counter()
        error = None
        try:
            self._close_item(item[1], item[3])
        except BaseException as exc:  # noqa: BLE001 - handed to the owner at its next settle
            error = exc
        dt = time.perf_counter() - t0
        with self._cv:
            self._queue.popleft()
            self._closed.append(item)
            self._busy -= 1
            self.stats["closed"] += 1
            self.stats["close_s"] += dt
            if error is not None and self._error is None:
                self._error = error
            self._cv.notify_all()
        return True

    def _loop(self) -> None:
        if self.device is not None:
            torch.cuda.set_device(self.device)
        while True:
            with self._cv:
                while not self._queue and not self._stop:
                    self._cv.wait()
                if not self._queue:
                    return
            self.run_one()
            now = time.monotonic()
            if now - self._last_report >= CLOSE_ASYNC_REPORT_S:
                self._last_report = now
                logger.info(self.summary())

    def _wait(self, who: str) -> None:
        # caller holds self._cv
        t0 = time.perf_counter()
        self.stats["joins_waited"] += 1
        self.waited_by[who] = self.waited_by.get(who, 0) + 1
        while self._busy:
            if not self._cv.wait(timeout=CLOSE_ASYNC_STUCK_S) and self._busy:
                raise RuntimeError(
                    f"{CLOSE_ASYNC_ENV}: {self._busy} queued close(s) not done after {CLOSE_ASYNC_STUCK_S:.0f} s "
                    f"(waiting in {who}); {self.summary()}"
                )
        self.stats["wait_s"] += time.perf_counter() - t0

    def join(self, who: str) -> list:
        """Owner thread: wait for every queued close; return the closed items (release order) for the follow-up."""
        with self._cv:
            self.stats["joins"] += 1
            if self._busy:
                self._wait(who)
            done, self._closed = self._closed, []
            error, self._error = self._error, None
        if error is not None:
            raise RuntimeError(
                f"{CLOSE_ASYNC_ENV}: a queued KvCache close failed: {error!r}"
            ) from error
        return done

    def wait_idle(self, who: str) -> None:
        """Any other thread: wait until no close is queued or running (the owner still runs the follow-up)."""
        with self._cv:
            if self._busy:
                self.stats["foreign_waits"] += 1
                self._wait(who)

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=30.0)
        logger.info(self.summary())

    def summary(self) -> str:
        st = self.stats
        close_ms = 1e3 * st["close_s"]
        wait_ms = 1e3 * st["wait_s"]
        hidden = 1.0 - wait_ms / close_ms if close_ms > 0 else 0.0
        top = sorted(self.waited_by.items(), key=lambda kv: -kv[1])[:4]
        return (
            f"KV_CLOSE_ASYNC {self.tag} submitted={st['submitted']} closed={st['closed']} "
            f"close_ms={close_ms:.1f} close_ms_mean={close_ms / max(1, st['closed']):.3f} joins={st['joins']} "
            f"joins_waited={st['joins_waited']} wait_ms={wait_ms:.1f} hidden={hidden:.3f} max_queue={st['max_queue']} "
            f"foreign_waits={st['foreign_waits']} waited_by={dict(top)}"
        )


def _close_async_python_callbacks(mgr) -> bool:
    """Whether this manager's caches can carry a Python priority callback (see _create_kv_cache)."""
    return (
        getattr(mgr, "_native_swa_priority", None) is None
        and int(getattr(mgr, "_swa_endpoint_rewind", 0) or 0) > 0
        and bool(getattr(mgr, "enable_block_reuse", False))
        and getattr(mgr, "block_reuse_policy", None) == BlockReusePolicy.ALL_REUSABLE
    )


#: Methods the instance barrier never wraps: the fence / settle machinery itself.
_KV_BARRIER_EXEMPT = frozenset({"kv_fence", "_close_async_settle"})


def _barrier_method(mgr, name: str):
    """Instance-level wrapper of method *name*: settle queued closes (TRTLLM_KV_CLOSE_ASYNC), then call the CLASS
    attribute (looked up per call, so later class-level patches such as the NVTX / MC_RANGE probes still apply)."""
    cls = type(mgr)

    def call(*args, **kwargs):
        closer = mgr._close_async
        if closer is not None and closer.pending():
            mgr._close_async_settle(name)
        return getattr(cls, name)(mgr, *args, **kwargs)

    call.__name__ = name
    call.__qualname__ = f"{cls.__name__}.{name}[kv_barrier]"
    return call


def _install_kv_barrier(mgr) -> int:
    """Wrap every plain method of the manager's class hierarchy on the instance (not properties, static or class
    methods, dunders, the fence machinery or the release path). Returns how many."""
    skip = set(_KV_BARRIER_EXEMPT) | _CLOSE_ASYNC_UNBARRIERED
    names = set()
    for klass in type(mgr).__mro__:
        if klass is object:
            continue
        for name, raw in vars(klass).items():
            if name in names or name.startswith("__") or name in skip:
                continue
            if not inspect.isfunction(
                raw
            ):  # staticmethod / classmethod / property / cached_property / data
                continue
            names.add(name)
    for name in names:
        setattr(mgr, name, _barrier_method(mgr, name))
    return len(names)


#: The TRTLLM_KV_CLOSE_ASYNC name of the barrier (tests, older call sites).
_install_close_barrier = _install_kv_barrier


def _close_async_for(mgr, rebalance: bool = False) -> Tuple[Optional[_AsyncCloser], int]:
    """TRTLLM_KV_CLOSE_ASYNC: (closer, mode) for this manager, or (None, 0) when off / refused (logged)."""
    raw = os.environ.get(CLOSE_ASYNC_ENV, "0").strip()
    if raw in ("", "0") or getattr(mgr, "is_draft", False):
        return None, 0
    if raw not in ("1", "2"):
        raise ValueError(f"{CLOSE_ASYNC_ENV} must be 0, 1 or 2 (got {raw!r})")
    mode = int(raw)
    tag = f"rank={mpi_rank()} pid={os.getpid()}"
    if rebalance or getattr(mgr, "is_linear_attention", False):
        logger.warning(
            f"{CLOSE_ASYNC_ENV}={raw} refused {tag}: KV pool rebalance / linear-attention stats read the "
            "native manager "
            "directly from the executor, outside the settle barrier; closes stay synchronous"
        )
        return None, 0
    if _close_async_python_callbacks(mgr):
        logger.warning(
            f"{CLOSE_ASYNC_ENV}={raw} refused {tag}: SWA endpoint priority without TRTLLM_KV_NATIVE_SWA_PRIORITY=1 "
            "puts a Python callback in the caches, and the closer must never need the GIL inside close(); "
            "closes stay synchronous"
        )
        return None, 0
    if mode == 2 and not getattr(mgr, "_defer_close_enabled", False):
        logger.warning(
            f"{CLOSE_ASYNC_ENV}=2 without TRTLLM_KV_DEFER_CLOSE=1 {tag}: no deferred closes, behaves as 1"
        )
    device = torch.cuda.current_device() if torch.cuda.is_available() else None
    return _AsyncCloser(tag, device=device), mode


def _session_leases_for(mgr) -> Optional[_SessionLeases]:
    """The manager's session leases, or None when off or unsupported (logged once)."""
    cap = int(os.environ.get(_SESSION_LEASE_ENV, "0") or 0)
    if cap <= 0:
        return None
    role = "draft" if mgr.is_draft else "target"
    checks = [
        ("not the base KV cache manager", type(mgr) is not KVCacheManagerV2),
        ("beam width above 1", mgr.max_beam_width != 1),
        (
            "a KV connector is attached",
            mgr.kv_connector_manager is not None
            and os.environ.get(_SESSION_LEASE_CONNECTOR_ENV, "0") != "1",
        ),
        ("Helix context parallelism", mgr._has_cp_helix),
    ]
    if mgr.is_draft:
        checks.append(("joint draft KV reuse", mgr._can_publish_block_reuse))
    else:
        checks += [
            ("block reuse is off", not mgr.enable_block_reuse or not mgr._can_publish_block_reuse),
            ("policy is not all_reusable", mgr.block_reuse_policy != BlockReusePolicy.ALL_REUSABLE),
            ("draft prompt lookahead", mgr.reuse_match_backoff != 0),
            ("context_recompute_tail is set", mgr._spec_recompute_tail != 0),
            (
                "SWA endpoint retire or fork anchor",
                mgr._swa_retirer is not None or mgr._swa_fork_anchor,
            ),
        ]
    off = [reason for reason, failed in checks if failed]
    if off:
        logger.warning(f"KVCacheManagerV2 session lease off ({role}): " + "; ".join(off))
        return None
    max_util = float(os.environ.get(_SESSION_LEASE_UTIL_ENV, "0.8"))
    logger.info(
        f"KVCacheManagerV2 session lease on ({role}): up to {cap} conversations; oldest closed above "
        f"GPU pool utilization {max_util}; KV connector {'yes' if mgr.kv_connector_manager is not None else 'no'}; "
        f"aggregated single-token requests {os.environ.get(_SESSION_LEASE_AGG_SINGLE_ENV, '0') == '1'}"
    )
    gate = _lease_gate_from_env()
    if gate is not None:
        logger.info(f"KVCacheManagerV2 session lease load gate on ({role}): {gate.describe()}")
    return _SessionLeases(
        cap,
        max_util,
        lambda: _introspection.storage_utilization(mgr.impl, GPU_LEVEL),
        mgr._close_leased_cache,
        mgr.tokens_per_block,
        role,
        connector=mgr.kv_connector_manager is not None,
        agg_single=os.environ.get(_SESSION_LEASE_AGG_SINGLE_ENV, "0") == "1",
        gate=gate,
    )


# Default 0 (off). N >= 1: under block_reuse_config.policy=all_reusable, keep each
# conversation's newest N sliding-window endpoints and free older ones as turns commit.
_SWA_ENDPOINT_RETIRE_ENV = "TRTLLM_KV_SWA_ENDPOINT_RETIRE"


def _swa_endpoint_retire_turns() -> int:
    """Endpoints kept per conversation under TRTLLM_KV_SWA_ENDPOINT_RETIRE; 0 is off."""
    turns = int(os.environ.get(_SWA_ENDPOINT_RETIRE_ENV, "").strip() or 0)
    if turns < 0:
        raise ValueError(f"{_SWA_ENDPOINT_RETIRE_ENV} must be 0 (off) or a turn count >= 1")
    return turns


@dataclass(slots=True)
class _SwaRetireState:
    current_request_id: Optional[int] = None
    # (committed endpoint, its drop plan), oldest first: the newest max_num_turns
    # are kept; older ones wait until retiring them is safe (_SwaEndpointRetirer).
    endpoint_plans: deque[Tuple[int, PlannedDropHandle]] = field(default_factory=deque)
    # Whether a turn of this conversation committed an endpoint.
    committed: bool = False
    last_request_id: Optional[int] = None


class _SwaEndpointRetirer(ConversationManager):
    """Retire superseded sliding-window endpoints while every prefix stays reusable.

    ``all_reusable`` commits every block, so shared prefixes (subagents, aux
    chains) stay reusable, but each turn leaves its endpoint pages at endpoint
    priority after the conversation moves on, where they compete with live
    endpoints. This keeps the newest ``max_num_turns`` endpoint plans per
    conversation (``per_conversation``'s drop plan: the windowed pages at the
    committed endpoint; full attention is never planned) and applies the oldest
    when a newer turn commits, so its unheld pages are freed at once.

    A superseded plan is applied only once it lies outside every kept endpoint's
    endpoint-priority range: the window plus ``swa_endpoint_rewind_tokens``
    before it, as ``_swa_endpoint_priority`` assigns. A next turn that resumes
    up to the rewind before an endpoint needs the window ending there, whose
    leading blocks precede that endpoint's own plan; while the endpoints are
    closer than the window plus the rewind, only the older plan covers those
    blocks, and applying it would free them at once. Until then the plan waits.

    Branch snapshots port Mamba's ``enable_branch_snapshot`` to SWA pools: a new
    conversation whose lookup leaves the radix tree mid-path records the point;
    the pages it creates in the window ending there get endpoint priority, and
    if its own endpoint plan overlaps that window the plan is kept apart and
    never retired by the conversation, so later siblings leaving the tree at
    the same point still reuse up to it. ``all_reusable`` already commits that
    window, so unlike Mamba no chunk boundary is needed there.

    Requests without a conversation id are left alone: they register no state,
    record no fork point and save no plan, so their pages keep the priorities
    they get with the retire off.
    """

    # Bounds for ids that never return (finished and recycled conversations);
    # an evicted entry's handles apply their plans when released.
    _MAX_CONVERSATIONS = 16384
    _MAX_BRANCH_PLANS = 4096
    # Waiting plans per conversation; past this the oldest is applied anyway.
    _MAX_WAITING_PLANS = 32
    _LOG_INTERVAL_S = 60.0

    def __init__(
        self,
        max_num_turns: int,
        windows: Sequence[int],
        tokens_per_block: int,
        rewind_tokens: int,
    ) -> None:
        super().__init__(max_num_turns)
        self._conversation_states: OrderedDict[str, _SwaRetireState] = OrderedDict()
        self._windows = sorted(set(windows))
        self._max_window = self._windows[-1]
        self._tokens_per_block = tokens_per_block
        self._rewind_tokens = rewind_tokens
        self._branch_points: Dict[int, int] = {}
        self._branch_plans: OrderedDict[int, PlannedDropHandle] = OrderedDict()
        self.counters: Dict[str, int] = defaultdict(int)
        self._next_log = time.monotonic() + self._LOG_INTERVAL_S

    def is_new_conversation(self, request: LlmRequest) -> bool:
        """Whether *request* may record a fork point as a new conversation.

        False for a turn whose conversation already committed an endpoint, and for a
        request without a conversation id.
        """
        conversation_id = _request_conversation_id(request)
        if conversation_id is None:
            return False
        state = self._conversation_states.get(conversation_id)
        return state is None or not state.committed

    def record_branch_point(self, request_id: int, point: int) -> None:
        self._branch_points[request_id] = point

    def prepare_request(self, request: LlmRequest) -> None:
        conversation_id = _request_conversation_id(request)
        if conversation_id is None:
            return
        if conversation_id in self._conversation_states:
            self._conversation_states.move_to_end(conversation_id)
        else:
            self._conversation_states[conversation_id] = _SwaRetireState()
            while len(self._conversation_states) > self._MAX_CONVERSATIONS:
                self._conversation_states.popitem(last=False)
                self.counters["conversations_evicted"] += 1
        super().prepare_request(request)

    def save_drop_plan(self, request: LlmRequest, kv_cache: _KVCache) -> None:
        request_id = request.py_request_id
        branch_point = self._branch_points.pop(request_id, None)
        conversation_id = _request_conversation_id(request)
        if conversation_id is None:
            return
        # get(): an overlapping same-id request can outlive its owner's state.
        state = self._conversation_states.get(conversation_id)
        if state is None or state.current_request_id != request_id:
            return
        try:
            drop_handle = kv_cache.plan_committed_block_drop()
        except RuntimeError as error:
            logger.warning(f"SWA endpoint retire: no drop plan for request {request_id}: {error}")
            drop_handle = None
        if drop_handle is None:
            self.counters["plans_missing"] += 1
        else:
            endpoint = kv_cache.num_committed_tokens
            state.committed = True
            self.counters["endpoints_planned"] += 1
            if (
                branch_point is not None
                and endpoint - branch_point < self._max_window + self._tokens_per_block
            ):
                self._branch_plans[request_id] = drop_handle
                self.counters["branch_plans_kept"] += 1
                while len(self._branch_plans) > self._MAX_BRANCH_PLANS:
                    self._branch_plans.popitem(last=False)[1].drop()
                    self.counters["branch_plans_retired"] += 1
            else:
                state.endpoint_plans.append((endpoint, drop_handle))
                # A recomputed (preempted) request commits again past its prompt;
                # its prompt endpoint may still be what the next turn matches, so
                # both retire at the next turn.
                if state.last_request_id != request_id:
                    self._retire_superseded(state)
                state.last_request_id = request_id
        self._release(conversation_id, state)
        self._maybe_log()

    def _block_span(self, first_token: int, endpoint: int) -> Tuple[int, int]:
        """[begin, end) of the blocks holding tokens first_token..endpoint."""
        block = self._tokens_per_block
        return max(0, first_token) // block, -(-endpoint // block)

    def _may_retire(self, endpoint: int, kept: Sequence[int]) -> bool:
        """True when the plan at ``endpoint`` reaches no kept endpoint's protected blocks.

        Per window, plan_committed_block_drop plans the live window ending at the
        endpoint (at least as wide), and _swa_endpoint_priority protects the
        window plus the rewind before each kept endpoint, since a next turn may
        resume anywhere in that rewind.
        """
        for window in self._windows:
            plan_begin, plan_end = self._block_span(endpoint + 1 - window, endpoint)
            for kept_endpoint in kept:
                begin, end = self._block_span(
                    kept_endpoint - self._rewind_tokens - window, kept_endpoint
                )
                if plan_begin < end and begin < plan_end:
                    return False
        return True

    def _retire_superseded(self, state: _SwaRetireState) -> None:
        """Apply the plans older than the newest max_num_turns that are safe to apply."""
        num_superseded = len(state.endpoint_plans) - self._max_num_turns
        if num_superseded <= 0:
            return
        superseded = [state.endpoint_plans.popleft() for _ in range(num_superseded)]
        kept = [endpoint for endpoint, _ in state.endpoint_plans]
        waiting = deque()
        for endpoint, handle in superseded:
            if self._may_retire(endpoint, kept):
                handle.drop()
                self.counters["endpoints_retired"] += 1
            else:
                waiting.append((endpoint, handle))
        while len(waiting) > self._MAX_WAITING_PLANS:
            waiting.popleft()[1].drop()
            self.counters["endpoints_retired_forced"] += 1
        waiting.extend(state.endpoint_plans)
        state.endpoint_plans = waiting

    def finish_request(self, request: LlmRequest) -> None:
        self._branch_points.pop(request.py_request_id, None)
        conversation_id = _request_conversation_id(request)
        if conversation_id is None:
            return
        state = self._conversation_states.get(conversation_id)
        if state is None or state.current_request_id != request.py_request_id:
            return
        self._release(conversation_id, state)

    def _release(self, conversation_id: str, state: _SwaRetireState) -> None:
        state.current_request_id = None
        # A conversation that committed stays known (bounded above), so its next
        # turn is a continuation rather than a branch.
        if not state.endpoint_plans and not state.committed:
            self._conversation_states.pop(conversation_id)

    def clear(self) -> None:
        self._branch_points.clear()
        self._branch_plans.clear()
        super().clear()

    def format_counters(self) -> str:
        counters = dict(sorted(self.counters.items()))
        plans = sum(len(state.endpoint_plans) for state in self._conversation_states.values())
        waiting = sum(
            max(0, len(state.endpoint_plans) - self._max_num_turns)
            for state in self._conversation_states.values()
        )
        return (
            f"conversations={len(self._conversation_states)} "
            f"branch_plans={len(self._branch_plans)} "
            f"endpoint_plans={plans} endpoints_waiting={waiting} "
            + " ".join(f"{name}={value}" for name, value in counters.items())
        )

    def _maybe_log(self) -> None:
        now = time.monotonic()
        if now >= self._next_log:
            self._next_log = now + self._LOG_INTERVAL_S
            logger.info(f"KVCacheManagerV2 SWA endpoint retire: {self.format_counters()}")


def _estimate_full_attn_size_per_token(
    layer_sizes: Sequence[int], attention_windows: Sequence[Optional[int]]
) -> int:
    return sum(
        layer_size
        for layer_size, window_size in zip(layer_sizes, attention_windows)
        if window_size is None or window_size <= 0
    )


def _compute_auto_host_tier_quota(
    quota: int,
    local_ranks: int,
    mem_available: float,
    memlock_limit: float,
    shares_device_memory: bool = False,
) -> int:
    """Compute the auto-provisioned host cache tier quota for a single rank.

    The host tier backs the MAX_UTILIZATION scheduler's suspend/resume path,
    so it must be positive. It defaults to the device quota, capped by the
    per-node available-memory budget shared with co-located ranks and by the
    pinnable-memory (RLIMIT_MEMLOCK) limit.

    On an integrated GPU the device pool and the host tier are the same
    physical memory, so ``mem_available`` counts bytes the device quota is
    about to consume. Charging the device quota against the budget keeps the
    two tiers from double-counting; when nothing is left the tier is dropped
    rather than falling back to the device quota.

    Args:
        quota: Device (GPU) KV cache quota in bytes; must be positive.
        local_ranks: Number of ranks co-located on this physical node.
        mem_available: Available host memory in bytes, or ``float("inf")``
            if unknown.
        memlock_limit: RLIMIT_MEMLOCK soft limit in bytes, or
            ``float("inf")`` if unlimited or unknown.
        shares_device_memory: Whether host and device memory are one physical
            pool (integrated GPU). Charges ``quota`` against ``mem_available``
            and allows a zero result.

    Returns:
        Host cache tier quota in bytes. Positive, except on integrated GPUs
        with no headroom left, where 0 means "provision no host tier".
    """
    if shares_device_memory and mem_available != float("inf"):
        mem_available = max(0.0, mem_available - quota)
    candidates = [quota]
    if mem_available != float("inf"):
        candidates.append(int(mem_available / local_ranks * 0.5))
    if memlock_limit != float("inf"):
        candidates.append(int(memlock_limit * 0.8))
    host_quota = min(candidates)
    if host_quota <= 0:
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
        logger.warning(
            f"KV cache manager v2 auto host tier sizing computed a "
            f"non-positive quota ({host_quota}); falling back to the "
            f"device quota {quota / (1 << 30):.2f}GiB"
        )
        host_quota = quota
    return host_quota


def _sync_host_tier_quota(host_quota: int, mapping: Mapping) -> int:
    """Reduce the auto-provisioned host cache tier quota to the fleet minimum.

    ``_compute_auto_host_tier_quota`` reads rank-local host state
    (``SC_AVPHYS_PAGES``, ``RLIMIT_MEMLOCK``), so co-scheduled ranks can arrive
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
    KEEP_HOST = 0
    USE_NO_HOST = 1
    ABORT = 2


def _sync_kv_cache_manager_init_status(
    local_status: _KVCacheManagerInitStatus, mapping: Mapping
) -> _KVCacheManagerInitStatus:
    """Return the most severe initialization status across all ranks."""
    if mapping.world_size > 1:
        local_status = _KVCacheManagerInitStatus(
            Distributed.get(mapping).allreduce(int(local_status), op=ReduceOp.MAX)
        )
    return local_status


_RemoteHostStepResult = TypeVar("_RemoteHostStepResult")


def _sync_remote_host_tier_step(
    step: Callable[[], _RemoteHostStepResult], requested: bool, mapping: Mapping, what: str
) -> Optional[_RemoteHostStepResult]:
    """Run an opt-in remote host tier step so that a failure on any rank raises on every rank.

    The lend and the import run before collectives every rank must reach (the host quota and init
    status allreduces). A failure raised on one rank only would leave the others blocked there until
    walltime, so the outcome is reduced first (MAX of a failure flag). When the tier is not
    requested (``requested`` False, the default) the step is not called, nothing is synchronized and
    None is returned, so the knob-off path reads nothing from ``mapping`` and runs no tier code. The
    steps (``maybe_lend``, ``build_remote_tier``) return None in exactly that case, since
    ``requested`` is False exactly when their knob parses to off.
    """
    if not requested:
        return None
    result: Optional[_RemoteHostStepResult] = None
    error: Optional[Exception] = None
    try:
        result = step()
    except Exception as exc:  # re-raised below, once every rank knows the outcome
        error = exc
    failed = int(error is not None)
    if mapping.world_size > 1:
        failed = int(Distributed.get(mapping).allreduce(failed, op=ReduceOp.MAX))
    if error is not None:
        raise error
    if failed:
        raise RuntimeError(f"{what} failed on another rank")
    return result


def _estimate_swa_cache_size(
    layer_sizes: Sequence[int],
    attention_windows: Sequence[Optional[int]],
    tokens_per_block: int,
    *,
    context: bool,
    scratch: bool,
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
            # Match AttnLifeCycle.get_stale_range(): the live interval contains
            # window_size + generation_capacity_headroom - 1 tokens. Across all
            # page offsets, that interval touches at most the count below.
            window_blocks = (
                math.ceil((window_size + generation_capacity_headroom - 2) / tokens_per_block) + 1
            )
            window_tokens = (sink_blocks + window_blocks) * tokens_per_block
            if not context:
                size_per_request += window_tokens * layer_size
            elif not scratch:
                size_per_token += layer_size
            else:
                scratch_key = (int(window_size), layer_size, sink_blocks)
                if scratch_key in scratch_keys:
                    size_per_request += window_tokens * layer_size
                else:
                    scratch_keys.add(scratch_key)
                    size_per_token += layer_size
    return size_per_token, size_per_request


def _get_shared_draft_block_width(spec_config, layer_specs, mapping=None) -> int:
    """Block width of the drafter whose layers share this manager, else 0.

    With ``pp_dflash_context_enabled`` a pipeline stage whose explicit layout
    holds no draft layer (they all sit on the last stage) charges the DFlash
    drafter's width too. Every stage then sizes a request's allocation and
    generation headroom alike, so an admission that the stages agree on is not
    refused by the last stage alone. Explicit layer specs come only from
    ``KvCacheCreator._build_unified_dflash_layer_specs``, i.e. a run whose
    target and draft layers share one manager.
    """
    from tensorrt_llm._torch.speculative import get_draft_block_width

    if layer_specs is not None and any(
        layer.owner is KVCacheLayerOwner.DRAFT for layer in layer_specs
    ):
        return get_draft_block_width(spec_config)
    if (
        layer_specs is not None
        and pp_dflash_context_enabled()
        and mapping is not None
        and mapping.pp_size > 1
        and spec_config is not None
        and spec_config.spec_dec_mode.is_dflash()
    ):
        return get_draft_block_width(spec_config)
    return 0


def _get_kv_alloc_extra_tokens(spec_config, layer_specs, mapping=None) -> int:
    """Tokens each request is allocated beyond its history, for spec decoding.

    ``get_num_extra_kv_tokens`` is the position-side count. When the drafter's
    layers share this manager, the drafter appends its whole block after the
    request's context, so that block must also fit in the allocation.
    """
    from tensorrt_llm._torch.speculative import get_num_extra_kv_tokens

    return max(
        get_num_extra_kv_tokens(spec_config),
        _get_shared_draft_block_width(spec_config, layer_specs, mapping),
    )


def _get_generation_kv_capacity(
    spec_config, *, is_draft: bool, layer_specs=None, mapping=None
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
        _get_kv_alloc_extra_tokens(spec_config, layer_specs, mapping)
        + spec_config.tokens_per_gen_step
        + dynamic_reserve
    )
    return reserve, headroom


def _estimate_cache_size_components(
    layer_sizes: Sequence[int],
    attention_windows: Sequence[int | None],
    tokens_per_block: int,
    *,
    scratch: bool,
    generation_capacity_headroom: int,
    layer_specs: Optional[Sequence[KVCacheLayerSpec]] = None,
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


def _gpu_piece_max_exponent() -> int:
    """Exponent of the largest GPU physical piece (2 MiB << exponent).

    Mirrors ``gpuPhysMemMaxExponent`` (storageManager.cpp):
    ``TLLM_KV_CACHE_MANAGER_V2_GPU_PIECE_MAX_MIB`` is a power of two from 2 to
    512 (MiB), default 32. Any other value is an error. The C++ side reads it
    once per process; set it before the process starts.
    """
    value = os.environ.get("TLLM_KV_CACHE_MANAGER_V2_GPU_PIECE_MAX_MIB", "")
    if value == "":
        return 4
    mib = int(value) if value.isascii() and value.isdigit() else 0
    if not (2 <= mib <= 512 and mib & (mib - 1) == 0):
        raise ValueError(
            "TLLM_KV_CACHE_MANAGER_V2_GPU_PIECE_MAX_MIB must be a power of two from 2 to 512, "
            f"got {value!r}"
        )
    return mib.bit_length() - 2


def _gpu_alloc_granularity(quota: int) -> int:
    """GPU pool allocation granularity for a given quota.

    Mirrors ``gpuPhysMemSize`` (storageManager.cpp): 2 MiB physical pieces,
    doubled as the quota grows past multiples of 1 GiB, up to the cap of
    ``_gpu_piece_max_exponent`` (32 MiB by default).
    """
    page = 2 << 20
    ratio = quota // (page * 512)
    exponent = 0 if ratio == 0 else min(_gpu_piece_max_exponent(), int(math.log2(ratio)))
    return page << exponent


def _get_static_cache_size_layer_components(
    model_config: ModelConfigPython,
    mapping: Mapping,
    num_layers: Optional[int] = None,
    *,
    max_seq_len: Optional[int] = None,
    kv_cache_config: Optional[KvCacheConfig] = None,
    is_external_draft: bool = False,
) -> tuple[List[int], List[Optional[int]]]:
    config = model_config.pretrained_config

    num_key_value_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
    if isinstance(num_key_value_heads, Iterable):
        num_key_value_heads = sum(num_key_value_heads) / len(num_key_value_heads)

    mla = hasattr(config, "kv_lora_rank") and config.kv_lora_rank is not None
    if mla:
        head_dim = config.kv_lora_rank + config.qk_rope_head_dim
        kv_factor = 1
    else:
        # Attention DP: every head, or the attention group's share (adp_groups; kv_head_tp_size).
        tp_size = adp_groups.attn_tp_size(mapping)
        head_dim = getattr(config, "head_dim", None)
        if not isinstance(head_dim, int):
            head_dim = config.hidden_size // config.num_attention_heads
        head_dim = head_dim * num_key_value_heads // tp_size
        kv_factor = 2

    cache_size_per_token = kv_factor * head_dim
    quant_config = model_config.quant_config
    if quant_config is not None and quant_config.quant_mode.has_fp8_kv_cache():
        layer_size = cache_size_per_token
    elif quant_config is not None and quant_config.quant_mode.has_fp4_kv_cache():
        layer_size = math.ceil(cache_size_per_token / 2) + math.ceil(cache_size_per_token / 16)
    else:
        assert quant_config is None or (not quant_config.quant_mode.has_kv_cache_quant()), (
            "Quantized kv cache is not expected"
        )
        layer_size = cache_size_per_token * 2

    if num_layers is None:
        total_attention_layers = model_config.get_num_attention_layers()
        local_layer_ids, _ = get_pp_layers(total_attention_layers, mapping)
    else:
        local_layer_ids = list(range(max(num_layers, 1)))
    num_attention_layers = len(local_layer_ids)
    layer_sizes = [layer_size] * num_attention_layers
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
        # Feed the coarse item property (content digest) and granular run
        # properties (item-local offset and span length) into the key
        # generator, so cache keys reflect the actual multimodal tokens being
        # rewritten.
        result[chunk_result_offset : chunk_result_offset + length] = (
            gen_multimodal_cache_key_tokens(
                vocab_size, digest, length, token_offset=item_token_offset
            )
        )

    return result


def _augment_tokens_with_contiguous_mm_metadata(
    vocab_size: int,
    result: list[TokenIdExt],
    multimodal_hashes: Sequence[Sequence[int]],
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
        )

    return result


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
):
    run_kv_cache_relocation = False
    for request in scheduled_batch.generation_requests:
        if request.state != LlmRequestState.GENERATION_COMPLETE:
            if (
                request.py_num_accepted_draft_tokens > 0
                and len(request.py_num_accepted_draft_tokens_indices) > 0
            ):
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
            int(cache_manager.head_dim * kv_cache_dtype_byte_size),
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
def _copy_swa_block_offsets_with_scratch_compiled(
    block_offsets: torch.Tensor,
    copy_idx: torch.Tensor,
    pool_ids: torch.Tensor,
    scales: torch.Tensor,
    layer_offsets: torch.Tensor,
    scratch_pages: torch.Tensor,
    block_positions: torch.Tensor,
    scratch_begs: torch.Tensor,
    scratch_ends: torch.Tensor,
    scratch_slots: torch.Tensor,
    num_contexts: torch.Tensor,
    output: torch.Tensor,
) -> None:
    base = block_offsets[pool_ids[:, :, None], copy_idx[None, None, :], 0, :]
    converted = torch.where(
        base == BAD_PAGE_INDEX,
        BAD_PAGE_INDEX,
        base * scales[:, :, None, None] + layer_offsets[:, :, None, None],
    )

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
    scratch_mask = scratch_mask_by_pool[pool_ids]
    converted = torch.where(scratch_mask, scratch_index, converted)

    output.copy_(converted.permute(0, 2, 1, 3))


@triton.jit(do_not_specialize=["num_seqs", "rows_width"])
def _convert_batch_block_offsets_kernel(
    rows_ptr,
    out_ptr,
    params_ptr,
    num_seqs,
    rows_width,
    out_pool_stride,
    num_blocks,
    BLOCK: tl.constexpr,
    BAD_PAGE: tl.constexpr,
):
    # grid = (num_op_pools, num_seqs, cdiv(num_blocks, BLOCK)): one column tile
    # of both lanes of one sequence's row in one attention-op table.
    op_pool = tl.program_id(0)
    seq = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    num_params = tl.num_programs(0) * 2
    for lane in tl.static_range(2):
        param = params_ptr + op_pool * 2 + lane
        pool = tl.load(param).to(tl.int64)
        scale = tl.load(param + num_params)
        offset = tl.load(param + 2 * num_params)
        # Columns past the snapshot's width are BAD_PAGE_INDEX, as in the host rows.
        src = rows_ptr + (pool * num_seqs + seq) * rows_width + cols
        base = tl.load(src, mask=cols < rows_width, other=BAD_PAGE)
        value = tl.where(base == BAD_PAGE, BAD_PAGE, base * scale + offset)
        dst = out_ptr + op_pool.to(tl.int64) * out_pool_stride + seq * 2 * num_blocks
        tl.store(dst + lane * num_blocks + cols, value, mask=cols < num_blocks)


def _convert_batch_block_offsets(
    rows: torch.Tensor, out: torch.Tensor, params: torch.Tensor, num_seqs: int
) -> None:
    """out[t, :num_seqs, lane] = rows[params[0, t, lane]] * params[1, t, lane] + params[2, t, lane].

    ``rows`` is [num_pools, num_seqs, width] base page indices; BAD_PAGE_INDEX is kept and
    written to the columns past ``width``.
    """
    num_blocks = out.shape[-1]
    assert rows.is_contiguous() and rows.shape[1] == num_seqs and rows.shape[2] <= num_blocks
    assert out.shape[2] == 2 and out[0].is_contiguous()
    assert params.shape == (3, out.shape[0], 2) and params.dtype == torch.int32
    assert params.is_contiguous()
    block = 1024
    grid = (out.shape[0], num_seqs, triton.cdiv(num_blocks, block))
    _convert_batch_block_offsets_kernel[grid](
        rows,
        out,
        params,
        num_seqs,
        rows.shape[2],
        out.stride(0),
        num_blocks,
        BLOCK=block,
        BAD_PAGE=BAD_PAGE_INDEX,
    )


class _AttentionOpPoolGroup(NamedTuple):
    """Layers sharing one attention-op page table (see _get_attention_op_pool_groups)."""

    pool_id: int  # life cycle whose base page indices fill the table
    base_address: int  # pool pointer: the first member's page in the physical pool
    scale: int  # pages per slot of the physical pool
    kv_offset: int  # V page - K page
    pool_mapping_offsets: Dict[int, int]  # local layer id -> kv_cache_pool_mapping offset


def _rewind_context_cursor(req: LlmRequest, reuse: int) -> None:
    """Pull a context cursor back to a shallower prefix. ``setPrepopulatedPromptLen``
    only moves forward, so leave the forward case to it -- it re-floors chunk size too.
    """
    if reuse < req.context_current_position:
        req.context_current_position = reuse


def _active_pages_by_cache_level(kv_cache) -> Optional[List[int]]:
    """A KV cache's active pages per cache level (GPU first), or None when the
    native introspection hook cannot report them."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import _introspection

    try:
        counts, _ = _introspection.active_page_stats(kv_cache)
    except (AttributeError, RuntimeError, TypeError):
        return None
    return counts


def _settle_context_cursor(req: LlmRequest, reuse: int, tokens_per_block: int) -> None:
    """Point a context cursor at a ``reuse``-token prefix, chunk included.

    The chunk is position-relative, so moving the position without it leaves the
    pair describing two different ranges -- a request re-entering after a
    narrowed chunk comes back with ``position + chunk`` short of ``prompt_len``,
    silently chunked. Spanning to the end is the right floor: the chunked
    scheduler overwrites it, and the non-chunked path wants exactly this value.
    """
    # ``reuse`` is ``num_committed_tokens``: the locally matched prefix alone. A
    # connector-served prefix is held -- pages, and the cache's ``history_length``
    # -- but never committed, because committing is for tokens this worker
    # computed. Settling a re-entering first chunk on the commit depth alone
    # therefore points it below KV the cache holds, and ``history_length`` cannot
    # be lowered to agree.
    reuse = max(reuse, req.py_connector_served_position)
    _rewind_context_cursor(req, reuse)
    req.set_prepopulated_prompt_len(reuse, tokens_per_block)
    req.context_chunk_size = req.context_remaining_length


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


def kv_head_tp_size(mapping) -> int:
    """How many ways a rank's KV heads are split: ``tp_size`` without attention DP, 1 under attention DP (every head),
    the attention group's size under attention-DP groups (``TRTLLM_ADPTP_ATTN_TP``). Same rule as the attention
    module (``Attention.__init__``) and the static size estimate (``_get_static_cache_size_layer_components``)."""
    return adp_groups.attn_tp_size(mapping)


def _kv_hooks():
    """The external KV pool hooks of this process (TRTLLM_KV_HOOKS, pyexecutor/kv_hooks.py), or None."""
    from .. import kv_hooks

    return kv_hooks.active()


class KVCacheManagerV2(BaseResourceManager):
    # Sparse managers attach a metadata batch during initialization.
    sparse_metadata_batch: Batch | None = None
    # Whether update_context_resources takes context_ends (TLLM_PP_STAGE_AGREE=1 stops each
    # stage's context commit at the chunk it handled). A subclass that overrides
    # update_context_resources without that argument sets this to False.
    _supports_pp_context_ends: bool = True
    # Connector side allocation stream (see `wait_allocation_fences`). Class-level empty defaults so managers
    # built without __init__ (test doubles) behave as without a connector; __init__ sets mutable ones.
    _allocation_stream = None
    _on_allocation_stream: "set[int] | frozenset[int]" = frozenset()
    _allocation_ready: "dict[int, torch.cuda.Event]" = {}
    # Stream for resumes made ahead of the step that reads them; see side_stream().
    _side_stream = None
    # Filled lazily by _cold_pool_group_membership(); the grouping is fixed after construction.
    # Declared on the class so it is present even when an instance is built without running __init__.
    _cold_pool_group_membership_cache: Optional[tuple[tuple[int, frozenset[int]], ...]] = None
    # Declared on the class for the same reason: prepare_context and the
    # connector-reservation cap read it on instances tests build without
    # running __init__. Zero disables the spec recompute tail.
    _spec_recompute_tail: int = 0
    # True on hybrid Mamba/GDN managers; __init__ then coerces a positive
    # recompute tail to a full re-prefill.
    _has_recurrent_state: bool = False
    # Block width of a drafter whose layers share this manager, else 0.
    _shared_draft_block_width: int = 0
    # Attention-op tables shared by layer groups instead of one per layer, else None.
    _attention_op_pool_groups: Optional[List["_AttentionOpPoolGroup"]] = None
    # Opt-in per-call block-offset snapshots (TLLM_KV_BLOCK_OFFSETS_SNAPSHOT=1),
    # see _copy_batch_block_offsets_snapshot. Declared on the class so instances
    # built without running __init__ keep the default (off) behavior.
    _snapshot_block_offsets: bool = False
    # Opt-in drop of stale SWA endpoint windows (TLLM_KV_SWA_STALE_ENDPOINT_KEEP); see
    # swa_stale_endpoint.py. Declared on the class so instances built without running
    # __init__ keep the default (off) behavior.
    _swa_stale_endpoints: Optional[SwaStaleEndpointTracker] = None
    # The draft rows a context server writes below each request's prompt end when its drafter
    # context is window-bounded (enable_draft_context_window); None writes every row. The
    # model engine hands it to the drafter context write through the speculative metadata.
    draft_context_keep_tokens: Optional[int] = None
    # The reuse guard of a window-bounded drafter context (draft_context_window.py), built with
    # draft_context_keep_tokens whenever block reuse is on. Declared on the class so instances
    # built without running __init__ keep the default (off) behavior.
    _draft_context_guard: Optional[DraftContextWindowGuard] = None
    # Opt-in (TLLM_KV_DRAFT_CONTEXT_HELD_KEYS=1, read with the guard): each request owns the
    # guard's prefix keys of its prompt (DraftContextWindowGuard owner), hashed once.
    _draft_context_held_keys: bool = False
    # Opt-in evict-first drop of idle child chains on a context worker
    # (TLLM_KV_SUBAGENT_IDLE_DROP_S); see subagent_idle_drop.py. Declared on the class so
    # instances built without running __init__ keep the default (off) behavior.
    _subagent_idle_drop: Optional[SubagentIdleDropTracker] = None
    # KV round trip (TRTLLM_KV_ROUND_TRIP=1): the runtime set by native/kv_round_trip/runtime.py, or None.
    _kv_round_trip = None
    # Opt-in protection of long idle chains on a context worker
    # (TLLM_KV_LONGCHAIN_PROTECT_ISL); see longchain_protect.py. Declared on the class so
    # instances built without running __init__ keep the default (off) behavior.
    _longchain_protect: Optional[LongChainProtector] = None
    # Opt-in Mooncake-backed last cache level (TLLM_KV_STORE_TIER); see store_tier.py. Declared on
    # the class so instances built without running __init__ keep the default (off) behavior.
    # store_level is the level index of the store tier when it is attached, else None.
    store_level: Optional[int] = None
    _store_tier: Optional[Any] = None
    _store_reserve_bytes: int = 0
    _store_label: str = ""
    # Opt-in size-aware FIFO fit gate for disagg generation-init admission
    # (TLLM_KV_DISAGG_GEN_FIT_GATE); see disagg_gen_fit_gate.py. Declared on the class so
    # instances built without running __init__ keep the default (off) behavior.
    _disagg_gen_fit_gate: Optional[DisaggGenFitGate] = None
    # Pool layout of ``pp_admission_snapshot`` (built at its first call).
    _pp_admission_layout: Optional[dict] = None
    # Opt-in per-stage counters of the context path (TRTLLM_PP_CTX_DIAG=1,
    # pp_ctx_diag.py), set by the executor; None counts nothing.
    ctx_diag = None
    # TLLM_KVCM_CALL_TIMING diagnostic; on the class so instances built without __init__ time nothing.
    _kvcm_timer: Optional["kvcm_call_timing.KvcmCallTimer"] = None

    @property
    def _kv_alloc_extra_tokens(self) -> int:
        """Tokens a request is allocated beyond its history for spec decoding.

        ``num_extra_kv_tokens`` is the position-side count; a shared drafter's
        block must also fit in the allocation.
        """
        return max(self.num_extra_kv_tokens, self._shared_draft_block_width)

    # Read by KvCacheCreator: a subclass that overrides the context
    # commit/history protocol opts out of generic reuse-match backoff.
    _supports_reuse_match_backoff = True
    # Deferred close (opt-in, TRTLLM_KV_DEFER_CLOSE=1): see arm_deferred_close().
    # Declared on the class so free_resources and shutdown also work on
    # instances built without running __init__.
    _defer_close_enabled: bool = False
    _defer_close_armed: bool = False
    _defer_close_scope: bool = False
    _deferred_closes: Tuple[Tuple[int, _KVCache], ...] = ()
    # TRTLLM_KV_CLOSE_ASYNC (see _AsyncCloser), set at the end of __init__.
    _close_async: Optional[_AsyncCloser] = None
    _close_async_mode: int = 0
    # Under TRTLLM_KV_SWA_ENDPOINT_RETIRE: the conversation manager, which also
    # takes SWA branch snapshots (see _SwaEndpointRetirer).
    _swa_retirer: Optional["_SwaEndpointRetirer"] = None
    _swa_pending_branch: Optional[Tuple[int, _SwaBranchCell]] = None
    # Session leases (TRTLLM_KV_SESSION_LEASE), set at the end of __init__, and the
    # SWA endpoint-priority cell of each lease-eligible cache (request id -> [callback]).
    _session_leases: Optional[_SessionLeases] = None

    @cached_property
    def _step_draft_lens(self) -> dict[int, deque[int]]:
        # Draft width of every generation step grown but not yet passed to
        # update_resources, oldest first. The overlap loop schedules step N+1
        # (overwriting _allocated_draft_lens) before it updates step N, so
        # update_resources reclaims each step's slots from this queue instead.
        # A cached property so it exists without running __init__.
        return {}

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
        num_reserved_index_slots: int = 1,
        disable_overlap_scheduler: bool = False,
        kv_events_config: Optional[KVEventsConfig] = None,
        is_estimating_kv_cache: bool = False,
        cold_page_codec_provider: Optional[object] = None,
        joint_kv_cache_reuse: bool = False,
        max_cuda_graph_batch_size: Optional[int] = None,
        layer_specs: Optional[Sequence[KVCacheLayerSpec]] = None,
        **kwargs,
    ) -> None:
        self.mapping = mapping
        self.dtype = dtype
        self._declared_target_layer_count = num_layers
        self.layer_specs = tuple(layer_specs) if layer_specs is not None else None
        self._validate_speculative_config(spec_config)
        self.is_disagg = is_disagg
        self.kv_connector_manager = kv_connector_manager
        # Filled on first use; the layer grouping does not change after init.
        self._connector_life_cycle_by_group: Optional[List[AttnLifeCycle]] = None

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
        self._legacy_draft_layer_ids = {
            global_layer_id
            for global_layer_id in self.pp_layers
            if is_draft
            or (
                spec_config is not None
                and layer_mask is None
                and global_layer_id >= self._declared_target_layer_count
            )
        }
        if self.layer_specs is not None:
            if is_draft and any(
                layer.owner is not KVCacheLayerOwner.DRAFT for layer in self.layer_specs
            ):
                raise ValueError("a draft mirror manager cannot own target cache layers")

        # Retained so consumers (e.g. CUDAGraphRunner.preallocate_padding_dummies)
        # can distinguish the throwaway estimation-phase managers from the
        # final ones: the estimation cache is sized with no headroom for
        # retained dummy requests.
        self.is_estimating_kv_cache = is_estimating_kv_cache
        # Opt-in (TLLM_KV_REMOTE_HOST_LEND_GIB): lend host memory of this rank to the context worker
        # with the same local rank, once per process, before the cache is sized.
        # A failure on one rank raises on every rank of this worker.
        _sync_remote_host_tier_step(
            lambda: remote_host_tier.maybe_lend(
                local_rank=mapping.local_rank,
                device_fn=torch.cuda.current_device,
                is_draft=is_draft,
                codec_configured=cold_page_codec_provider is not None,
                global_rank=mapping.rank,
            ),
            requested=remote_host_tier.lend_requested(),
            mapping=mapping,
            what="Lending host memory for the remote host KV tier",
        )

        # Set True by a compression manager; generation-step resize then leaves history untouched.
        self.kv_compression_manages_history: bool = False
        self.enable_swa_scratch_reuse = (
            kv_cache_config.enable_swa_scratch_reuse
            and not self.is_draft
            and not (
                self.layer_specs is not None
                and any(layer.owner is KVCacheLayerOwner.DRAFT for layer in self.layer_specs)
            )
        )
        block_reuse_config = kv_cache_config.block_reuse_config
        self.block_reuse_policy = BlockReusePolicy(block_reuse_config.policy)
        self._swa_endpoint_rewind = block_reuse_config.swa_endpoint_rewind_tokens
        # Opt-in: protect the sliding-window pages at a detected divergence
        # point (see _swa_endpoint_priority). Eviction priority only.
        self._swa_fork_anchor = _swa_fork_anchor_enabled() and self._swa_endpoint_rewind > 0
        self._swa_fork_stats = [0, 0, 0]  # requests, fork anchors set, fork tokens
        # Opt-in (TLLM_PP_STAGE_AGREE_FORK_COHERENT=1, pp_fork_coherent.py): keep each
        # request's fork cell, so the first PP rank's fork point can be set on the
        # capped claims (eviction priority only). None (nothing kept) when off.
        self._pp_fork_cells = None
        if self._swa_fork_anchor and not is_draft:
            from ..pp_fork_coherent import fork_coherent_requested

            if fork_coherent_requested():
                self._pp_fork_cells = {}
        if self._swa_fork_anchor and not is_draft:
            logger.info(
                "KVCacheManagerV2: TRTLLM_KV_SWA_FORK_ANCHOR=1: sliding-window pages at a "
                "pruned prefix-match divergence point get the endpoint eviction priority"
            )
        # Opt-in: on close, demote the reused endpoint window a request extended
        # past (superseded anchor) to a low eviction priority, so old anchors are
        # evicted before the current ones. Eviction priority only.
        self._swa_demote_anchors = _swa_demote_anchors_enabled() and self._swa_endpoint_rewind > 0
        self._swa_demote_prio = _swa_demote_priority() if self._swa_demote_anchors else None
        self._swa_demote_stats = [0, 0, 0]  # closed caches, caches that demoted, demoted pages
        if self._swa_demote_anchors and not is_draft:
            logger.info(
                "KVCacheManagerV2: TRTLLM_KV_SWA_DEMOTE_ANCHORS=1: superseded sliding-window "
                f"endpoint pages are demoted to eviction priority {self._swa_demote_prio} on close"
            )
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
        if tail > 0 and self._has_recurrent_state:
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

        # Attention DP: every KV head, or the attention group's share under attention-DP groups (adp_groups). This
        # must equal the attention module's per-rank KV heads: num_kv_heads_per_layer shapes every paged view the
        # attention kernels read.
        tp_size = kv_head_tp_size(mapping)

        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.tokens_per_block = tokens_per_block
        # Helix super-block ledger: bookkeeping runs in GLOBAL tokens, one
        # ledger block = cp_size physical pages (one per rank), while
        # self.tokens_per_block stays the PHYSICAL kernel page size.
        self._has_cp_helix = mapping.has_cp_helix()
        self._helix_cp_rank = mapping.cp_rank if self._has_cp_helix else 0
        self._helix_cp_size = mapping.cp_size if self._has_cp_helix else 1
        self._ledger_tokens_per_block = tokens_per_block * self._helix_cp_size
        if self._has_cp_helix:
            if kv_cache_config.enable_block_reuse:
                raise ValueError(
                    "KVCacheManagerV2 does not support block reuse with "
                    "helix context parallelism: a ledger block's bytes span "
                    "all CP ranks, so publishing it requires a group-wide "
                    "protocol. Set kv_cache_config.enable_block_reuse=False."
                )
            if is_draft:
                raise ValueError(
                    "KVCacheManagerV2 does not support a draft cache "
                    "manager with helix context parallelism."
                )
            if mapping.enable_attention_dp:
                raise ValueError(
                    "KVCacheManagerV2 does not support attention-DP with "
                    "helix context parallelism: disagg transfer-completion "
                    "consensus is skipped under attention-DP, so the "
                    "scheduler's request view would not be rank-invariant "
                    "across the CP group."
                )
        self.max_seq_len = max_seq_len
        self.max_batch_size = max_batch_size
        self.max_cuda_graph_batch_size = max_cuda_graph_batch_size
        self.max_num_tokens = max_num_tokens
        self.kv_factor = 1 if kv_cache_type == CacheTypeCpp.SELFKONLY else 2
        from tensorrt_llm._torch.speculative import draft_prompt_lookahead, get_num_extra_kv_tokens

        self.num_extra_kv_tokens = get_num_extra_kv_tokens(spec_config)
        self._shared_draft_block_width = _get_shared_draft_block_width(
            spec_config, self.layer_specs, mapping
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
        # Unsupported adapters keep their main-like reuse endpoint.
        self.reuse_match_backoff = draft_prompt_lookahead(spec_config) or 0
        if not self._supports_reuse_match_backoff:
            self.reuse_match_backoff = 0
        # Mirror V1's KV reserve sizing (see V1 __init__ for rationale).
        self._kv_reserve_draft_tokens, self._generation_kv_capacity_headroom = (
            _get_generation_kv_capacity(
                spec_config, is_draft=self.is_draft, layer_specs=self.layer_specs, mapping=mapping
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
        self.sparse_metadata_batch: Batch | None = None
        logger.info(f"[KVCacheManager] execution_stream: {self._stream}")
        # Diagnostic (TLLM_KVCM_CALL_TIMING): wall / thread-CPU time of the C++ calls in the critical window.
        self._kvcm_timer = kvcm_call_timing.from_env(rank=getattr(mapping, "rank", None))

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

        # A D-token match backoff needs D more physical SWA history at the
        # committed endpoint so commit_min_snapshot still covers the rewind.
        if kv_cache_config.enable_block_reuse and self.reuse_match_backoff:
            self.max_attention_window_vec = _extend_swa_windows_for_reuse(
                self.max_attention_window_vec,
                self.reuse_match_backoff,
                max_seq_len,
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
                    block_size=self.tokens_per_block,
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
            assert len(num_kv_heads) == self.num_layers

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

        self.is_vswa = uses_vswa_kv_cache_layout(self.max_attention_window_vec)

        max_util_for_resume = kv_cache_config.max_util_for_resume
        quota = sys.maxsize
        if (
            kv_cache_config.max_gpu_total_bytes is not None
            and kv_cache_config.max_gpu_total_bytes > 0
        ):
            quota = int(kv_cache_config.max_gpu_total_bytes)
            logger.info(f"max_gpu_total_bytes is provided. New quota is {quota / (1 << 30)}GiB")
        if kv_cache_config.max_tokens is not None:
            quota_from_max_tokens = int(
                math.ceil(
                    self._get_quota_from_max_tokens(kv_cache_config.max_tokens)
                    / max_util_for_resume
                )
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

        # Sync resumable token capacity across ranks so the scheduler produces
        # identical batches. Normalize to tokens because cache costs vary
        # across PP ranks, including fixed per-rank costs.
        if mapping.world_size > 1:
            dist = Distributed.get(mapping)
            resumable_quota = int(quota * max_util_for_resume)
            local_max_tokens = self._get_max_tokens_from_quota(resumable_quota)
            max_tokens = dist.allreduce(local_max_tokens, op=ReduceOp.MIN)
            # inf max_tokens means all layers are SWA and every rank quota can
            # fit all SWA fixed cache. An all-SWA pipeline stage may opt out of
            # the clamp (_keeps_all_swa_stage_quota).
            if not math.isinf(max_tokens) and not _keeps_all_swa_stage_quota(
                mapping.pp_size, local_max_tokens, self._pp_context_server_environ()
            ):
                # allreduce(MIN) must never increase the local quota. The
                # token↔quota round-trip is not identity when SWA layers
                # dominate (full_attn_size_per_token==0), so clamp to guard
                # against a bogus inflation (nvbugs/6418103).
                synced_quota = int(
                    math.ceil(self._get_quota_from_max_tokens(max_tokens) / max_util_for_resume)
                )
                stage_quota = _pp_stage_device_quota(
                    quota, synced_quota, mapping.pp_size, mapping.pp_rank
                )
                if stage_quota > synced_quota:
                    logger.info(
                        f"{PP_STAGE_KV_BALANCE_ENV}=1: pipeline stage {mapping.pp_rank} "
                        f"keeps its device quota {stage_quota / (1 << 30):.2f}GiB "
                        f"({local_max_tokens / 1e6:.3f} M tokens) above the synced "
                        f"{synced_quota / (1 << 30):.2f}GiB ({max_tokens / 1e6:.3f} M tokens)"
                    )
                quota = stage_quota

        logger.info(f"KV cache manager v2 device quota set to {quota / (1 << 30)}GiB")

        cache_tiers: List[CacheTierConfig] = [GpuCacheTierConfig(quota=int(quota))]
        # A capacity-only connector registers nothing for migration to
        # invalidate, so it keeps the tier the scheduler spills to. The
        # rejection of non-GPU tiers in `PyExecutor` exempts it to match.
        connector_registers_pages = (
            kv_connector_manager is not None and not kv_connector_manager.capacity_only
        )
        if connector_registers_pages and kv_cache_config.host_cache_size is None:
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
        elif kv_cache_config.host_cache_size is not None and kv_cache_config.host_cache_size >= 0:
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
            import resource

            # Rank-aware host tier sizing: divide the per-node memory budget
            # by the number of ranks sharing this physical node.  Each rank
            # independently provisions a host tier; without this, N
            # co-located ranks each reserving a device-quota-sized block can
            # OOM the host (observed on GB300 NVL72 with 4 ranks/node and
            # ~170GiB device quota each on a 975GiB node).
            local_ranks = max(1, Distributed.get(mapping).local_world_size)

            try:
                mem_available = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
            except (ValueError, OSError):
                mem_available = float("inf")
            try:
                _soft, _hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
                memlock_limit = _soft if _soft != resource.RLIM_INFINITY else float("inf")
            except (ValueError, OSError):
                memlock_limit = float("inf")
            host_quota = _compute_auto_host_tier_quota(
                quota,
                local_ranks,
                mem_available,
                memlock_limit,
                shares_device_memory=is_device_integrated(),
            )
            logger.info(
                f"KV cache manager v2 auto host tier sizing: "
                f"{local_ranks} co-located rank(s) on this node, "
                f"available host memory {mem_available / (1 << 30):.2f}GiB"
            )
            # Reduce the rank-local auto quota to the fleet minimum; see
            # _sync_host_tier_quota for why divergence wedges collectives.
            host_quota = _sync_host_tier_quota(host_quota, mapping)
        host_tier_index: Optional[int] = None
        if host_quota > 0:
            host_tier_index = len(cache_tiers)
            cache_tiers.append(HostCacheTierConfig(quota=int(host_quota)))
            logger.info(
                f"KV cache manager v2 host cache quota set to {host_quota / (1 << 30):.2f}GiB"
            )
        disk_cache_size = kv_cache_config.disk_cache_size
        if disk_cache_size is not None and disk_cache_size > 0:
            disk_cache_path = kv_cache_config.disk_cache_path
            assert disk_cache_path is not None
            cache_tiers.append(
                DiskCacheTierConfig(quota=int(disk_cache_size), path=disk_cache_path)
            )
            logger.info(
                f"KV cache manager v2 disk cache quota set to {disk_cache_size / (1 << 30):.2f}GiB at {disk_cache_path}"
            )
        # Opt-in (TLLM_KV_REMOTE_HOST_TIER=1): host memory lent by a generation worker, as the last
        # cache level. Off unless set; any failure raises on every rank (no fallback to the local
        # tiers only).
        remote_host_cache_tier = _sync_remote_host_tier_step(
            lambda: remote_host_tier.build_remote_tier(
                local_rank=mapping.local_rank,
                is_draft=is_draft,
                is_estimating=is_estimating_kv_cache,
                local_host_quota=int(host_quota),
                codec_configured=cold_page_codec_provider is not None,
                has_disk_tier=disk_cache_size is not None and disk_cache_size > 0,
                global_rank=mapping.rank,
            ),
            requested=remote_host_tier.tier_requested(),
            mapping=mapping,
            what="Importing the remote host KV tier",
        )
        if remote_host_cache_tier is not None:
            cache_tiers.append(remote_host_cache_tier)
            logger.info(
                f"KV cache manager v2 remote host cache quota set to "
                f"{remote_host_cache_tier.quota / (1 << 30):.2f}GiB"
            )
        if host_tier_index is not None and self._pp_stage_host_balance_applies(
            kv_cache_config, mapping, is_draft=is_draft, is_estimating=is_estimating_kv_cache
        ):
            store_quota = 0
            if os.environ.get(STORE_TIER_ENV, "").strip() not in ("", "0"):
                # The store level is planned below, after the host tier is sized; it holds
                # full-attention tokens of this stage too, so the balance counts it.
                from . import store_tier

                store_quota = store_tier.planned_quota_bytes()
            balanced_host_quota = self._pp_stage_balanced_host_quota(
                kv_cache_config,
                mapping,
                device_quota=int(quota),
                host_quota=int(host_quota),
                remote_quota=(
                    int(remote_host_cache_tier.quota) if remote_host_cache_tier is not None else 0
                ),
                store_quota=store_quota,
            )
            if balanced_host_quota != host_quota:
                host_quota = balanced_host_quota
                cache_tiers[host_tier_index] = HostCacheTierConfig(quota=int(host_quota))
        # Opt-in (TLLM_KV_STORE_TIER=mooncake): a last cache level whose slots are objects of a
        # Mooncake store, below the host tier. Off unless set, and the store module is imported only
        # then; any failure raises on every rank (no fallback to the local tiers only).
        store_plan = None
        if os.environ.get(STORE_TIER_ENV, "").strip() not in ("", "0"):
            from . import store_tier

            store_plan = _sync_remote_host_tier_step(
                lambda: store_tier.plan_tier(
                    mapping=mapping,
                    is_draft=is_draft,
                    is_estimating=is_estimating_kv_cache,
                    local_host_quota=int(host_quota),
                    codec_configured=cold_page_codec_provider is not None,
                    has_disk_tier=disk_cache_size is not None and disk_cache_size > 0,
                    has_remote_host_tier=remote_host_cache_tier is not None,
                ),
                requested=True,
                mapping=mapping,
                what="Planning the Mooncake store KV tier",
            )
        if store_plan is not None:
            cache_tiers.append(store_plan.tier_config)
            logger.info(
                f"KV cache manager v2 store cache quota set to "
                f"{store_plan.quota_bytes / (1 << 30):.2f}GiB"
            )

        self.vocab_size = vocab_size

        config = self._build_base_config(
            kv_cache_config,
            tokens_per_block=tokens_per_block,
            cache_tiers=cache_tiers,
        )
        config = self._build_cache_config(config)
        config = self._remove_zero_size_buffers(config)
        has_host_cache_tier = any(
            isinstance(tier, HostCacheTierConfig) for tier in config.cache_tiers
        )

        def create_cold_page_codec(cache_config: object) -> Optional[object]:
            if cold_page_codec_provider is None:
                return None
            # A drafter's layers in a manager it shares with the target keep
            # their cold pages lossless; only the target's layers are encoded,
            # so only their dtypes have to agree.
            layer_specs = self.layer_specs or ()
            lossless_layers = frozenset(
                local_id
                for local_id, layer in enumerate(layer_specs)
                if layer.owner is KVCacheLayerOwner.DRAFT
            )
            encoded_dtypes = {
                layer.dtype
                for local_id, layer in enumerate(layer_specs)
                if local_id not in lossless_layers
            }
            if len(encoded_dtypes) > 1:
                raise NotImplementedError(
                    "cold-page compression does not yet support mixed-dtype KV-cache layer specs"
                )
            if encoded_dtypes:
                runtime_dtype = next(iter(encoded_dtypes))
            else:
                runtime_dtype = layer_specs[0].dtype if layer_specs else self.dtype
            return cold_page_codec_provider.create_cold_page_codec(
                cache_config,
                runtime_dtype=runtime_dtype,
                pp_layers=self.pp_layers,
                num_kv_heads_per_layer=self.num_kv_heads_per_layer,
                head_dim_per_layer=self.head_dim_per_layer,
                is_draft=self.is_draft,
                lossless_layers=lossless_layers,
            )

        mappings_before_host_tier = (
            host_tier_memory.anonymous_mappings()
            if has_host_cache_tier and host_tier_memory.collapse_enabled()
            else None
        )
        # TRTLLM_KV_HOST_TIER_NUMA_RESERVE_GIB (default off): hold local-node bytes while the
        # host tier is built, so that a full node spills the tier tail instead of the later
        # CPU-hot allocations, and log where the tier landed. See host_tier_memory.
        mappings_before_numa_census = (
            host_tier_memory.anonymous_mappings()
            if has_host_cache_tier and host_tier_memory.numa_reserve_enabled()
            else None
        )
        numa_reserve = (
            host_tier_memory.acquire_numa_reserve(mapping.rank)
            if has_host_cache_tier and host_tier_memory.numa_reserve_enabled()
            else None
        )

        candidate: Optional[KVCacheManagerPy] = None
        event_sink = (
            self.event_manager.event_sink
            if isinstance(self.event_manager, StreamingKVCacheEventManager)
            else self.event_manager
        )
        #: Mooncake store L1-exclusive pre-save (connectors/mooncake_store/l1_exclusive.py, its L1_EXCLUSIVE_ENV): a
        #: private native sink of one full-attention life cycle's stored/removed blocks, drained by the connector
        #: once per iteration. Only when nothing else consumes KV cache events: a manager takes one sink.
        self.l1_exclusive_event_sink = None
        if (
            event_sink is None
            and not self.is_draft
            and os.environ.get("TRTLLM_MOONCAKE_STORE_L1_EXCLUSIVE", "0") in ("1", "2")
        ):
            from tensorrt_llm.runtime.kv_cache_manager_v2 import StreamingEventSink

            event_sink = self.l1_exclusive_event_sink = StreamingEventSink(
                max_entries=1 << 20, mm_token_id_offset=None
            )
        if not has_host_cache_tier:
            candidate = KVCacheManagerPy(
                config,
                event_manager=event_sink,
                cold_page_codec=create_cold_page_codec(config),
            )
        else:
            init_error: Optional[Exception] = None
            local_init_status = _KVCacheManagerInitStatus.KEEP_HOST
            try:
                candidate = KVCacheManagerPy(
                    config,
                    event_manager=event_sink,
                    cold_page_codec=create_cold_page_codec(config),
                )
            except Exception as error:
                # The no-host-tier rebuild would drop the remote host tier or the store tier too:
                # with either tier requested, every failure aborts.
                if (
                    isinstance(error, (CuError, KVCacheOutOfMemoryError))
                    and remote_host_cache_tier is None
                    and store_plan is None
                ):
                    local_init_status = _KVCacheManagerInitStatus.USE_NO_HOST
                else:
                    init_error = error.with_traceback(None)
                    local_init_status = _KVCacheManagerInitStatus.ABORT

            init_status = _sync_kv_cache_manager_init_status(local_init_status, mapping)
            # Every rank has built its host tier once the status allreduce returns.
            if numa_reserve is not None:
                numa_reserve.release()

            if init_status == _KVCacheManagerInitStatus.ABORT:
                if candidate is not None:
                    candidate.shutdown()
                if init_error is not None:
                    raise init_error
                raise RuntimeError("KV cache manager initialization failed on another rank")

            if init_status == _KVCacheManagerInitStatus.USE_NO_HOST:
                logger.warning(
                    "At least one rank could not use the KV cache manager host tier "
                    "(cuMemHostRegister may have failed). Rebuilding without the "
                    "host cache tier on all ranks."
                )
                fallback_error: Optional[Exception] = None
                try:
                    if candidate is not None:
                        candidate.shutdown()
                    candidate = None
                    config = replace(
                        config,
                        cache_tiers=[
                            tier
                            for tier in config.cache_tiers
                            if not isinstance(tier, HostCacheTierConfig)
                        ],
                    )
                    candidate = KVCacheManagerPy(
                        config,
                        event_manager=event_sink,
                        cold_page_codec=create_cold_page_codec(config),
                    )
                except Exception as error:
                    fallback_error = error.with_traceback(None)

                local_fallback_status = (
                    _KVCacheManagerInitStatus.USE_NO_HOST
                    if fallback_error is None
                    else _KVCacheManagerInitStatus.ABORT
                )
                fallback_status = _sync_kv_cache_manager_init_status(local_fallback_status, mapping)

                if fallback_status == _KVCacheManagerInitStatus.ABORT:
                    if candidate is not None:
                        candidate.shutdown()
                    if fallback_error is not None:
                        raise fallback_error
                    raise RuntimeError(
                        "KV cache manager initialization without the host cache tier "
                        "failed on another rank"
                    )

        assert candidate is not None
        self.kv_cache_manager_py_config = config
        self.impl = candidate
        if mappings_before_host_tier is not None and any(
            isinstance(tier, HostCacheTierConfig) for tier in config.cache_tiers
        ):
            # The remote tier's address ranges are GPU-only mappings of another node's memory.
            host_tier_memory.collapse_new_mappings(
                mappings_before_host_tier,
                exclude=(
                    candidate.get_remote_host_address_ranges()
                    if remote_host_cache_tier is not None
                    else ()
                ),
            )
        if mappings_before_numa_census is not None and any(
            isinstance(tier, HostCacheTierConfig) for tier in config.cache_tiers
        ):
            host_tier_memory.numa_census(
                mappings_before_numa_census,
                mapping.rank,
                exclude=(
                    candidate.get_remote_host_address_ranges()
                    if remote_host_cache_tier is not None
                    else ()
                ),
            )
        self._remote_host_level: Optional[int] = None
        self._remote_host_stats: Optional[remote_host_tier.RemoteHostTierStats] = None
        if remote_host_cache_tier is not None:
            remote_stats = candidate.get_remote_host_tier_stats()
            self._remote_host_level = int(remote_stats["level"])
            if self._remote_host_level != len(config.cache_tiers) - 1:
                raise RuntimeError(
                    f"remote host tier landed at level {self._remote_host_level}, expected the last"
                )
            self._remote_host_stats = remote_host_tier.RemoteHostTierStats(
                rank=mapping.local_rank,
                stats_fn=candidate.get_remote_host_tier_stats,
                storage_fn=lambda level: candidate.get_storage_statistics(CacheLevel(level)),
            )
            self._remote_host_stats.maybe_log(time.monotonic(), force=True)
            if remote_host_tier.merged_import() is not None:
                # Several lenders (TLLM_KV_REMOTE_HOST_NUM_LENDERS): before the level is used, log
                # how many chunks of each lender every pool group maps.
                remote_host_tier.log_lender_spread(
                    candidate.get_remote_host_address_ranges(),
                    candidate.get_storage_statistics(CacheLevel(self._remote_host_level)),
                )
        if store_plan is not None:
            # After the collapse above: the attach registers the host tier with the store, and a
            # registered range blocks the collapse of its mappings.
            from . import store_tier

            # The runtime this rank attached, also when the step then raises because another rank
            # failed: it is detached and closed before the error leaves.
            attached: list = []

            def attach_store_tier():
                attached.append(store_tier.StoreTierRuntime.attach(store_plan, candidate, mapping))
                return attached[-1]

            try:
                self._store_tier = _sync_remote_host_tier_step(
                    attach_store_tier,
                    requested=True,
                    mapping=mapping,
                    what="Attaching the Mooncake store KV tier",
                )
                store_level = int(candidate.get_store_level_stats()["level"])
                if store_level != len(config.cache_tiers) - 1:
                    raise RuntimeError(
                        f"store tier landed at level {store_level}, expected the last"
                    )
            except BaseException:
                self._store_tier = None
                for runtime in attached:
                    runtime.abandon()
                raise
            self.store_level = store_level
            self._store_reserve_bytes = int(store_plan.reserve_bytes)
            self._store_label = str(store_plan.tier_config.store.label)
        self.can_evict = len(config.cache_tiers) > 1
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

        # Both backends build layer_grouping on demand, and the layer order
        # within a group is not part of its contract. Cache a stable physical-
        # layout representative for each role from the public pool descriptors.
        self.num_pools = len(self.impl.layer_grouping)
        self._pool_layer_ids_by_role: Dict[Tuple[int, DataRole], LayerId] = {}
        for pool_group in self.impl.pool_group_descs:
            for variant in pool_group.slot_desc.variants:
                pool_id = int(variant.layer_group_id)
                for coalesced in variant.coalesced_buffers:
                    for buffer_id in coalesced.buffer_ids:
                        self._pool_layer_ids_by_role.setdefault(
                            (pool_id, buffer_id.role), buffer_id.layer_id
                        )
        num_layers = len(config.layers)
        self.layer_to_pool_mapping_dict: dict[int, int] = {
            layer_id: self.impl.get_layer_group_id(layer_id)
            for layer_id in typed_range(LayerId(num_layers))
        }

        self.kv_cache_map: dict[int, _KVCache] = {}
        self._disagg_receive_ready: dict[int, torch.cuda.Event] = {}
        # Prefix exports (TLLM_KV_PREFIX_PULL): onboarding-complete event per export claim.
        self._prefix_export_ready: dict[int, torch.cuda.Event] = {}
        # See `wait_allocation_fences`.
        self._allocation_stream: torch.cuda.Stream | None = None
        self._on_allocation_stream: set[int] = set()
        self._allocation_ready: dict[int, torch.cuda.Event] = {}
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

        # Pad max_blocks_per_seq to next multiple of 4 (copy_block_offsets kernel).
        # Include the same maximum generation lead used by allocation and sizing.
        max_seq_capacity = self.max_seq_len + self._generation_kv_capacity_headroom
        self.max_blocks_per_seq = (
            max_seq_capacity + self._ledger_tokens_per_block - 1
        ) // self._ledger_tokens_per_block
        if self.max_blocks_per_seq % 4 != 0:
            self.max_blocks_per_seq = ((self.max_blocks_per_seq + 3) // 4) * 4

        self.enable_block_reuse = kv_cache_config.enable_block_reuse
        self.enable_partial_reuse = kv_cache_config.enable_partial_reuse
        self.disk_prefetch_num_reqs = kv_cache_config.disk_prefetch_num_reqs
        if self.store_level is not None and (
            self.disk_prefetch_num_reqs <= 0 or not self.enable_block_reuse
        ):
            logger.warning(
                "KV cache manager v2: the store tier is attached but store pages are never "
                "prefetched to the host tier (kv_cache_config.disk_prefetch_num_reqs="
                f"{self.disk_prefetch_num_reqs}, enable_block_reuse={self.enable_block_reuse}); "
                "every store hit is read when its request is scheduled"
            )
        enable_conversation_manager = (
            self.enable_block_reuse
            and self.block_reuse_policy == BlockReusePolicy.PER_CONVERSATION
            and self._can_publish_block_reuse
        )
        self.conversation_manager = (
            ConversationManager(block_reuse_config.max_num_turns)
            if enable_conversation_manager
            else None
        )
        swa_retire_turns = _swa_endpoint_retire_turns()
        if swa_retire_turns:
            swa_windows = [w for w in self.max_attention_window_vec if w is not None]
            inactive = [
                reason
                for reason, failed in (
                    ("block reuse is off", not self.enable_block_reuse),
                    (
                        f"policy is {self.block_reuse_policy}",
                        self.block_reuse_policy != BlockReusePolicy.ALL_REUSABLE,
                    ),
                    ("the manager does not publish reuse", not self._can_publish_block_reuse),
                    ("recurrent-state manager", self._has_recurrent_state),
                    ("no sliding-window layer", not swa_windows),
                )
                if failed
            ]
            if inactive:
                logger.warning(
                    f"{_SWA_ENDPOINT_RETIRE_ENV}={swa_retire_turns} is inactive: "
                    + "; ".join(inactive)
                )
            else:
                retirer = _SwaEndpointRetirer(
                    swa_retire_turns,
                    swa_windows,
                    self.tokens_per_block,
                    self._swa_endpoint_rewind,
                )
                self.conversation_manager = self._swa_retirer = retirer
                logger.info(
                    f"KVCacheManagerV2 SWA endpoint retire on ({_SWA_ENDPOINT_RETIRE_ENV}="
                    f"{swa_retire_turns}): all_reusable, keep {swa_retire_turns} newest "
                    f"endpoint(s) per conversation, older plans wait while they reach a kept "
                    f"endpoint's window+rewind, windows {retirer._windows}, "
                    f"rewind {self._swa_endpoint_rewind}, branch snapshot priority "
                    f"{'on' if self._swa_endpoint_rewind > 0 else 'off: rewind 0'}, "
                    "requests without a conversation id are left alone, "
                    f"is_draft={self.is_draft}"
                )
        self._swa_stale_endpoints = self._make_swa_stale_endpoint_tracker()
        if self._swa_retirer is not None and self._swa_stale_endpoints is not None:
            # Both would drop the planned windows of superseded SWA endpoints of this manager.
            raise ValueError(
                f"{_SWA_ENDPOINT_RETIRE_ENV} and {SWA_STALE_ENDPOINT_KEEP_ENV} both retire "
                "superseded sliding-window endpoints of this KV cache manager; set at most one "
                "of them"
            )
        self._subagent_idle_drop = self._make_subagent_idle_drop_tracker()
        self._longchain_protect = self._make_longchain_protector()
        self._disagg_gen_fit_gate = self._make_disagg_gen_fit_gate(
            float(kv_cache_config.max_util_for_resume)
        )

        # With pipeline parallelism, multiple microbatches can be in-flight
        # simultaneously, so we need slots for all concurrent sequences.
        # Reserve stable slots for persistent request IDs such as CUDA-graph
        # padding requests. The default preserves the main-branch allocation.
        # In disaggregated mode, use a coefficient of 2: at any moment up to
        # `max_num_sequences` requests can be actively generating while another
        # up to `max_num_sequences` requests are still in KV transfer
        # (TRANS_IN_PROGRESS) and continue to hold their index slots. The 2x
        # capacity lets the next batch of active requests acquire slots without
        # waiting for the previous batch's transfers to finish. With the overlap
        # scheduler on (non-PP), a retiring request holds its lease one extra
        # iteration and needs the same coefficient.
        max_num_sequences = max_batch_size * mapping.pp_size
        needs_extra_leases = is_disagg or (not disable_overlap_scheduler and not mapping.has_pp())
        assert num_reserved_index_slots >= 0, "num_reserved_index_slots must be non-negative"
        # Both diagnostics below are off unless their environment variable is
        # set; with neither set nothing here changes any allocation, any page
        # content or any reported count.
        self._guard_page_fill = os.environ.get("TRTLLM_KV_GUARD_PAGE", "").strip().lower()
        self._guard_page_value = _parse_kv_fill_value(self._guard_page_fill, "TRTLLM_KV_GUARD_PAGE")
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
        self.max_admissible_sequences = max_num_sequences * (2 if needs_extra_leases else 1)
        # A disaggregated generation worker that prefetches KV for requests
        # beyond max_batch_size holds that many more leases at once.
        self.max_admissible_sequences += resolve_disagg_gen_prefetch_requests(
            is_disagg=is_disagg,
            enable_attention_dp=mapping.enable_attention_dp,
            has_pp=mapping.has_pp(),
            warn=False,
        )
        # The guard page is held by a permanent sequence, so it needs an index
        # slot of its own. Taking one of the scheduler's would change which
        # requests get admitted, so a run with the diagnostic on would no
        # longer be comparable with the run it is being read against.
        index_mapper_capacity = (
            self.max_admissible_sequences
            + num_reserved_index_slots
            + (1 if self._guard_page_value is not None else 0)
        )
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
        self._defer_close_enabled = (
            os.environ.get("TRTLLM_KV_DEFER_CLOSE", "0") == "1" and not self.is_draft
        )
        # Requests whose pages a connector is still reading from, so the
        # release half of `preempt_request` has to wait.
        self._pending_preemption: Dict[int, LlmRequest] = {}
        self._prepare_page_table_tensor(index_mapper_capacity)
        self._sparse_layer_group_ids = tuple(
            sorted(
                {
                    self.layer_to_pool_mapping_dict[buf.layer_id]
                    for buf in self.impl.all_buffer_ids
                    if self.impl.is_sparse(buf.layer_id, buf.role)
                }
            )
        )
        self._snapshot_block_offsets = os.environ.get("TLLM_KV_BLOCK_OFFSETS_SNAPSHOT", "0") == "1"
        if self._sparse_layer_group_ids:
            self.sparse_metadata_batch = Batch(
                self.impl, index_mapper_capacity, self.max_blocks_per_seq, self.max_beam_width
            )

        self._log_kv_cache_pool_lifecycle_mapping()
        self._reserve_guard_page()
        self._lease_cells: Dict[int, list] = {}
        self._session_leases = _session_leases_for(self)
        self._setup_priority_knobs()
        self._close_async, self._close_async_mode = _close_async_for(
            self, rebalance=bool(getattr(kv_cache_config, "enable_kv_pool_rebalance", False))
        )
        if self._close_async is not None:
            n_barrier = _install_kv_barrier(self)
            logger.warning(
                f"KV_CLOSE_ASYNC on ({CLOSE_ASYNC_ENV}={self._close_async_mode}) {self._close_async.tag} "
                f"device={self._close_async.device} "
                f"barrier_methods={n_barrier} native_prio={self._native_swa_priority is not None} "
                f"defer_close={self._defer_close_enabled}"
            )

        # Last: bind the publisher socket and start its thread only once every check
        # above has passed. Constructing the manager is side-effect free, so a failure
        # anywhere earlier -- including the rank-coordinated aborts, where this rank
        # raises because a peer failed -- leaves nothing bound to clean up.
        if isinstance(self.event_manager, StreamingKVCacheEventManager):
            self.event_manager.start()
            logger.info("Streaming KV event fast path reuses V2 radix block hashes")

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
        # The TRTLLM attention path (copyBatchBlockOffsetsToDevice) parks every
        # BAD_PAGE_INDEX entry -- K and V alike -- on page index 0, and the
        # trtllm-gen FP8 kernels multiply the masked (P = 0) rows of a loaded
        # page into the output, so one non-finite byte there turns every
        # sliding-window row whose first KV tile spans evicted blocks into NaN.
        # The guard protects that path only when it IS page 0 (the first slot
        # a fresh pool hands out); say so when it is not.
        not_zero = sorted({page for page in self._guard_page_by_layer.values() if page != 0})
        if not_zero:
            logger.warning(
                f"KVCacheManagerV2: guard page landed on page(s) {not_zero[:4]}, not 0: the TRTLLM "
                "attention path still parks evicted sliding-window entries on page 0 (a live page)"
            )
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
        protected = (committed + self.tokens_per_block - 1) // self.tokens_per_block
        num_blocks = int(kv_cache.num_blocks)
        state = self._fresh_pages_filled.setdefault(request_id, {})
        filled = 0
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
            # fill exists to catch stays covered. (This assumes every shrink is
            # observed by a fill call before the ordinal is regrown, which holds
            # because a fill follows every resize, and release clears the state.)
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
            for layer_idx in self.pp_layers:
                if self.layer_to_pool_mapping_dict[self.layer_offsets[layer_idx]] != pool_id:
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
            # fill has to be complete before it starts. A stream-ordered write
            # would be enough on one stream; the synchronise makes it true
            # whichever stream the manager and the model are using.
            torch.cuda.synchronize()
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

    def _get_layer_kv_factor_by_local_id(self, local_layer_id: int) -> int:
        if self.layer_specs is not None:
            return self.layer_specs[local_layer_id].kv_factor
        return self.kv_factor

    def _get_layer_page_table_roles(
        self, local_layer_id: int, pool_id: int
    ) -> Tuple[DataRole, Optional[DataRole]]:
        if self.layer_specs is None:
            return self._get_pool_roles(pool_id)
        return Role.KEY, (Role.VALUE if self.layer_specs[local_layer_id].kv_factor == 2 else None)

    def _get_layer_dtype_by_local_id(self, local_layer_id: int) -> DataType:
        if self.layer_specs is not None:
            return self.layer_specs[local_layer_id].dtype
        return self.dtype

    def _get_layer_roles_by_local_id(self, local_layer_id: int) -> tuple[DataRole, ...]:
        if self.layer_specs is not None:
            return self.layer_specs[local_layer_id].buffer_roles
        return tuple(self._get_buffer_roles_for_layer(local_layer_id))

    def _get_block_scale_role(self, role_a: DataRole, layer_id: int) -> Optional[DataRole]:
        """Select block scales for a role and local layer in the pool mapping."""
        if self._get_layer_dtype_by_local_id(layer_id) != DataType.NVFP4 or role_a != Role.KEY:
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
        if self._attention_op_pool_groups is not None:
            kv_cache_pool_mapping_list = [None] * self.num_local_layers
            for group_idx, group in enumerate(self._attention_op_pool_groups):
                kv_cache_pool_pointers_list.append([group.base_address, 0])
                for layer_id, offset in group.pool_mapping_offsets.items():
                    kv_cache_pool_mapping_list[layer_id] = [group_idx, offset]
        elif self._use_per_layer_page_tables:
            for layer_id in typed_range(LayerId(self.num_local_layers)):
                pool_id = self.impl.get_layer_group_id(layer_id)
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
                layer_group_id = self.impl.get_layer_group_id(layer_id)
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
                }
            )
            > 1
            for pool_id, layer_ids in enumerate(self.impl.layer_grouping)
        )
        if self.layer_specs is not None:
            storage_layouts = {(layer.dtype, layer.kv_factor) for layer in self.layer_specs}
            self._use_per_layer_page_tables |= len(storage_layouts) > 1
            self._use_per_layer_page_tables |= self._has_fp8_draft_pool()
        # Layers whose per-layer tables differ only by a page offset share one table.
        self._attention_op_pool_groups = (
            self._get_attention_op_pool_groups() if self._use_per_layer_page_tables else None
        )
        if self._attention_op_pool_groups is not None:
            self._use_per_layer_page_tables = False
            self.num_attention_op_pools = len(self._attention_op_pool_groups)
        elif self._use_per_layer_page_tables:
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
                self.kv_offset[pool_id] = exact_div(
                    self.impl.get_mem_pool_base_address(layer_id, role_b, PageIndexMode.SHARED)
                    - self.impl.get_mem_pool_base_address(layer_id, role_a, PageIndexMode.SHARED),
                    self.impl.get_page_stride(layer_id, role_a),
                )
            else:
                self.kv_offset[pool_id] = 0
        # Plain-int mirror of index_scales so the per-step block-table build
        # does not index a tensor per request (see get_batch_cache_indices*).
        self._index_scale_ints: List[int] = self.index_scales.tolist()

        # Keep unused block offsets as safe block index 0.
        self.host_kv_cache_block_offsets = torch.zeros(
            self.num_pools,
            index_mapper_capacity * self.max_beam_width,
            2,  # key and value
            self.max_blocks_per_seq,
            dtype=torch.int32,
            pin_memory=prefer_pinned(),
            device="cpu",
        )
        if self._use_per_layer_page_tables:
            self._prepare_swa_scratch_copy_tensors(index_mapper_capacity)
        elif self._attention_op_pool_groups is not None:
            groups = self._attention_op_pool_groups
            # Lane l of table t: scale * base index of the group's life cycle + K/V offset.
            self._prepare_batch_block_offsets_copy(
                index_mapper_capacity * self.max_copy_beam_width,
                torch.tensor([[g.pool_id, g.pool_id] for g in groups], dtype=torch.int32),
                torch.tensor([[g.scale, g.scale] for g in groups], dtype=torch.int32),
                torch.tensor([[0, g.kv_offset] for g in groups], dtype=torch.int32),
            )

    def _has_fp8_draft_pool(self) -> bool:
        """Whether draft-owned FP8 layers keep a pool of their own (``FP8_DRAFT_COALESCING_GROUP``).

        That pool shares its life cycle with the target's pool and can have the target's
        page stride and storage layout, so the checks above do not tell it apart. One pool
        pointer and page-index scale per life cycle cannot address two physical pools of
        different slot sizes: such a manager builds attention-op tables per physical pool,
        as a BF16 draft (a different storage layout) does.
        """
        return self.layer_specs is not None and any(
            _layer_buffer_coalescing_group(layer, Role.KEY) == FP8_DRAFT_COALESCING_GROUP
            for layer in self.layer_specs
        )

    def _get_attention_op_pool_groups(self) -> Optional[List[_AttentionOpPoolGroup]]:
        """Group layers that can share one attention-op page table, else None.

        A per-layer table holds ``base * scale + layer_offset`` pages from its
        physical pool's origin. Layers of one life cycle and physical pool with
        the same page stride, scale, K/V distance and kv factor differ only by
        ``layer_offset``, which, as on the SHARED path, can move to the pool
        mapping (the attention op adds ``offset * kv_factor`` pages). Unified
        target/draft caches then need a table per (life cycle, page size), not
        per layer. Not for SWA scratch slots, NVFP4 scale pools, expanded page
        indices, or subclasses with their own layouts.
        """
        if type(self) is not KVCacheManagerV2 or self.enable_swa_scratch_reuse:
            return None
        members: Dict[tuple, List[Tuple[int, int]]] = {}
        for layer_id in typed_range(LayerId(self.num_local_layers)):
            if self._get_layer_dtype_by_local_id(layer_id) == DataType.NVFP4:
                return None
            pool_id = self.impl.get_layer_group_id(layer_id)
            role_a, role_b = self._get_layer_page_table_roles(layer_id, pool_id)
            roles = (role_a,) if role_b is None else (role_a, role_b)
            key = self.impl.get_page_index_converter(layer_id, role_a)
            value = key if role_b is None else self.impl.get_page_index_converter(layer_id, role_b)
            strides = {self.impl.get_page_stride(layer_id, r) for r in roles}
            origins = {
                self.impl.get_mem_pool_base_address(layer_id, r, PageIndexMode.PER_LAYER)
                for r in roles
            }
            # K and V must be addressable from one pool pointer with one stride.
            if len(strides) > 1 or len(origins) > 1 or value.scale != key.scale:
                return None
            if key.expansion != 1 or value.expansion != 1:
                return None
            kv_factor = self._get_layer_kv_factor_by_local_id(layer_id)
            group_key = (
                int(pool_id),
                origins.pop(),
                strides.pop(),
                int(key.scale),
                int(value.layer_offset) - int(key.layer_offset),
                kv_factor,
                int(key.layer_offset) % kv_factor,
            )
            members.setdefault(group_key, []).append((int(layer_id), int(key.layer_offset)))
        groups = []
        for (pool_id, origin, stride, scale, kv_offset, kv_factor, _), layers in members.items():
            first = min(offset for _, offset in layers)
            groups.append(
                _AttentionOpPoolGroup(
                    pool_id,
                    origin + first * stride,
                    scale,
                    kv_offset,
                    {layer_id: (offset - first) // kv_factor for layer_id, offset in layers},
                )
            )
        return groups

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
        return exact_div(
            addr_offset,
            self.get_layer_bytes_per_token(layer_id, Role.KEY)
            * self._get_layer_kv_factor_by_local_id(layer_id)
            * self.tokens_per_block,
        )

    def _get_runtime_cache_size_layer_components(self) -> tuple[List[int], List[Optional[int]]]:
        if self.layer_specs is not None:
            return (
                [layer.bytes_per_token() for layer in self.layer_specs],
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

    def _pp_context_server_environ(self) -> Any:
        """The environment this manager's PP context-server knob readers read.

        See ``disaggregation/pp_context_server.py``: the automatic settings on a
        disaggregated server at ``pipeline_parallel_size > 1`` that sets none of
        the knobs, the process environment otherwise.
        """
        mapping = self.mapping
        return pp_context_server_environ(
            pp_size=mapping.pp_size,
            disaggregated=bool(getattr(self, "is_disagg", False)),
            tp_size=mapping.tp_size,
            cp_size=mapping.cp_size,
            enable_attention_dp=bool(mapping.enable_attention_dp),
        )

    @staticmethod
    def _pp_stage_host_balance_applies(
        kv_cache_config: KvCacheConfig, mapping: Mapping, *, is_draft: bool, is_estimating: bool
    ) -> bool:
        """Whether this manager sizes its host tier together with the other pipeline stages.

        Opt-in (``TRTLLM_PP_STAGE_HOST_BALANCE=1``, see ``pp_stage_host_balance``), and only on
        the target manager of a pipeline-parallel DFlash context server
        (``pp_dflash_context_enabled``) with an explicit ``host_cache_size``. Every input is the
        same on every rank of one server, so either every rank enters the exchange in
        ``_pp_stage_balanced_host_quota`` or none does.
        """
        # A DFlash context server is a disaggregated one: in the automatic mode
        # (pp_context_server.py) the balance runs on every such server.
        environ = pp_context_server_environ(
            pp_size=mapping.pp_size,
            disaggregated=pp_dflash_context_enabled(),
            tp_size=mapping.tp_size,
            cp_size=mapping.cp_size,
            enable_attention_dp=bool(mapping.enable_attention_dp),
        )
        if not pp_stage_host_balance.stage_host_balance_requested(environ):
            return False
        if not (pp_dflash_context_enabled() and mapping.pp_size > 1):
            logger.warning(
                f"{pp_stage_host_balance.STAGE_HOST_BALANCE_ENV}=1 has no effect without the "
                "pipeline-parallel DFlash context placement; the host tier keeps its configured size"
            )
            return False
        return (
            not is_draft
            and not is_estimating
            and kv_cache_config.host_cache_size is not None
            and kv_cache_config.host_cache_size > 0
        )

    def _pp_stage_balanced_host_quota(
        self,
        kv_cache_config: KvCacheConfig,
        mapping: Mapping,
        *,
        device_quota: int,
        host_quota: int,
        remote_quota: int,
        store_quota: int = 0,
    ) -> int:
        """This rank's host tier when every stage holds the same full-attention tokens.

        The ranks exchange their tier sizes and the cost of a full-attention token under this
        stage's ``pool_ratio``; ``pp_stage_host_balance.plan_stage_host_tiers`` then keeps the
        configured host total. The tiers the balance does not resize are the device tier, the
        remote host tier (``remote_quota``) and the store level (``store_quota``). When any rank
        cannot take part, every rank keeps ``host_quota``.
        """
        layer_sizes, windows = self._get_runtime_cache_size_layer_components()
        sinks = (
            [layer.num_sink_tokens for layer in self.layer_specs]
            if self.layer_specs is not None
            else [None] * len(layer_sizes)
        )
        cost = pp_stage_host_balance.full_attention_token_cost(
            kv_cache_config.pool_ratio,
            layer_sizes,
            windows,
            sinks,
            self.max_seq_len,
            self.tokens_per_block,
        )
        local = (
            None
            if cost is None
            else (
                socket.gethostname(),
                cost[0],
                host_quota,
                device_quota + remote_quota + store_quota,
            )
        )
        gathered = Distributed.get(mapping).allgather(local)
        shapes = [
            None if entry is None else pp_stage_host_balance.StageTierShape(*entry)
            for entry in gathered
        ]
        plan, reason = pp_stage_host_balance.plan_stage_host_tiers(shapes)
        env = pp_stage_host_balance.STAGE_HOST_BALANCE_ENV
        if plan is None:
            logger.warning(f"{env}=1: every rank keeps its configured host tier: {reason}")
            return host_quota
        if mapping.rank == 0:
            for line in pp_stage_host_balance.describe_plan(shapes, plan):
                logger.info(f"{env}=1: {line}")
        balanced = plan.host_bytes[mapping.rank]
        logger.info(
            f"{env}=1: pipeline stage {mapping.pp_rank} host tier "
            f"{host_quota / (1 << 30):.2f} -> {balanced / (1 << 30):.2f}GiB (full-attention share "
            f"{cost[1]:.4f}); every stage holds {plan.full_tokens / 1e6:.3f} M full-attention "
            f"tokens over its tiers, host tiers total {sum(plan.host_bytes) / (1 << 30):.2f}GiB "
            f"of {sum(shape.host_bytes for shape in shapes) / (1 << 30):.2f}GiB configured"
        )
        return balanced

    def _get_generation_request_capacity(self) -> int:
        """Return the resident generation requests used for SWA sizing."""
        return self.max_batch_size

    def _get_max_tokens_from_quota(self, quota: int) -> float:
        """Rank-local byte quota -> token capacity (GLOBAL tokens under helix)."""
        tokens = self._get_max_tokens_from_quota_impl(quota)
        if self._has_cp_helix and not math.isinf(tokens):
            # Floor to whole physical pages before scaling: a ledger block
            # allocates one full page on every CP rank, so a partial
            # trailing page in the rank-local budget is never usable.
            tokens = int(tokens) // self.tokens_per_block * self.tokens_per_block
            tokens *= self._helix_cp_size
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
        """Token capacity (GLOBAL tokens under helix) -> rank-local byte quota."""
        if self._has_cp_helix:
            # Round up to whole ledger blocks first: allocation is page-
            # granular on every rank, so a request of N global tokens costs
            # ceil(N / ledger_tpb) full physical pages per rank.
            blocks = -(-int(max_tokens) // self._ledger_tokens_per_block)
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
        return [int(layer_group_id) for layer_group_id in range(len(self.impl.layer_grouping))]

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

        Debug level only, and the guard runs before any of the strings or the
        page-index scan are built, so a default run does no additional work.
        """
        if new_capacity <= pre_capacity or not logger.is_debug_enabled():
            return
        for layer_group_id, window_size in self._get_windowed_layer_group_sizes().items():
            if not (pre_capacity <= window_size < new_capacity):
                continue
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
        # Assumes every layer in a group shares the same sliding_window_size,
        # which is how `impl.layer_grouping` partitions layers today. Only the
        # first layer's window is read; if the grouping policy ever permits
        # mixed windows in one group, this needs to fan out per-layer.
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
        for layer_group_id, layer_ids in enumerate(self.impl.layer_grouping):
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
            pool_id = self.layer_to_pool_mapping_dict[layer_id]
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
        if not self.enable_swa_scratch_reuse:
            # No scratch slots: each step converts only the batch's rows.
            self._prepare_batch_block_offsets_copy(
                staging_capacity, pool_ids, scales, layer_offsets
            )
            return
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
        self._device_copy_idx_staging = torch.zeros(
            staging_capacity,
            dtype=torch.long,
            device=device,
        )
        self._device_num_contexts = torch.empty((), dtype=torch.int32, device=device)
        self._device_attention_op_pool_ids = pool_ids.to(device=device)
        self._device_attention_op_scales = scales.to(device=device)
        self._device_attention_op_layer_offsets = layer_offsets.to(device=device)
        self._device_attention_op_scratch_pages = scratch_pages.to(device=device)
        self._device_block_positions = torch.arange(
            self.max_blocks_per_seq,
            dtype=torch.int32,
            device=device,
        )

        min_scale = int(scales.min().item()) if scales.numel() > 0 else 1
        max_scratch_pages = int(scratch_pages.max().item()) if scratch_pages.numel() > 0 else 1
        self._max_scratch_slots = max(
            1,
            (self.max_blocks_per_seq * max_scratch_pages + min_scale - 1) // min_scale,
        )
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

    def _copy_idx_to_device(self, copy_idx: torch.Tensor) -> torch.Tensor:
        self._device_copy_idx_staging[: copy_idx.size(0)].copy_(copy_idx, non_blocking=True)
        return self._device_copy_idx_staging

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
                desc = self.kv_cache_map[request_id].get_scratch_desc(pool_id)
                if desc is None:
                    continue
                slot_ids = desc.slot_ids
                if len(slot_ids) > self._max_scratch_slots:
                    raise RuntimeError(
                        f"Scratch slot count {len(slot_ids)} exceeds staging capacity "
                        f"{self._max_scratch_slots}"
                    )
                host_begs[pool_id, context_idx] = int(desc.range.beg)
                host_ends[pool_id, context_idx] = int(desc.range.end)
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

    def _prepare_batch_block_offsets_copy(
        self,
        capacity: int,
        pool_ids: torch.Tensor,
        scales: torch.Tensor,
        offsets: torch.Tensor,
    ) -> None:
        """Buffers for converting only the batch's rows of the attention-op tables.

        Lane ``l`` of table ``t`` is ``scales[t, l] * base + offsets[t, l]``, where
        ``base`` is the request's base page index in pool ``pool_ids[t, l]``.
        """
        device = torch.device("cuda", torch.cuda.current_device())
        # Device copy of each step's host-row snapshot, viewed at that step's shape.
        self._device_batch_block_offsets = torch.empty(
            self.num_pools * capacity * self.max_blocks_per_seq, dtype=torch.int32, device=device
        )
        self._device_attention_op_params = torch.stack(
            [pool_ids.to(torch.int32), scales, offsets]
        ).to(device)

    def _copy_batch_block_offsets_by_op_pool(
        self,
        dst_tensor: torch.Tensor,
        request_ids: List[int],
        copy_idx: torch.Tensor,
        num_seqs: int,
    ) -> None:
        # A captured graph would replay this step's transient snapshot.
        assert not torch.cuda.is_current_stream_capturing()
        if num_seqs == 0:
            return
        # A row is BAD_PAGE_INDEX past its cache's num_blocks: snapshot up to the widest.
        caches = [self.kv_cache_map.get(request_id) for request_id in request_ids]
        width = (
            self.max_blocks_per_seq
            if None in caches
            else max([1] + [cache.num_blocks for cache in caches])
        )
        # Snapshot the batch's host rows now: an async copy reads its source when it
        # runs, and the host table keeps changing for the next step (nvbug 6293536).
        # The caching host allocator keeps this buffer until the copy has run.
        rows = torch.empty(
            self.num_pools, num_seqs, width, dtype=torch.int32, pin_memory=prefer_pinned()
        )
        # Row by row on this thread, without an intra-op thread team.
        host_rows, snapshot = self.host_kv_cache_block_offsets.numpy(), rows.numpy()
        for seq, row in enumerate(copy_idx.tolist()):
            snapshot[:, seq] = host_rows[:, row, 0, :width]
        device_rows = self._device_batch_block_offsets[: rows.numel()].view(rows.shape)
        device_rows.copy_(rows, non_blocking=True)
        _convert_batch_block_offsets(
            device_rows,
            dst_tensor[: self.num_attention_op_pools],
            self._device_attention_op_params,
            num_seqs,
        )

    def _copy_batch_block_offsets_per_layer(
        self,
        dst_tensor: torch.Tensor,
        request_ids: List[int],
        copy_idx: torch.Tensor,
        num_contexts: int,
        num_seqs: int,
    ) -> None:
        if not self.enable_swa_scratch_reuse:
            self._copy_batch_block_offsets_by_op_pool(dst_tensor, request_ids, copy_idx, num_seqs)
            return
        device_copy_idx = self._copy_idx_to_device(copy_idx)
        self._device_kv_cache_block_offsets_input.copy_(
            self.host_kv_cache_block_offsets,
            non_blocking=True,
        )
        scratch_begs, scratch_ends, scratch_slots = self._copy_scratch_metadata_to_device(
            request_ids,
            num_contexts,
        )
        self._device_num_contexts.fill_(num_contexts)
        _copy_swa_block_offsets_with_scratch_compiled(
            self._device_kv_cache_block_offsets_input,
            device_copy_idx,
            self._device_attention_op_pool_ids,
            self._device_attention_op_scales,
            self._device_attention_op_layer_offsets,
            self._device_attention_op_scratch_pages,
            self._device_block_positions,
            scratch_begs,
            scratch_ends,
            scratch_slots,
            self._device_num_contexts,
            self._device_attention_op_block_offsets_staging,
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
        if self.layer_specs is not None:
            return list(self.layer_specs[local_layer_idx].buffer_roles)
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

            if typical_seq_len is not None:
                # Model one context request and enough generation requests to fill
                # the resident request capacity without over-provisioning windowed
                # cache pools.
                generation_request_capacity = self._get_generation_request_capacity()
                context_capacity = (
                    self.max_num_tokens if self.max_num_tokens is not None else typical_seq_len
                ) + self._kv_alloc_extra_tokens
                generation_history_length = max(0, typical_seq_len - self.max_draft_len - 1)
                typical_step = BatchDesc(
                    [KVCacheDesc(capacity=context_capacity, history_length=0)]
                    + [
                        KVCacheDesc(
                            capacity=typical_seq_len,
                            history_length=generation_history_length,
                            beam_width=beam_width,
                        )
                    ]
                    * (generation_request_capacity - 1)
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

        if self.layer_specs is not None:
            scale_roles = (Role.KEY_BLOCK_SCALE, Role.VALUE_BLOCK_SCALE)
            layer_configs = [
                AttentionLayerConfig(
                    layer_id=LayerId(local_layer_id),
                    buffers=[
                        BufferConfig(
                            role=role,
                            size=layer.bytes_per_token(role) * tokens_per_block,
                            # Keep NVFP4 data, its scales, FP8 draft data and other data
                            # separate while preserving matching K/V page order. Only
                            # nonzero groups reach the binding (_coalescing_group_kwargs).
                            **_coalescing_group_kwargs(_layer_buffer_coalescing_group(layer, role)),
                        )
                        for role in (Role.KEY, Role.VALUE, *scale_roles)
                        if role in layer.buffer_roles
                    ],
                    sliding_window_size=self.max_attention_window_vec[local_layer_id],
                    num_sink_tokens=layer.num_sink_tokens,
                )
                for local_layer_id, layer in enumerate(self.layer_specs)
            ]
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

        return KVCacheManagerConfigPy(
            # Used by the backend only for token<->block arithmetic and
            # radix hashing; BufferConfig.size above stays the physical page.
            tokens_per_block=self._ledger_tokens_per_block,
            cache_tiers=cache_tiers,
            layers=layer_configs,
            typical_step=typical_step,
            constraints=constraints,
            max_util_for_resume=kv_cache_config.max_util_for_resume,
            enable_partial_reuse=kv_cache_config.enable_partial_reuse,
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
            reuse_match_backoff=self.reuse_match_backoff,
            enable_stats=self.enable_stats,
            swa_scratch_reuse=scratch_reuse_config,
            commit_min_snapshot=(
                kv_cache_config.enable_block_reuse
                and self.block_reuse_policy != BlockReusePolicy.ALL_REUSABLE
            ),
            initial_pool_ratio=kv_cache_config.pool_ratio,
        )

    def _build_cache_config(self, config: KVCacheManagerConfigPy) -> KVCacheManagerConfigPy:
        """Customize the general cache config for a specialized cache manager."""
        return config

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
                        )
                    )
                else:
                    layers.append(SsmLayerConfig(layer_id=layer_id, buffers=buffers))

        if not layers:
            raise ValueError("KVCacheManagerV2 requires at least one non-empty local cache layer")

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

    def _get_typical_seq_len(self, kv_cache_config: KvCacheConfig) -> int | None:
        """Return the configured typical sequence length, if any."""
        return kv_cache_config.avg_seq_len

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

    def get_disagg_pool_view_partition(self, layer_id: LayerId, role: DataRole):
        """Keep target and draft layers in separate transfer views.

        Target and draft layers may share a physical pool, but each model has
        its own head geometry, so the transfer layout must keep them apart
        whatever the storage coalescing does. Managers without draft-owned
        layers need no partition.
        """
        layer_specs = getattr(self, "layer_specs", None)
        if layer_specs is None or not any(
            layer.owner is KVCacheLayerOwner.DRAFT for layer in layer_specs
        ):
            return None
        return layer_specs[int(layer_id)].owner.value

    def get_layer_cache_spec(self, global_layer_id: int) -> KVCacheLayerSpec:
        """Return an explicitly supplied rank-local layer specification."""
        if self.layer_specs is None:
            raise RuntimeError("this manager was not constructed with explicit layer specs")
        try:
            local_layer_id = self.layer_offsets[global_layer_id]
        except KeyError as error:
            raise KeyError(f"global layer {global_layer_id} is not local to this rank") from error
        return self.layer_specs[local_layer_id]

    def get_layer_owner(self, global_layer_id: int) -> KVCacheLayerOwner:
        if self.layer_specs is not None:
            return self.get_layer_cache_spec(global_layer_id).owner
        if global_layer_id in self._legacy_draft_layer_ids:
            return KVCacheLayerOwner.DRAFT
        if global_layer_id not in self.layer_offsets:
            raise KeyError(f"global layer {global_layer_id} is not local to this rank")
        return KVCacheLayerOwner.TARGET

    def get_layer_dtype(self, global_layer_id: int) -> DataType:
        if self.layer_specs is None:
            if global_layer_id not in self.layer_offsets:
                raise KeyError(f"global layer {global_layer_id} is not local to this rank")
            return self.dtype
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
        if self.layer_specs is None or not self.draft_layer_ids:
            return None
        return self

    @property
    def execution_stream(self) -> torch.cuda.Stream:
        """The stream this manager orders page reuse on (the executor's forward stream).

        Work queued here on a page, including a previous owner's last forward, is
        complete once an event recorded here after allocation completes, and the
        connector side allocation stream is joined into it when a batch is reported
        (see `_adopt_allocation_stream`). A writer on another stream orders itself
        behind such an event, not behind the executor's current stream, which only
        joins this one around forwards.
        """
        return self._stream

    @property
    def blocks_in_primary_pool(self) -> int:
        """
        Get the number of blocks in the primary pool.
        """
        return self.impl.get_page_index_upper_bound(0, Role.KEY)

    def wait_allocation_fences(self, request_ids: Iterable[int]) -> None:
        """Block until the pages given to these requests are free of earlier GPU work.

        For writers no CUDA stream orders, such as the NIC. Caches the connector
        may write into are allocated on a side stream until their batch is
        reported, so waiting for them skips the execution stream. Any other
        request waits for the execution stream.

        Args:
            request_ids: Requests whose pages are about to be written.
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
                events.append(ready)
            elif request_id in self.kv_cache_map:
                self._stream.synchronize()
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
        ready = torch.cuda.Event()
        ready.record(self._allocation_stream)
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

    def get_buffers(self, layer_idx: int, kv_layout: str = "NHD") -> Optional[torch.Tensor]:
        """Return a zero-copy KV view; its slot dimension may be strided."""
        layer_offset = self.layer_offsets[layer_idx]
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
        if kv_layout == "NHD":
            shape = [
                self.impl.get_page_index_upper_bound(layer_offset, Role.KEY) // layer_kv_factor,
                layer_kv_factor,
                self.tokens_per_block,
                self.num_kv_heads_per_layer[layer_offset],
                layer_head_dim // element_per_container,
            ]
        else:
            shape = [
                self.impl.get_page_index_upper_bound(layer_offset, Role.KEY) // layer_kv_factor,
                layer_kv_factor,
                self.num_kv_heads_per_layer[layer_offset],
                self.tokens_per_block,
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
        return clamped

    def get_num_free_blocks(self) -> int:
        # NOTE This method is used to get the number of blocks in the primary pool not the FREE blocks.
        # However, since we only use this function when the kv cache manager is empty, so it is safe to do so.
        #
        # "Empty" means no request holds a cache. The guard page, when it is
        # enabled, is held by a permanent reservation made at construction, not
        # by a request, so it is excluded from the check and subtracted from
        # the count: a caller sizing itself off this number must not plan to
        # use the page the guard owns.
        reserved = set(self.kv_cache_map) & _RESERVED_REQUEST_IDS
        assert not set(self.kv_cache_map) - reserved, (
            "get_num_free_blocks is only used when the kv cache manager is empty"
        )
        max_num_pages = max(
            [
                self.impl.get_page_index_upper_bound(layer_id, Role.KEY)
                for layer_id in typed_range(LayerId(self.num_local_layers))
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
            if draft_len == 0 and not self.is_draft and not req.py_disable_speculative_decoding:
                draft_len = self.max_total_draft_tokens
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

    def try_allocate_generation(self, req: LlmRequest) -> bool:
        """Try to allocate one additional KV cache slot for a generation request.

        Resumes from suspended state if needed, then resizes capacity by 1 (+
        draft tokens). Returns True on success, False if allocation failed.
        """
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        if kv_cache is None:
            return False

        if not kv_cache.is_active:
            resumed = kv_cache.resume(self._stream.cuda_stream, is_decoding=True)
            if self._disagg_gen_fit_gate is not None:
                self._disagg_gen_fit_gate.note_resident_resumed(resumed)
            if not resumed:
                return False
            self._restore_page_index_bufs(req.py_request_id, kv_cache)
        elif not kv_cache.enter_decode():
            return False

        if not self._ensure_generation_beam_width(req, kv_cache):
            return False

        request_id = req.py_request_id
        draft_slots = self._generation_draft_slots(req)
        self._allocated_draft_lens.pop(request_id, None)
        is_helix_req = self._has_cp_helix and not req.is_dummy_request
        if is_helix_req:
            self._set_helix_rank_fields(req)
        pre_capacity = kv_cache.capacity
        new_capacity = pre_capacity + 1 + draft_slots
        if self._kvcm_timer is None:
            grown = kv_cache.resize(new_capacity)
        else:
            grown = self._kvcm_timer.call("grow", kv_cache, kv_cache.resize, new_capacity)
        if not grown:
            return False
        self._fill_fresh_kv_pages(req.py_request_id)
        self._log_window_crossing(req, kv_cache, pre_capacity, new_capacity, "generation")
        if is_helix_req:
            # Commit only on success so a same-pass retry recomputes the
            # same step instead of skipping one.
            req.py_helix_decode_group_index += 1
        self._allocated_draft_lens[request_id] = draft_slots
        self._step_draft_lens.setdefault(request_id, deque()).append(draft_slots)
        return True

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
        request_id = req.py_request_id
        draft_slots = self._allocated_draft_lens.pop(request_id, None)
        if draft_slots is None:
            return
        step_widths = self._step_draft_lens.get(request_id)
        if step_widths:
            step_widths.pop()
        kv_cache = self.kv_cache_map.get(request_id)
        if kv_cache is None or not kv_cache.is_active:
            return
        if self._has_cp_helix and not req.is_dummy_request and req.py_helix_decode_group_index > 0:
            # The forward pass for this step is skipped; give the step back.
            req.py_helix_decode_group_index -= 1
        reverted_cap = kv_cache.capacity - 1 - draft_slots
        if reverted_cap < 0:
            return
        if not kv_cache.resize(reverted_cap):
            raise RuntimeError(
                f"Failed to revert KV cache capacity for request "
                f"{req.py_request_id} from {kv_cache.capacity} to "
                f"{reverted_cap}"
            )

    def revert_allocate_context(self, req: LlmRequest) -> bool:
        """Undo this iteration's context resize. False means the cache was dropped,
        not shrunk (history outran pre-resize capacity); the caller drops any draft pool.
        """
        if self._connector_reservations_enabled():
            if self.kv_connector_manager.get_prefix_reservation(req) is not None:
                self.free_resources(req)
                rewind_context_after_cache_drop(req, self.tokens_per_block)
                return False
        pre_cap = getattr(req, "py_ctx_pre_resize_cap", None)
        if pre_cap is None:
            return True
        req.py_ctx_pre_resize_cap = None
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        if kv_cache is None or not kv_cache.is_active:
            return True
        if pre_cap >= kv_cache.capacity:
            return True
        if kv_cache.history_length > pre_cap:
            self.free_resources(req)
            rewind_context_after_cache_drop(req, self.tokens_per_block)
            return False
        history_length = min(kv_cache.history_length, pre_cap)
        if not kv_cache.resize(pre_cap, history_length):
            raise RuntimeError(
                f"Failed to revert KV cache capacity for context "
                f"request {req.py_request_id} from {kv_cache.capacity} "
                f"to {pre_cap}"
            )
        if pre_cap > 0:
            kv_cache.suspend()
        return True

    def _set_page_index_bufs(self, request_id: int, kv_cache: _KVCache) -> None:
        assert kv_cache.beam_width <= self.max_beam_width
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

        try:
            kv_cache.beam_width = target_beam_width
        except OutOfPagesError:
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

        if self.sparse_metadata_batch is not None:
            index = self.index_mapper.get_index(request_id)
            self.sparse_metadata_batch.add(kv_cache, index)

    def _resume_and_restore(self, req_id: int, kv_cache, cuda_stream: int | None = None) -> bool:
        """Resume a suspended KV cache and restore its page index buffers.

        The cache is resumed onto *cuda_stream*, or onto the request's own stream
        (``_cache_stream``) when none is given. Returns True if the cache is (or
        becomes) active, False on failure.
        """
        if kv_cache.is_active:
            return True
        stream = self._cache_stream(req_id) if cuda_stream is None else cuda_stream
        if self._kvcm_timer is None:
            resumed = kv_cache.resume(stream)
        else:
            resumed = self._kvcm_timer.call("resume", kv_cache, kv_cache.resume, stream)
        if not resumed:
            return False
        self._restore_page_index_bufs(req_id, kv_cache)
        return True

    def _resume_context_cache(
        self, req: LlmRequest, kv_cache, cuda_stream: int | None = None
    ) -> bool:
        """``_resume_and_restore`` for a context chunk's cache, onto *cuda_stream* if given.

        With the context-path counters (``ctx_diag``), a resume of a
        suspended cache is counted with the cache's active pages per cache
        level just before it (those below the GPU are the pages it brings onto
        the GPU) and the host time of the call.
        """
        diag = self.ctx_diag
        if diag is None or kv_cache.is_active:
            return self._resume_and_restore(req.py_request_id, kv_cache, cuda_stream)
        pages_by_level = _active_pages_by_cache_level(kv_cache)
        start = time.perf_counter()
        resumed = self._resume_and_restore(req.py_request_id, kv_cache, cuda_stream)
        diag.context_resumed(
            not req.is_first_context_chunk,
            resumed,
            pages_by_level,
            time.perf_counter() - start,
            count_event=not self.is_draft,
        )
        return resumed

    def _setup_priority_knobs(self) -> None:
        """TRTLLM_KV_NATIVE_SWA_PRIORITY / TRTLLM_KV_PRIO_CB_STATS (both off by default; see their constants)."""
        self._prio_rank = mpi_rank()
        self._native_swa_priority = None
        # TLLM_KV_CACHE_MANAGER_V2_NATIVE_SWA_PRIORITY=1 (the GB300 recipes' name) selects the same native object.
        if (
            os.environ.get(NATIVE_SWA_PRIORITY_ENV, "0") == "1"
            or os.environ.get("TLLM_KV_CACHE_MANAGER_V2_NATIVE_SWA_PRIORITY", "") == "1"
        ):
            native_cls = _native_swa_priority_class()
            if native_cls is None:
                raise RuntimeError(
                    f"{NATIVE_SWA_PRIORITY_ENV}=1 needs the kv_cache_manager_v2 bindings with SwaEndpointPriority "
                    "(the rebuilt bindings .so); these bindings do not have it"
                )
            self._native_swa_priority = native_cls
        self._prio_cb_stats = os.environ.get(PRIO_CB_STATS_ENV, "0") == "1"
        if (self._native_swa_priority is not None or self._prio_cb_stats) and not self.is_draft:
            _PRIO_STATS.start(f"rank={self._prio_rank} pid={os.getpid()}")

    def _adopt_leased_cache(self, req: LlmRequest):
        """Take over the leased cache of *req*'s conversation, or None for the normal path."""
        if self.index_mapper.num_free_slots() == 0:
            return None  # the normal path declines too; the request retries next iteration
        entry = self._session_leases.admit(req, self._reuse_token_source(req))
        if entry is None:
            return None
        kv_cache, cell = entry[1], entry[3]
        if cell is not None:
            if getattr(self, "_native_swa_priority", None) is not None and not callable(cell[0]):
                # TRTLLM_KV_NATIVE_SWA_PRIORITY: the cache prices pages through this native object; point it at the
                # new prompt (no fork, no branch), as the Python path swaps in a fresh closure.
                cell[0].retarget(int(req.prompt_len))
            else:
                cell[0] = _swa_endpoint_priority(
                    req.prompt_len, self.tokens_per_block, self._swa_endpoint_rewind
                )
            self._lease_cells[req.py_request_id] = cell
        self.kv_cache_map[req.py_request_id] = kv_cache
        index = self.index_mapper.add_new_sequence(req.py_request_id)
        if self.sparse_metadata_batch is not None:
            self.sparse_metadata_batch.add(kv_cache, index)
        self._set_page_index_bufs(req.py_request_id, kv_cache)
        if not self.is_draft:
            # Read by the KV connector (TRTLLM_KV_SESSION_LEASE_SKIP_STORE_LOOKUP); same value on every rank.
            req.py_lease_adopted_tokens = int(kv_cache.num_committed_tokens)
        return kv_cache

    def _close_leased_cache(self, request_id: int, kv_cache: _KVCache) -> None:
        kv_cache.close()
        self._note_swa_demote(kv_cache)
        self.impl.clear_stats_excluded(request_id)

    def _retry_resize_shedding_leases(self, kv_cache: _KVCache, capacity: int) -> bool:
        """After a failed resize, close leased caches oldest first and retry."""
        while self._session_leases is not None and self._session_leases.close_oldest():
            if kv_cache.resize(capacity):
                return True
        return False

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

    def _record_branch_snapshot_point(
        self, req: LlmRequest, kv_cache: _KVCache, num_lookup_tokens: Optional[int]
    ) -> None:
        """Hook for recurrent-state managers; attention-only caches have no snapshots.

        Under TRTLLM_KV_SWA_ENDPOINT_RETIRE it takes SWA branch snapshots with the
        Mamba manager's branch-point rules (see _SwaEndpointRetirer).
        """
        retirer = self._swa_retirer
        if retirer is None:
            return
        pending, self._swa_pending_branch = self._swa_pending_branch, None
        counters = retirer.counters
        if num_lookup_tokens is None or req.is_dummy_request:
            counters["branch_skip_no_fresh_match"] += 1
            return
        if _request_conversation_id(req) is None:
            counters["branch_skip_no_conversation_id"] += 1
            # Traffic without conversation ids saves no plan; log the counters from here too.
            retirer._maybe_log()
            return
        if not retirer.is_new_conversation(req):
            counters["branch_skip_continuing_turn"] += 1
            return
        divergence = kv_cache._get_num_reusable_tokens_before_pruning()
        if divergence >= num_lookup_tokens:
            counters["branch_skip_no_divergence"] += 1
            return
        # Align down: past a block boundary the match is a partial-match child.
        point = (divergence // self.tokens_per_block) * self.tokens_per_block
        if point == 0:
            counters["branch_skip_aligned_to_zero"] += 1
            return
        if point >= req.prompt_len:
            counters["branch_skip_at_prompt_end"] += 1
            return
        retirer.record_branch_point(req.py_request_id, point)
        if point <= kv_cache.num_committed_tokens:
            # Reuse reached the fork, so its window exists; only keep it from retiring.
            counters["branch_snapshots_existing"] += 1
        elif pending is not None and pending[0] == req.py_request_id:
            pending[1].point = point
            counters["branch_snapshots_taken"] += 1
        else:
            counters["branch_skip_no_priority_callback"] += 1

    def probe_context_reuse(self, req: LlmRequest, include_claimed: bool = False) -> int | None:
        """Reusable prefix depth for this pool, without claiming pages.

        The lookup includes this pool's prompt lookahead as evidence, and the core
        applies ``reuse_match_backoff`` in the same match. A paired caller takes
        the common usable depth. ``None``: nothing to probe -- reuse is off, or the
        request already holds a settled cache claim and ``include_claimed`` is
        False. With ``include_claimed`` a held claim is probed too: the depth is
        what a fresh claim would match once that one is released (the PP stage
        agreement, ``pp_stage_agree.py``). A request holding a stage-agreement
        reservation reports the reserved depth instead of None.
        """
        if not self.enable_block_reuse:
            return None
        if req.py_request_id in self.kv_cache_map and not include_claimed:
            return reserved_depth(req)
        if self._session_leases is not None:
            leased = self._session_leases.peek(req, self._reuse_token_source(req))
            if leased is not None:
                return leased
        return self.impl.probe_reuse(
            ReuseScope(lora_id=req.lora_task_id, salt=self._derive_reuse_salt(req.cache_salt)),
            self._context_reuse_tokens(req),
        )

    def prepare_context_cache(
        self,
        req: LlmRequest,
        reuse_limit: int | None = None,
        resume: bool = True,
        claim_only: bool = False,
        resume_stream: int | None = None,
    ) -> int | None:
        """Create/resume a context cache without touching request cursors. ``reuse_limit``
        caps the claimed depth while retaining its lookahead evidence; the returned
        match lets the scheduler check both pools agree.

        ``claim_only`` (or ``resume=False``, a first chunk's PP stage-agreement
        reservation, ``pp_stage_agree.py``) stops a first chunk after the claim,
        leaving the cache suspended: it holds its matched pages without
        onboarding them (they are never dropped, but can still move to a lower
        cache tier); a later call finds it and only resumes it.
        ``resume_stream`` resumes a first chunk onto that stream instead of the
        execution stream; see ``rejoin_execution_stream``.
        """
        if req.is_first_context_chunk:
            if self.conversation_manager is not None:
                self.conversation_manager.prepare_request(req)
            kv_cache = self.kv_cache_map.get(req.py_request_id)
            self._place_on_allocation_stream(req, kv_cache)
            # Stays None when the cache was resumed rather than freshly
            # matched, which is also the case where no branch point applies.
            num_lookup_tokens = None
            if kv_cache is None and self._session_leases is not None and reuse_limit is None:
                kv_cache = self._adopt_leased_cache(req)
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
                kv_cache = self._create_kv_cache(
                    req.py_request_id,
                    req.lora_task_id,
                    tokens,
                    cache_salt=req.cache_salt,
                    is_dummy=req.is_dummy,
                    enable_request_stats=req.return_perf_metrics,
                    expected_prompt_length=(
                        req.total_input_len_cp if self._has_cp_helix else req.prompt_len
                    ),
                )
                if kv_cache is None:
                    return None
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
            if claim_only or not resume:
                return kv_cache.num_committed_tokens
            if not self._resume_context_cache(req, kv_cache, resume_stream):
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

    def _context_claim_limit(self, req: LlmRequest) -> int | None:
        """The reuse claim cap ``prepare_context`` applies to *req*, or None for none.

        Hidden-state drafters need a recomputed prompt tail: cap the reuse
        CLAIM rather than rewinding the cursor afterwards. A capped claim is
        just a shorter match, so the core materializes every page the
        recompute needs (for SWA life cycles only sink and live-window pages
        at the matched endpoint are onboarded; a cursor rewound below that
        endpoint would read and write spans with no pages behind them). The
        tail check runs first: partially constructed managers carry only the
        class-level zero tail.

        A pipeline stage agreement (``pp_stage_agree.py``) caps the claim at
        the depth every stage can reuse, and a window-bounded drafter context
        (``draft_context_window.py``) caps a first chunk's claim so that the
        inherited part of its drafter window holds only written draft rows.
        """
        limit = None
        if self._spec_recompute_tail:
            limit = _spec_recompute_claim_limit(
                req,
                tail=self._spec_recompute_tail,
                tokens_per_block=self.tokens_per_block,
                is_draft=self.is_draft,
            )
        pp_cap = getattr(req, "py_pp_reuse_cap", None)
        if pp_cap is not None:
            limit = pp_cap if limit is None else min(limit, pp_cap)
        guard = self._draft_context_guard if req.is_first_context_chunk else None
        if guard is not None:
            window_cap = self._draft_context_claim_limit(req, guard)
            if window_cap is not None:
                limit = window_cap if limit is None else min(limit, window_cap)
        return limit

    def claim_context(self, req: LlmRequest) -> bool:
        """Create a first context chunk's cache and claim its reusable prefix, without resuming it.

        The claim is the radix match ``prepare_context`` makes, with the same
        cap. The cache stays suspended, so no GPU page is taken; the next
        ``prepare_context`` finds it and only resumes it (eviction, onboarding,
        page locks) and settles the cursor. This lets a caller spread the two
        halves of a long prompt's admission over separate iterations. Returns
        False when no cache could be created; nothing is left behind then.
        """
        assert req.is_first_context_chunk and not req.is_disagg_generation_init_state, (
            f"req {req.py_request_id}: claim_context takes a first context chunk"
        )
        return self.prepare_context(req, resume=False)

    def side_stream(self) -> int:
        """Handle of a stream for resumes whose pages only a later step reads.

        A resume makes its cache's stream wait for the page copies it starts
        (eviction, then onboarding). Resumed here rather than on the execution
        stream, a cache leaves the steps queued meanwhile free of that wait
        until ``rejoin_execution_stream`` hands it back.
        """
        if self._side_stream is None:
            self._side_stream = torch.cuda.Stream(device=self._stream.device)
        return self._side_stream.cuda_stream

    def rejoin_execution_stream(self, req: LlmRequest) -> None:
        """Move *req*'s cache back onto the execution stream.

        Switching an active cache's stream makes the new stream wait for the
        old one, so work queued on the execution stream from here on waits for
        the copies of a resume made on ``side_stream``.
        """
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        if kv_cache is not None and kv_cache.cuda_stream != self._stream.cuda_stream:
            kv_cache.cuda_stream = self._stream.cuda_stream

    def prepare_context(
        self, req: LlmRequest, resume: bool = True, resume_stream: int | None = None
    ) -> bool:
        """Create/resume the cache and expose local or reserved reuse before budgeting.

        ``resume=False`` (a first chunk's claim: ``claim_context`` or a PP
        stage-agreement reservation) only creates the cache, suspended, and
        leaves the cursor alone. ``resume_stream``: see ``prepare_context_cache``.
        """
        assert not req.is_disagg_generation_init_state, (
            f"req {req.py_request_id}: use prepare_disagg_gen_init"
        )
        limit = self._context_claim_limit(req)
        guard = self._draft_context_guard if req.is_first_context_chunk else None
        if not resume:
            claimed = self.prepare_context_cache(req, limit, resume=False)
            if claimed is not None and guard is not None:
                self._note_draft_context_claim(req, guard, claimed)
            return claimed is not None
        if resume_stream is None:
            reused = self.prepare_context_cache(req, limit)
        else:
            reused = self.prepare_context_cache(req, limit, resume_stream=resume_stream)
        if reused is None:
            return False
        # First chunk only: num_committed_tokens holds at the initial prefix
        # until context end, so reapplying later would rewind the cursor.
        if req.is_first_context_chunk and self.enable_block_reuse:
            _settle_context_cursor(req, reused, self.tokens_per_block)
        if guard is not None:
            self._note_draft_context_claim(req, guard, min(reused, req.context_current_position))
            if self._draft_context_held_keys:
                guard.release(req)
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
        if self._has_cp_helix and not req.is_dummy_request:
            raise ValueError(
                "resize_context is not helix-aware: its rank-local chunk "
                "target would under-size the global ledger. Helix requests "
                "are disagg-generation-only and must never take the context "
                "path."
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
        resize_args = (capacity, history) if history is not None else (capacity,)
        if self._kvcm_timer is None:
            success = kv_cache.resize(*resize_args)
        else:
            success = self._kvcm_timer.call("ctx_chunk", kv_cache, kv_cache.resize, *resize_args)
        if not success and history is None:
            success = self._retry_resize_shedding_leases(kv_cache, capacity)
        if not success:
            logger.debug(
                f"[KVCacheManagerV2] request {req.py_request_id} failed to resize KV cache "
                f"from {pre_cap} to {capacity} tokens on the context path "
                f"(context_current_position={req.context_current_position}, "
                f"num_tokens={num_tokens})"
            )
            if reservation is not None:
                self.free_resources(req)
                rewind_context_after_cache_drop(req, self.tokens_per_block)
            elif req.is_first_context_chunk:
                kv_cache.suspend()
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
        if kv_cache is None or not self._resume_context_cache(req, kv_cache):
            return False

        target = req.context_current_position + num_tokens + self._kv_alloc_extra_tokens
        return kv_cache.resize(max(kv_cache.capacity, target))

    def _disagg_gen_init_target(self, req: LlmRequest) -> tuple[int, int]:
        """Return ``(capacity, history_length)`` a disagg generation-init allocates.

        ``prompt_len`` is the full incoming prompt length, robust to block
        reuse (which may leave a non-zero context_current_position). Helix
        requests carry the rank-local strided slice in prompt_len; the global
        ledger sizes off the full prompt instead.
        """
        prompt_len = req.total_input_len_cp if self._has_cp_helix else req.prompt_len
        target = prompt_len + get_draft_token_length(req) + self._kv_alloc_extra_tokens
        return target, prompt_len

    @property
    def disagg_gen_fit_gate(self) -> Optional[DisaggGenFitGate]:
        """The opt-in generation-init fit gate, or None when it is off.

        The scheduler reads it to keep generation-init admission in arrival
        order within a pass (``disagg_gen_fit_gate.py``).
        """
        return self._disagg_gen_fit_gate

    def _make_disagg_gen_fit_gate(self, max_util_for_resume: float) -> Optional[DisaggGenFitGate]:
        """Build the generation-init fit gate when TLLM_KV_DISAGG_GEN_FIT_GATE is set."""
        u_hi = parse_disagg_gen_fit_gate()
        if u_hi is None:
            return None
        if self.is_draft:
            logger.info(
                f"[disagg-gen-fit-gate] {DISAGG_GEN_FIT_GATE_ENV}={u_hi} ignored: "
                "this is the draft KV cache manager"
            )
            return None
        mapping = self.mapping
        if mapping.pp_size > 1:
            # Every stage has its own pool totals and a follower re-runs the scheduler on
            # them: a stage that refused a generation-init its leader admitted would hold no
            # cache for the prompt it receives.
            logger.warning(
                f"[disagg-gen-fit-gate] {DISAGG_GEN_FIT_GATE_ENV}={u_hi} ignored: pipeline "
                f"parallelism (pp_size={mapping.pp_size}) needs one decision for every stage"
            )
            return None
        totals = [int(s.total) for s in self._get_storage_statistics(CacheLevel(GPU_LEVEL))]
        if mapping.world_size > 1 and not mapping.enable_attention_dp:
            # Every rank decides alone, which is one decision only while every rank sees the
            # same pool. Check the totals once, here; the used counts follow the same
            # schedule on every rank.
            all_totals = Distributed.get(mapping).allgather(totals)
            if any(list(other) != totals for other in all_totals):
                raise ValueError(
                    f"[disagg-gen-fit-gate] {DISAGG_GEN_FIT_GATE_ENV} needs the same GPU pages "
                    f"per pool group on every rank, got {all_totals}"
                )
        if max_util_for_resume < u_hi:
            logger.warning(
                f"[disagg-gen-fit-gate] max_util_for_resume {max_util_for_resume:.4f} is below "
                f"U_hi {u_hi:.4f}: the resume gate still refuses a generation-init above "
                "max_util_for_resume. Set both to the same value."
            )
        reserve = disagg_gen_fit_gate_reserve()
        logger.info(
            f"[disagg-gen-fit-gate] enabled: U_hi={u_hi:.4f} fifo "
            f"max_util_for_resume={max_util_for_resume:.4f} reserve={reserve:.4f} "
            f"tokens_per_block={self.tokens_per_block} gpu_pages_per_pool_group={totals}"
        )
        gate = DisaggGenFitGate(u_hi, name=f" rank={mpi_rank()}", reserve=reserve)
        gate.free_probe = self._disagg_gen_fit_gate_free_pages
        return gate

    def _disagg_gen_fit_gate_free_pages(self) -> list[int]:
        """GPU pages per pool group that are neither used nor evictable (the gate's margin)."""
        return [
            int(s.total) - int(s.unavailable)
            for s in self._get_storage_statistics(CacheLevel(GPU_LEVEL))
        ]

    def _disagg_gen_init_page_demand(self, req: LlmRequest) -> list[int]:
        """GPU pages per pool group that ``prepare_disagg_gen_init`` allocates for *req*.

        The core's own slot count for one fresh cache resized to the
        generation-init target with history at the prompt end: full-attention
        life cycles take every block, sliding-window ones only the blocks of
        their live window. Pages a matched reuse prefix would supply, or that a
        suspended cache left by an earlier refused attempt still holds, are not
        subtracted (the generation server runs without block reuse), so the
        demand is never below what the resize takes.
        """
        target, prompt_len = self._disagg_gen_init_target(req)
        batch = BatchDesc(
            [KVCacheDesc(capacity=target, history_length=prompt_len, prompt_length=prompt_len)]
        )
        return [
            int(slots)
            for slots in _introspection.compute_slots_for_batch(
                self.impl, batch, self.tokens_per_block
            )
        ]

    def _disagg_gen_init_fits(self, req: LlmRequest, gate: DisaggGenFitGate) -> bool:
        """Whether the fit gate admits *req* at the current GPU pool usage."""
        if req.is_dummy or self.has_active_cache(req):
            # A dummy never takes this path in serving, and an active cache has
            # its pages already: nothing new to fit.
            return True
        stats = self._get_storage_statistics(CacheLevel(GPU_LEVEL))
        used = [int(s.unavailable) for s in stats]
        total = [int(s.total) for s in stats]
        admit = gate.check(
            used, self._disagg_gen_init_page_demand(req), total, request_id=req.py_request_id
        )
        if not admit:
            logger.debug(
                f"[disagg-gen-fit-gate] request {req.py_request_id} refused: "
                f"used {used} total {total} U_hi {gate.u_hi}"
            )
        return admit

    def prepare_disagg_gen_init(self, req: LlmRequest) -> bool:
        """Prepare KV cache for a disagg generation init request.

        Allocates capacity for the full prompt (+ draft) and sets
        ``kv_cache.history_length`` to ``prompt_len``. Returns True on
        success, False if preparation or resize failed (cache is suspended
        on resize failure) or the opt-in fit gate refused the request (no
        cache is created then).
        """
        gate = self._disagg_gen_fit_gate
        if gate is not None and not self._disagg_gen_init_fits(req, gate):
            return False
        # rt_post_budget: allocated in / waiting for a post-launch slot
        _g = getattr(self, "_rt_gate", None)
        if _g is not None:
            _r = _g(req)
            if _r is not None:
                return _r
        reused = self.prepare_context_cache(req)
        if reused is None:
            return False
        # Deliberately no claim cap here: a disagg generation-init request
        # receives its prompt KV from the context worker and never runs a
        # prefill forward on this engine, so there is no drafter hidden state
        # to recover. A DFlash drafter's prompt window arrives in the same
        # pages when its draft layers share this manager (disagg draft window).
        if self.enable_block_reuse:
            _settle_context_cursor(req, reused, self.tokens_per_block)

        kv_cache = self.kv_cache_map.get(req.py_request_id)
        if kv_cache is None:
            return False

        target, prompt_len = self._disagg_gen_init_target(req)
        capacity = max(kv_cache.capacity, target)
        pre_cap = kv_cache.capacity
        # A request that ``prepare_disagg_gen_init_step`` grew part of the way
        # keeps the capacity it had before admission.
        stepped_pre_cap = getattr(req, "py_disagg_gen_init_pre_cap", None)
        if stepped_pre_cap is not None:
            pre_cap = stepped_pre_cap

        if self._kvcm_timer is None:
            success = kv_cache.resize(capacity, prompt_len)
        else:
            success = self._kvcm_timer.call(
                "admit", kv_cache, kv_cache.resize, capacity, prompt_len
            )
        if not success:
            if req.is_first_context_chunk:
                kv_cache.suspend()
            return False
        if stepped_pre_cap is not None:
            req.py_disagg_gen_init_pre_cap = None
        self._fill_fresh_kv_pages(req.py_request_id)
        self._log_window_crossing(req, kv_cache, pre_cap, capacity, "disagg_gen_init")
        req.py_ctx_pre_resize_cap = pre_cap if capacity > pre_cap else None
        # RDMA cannot observe cache-stream ordering. Capture readiness here so
        # receive publication waits for admission's copies and recycled-slot
        # dependencies without waiting for later execution-stream work.
        ready = torch.cuda.Event()
        ready.record(self._stream)
        self._disagg_receive_ready[req.py_request_id] = ready
        if gate is not None:
            gate.note_admitted(req.py_request_id)
        return True

    def prepare_disagg_gen_init_step(
        self, req: LlmRequest, max_tokens: int
    ) -> tuple[Optional[bool], int]:
        """Run ``prepare_disagg_gen_init`` in bounded steps of capacity growth.

        The first call runs the fit gate and creates the cache as the one-shot
        path does. Each call then grows the capacity by at most ``max_tokens``,
        keeping the history at the new capacity (never past the prompt), so a
        sliding-window life cycle holds only its live window while it grows.
        The call that reaches the target finishes exactly as
        ``prepare_disagg_gen_init``: resize to the target with the history at
        the prompt end, fresh-page fill, readiness event, fit-gate note.

        Returns ``(status, grown)``: status True when the request is prepared,
        None when it needs another call, False on refusal or failure (the cache
        is suspended on a resize failure, as in the one-shot path); ``grown`` is
        the capacity this call added, in tokens.

        A call after a failure resumes where the one-shot path would: a cache
        left suspended by a failed resize (or suspended by anyone else while it
        grew) goes through the fit gate and ``prepare_context_cache`` again,
        which resumes it, and growth continues from its capacity.
        """
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        if kv_cache is None or not kv_cache.is_active:
            gate = self._disagg_gen_fit_gate
            if gate is not None and not self._disagg_gen_init_fits(req, gate):
                return False, 0
            reused = self.prepare_context_cache(req)
            if reused is None:
                return False, 0
            kv_cache = self.kv_cache_map.get(req.py_request_id)
            if kv_cache is None or not kv_cache.is_active:
                return False, 0
            if getattr(req, "py_disagg_gen_init_pre_cap", None) is None:
                # First creation; a resumed cache keeps its pre-admission capacity.
                if self.enable_block_reuse:
                    _settle_context_cursor(req, reused, self.tokens_per_block)
                req.py_disagg_gen_init_pre_cap = kv_cache.capacity
        target, prompt_len = self._disagg_gen_init_target(req)
        start_cap = kv_cache.capacity
        step_cap = start_cap + max(max_tokens, self.tokens_per_block)
        if step_cap >= target:
            return self._finish_disagg_gen_init(req, kv_cache, target, prompt_len), max(
                0, target - start_cap
            )
        if not kv_cache.resize(step_cap, min(prompt_len, step_cap)):
            if req.is_first_context_chunk:
                kv_cache.suspend()
            return False, 0
        return None, step_cap - start_cap

    def _finish_disagg_gen_init(
        self, req: LlmRequest, kv_cache, target: int, prompt_len: int
    ) -> bool:
        """Last step of ``prepare_disagg_gen_init_step``: the one-shot path's tail."""
        pre_cap = getattr(req, "py_disagg_gen_init_pre_cap", None)
        if pre_cap is None:
            pre_cap = kv_cache.capacity
        capacity = max(kv_cache.capacity, target)
        if not kv_cache.resize(capacity, prompt_len):
            if req.is_first_context_chunk:
                kv_cache.suspend()
            return False
        req.py_disagg_gen_init_pre_cap = None
        self._fill_fresh_kv_pages(req.py_request_id)
        self._log_window_crossing(req, kv_cache, pre_cap, capacity, "disagg_gen_init")
        req.py_ctx_pre_resize_cap = pre_cap if capacity > pre_cap else None
        ready = torch.cuda.Event()
        ready.record(self._stream)
        self._disagg_receive_ready[req.py_request_id] = ready
        gate = self._disagg_gen_fit_gate
        if gate is not None:
            gate.note_admitted(req.py_request_id)
        return True

    def take_disagg_receive_ready(self, req: LlmRequest) -> torch.cuda.Event | None:
        """Hand over the readiness event recorded at ``req``'s disagg admission.

        The caller then owns the ordering guarantee: the receive destination
        may be published only after the event completes. ``prepare_resources``
        does not wait on a taken event.
        """
        return self._disagg_receive_ready.pop(req.py_request_id, None)

    # -- cross-instance prefix pull (TLLM_KV_PREFIX_PULL, prefix_pull.py) -------------------------

    def prefix_export_claim(self, req: LlmRequest) -> int | None:
        """Claim ``req``'s reusable prefix for a cross-instance export; no forward follows.

        The claim is the ordinary context reuse match under the caps a local context request gets
        (hidden-state recompute tail, drafter-window guard), so the core onboards host and store
        pages and prunes sliding-window life cycles to an endpoint whose pages exist. The cache
        holds the pages until ``prefix_export_release``; it commits nothing and its match is not
        counted as user-visible reuse. The IndexMapper slot is released at once (a send reads the
        cache's own page indices).

        Returns the block-aligned claimed depth, or None when nothing was claimed (the request
        then holds nothing).
        """
        if not self.enable_block_reuse or self.is_draft:
            return None
        limit = None
        if self._spec_recompute_tail:
            limit = _spec_recompute_claim_limit(
                req,
                tail=self._spec_recompute_tail,
                tokens_per_block=self.tokens_per_block,
                is_draft=self.is_draft,
            )
        guard = self._draft_context_guard
        if guard is not None:
            # The export writes no drafter rows, so the claim is capped but not noted.
            window_cap = self._draft_context_claim_limit(req, guard, count=False)
            guard.release(req)
            if window_cap is not None:
                limit = window_cap if limit is None else min(limit, window_cap)
        kv_cache = self._create_kv_cache(
            req.py_request_id,
            req.lora_task_id,
            self._context_reuse_tokens(req, limit),
            cache_salt=req.cache_salt,
            expected_prompt_length=req.prompt_len,
        )
        if kv_cache is None:
            return None
        kv_cache.cuda_stream = self._stream.cuda_stream
        kv_cache.stop_committing()
        kv_cache.drop_cached_token_attribution()
        if not self._resume_and_restore(req.py_request_id, kv_cache):
            self.free_resources(req)
            return None
        self.release_index_slot(req.py_request_id)
        depth = kv_cache.num_committed_tokens // self.tokens_per_block * self.tokens_per_block
        if depth == 0:
            self.free_resources(req)
            return None
        ready = torch.cuda.Event()
        ready.record(self._stream)
        self._prefix_export_ready[req.py_request_id] = ready
        return depth

    def prefix_export_ready(self, req: LlmRequest) -> bool:
        """Whether the export claim's onboarding copies have completed (non-blocking)."""
        ready = self._prefix_export_ready.get(req.py_request_id)
        return ready is None or ready.query()

    def prefix_export_release(self, req: LlmRequest, demote: bool) -> tuple[int, int]:
        """Release an export claim; with ``demote`` mark the exported chain evict-first.

        The core demotes only blocks no other request holds, so a prefix that another request on
        this instance still uses stays where it is. Returns (planned, demoted) block counts.
        """
        self._prefix_export_ready.pop(req.py_request_id, None)
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        handle = None
        if demote and kv_cache is not None and kv_cache.num_committed_tokens > 0:
            handle = kv_cache.plan_committed_chain_demote(0)
        self.free_resources(req)
        if handle is None:
            return 0, 0
        result = handle.demote()
        return int(result[0]), int(result[1])

    def prefix_import_mark_unvouched(
        self, req: LlmRequest, local_tokens: int, reader_prompt_len: int
    ) -> int:
        """Mark the draft rows of an imported prefix that its source did not vouch for.

        ``req`` holds the imported prefix (its prompt is the imported tokens), ``local_tokens`` is
        this cache's own matched depth below it and ``reader_prompt_len`` the prompt length of the
        request the prefix was imported for. A window-bounded drafter context writes only the last
        rows of each prompt, and the drafter-context guard knows which rows are unwritten only
        from its own notes, which imported pages lack. The source's export claim was capped over
        the importing prompt's drafter window, so only the imported blocks below that window are
        marked (``unvouched_import_blocks``). No-op without the guard. Returns the blocks marked.
        """
        guard = self._draft_context_guard
        if guard is None:
            return 0
        first, end = unvouched_import_blocks(
            local_tokens,
            req.prompt_len,
            reader_prompt_len,
            guard.read_tokens,
            self.tokens_per_block,
        )
        if end <= first:
            return 0
        tokens, seed = self._draft_context_scope(req)
        return guard.mark_blocks(tokens, first, end, seed)

    def get_history_length(self, req: LlmRequest) -> int | None:
        """Return the cache's current history_length, or None if no cache.

        Exposes the per-request SWA history watermark so callers
        (e.g., the disagg transceiver) can verify scheduler/cache contracts
        without reaching into ``kv_cache_map`` directly.
        """
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        if kv_cache is None:
            return None
        return kv_cache.history_length

    def extend_capacity_for_tokens(self, request: LlmRequest) -> None:
        """Extend KV cache capacity for the CUDA-graph padding delta.

        ``try_allocate_generation`` allocated capacity for the schedule-reduced
        draft length.  After padding restores ``py_draft_tokens`` to the static
        max, we must extend by exactly the difference so that the subsequent
        rewind (which operates on the padded length) does not underflow.

        The delta is computed from ``_allocated_draft_lens`` (recorded by
        ``try_allocate_generation``) vs the current draft length (post-padding).
        """
        allocated = self._allocated_draft_lens.get(request.py_request_id)
        if allocated is None:
            return
        current_draft_len = get_draft_token_length(request)
        delta = current_draft_len - allocated
        if delta <= 0:
            return
        kv_cache = self.kv_cache_map[request.py_request_id]
        new_capacity = kv_cache.capacity + delta
        success = kv_cache.resize(new_capacity)
        if not success:
            raise ValueError(
                f"Failed to extend capacity of KV cache for request "
                f"{request.py_request_id} by {delta} tokens "
                f"(target capacity {new_capacity})"
            )
        self._allocated_draft_lens[request.py_request_id] = current_draft_len
        step_widths = self._step_draft_lens.get(request.py_request_id)
        if step_widths:
            step_widths[-1] = current_draft_len

    def suspend_request(self, req: LlmRequest) -> None:
        """Suspend a request's KV cache, allowing pages to migrate to a secondary tier."""
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        if kv_cache is not None and kv_cache.is_active:
            if self._kv_round_trip is not None:
                if self._kv_round_trip.gen_holds(req):
                    # KV round trip: a context rank may be copying this request's prompt pages; they stay resident.
                    return
                # KV round trip: suspend / resume move the pages a return would copy back; the chain is dropped instead.
                # False: a READY went out since the check above; the pages stay.
                if self._kv_round_trip.gen_note_suspend(req) is False:
                    return
            kv_cache.suspend()
            if self._disagg_gen_fit_gate is not None and req.is_generation_in_progress_state:
                self._disagg_gen_fit_gate.note_resident_suspended()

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
        """True when a suspended page has somewhere to be evicted to."""
        return len(self.impl.cache_tier_list) > 1

    def available_pages_per_level(self) -> list[list[int]]:
        """Free plus evictable slots of every pool group, per cache level (GPU first).

        Read by the PP stage agreement (``TLLM_PP_STAGE_AGREE=1``) around a
        reservation to log what one reserved prefix pins on this stage, and to
        decide whether a further reservation leaves room for a chunk.
        """
        return [
            [int(stats.available) for stats in self._get_storage_statistics(CacheLevel(level))]
            for level in range(len(self.impl.cache_tier_list))
        ]

    def has_room_for_context_tokens(self, num_tokens: int) -> bool:
        """Whether one more context chunk of ``num_tokens`` tokens could get pages
        while every held page stays where it is.

        ``TLLM_PP_STAGE_AGREE=1`` only (``KVCacheV2Scheduler.reservation_leaves_chunk_room``).
        On every cache level each pool group needs a free or evictable slot per
        block the chunk touches, for each attention life cycle it serves: the
        chunk's new pages are taken on GPU, and the pages they evict move down,
        so a lower level needs the room too. This is an upper bound of the real
        demand (a sliding-window life cycle may need fewer pages), so the answer
        errs towards "no room".
        """
        blocks = -(-num_tokens // self.tokens_per_block) + 1
        attention_life_cycles = {
            life_cycle_id: pool_group_id
            for life_cycle_id, (pool_group_id, _, kind) in self._stats_life_cycle_metadata().items()
            if kind == "attention"
        }
        demand_per_level = [defaultdict(int) for _ in self.impl.cache_tier_list]
        for pool_group_id in attention_life_cycles.values():
            demand_per_level[GPU_LEVEL][pool_group_id] += blocks
        for pool_group_id, life_cycle_ids in self._cold_pool_group_membership():
            need = blocks * len(attention_life_cycles.keys() & set(life_cycle_ids))
            for level in range(1, len(demand_per_level)):
                demand_per_level[level][pool_group_id] += need
        available = self.available_pages_per_level()
        if self._kv_round_trip is not None:
            # The return slot reserve refills from the GPU pool group of full attention.
            for pool_group_id in demand_per_level[GPU_LEVEL]:
                available[GPU_LEVEL][pool_group_id] -= self._kv_round_trip.deficit_slots(
                    pool_group_id
                )
        return all(
            available[level][pool_group_id] >= need
            for level, demand in enumerate(demand_per_level)
            for pool_group_id, need in demand.items()
        )

    def pp_admission_snapshot(self):
        """The GPU pool constraints a pipeline-parallel follower reports to the first rank.

        ``TRTLLM_PP_DFLASH_CONTEXT=1`` with ``TLLM_PP_STAGE_AGREE=1`` only
        (``pp_admission.py``): the first rank admits a new prompt only while
        every follower's constraints have room for it. One constraint per GPU
        pool group, listing the attention life cycles whose chunks take its
        slots (the grouping ``has_room_for_context_tokens`` charges), with its
        free plus evictable slots, the slots left below
        ``max_util_for_resume`` (``_resume_gate_refuses``) and the tokens a
        request is allocated beyond its history. The levels below the GPU are
        left out: a chunk's new pages evict reusable pages, which stay
        evictable on the level below, so they take no room there that free
        plus evictable counts. Side-effect free; the pool layout is computed
        once, the statistics are read on every call.

        Returns:
            A ``pp_admission.StageSnapshot``.
        """
        from ..pp_admission import Constraint, StageSnapshot

        layout = self._pp_admission_layout
        if layout is None:
            layout = self._pp_admission_layout = self._build_pp_admission_layout()
        max_util = float(self.impl.init_config.max_util_for_resume)
        extra_tokens = int(self._kv_alloc_extra_tokens)
        constraints = []
        for pool_group_id, stats in enumerate(self._get_storage_statistics(CacheLevel(GPU_LEVEL))):
            total, available = int(stats.total), int(stats.available)
            if self._kv_round_trip is not None:
                # Slots the return slot reserve still refills (and a follower's GPU return budget).
                available -= self._kv_round_trip.deficit_slots(pool_group_id)
            # One slot of margin for the float comparison of the gate.
            margin = math.ceil(total * (1.0 - max_util)) + 1
            constraints.append(
                Constraint(
                    available,
                    available - margin,
                    total - margin,
                    layout.get(pool_group_id, ()),
                    extra_tokens,
                )
            )
        return StageSnapshot(self.tokens_per_block, tuple(constraints))

    def _build_pp_admission_layout(self) -> dict:
        """Per GPU pool group, the window bound of every attention life cycle it
        serves (None for full attention), for ``pp_admission_snapshot``.

        A sliding-window life cycle holds at most its sink blocks plus the
        blocks its live interval (the window plus the generation headroom,
        ``AttnLifeCycle.get_stale_range``) touches at any page offset, and never
        less than the window plus one block of alignment.
        """
        tokens_per_block = self.tokens_per_block
        headroom = int(self._generation_kv_capacity_headroom)
        layers = self.kv_cache_manager_py_config.layers
        layout = {}
        for life_cycle_id, (pool_group_id, _, kind) in sorted(
            self._stats_life_cycle_metadata().items()
        ):
            if kind != "attention":
                continue
            layer = layers[int(self.impl.layer_grouping[life_cycle_id][0])]
            window = getattr(layer, "window_size", None)
            if window is None:
                bound = None
            else:
                window = int(window)
                sink = getattr(layer, "num_sink_tokens", None) or 0
                live = max(
                    math.ceil((window + headroom - 2) / tokens_per_block),
                    math.ceil(window / tokens_per_block),
                )
                bound = math.ceil(sink / tokens_per_block) + live + 1
            layout[pool_group_id] = layout.get(pool_group_id, ()) + (bound,)
        return layout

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

    def has_active_cache(self, req: LlmRequest) -> bool:
        """Whether *req* already holds an ACTIVE cache in this pool.

        Cheap and side-effect-free. The scheduler uses it to prove that
        re-running ``prepare_context`` for *req* would be a no-op (no fresh
        reuse claim, no resume), which is one precondition for skipping the
        request's per-iteration admission work entirely.
        """
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        return kv_cache is not None and kv_cache.is_active

    def _resume_gate_refuses(self) -> bool:
        """Side-effect-free preview of ``_KVCache.resume``'s utilization gate.

        The exact first check ``resume`` makes on BOTH backends: the maximum
        GPU-level pool-group utilization compared against
        ``max_util_for_resume`` (python ``_core/_kv_cache.py::resume`` and C++
        ``kvCache.cpp::KvCache::resume`` implement the same refusal).
        ``storage_utilization`` dispatches to whichever backend is loaded, and
        the threshold is read from the impl's own config so the comparison
        uses the very value the gate compares against. Empty utilization (no
        pool groups) mirrors the C++ treatment: not refused.
        """
        utilization = _introspection.storage_utilization(self.impl, GPU_LEVEL)
        if not utilization:
            return False
        return max(utilization) > self.impl.init_config.max_util_for_resume

    def gpu_utilization_per_pool_group(self) -> list[float]:
        """GPU utilization of every pool group, as ``KvCache::resume`` gates it (diagnostics only).

        Read by a pipeline-parallel follower that released reservations before
        adopting the first rank's batch (``TLLM_PP_FOLLOWER_EARLY_RELEASE=1``,
        ``pp_stage_agree.py``) to log the utilization it adopts at. Side-effect
        free.
        """
        return [
            round(float(value), 4)
            for value in _introspection.storage_utilization(self.impl, GPU_LEVEL)
        ]

    def admission_state(self, req: LlmRequest) -> str:
        """One line on this pool's state for admitting ``req`` now (diagnostics only).

        Read by a pipeline-parallel follower that cannot adopt a context chunk
        the first rank scheduled (``TLLM_PP_ADOPT_IN_ADMISSION_ORDER=1``,
        ``pp_stage_agree.py``): the GPU utilization of every pool group against
        ``max_util_for_resume`` (``_resume_gate_refuses``: a suspended cache is
        not resumed above it, whatever room is left), the free plus evictable
        slots per cache level and pool group, and the state of the request's
        cache. Side-effect free.
        """
        utilization = [
            round(float(value), 4)
            for value in _introspection.storage_utilization(self.impl, GPU_LEVEL)
        ]
        threshold = float(self.impl.init_config.max_util_for_resume)
        gate = "refused" if utilization and max(utilization) > threshold else "allowed"
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        if kv_cache is None:
            cache = "no cache"
        else:
            cache = (
                f"cache {'active' if kv_cache.is_active else 'suspended'}, "
                f"{kv_cache.num_committed_tokens} committed tokens, "
                f"capacity {kv_cache.capacity}"
            )
        return (
            f"KV pool: GPU utilization per pool group {utilization}, "
            f"max_util_for_resume {threshold:.3f} (a resume is {gate} now); "
            "free + evictable slots per cache level and pool group "
            f"{self.available_pages_per_level()}; request {req.py_request_id}: {cache}"
        )

    def mirror_admission_certainly_blocked(self, req: LlmRequest) -> bool:
        """Whether ``admit_mirror(req)`` would certainly be refused right now.

        A cheap O(1), side-effect-free preview for the scheduler: True only
        when *req* already has a SUSPENDED mirror whose resume the
        ``max_util_for_resume`` gate would refuse (``_resume_gate_refuses``).
        False in every other case — no mirror yet (creating one is a side
        effect the real admission must keep), mirror already active (admission
        is a no-op success), or utilization at/below the gate (the resume
        could succeed).

        One-sided by construction: True implies ``admit_mirror`` would return
        False, so a caller acting on it can never change a scheduling
        decision — only skip work whose outcome is already determined.
        """
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        if kv_cache is None or kv_cache.is_active:
            return False
        return self._resume_gate_refuses()

    # ---- prepare_resources ----

    def _life_cycle_by_layer_group(self) -> List[AttnLifeCycle]:
        """Attention life cycle per layer group.

        Every layer in a group shares one life cycle, which is how
        ``impl.layer_grouping`` partitions layers, so the first layer describes
        the group. A group with no window -- full attention, or a group whose
        layers carry no window at all -- yields an empty stale range.
        """
        if self._connector_life_cycle_by_group is None:
            layers = self.kv_cache_manager_py_config.layers
            self._connector_life_cycle_by_group = [
                AttnLifeCycle.make(
                    getattr(layer, "window_size", None),
                    getattr(layer, "num_sink_tokens", None),
                    self.tokens_per_block,
                )
                for layer in (layers[int(layer_ids[0])] for layer_ids in self.impl.layer_grouping)
            ]
        return self._connector_life_cycle_by_group

    def _stale_block_range(self, layer_group_id: int, history_length: int) -> Tuple[int, int]:
        """Block ordinals ``[start, end)`` that ``layer_group_id`` no longer reads.

        The cache's own life cycle decides this, so the connector's view and the
        allocator's cannot drift. ``start`` is not 0 whenever attention sinks are
        configured: the first ``num_sink_tokens`` stay live however far below the
        window they fall, and masking them would hide from the connector pages
        attention still reads.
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
        return self.get_page_indices_by_layer_group_for_id(request.py_request_id)

    def get_page_indices_by_layer_group_for_id(
        self, request_id: int, mask_stale: bool = True
    ) -> List[List[int]]:
        """`get_page_indices_by_layer_group` by request id, on this rank's own slots.

        Slot choice is rank-local: a recycled slot whose last GPU use has
        finished is preferred over a never-used one, and that depends on this
        rank's GPU progress. Tensor-parallel ranks therefore agree on which
        blocks a request holds but not always on their slots, and a connector
        that receives rank 0's indices maps them back through this.

        ``mask_stale=False`` returns the slots attached at every ordinal, without
        masking the blocks the window has passed: a translation from another
        rank's slot has to find whatever that rank handed out.
        """
        kv_cache = self.kv_cache_map.get(request_id)
        if kv_cache is None:
            return [[] for _ in range(len(self.impl.layer_grouping))]
        if mask_stale and _PAGE_DELTA_MODE:
            return self._page_indices_from_rows(kv_cache, ())
        # A module function, not a method: tests drive this method unbound on a stand-in manager (pgfix_fast).
        return _full_page_table(self, kv_cache, mask_stale)

    def _full_page_indices(self, kv_cache, mask_stale: bool = True) -> List[List[int]]:
        """The page table of ``kv_cache`` per layer group, from the full query."""
        return _full_page_table(self, kv_cache, mask_stale)

    def get_page_indices_by_layer_group_from(
        self, request: LlmRequest, starts: Sequence[int]
    ) -> List[List[int]]:
        """``get_page_indices_by_layer_group(request)[g][starts[g]:]`` for every layer group ``g``.

        A connector that has reported the first ``starts[g]`` ordinals of each group needs only the rest; a group
        past the end of ``starts`` starts at 0. With `PAGE_DELTA_ENV` the suffix is read from the published rows, so
        a step costs the new blocks rather than the whole table; without it, the full table is sliced.
        """
        kv_cache = self.kv_cache_map.get(request.py_request_id)
        if kv_cache is None:
            return [[] for _ in range(len(self.impl.layer_grouping))]
        if not _PAGE_DELTA_MODE:
            full = self._full_page_indices(kv_cache)
            return [indices[_start(starts, g) :] for g, indices in enumerate(full)]
        return self._page_indices_from_rows(kv_cache, starts)

    def _page_indices_from_rows(self, kv_cache, starts: Sequence[int]) -> List[List[int]]:
        """`PAGE_DELTA_ENV`: the masked page table of ``kv_cache`` from ``starts[g]`` on, per group, read from the
        published rows.

        A published row entry is the slot of the page the cache holds a lock on at that ordinal, which is the
        unmasked table's entry (see `lookup_local_page_indices_for_id`). An ordinal the row publishes no slot for
        (BAD) may still have a page attached: inside the stale range the mask writes BAD whatever is attached, so
        only a BAD at a live ordinal sends the group to the full query. Mode 2 also runs the full query for every
        group, counts groups that differ and returns the full query's answer.
        """
        num_groups = len(self.impl.layer_grouping)
        history_length = kv_cache.history_length
        num_blocks = int(kv_cache.num_blocks)
        verify = _PAGE_DELTA_MODE >= 2
        full = self._full_page_indices(kv_cache) if verify else None
        out: List[List[int]] = []
        fallbacks = mismatches = 0
        for layer_group_id in range(num_groups):
            start = _start(starts, layer_group_id)
            stale_start, stale_end = self._stale_block_range(layer_group_id, history_length)
            row = np.asarray(kv_cache.get_base_page_indices(layer_group_id))
            begin = min(start, num_blocks)
            suffix = np.array(row[begin:num_blocks], dtype=np.int64)
            lo, hi = max(begin, stale_start), min(stale_end, num_blocks)
            live_bad = suffix == BAD_PAGE_INDEX
            if lo < hi:
                live_bad[lo - begin : hi - begin] = False
            if len(suffix) != num_blocks - begin or bool(live_bad.any()):
                fallbacks += 1
                if full is None:  # once per call, for every group that needs it
                    full = self._full_page_indices(kv_cache)
                answer = full[layer_group_id][start:]
            else:
                if lo < hi:
                    suffix[lo - begin : hi - begin] = BAD_PAGE_INDEX
                answer = suffix.tolist()
            if verify:
                exact = full[layer_group_id][start:]
                if answer != exact:
                    mismatches += 1
                answer = exact
            out.append(answer)
        _page_delta_count(num_groups, fallbacks, mismatches)
        return out

    def lookup_local_page_indices_for_id(
        self, request_id: int, wanted: Dict[int, np.ndarray], verify: bool = False
    ) -> Tuple[Dict[int, np.ndarray], int, int]:
        """This rank's slots at the given block ordinals, without building the request's whole page table.

        For every layer group ``g`` in ``wanted`` (an int64 array of block ordinals, each >= 0), returns an int64
        array aligned with it holding exactly what
        ``get_page_indices_by_layer_group_for_id(request_id, mask_stale=False)[g][ordinal]`` holds, and
        ``BAD_PAGE_INDEX`` where that table has no entry (an ordinal past the request's blocks, a group out of
        range, or a request with no cache here). The slot-divergence fix (``MooncakeStoreConnectorWorker._localize``)
        needs a handful of ordinals per request every iteration, and the full unmasked table walks every block of
        every group in C++ and converts it to Python lists.

        The cache publishes, per block ordinal, the slot of each page it holds a lock on: its base page index row,
        which the C++ manager writes whenever a lock is taken (the slot of the locked page) or dropped (BAD), or
        the locked page moves level. A locked page is the page attached at that ordinal, so a published entry is
        the unmasked table's entry. An ordinal that reads BAD there may still have a page attached (a block the
        window has passed, or a suspended cache, both of which hold pages without locking them), so a group with
        any such ordinal is answered from the full unmasked query instead, as are all groups when ``verify`` is
        set (the published answer is then compared, and the full query's answer returned).

        Returns:
            (slots by group, groups answered by the full query, groups whose published answer differed under
            ``verify``).
        """
        num_groups = len(self.impl.layer_grouping)
        kv_cache = self.kv_cache_map.get(request_id)
        out: Dict[int, np.ndarray] = {}
        fallbacks = mismatches = 0
        # The unmasked table has exactly num_blocks entries per group (one per block, BAD where no page).
        num_blocks = int(kv_cache.num_blocks) if kv_cache is not None else 0
        for layer_group_id, ordinals in wanted.items():
            slots = np.full(len(ordinals), BAD_PAGE_INDEX, dtype=np.int64)
            if kv_cache is None or not 0 <= layer_group_id < num_groups or len(ordinals) == 0:
                out[layer_group_id] = slots
                continue
            # A zero-copy view of the published row (an external row is padded past num_blocks); the gather copies.
            row = np.asarray(kv_cache.get_base_page_indices(layer_group_id))
            published = min(len(row), num_blocks)
            inside = ordinals < published
            slots[inside] = row[:published][ordinals[inside]]
            # Ordinals the table has an entry for but the row publishes none (BAD) for: only the full query knows.
            unpublished = bool(((ordinals < num_blocks) & (slots == BAD_PAGE_INDEX)).any())
            if unpublished or verify:
                full = np.array(
                    list(kv_cache.get_aggregated_page_indices(layer_group_id, valid_only=False)),
                    dtype=np.int64,
                )
                exact = np.full(len(ordinals), BAD_PAGE_INDEX, dtype=np.int64)
                within = ordinals < len(full)
                exact[within] = full[ordinals[within]]
                if unpublished:
                    fallbacks += 1
                if verify:
                    # Wherever the fast path would have answered alone it must equal the full query.
                    trusted = (
                        slots != BAD_PAGE_INDEX
                        if unpublished
                        else np.ones(len(ordinals), dtype=bool)
                    )
                    if not np.array_equal(exact[trusted], slots[trusted]):
                        mismatches += 1
                slots = exact
            out[layer_group_id] = slots
        return out, fallbacks, mismatches

    def kv_fence(self, who: str = "step") -> None:
        """TRTLLM_KV_CLOSE_ASYNC: settle queued closes. The executor calls it at the top of each scheduling pass, so
        no rank's scheduling reads the manager with a close in flight. A no-op with the knob off."""
        closer = self._close_async
        if closer is not None and closer.pending():
            self._close_async_settle("kv_fence:" + who)

    @nvtx_range("prepare_resources_kv_cache_manager_v2")
    def prepare_resources(self, scheduled_batch: ScheduledRequests):
        remote_host_stats = getattr(self, "_remote_host_stats", None)
        if remote_host_stats is not None:
            remote_host_stats.maybe_log(time.monotonic())
        if self._store_tier is not None:
            self._store_tier.maybe_log(time.monotonic())
        for request in scheduled_batch.context_requests:
            ready = self._disagg_receive_ready.get(request.py_request_id)
            if ready is not None:
                ready.synchronize()
                del self._disagg_receive_ready[request.py_request_id]

        if self.is_draft:
            # Mirror the main manager. Under one-model spec decoding the
            # scheduler may already have created the context cache.
            self._prepare_draft_resources(scheduled_batch)
            self._publish_sparse_metadata()
            return

        # KV pages are allocated in `KVCacheV2Scheduler`, so by this point every
        # scheduled request already has them and its page indices are readable.
        # That is what makes this the place to drive the connector.
        #
        # A capacity-only connector cannot reach those pages, so reporting them
        # would cost a page index gather per context request for nothing.
        if self.kv_connector_manager is not None and not self.kv_connector_manager.capacity_only:
            self._run_kv_connector_hooks(scheduled_batch)
        self._publish_sparse_metadata()
        self._reserve_free_host_slots_for_store()

    def _reserve_free_host_slots_for_store(self) -> None:
        """Keep free host-tier slots ahead of the next step when the store tier is attached.

        Runs after this step's allocations: the evicted host pages go down to the store, and those
        puts finish during the forward, so the next step's GPU-to-host copies take ready slots
        instead of waiting on a put.
        """
        if self.store_level is None:
            return
        self.impl.keep_free_bytes(self.store_level - 1, self._store_reserve_bytes)

    def store_read_progress(self) -> Optional[tuple[int, int, bool]]:
        """The store tier's read counters: pages whose reads were enqueued (``promoted_pages``),
        rows the store IO completed (``get_rows``, one row per page), and whether every store op
        enqueued so far has finished (each one handed to the IO and none still queued or running);
        None without a store tier.

        The opt-in store admission gate (``store_admit_gate``) compares them to tell whether a
        prefetch's reads landed.
        """
        if self.store_level is None:
            return None
        stats = self.impl.get_store_level_stats()
        io_idle = (
            int(stats.get("ops_submitted", 0)) >= int(stats.get("ops_enqueued", 0))
            and int(stats.get("queued_ops", 0)) == 0
        )
        return int(stats.get("promoted_pages", 0)), int(stats.get("get_rows", 0)), io_idle

    def _publish_sparse_metadata(self) -> None:
        """Refresh stable GPU rows on the execution stream before model work.

        Batch rows match IndexMapper slots, including holes. Sparse consumers use
        ``sparse_metadata_batch`` for raw tables and eligible-history counts.
        Readers on another stream must use Batch.wait_ready/record_read.
        """
        if self.sparse_metadata_batch is not None:
            self.sparse_metadata_batch.record_read(self._stream.cuda_stream)
            self.sparse_metadata_batch.publish(self._stream.cuda_stream)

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
        # Connector acceptance can resize requests after prepare_resources.
        self._publish_sparse_metadata()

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
        reservation = self.kv_connector_manager.reserve_prefix(req, local_end)
        if reservation is None:
            return
        # Loads end at full blocks and leave the final prompt token for logits.
        end = min(reservation.end, req.prompt_len - 1)
        end = end // self.tokens_per_block * self.tokens_per_block
        # A connector-served prefix starves a hidden-state drafter exactly like
        # local reuse does. Cap the reservation at the same claim limit, so
        # the recomputed tail stays local by construction; a full-re-prefill
        # tail (-1) caps to zero and releases the reservation below.
        limit = _spec_recompute_claim_limit(
            req,
            tail=self._spec_recompute_tail,
            tokens_per_block=self.tokens_per_block,
            is_draft=self.is_draft,
        )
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
            self.free_resources(req)
            rewind_context_after_cache_drop(req, self.tokens_per_block)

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
            if reservation is not None and not self._reserved_prefix_allocated(req, reservation):
                raise RuntimeError(
                    f"Request {req.request_id} has no allocation for its reserved KV prefix"
                )
            self._accept_connector_prefix_reservation(req, reservation)

    def _reserved_prefix_allocated(self, req: LlmRequest, reservation) -> bool:
        """Whether ``req``'s cache holds the reserved prefix and the chunk after it (the load's destination)."""
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        return (
            kv_cache is not None
            and kv_cache.is_active
            and kv_cache.history_length >= reservation.end
            and req.context_current_position == reservation.end
            and kv_cache.capacity >= reservation.end + req.context_chunk_size
        )

    def _accept_connector_prefix_reservation(self, req: LlmRequest, reservation) -> None:
        """Confirm ``req``'s reservation (if any) against its allocation and report the allocation, exactly once."""
        by_group = self.get_page_indices_by_layer_group(req)
        flat = by_group[0] if len(by_group) == 1 else []
        if reservation is not None:
            self.kv_connector_manager.accept_prefix_load(
                req, reservation.start, reservation.end, by_group
            )
            req.py_connector_served_position = reservation.end
        self.kv_connector_manager.update_state_after_alloc(req, flat, by_group)
        req.py_connector_allocation_reported = True

    def try_admit_early_prefix_load(
        self, req: LlmRequest, max_inflight: int, in_pass: bool = False
    ) -> bool:
        """Bind-time prefetch (scheduler TRTLLM_SCHED_BIND_PREFETCH): accept and park ``req`` now if its first chunk
        was just claimed with an asynchronous connector prefix reservation, instead of charging it to the forward and
        parking it after the batch is built. Called by the scheduler before the pass for a first chunk the rank sees
        for the first time, right after the claim. Refused (False, nothing
        changed) unless: reservations are on, ``req`` is a real first chunk not yet reported, its reservation is
        asynchronous and non-empty, its allocation holds the reserved prefix and chunk, and fewer than
        ``max_inflight`` asynchronous prefix loads are in flight on this rank. On acceptance the load is the same
        object the batch path would create (``accept_prefix_load`` + ``update_state_after_alloc``), dispatched at
        the next batch start; the connector parks the request (DISAGG_GENERATION_TRANS_IN_PROGRESS) and its
        completion returns it to CONTEXT_INIT holding the allocation, as for a load parked from the batch. Returns
        whether the request was parked; an accepted reservation that produced no asynchronous load (the trim left
        nothing) returns False and the request continues as an ordinary scheduled request (already reported).

        ``in_pass`` (in-pass prefix loads, connectors/landing_gate.py IN_PASS_LOADS_ENV): the connector keeps the
        request in this pass instead (``keep_prefix_load_in_pass``: it stays CONTEXT_INIT and computes over its load in
        flight); parked as above if the connector refuses. True either way; the request's state tells which.
        """
        if (
            not self._connector_reservations_enabled()
            or req.is_dummy
            or not req.is_first_context_chunk
            or req.py_connector_allocation_reported
        ):
            return False
        manager = self.kv_connector_manager
        if not manager.should_add_sequence(req):
            return False
        reservation = manager.get_prefix_reservation(req)
        if reservation is None or not reservation.is_async or reservation.end <= reservation.start:
            return False
        if manager.num_async_prefix_loads() >= max_inflight:
            return False
        if not self._reserved_prefix_allocated(req, reservation):
            return False
        self._accept_connector_prefix_reservation(req, reservation)
        if in_pass and manager.keep_prefix_load_in_pass(req):
            return True
        return manager.park_early_prefix_load(req)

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
        return not req.is_disagg_generation_init_state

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
        num_tokens, load_async = self.kv_connector_manager.query_num_new_matched_tokens(
            req, local_end
        )
        offered_end = min(local_end + num_tokens, req.prompt_len - 1)
        # The same hidden-state-drafter cap the reservation path applies (see
        # `_prepare_connector_prefix_reservation`): the recomputed tail stays
        # local, so the drafter sees target hidden states for it.
        limit = _spec_recompute_claim_limit(
            req,
            tail=self._spec_recompute_tail,
            tokens_per_block=self.tokens_per_block,
            is_draft=self.is_draft,
        )
        if limit is not None:
            offered_end = min(offered_end, limit)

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
        return position > local_end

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
        prompt_len = req.prompt_len
        scheduler_chunk = req.context_chunk_size
        chunk_end = min(local_end + scheduler_chunk, prompt_len)

        candidates = []
        if offered_end < chunk_end:
            candidates.append((offered_end, chunk_end))
        else:
            # `==` belongs here, not above: an offer that reaches the chunk end
            # exactly leaves the forward pass nothing to compute unless the
            # window moves.
            shifted_end = min(offered_end + scheduler_chunk, prompt_len)
            if shifted_end < prompt_len:
                # A non-final chunk must end on a block boundary or the next
                # chunk fragments the cache.
                shifted_end = (shifted_end // tokens_per_block) * tokens_per_block
            candidates.append((offered_end, shifted_end))
            # Fall back to the largest whole-block prefix the pages that already
            # exist can hold while still leaving a chunk to compute. Whole
            # blocks because that is the granularity a connector transfers in.
            capped = ((chunk_end - 1) // tokens_per_block) * tokens_per_block
            candidates.append((capped, chunk_end))

        for position, end in candidates:
            if position <= local_end or end <= position:
                continue
            if self._resize_for_connector_prefix(req, kv_cache, position, end):
                return position, end - position
        return None

    def _resize_for_connector_prefix(
        self, req: LlmRequest, kv_cache, position: int, end: int
    ) -> bool:
        """Cover ``[0, end)`` and mark ``[0, position)`` as already valid.

        ``position`` becomes the cache's ``history_length``, which is the sole
        input to the sliding-window stale-range computation -- passing the
        served end is what stops the prefix costing a page per block in a
        sliding-window layer group. When the capacity is unchanged the call
        cannot fail, since no new slot is requested.
        """
        target = end + self._kv_alloc_extra_tokens
        if end >= req.prompt_len:
            target += get_draft_token_length(req)
        pre_cap = kv_cache.capacity
        capacity = max(pre_cap, target)
        if self._kvcm_timer is None:
            covered = kv_cache.resize(capacity, position)
        else:
            covered = self._kvcm_timer.call(
                "ctx_prefix", kv_cache, kv_cache.resize, capacity, position
            )
        if not covered:
            logger.debug(
                "req %s: could not cover a connector prefix through %d (capacity %d -> %d)",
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
        req.py_connector_served_position = position

    def _mirror_draft_kv_cache(self, req: LlmRequest, adopt_lease: bool = False):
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
        if adopt_lease and self._session_leases is not None:
            kv_cache = self._adopt_leased_cache(req)
            if kv_cache is not None:
                return kv_cache
        kv_cache = self._create_kv_cache(
            req.py_request_id,
            req.lora_task_id,
            None,
            cache_salt=req.cache_salt,
            is_dummy=req.is_dummy,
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
        only raise, and the raise kills every rank.

        The first question is always how big the draft pool was and how full, so the
        message answers it rather than leaving post-hoc arithmetic over the split log.

        """
        live = sum(c.capacity for c in self.kv_cache_map.values())
        return (
            f" [draft pool: {len(self.kv_cache_map)} live caches holding "
            f"{live} tokens, gpu_max_tokens={self._gpu_max_tokens}]"
        )

    def _prepare_draft_resources(self, scheduled_batch: ScheduledRequests):
        """Create/resize KV caches in the draft V2 manager for scheduled requests.

        The main V2 scheduler manages capacity in the primary KV cache
        manager. The draft manager mirrors scheduled requests so that its
        IndexMapper contains the correct request IDs. With block reuse, the
        scheduler pre-creates context caches to coordinate the reusable prefix.
        """
        # Joint V2 reuse deliberately shares the target request progress. A
        # separate draft engine still uses the legacy draft request view.
        with request_context(not self.enable_joint_kv_cache_reuse, scheduled_batch):
            for req in scheduled_batch.context_requests:
                kv_cache = self._mirror_draft_kv_cache(req, adopt_lease=True)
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
                if not kv_cache.resize(capacity) and not self._retry_resize_shedding_leases(
                    kv_cache, capacity
                ):
                    raise RuntimeError(
                        f"Draft KV cache context resize failed for request "
                        f"{req.py_request_id}: could not resize to {capacity} tokens"
                        f"{self._draft_pool_diagnostic()}"
                    )

            for req in scheduled_batch.generation_requests:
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
                if req.py_request_id in self._allocated_draft_lens:
                    continue
                new_cap = self._required_gen_capacity(req, kv_cache.capacity)
                if not kv_cache.resize(new_cap):
                    raise RuntimeError(
                        f"Draft KV cache generation resize failed for request "
                        f"{req.py_request_id}: could not resize to {new_cap} tokens"
                        f"{self._draft_pool_diagnostic()}"
                    )

    def _reuse_token_source(self, req: LlmRequest) -> Sequence[int]:
        """Beam-0 tokens for block reuse, in the form the active backend consumes.

        The C++ backend ingests a zero-copy int32 view (get_tokens_view) — no per-token
        PyLong allocation. The pure-Python backend cannot consume a numpy array, so it gets
        a plain list (get_tokens), preserving pre-optimization behavior. ``_cpp_introspection``
        is None exactly when the Python backend is active.
        """
        if _cpp_introspection is not None:
            return req.get_tokens_view(DEFAULT_BEAM_INDEX)
        return req.get_tokens(DEFAULT_BEAM_INDEX)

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

        For text-only requests this is a no-op.
        """
        if end is None:
            end = len(tokens)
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
        if self.vocab_size is None:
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
                self.vocab_size, result, req.multimodal_hashes, run_metadata, chunk_start, chunk_end
            )

        return _augment_tokens_with_contiguous_mm_metadata(
            self.vocab_size,
            result,
            req.multimodal_hashes,
            req.multimodal_positions,
            req.multimodal_lengths,
            chunk_start,
            chunk_end,
        )

    def _stats_window_size(self, window_size: Optional[int]) -> int:
        return self.max_seq_len if window_size is None else int(window_size)

    def _stats_life_cycle_window_size(self, life_cycle) -> Optional[int]:
        if not isinstance(life_cycle, AttnLifeCycle):
            return None
        return self._stats_window_size(life_cycle.window_size)

    def _get_storage_statistics(self, cache_level: CacheLevel):
        return self.impl.get_storage_statistics(cache_level)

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
        names = [_CACHE_TIER_NAMES.get(tier, str(tier)) for tier in self.impl.cache_tier_list]
        remote_level = getattr(self, "_remote_host_level", None)
        if remote_level is not None:
            names[remote_level] = "host_remote"
        if self.store_level is not None:
            names[self.store_level] = f"store_{self._store_label or 'store'}"
        return names

    def _stats_life_cycle_metadata(self) -> dict[int, tuple[int, Optional[int], str]]:
        # life cycle (== layer group) -> pool group is static structure exposed by
        # the public pool_group_descs API; no introspection needed.
        pool_groups_by_life_cycle = {
            int(variant.layer_group_id): int(pool_group.pool_group_index)
            for pool_group in self.impl.pool_group_descs
            for variant in pool_group.slot_desc.variants
        }

        metadata: dict[int, tuple[int, Optional[int], str]] = {}
        for life_cycle_id, layer_ids in enumerate(self.impl.layer_grouping):
            if not layer_ids:
                continue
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
        kv_cache_stats.allocated_bytes = self.impl.get_quota(GPU_LEVEL)

        return kv_cache_stats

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
        reused_blocks_by_level = self.impl.get_and_reset_iteration_reused_blocks_by_level()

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
        prepare_resource: bool = True,
        max_num_draft_tokens: int = 0,
        kv_reserve_draft_tokens: Optional[int] = None,
        use_mrope: bool = False,
        max_beam_width: int = 1,
        encoder_output_lens: Optional[List[int]] = None,
        draft_kv_cache_manager: Optional["BaseResourceManager"] = None,
        capture_sampling_params: Optional[SamplingParams] = None,
    ):
        _kv_draft = (
            kv_reserve_draft_tokens if kv_reserve_draft_tokens is not None else max_num_draft_tokens
        )

        beam_width = max_beam_width
        requests = []
        # A joint-reuse draft commits history with the target; an unpaired mirror pins every token.
        draft_commits_history = getattr(
            draft_kv_cache_manager, "enable_joint_kv_cache_reuse", False
        )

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
            if self._has_cp_helix:
                # Keep the frozen dummy fields self-consistent (the active
                # rank's past_seen = seqlen - 1 must stay >= 1).
                token_num = max(token_num, 2)
            # token_num - 1 is the past history length in generation.
            history_hint = max(0, token_num - 1) if is_gen and not materialize_history else None
            draft_history_hint = history_hint if draft_commits_history else None
            encoder_output_len = encoder_output_lens[i] if encoder_output_lens is not None else None
            encoder_input_tokens = (
                [1] * encoder_output_len if encoder_output_len is not None else None
            )
            # Using 1 instead of 0 prevents NaN during warmup in e.g. Deepseek
            input_tokens = [1 for _ in range(token_num)]
            req = LlmRequest(
                request_id=req_id,
                max_new_tokens=1,
                input_tokens=input_tokens,
                sampling_config=sampling_params._get_sampling_config(),
                is_streaming=False,
                encoder_input_tokens=encoder_input_tokens,
                encoder_output_len=encoder_output_len,
            )
            req.is_dummy_request = True
            req.paged_kv_block_ids = []
            if prepare_resource:
                expected_prompt_length = token_num - 1 if is_gen else token_num
                # Dummy/warmup request. ``stop_committing()`` below blocks all
                # writes to the radix tree, so the choice of branch does not
                # affect committed state. ``cache_salt`` is left defaulted
                # to None to avoid coupling synthetic data to any salted branch.
                kv_cache = self._create_kv_cache(
                    req.py_request_id,
                    req.lora_task_id,
                    input_tokens,
                    is_dummy=req.is_dummy,
                    expected_prompt_length=expected_prompt_length,
                )
                # Saturated IndexMapper (e.g. disagg gen trans in progress)
                # returns None; retry next iter.
                if kv_cache is None:
                    release_resources(req)
                    return None
                assert kv_cache.num_committed_tokens == 0
                success = kv_cache.resume(self._stream.cuda_stream)
                if not success:
                    release_resources(req)
                    return None
                kv_cache.stop_committing()
                dummy_capacity = token_num + self._kv_alloc_extra_tokens
                if is_gen and not materialize_history:
                    kv_cache.enable_swa_scratch_reuse = False
                # Need to hint the committed history to activate stale-block
                # optimization and match the solver's pool budget.
                success = kv_cache.resize(dummy_capacity, history_length=history_hint)
                if not success:
                    release_resources(req)
                    return None
                draft_kv_cache = None
                if draft_kv_cache_manager is not None:
                    draft_kv_cache = draft_kv_cache_manager._create_kv_cache(
                        req.py_request_id,
                        req.lora_task_id,
                        input_tokens,
                        is_dummy=req.is_dummy,
                        expected_prompt_length=expected_prompt_length,
                    )
                    # Dummy path: see comment above, no salt.
                    if draft_kv_cache is None:
                        release_resources(req)
                        return None
                    success = draft_kv_cache.resume(draft_kv_cache_manager._stream.cuda_stream)
                    if not success:
                        release_resources(req, free_draft_resources=True)
                        return None
                    draft_kv_cache.stop_committing()
                    success = draft_kv_cache.resize(
                        dummy_capacity, history_length=draft_history_hint
                    )
                    if not success:
                        release_resources(req, free_draft_resources=True)
                        return None

            if is_gen:
                req.state = LlmRequestState.GENERATION_IN_PROGRESS
                req.prompt_len = token_num - 1
                req.py_prompt_len = req.prompt_len
                req.py_draft_tokens = [1] * max_num_draft_tokens
                if self._has_cp_helix:
                    # Frozen fields (V1 parity): dummies never pass the
                    # per-step derivation — last CP rank active, shared
                    # synthetic global length.
                    if self._helix_cp_rank == self._helix_cp_size - 1:
                        req.py_helix_is_inactive_rank = False
                        req.prompt_len = token_num - 1
                    else:
                        req.py_helix_is_inactive_rank = True
                        req.prompt_len = token_num
                    req.py_prompt_len = req.prompt_len
                    req.seqlen_this_rank_cp = req.prompt_len
                    req.total_input_len_cp = token_num * self._helix_cp_size - 1
                    req.py_decoding_iter = 1
                if prepare_resource:
                    if not self._ensure_generation_beam_width(req, kv_cache):
                        release_resources(req, free_draft_resources=draft_kv_cache is not None)
                        return None
                    # token_num already includes the current generation input.
                    new_capacity = kv_cache.capacity + _kv_draft
                    success = kv_cache.resize(new_capacity, history_length=history_hint)
                    if not success:
                        release_resources(req, free_draft_resources=draft_kv_cache is not None)
                        return None
                    if draft_kv_cache is not None:
                        if not draft_kv_cache_manager._ensure_generation_beam_width(
                            req, draft_kv_cache
                        ):
                            release_resources(req, free_draft_resources=True)
                            return None
                        success = draft_kv_cache.resize(
                            new_capacity, history_length=draft_history_hint
                        )
                        if not success:
                            release_resources(req, free_draft_resources=True)
                            return None

            if use_mrope:
                _populate_dummy_mrope_config(req, token_num, is_gen)
            requests.append(req)

        return requests

    def try_commit_blocks(self, request: LlmRequest, commit_end: Optional[int] = None) -> None:
        """Commit the request's computed context blocks for reuse.

        Args:
            request: the context request.
            commit_end: commit up to this token position instead of the request's
                live cursor (the end of the chunk being handled; the pipeline
                stage agreement passes it because under PP the cursor runs ahead
                of the chunks whose forward completed).
        """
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

        if commit_end is None:
            commit_end = request.context_current_position
            context_done = request.context_remaining_length == 0
        else:
            prompt_end = request.context_current_position + request.context_remaining_length
            context_done = commit_end >= prompt_end
        # Session lease: a lease-eligible request keeps its partial last block uncommitted and its cache
        # open for commits by the conversation's next turn (close() stops committing otherwise).
        lease = (
            self._session_leases is not None
            and context_done
            and self._session_leases.registered(request)
        )
        if lease:
            commit_end -= commit_end % self.tokens_per_block
        if commit_end > kv_cache.num_committed_tokens:
            tokens = self._augment_tokens_for_block_reuse(
                self._reuse_token_source(request),
                request,
                start=kv_cache.num_committed_tokens,
                end=commit_end,
            )
            # TODO: On a disaggregated prefill server, pass is_end=True for
            # the last context chunk to improve performance.
            if self._kvcm_timer is None:
                kv_cache.commit(tokens)
            else:
                self._kvcm_timer.call("commit", kv_cache, kv_cache.commit, tokens)
        if context_done and not lease:
            kv_cache.stop_committing()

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
            self._detach_index_slot(kv_cache)
        self.index_mapper.remove_sequence(request_id)
        self._early_freed_index_requests.add(request_id)

    def _detach_index_slot(self, kv_cache: _KVCache) -> None:
        """Unbind a cache from its IndexMapper slot's page-index buffers (and
        the sparse metadata batch) so the slot can be reused while the cache
        stays open."""
        if self.sparse_metadata_batch is not None:
            self.sparse_metadata_batch.record_read(self._stream.cuda_stream)
            self.sparse_metadata_batch.remove(kv_cache)
        for beam_idx in range(int(kv_cache.beam_width)):
            for pool_idx in range(self.num_pools):
                kv_cache.set_base_page_index_buf(BeamIndex(beam_idx), pool_idx, None)

    def arm_deferred_close(self, armed: bool) -> bool:
        """Arm or disarm deferred closing of finished requests' caches.

        While armed, free_resources called inside deferring_closes() releases
        the (non-dummy) request's IndexMapper slot at once (as
        release_index_slot does) and queues the cache; its close(), which
        commits the last block and releases the pages, runs in
        flush_deferred_closes(). Every other release (preemption, admission
        rollbacks, reservation drops) closes at once, since its caller counts
        on the pages being free when it returns. The overlap executor arms this
        only for its loop, releases terminated requests inside
        deferring_closes(), and flushes right after launching each forward
        step, where the GPU still has queued work to cover the close, before it
        waits on an empty request queue with no request left, and before it
        fires a control request. Takes effect only with TRTLLM_KV_DEFER_CLOSE=1
        on a target-model manager. Disarming flushes. Returns whether deferred
        closing is armed.
        """
        was_armed = self._defer_close_armed
        self._defer_close_armed = bool(armed) and self._defer_close_enabled
        if self._defer_close_armed and not was_armed:
            logger.info(
                "KVCacheManagerV2: deferred close armed (TRTLLM_KV_DEFER_CLOSE=1): finished "
                "requests' caches close after the next forward step is launched"
            )
        if not self._defer_close_armed:
            self.flush_deferred_closes()
        return self._defer_close_armed

    @contextlib.contextmanager
    def deferring_closes(self) -> Iterator[None]:
        """Let free_resources defer the close of the requests it releases for
        the duration, while deferred closing is armed (arm_deferred_close).
        For the release of requests that have terminated only."""
        outer = self._defer_close_scope
        self._defer_close_scope = True
        try:
            yield
        finally:
            self._defer_close_scope = outer

    def flush_deferred_closes(self, max_tokens: int | None = None) -> int:
        """Close the caches whose close() free_resources deferred, in the order
        their requests finished. Returns how many were closed.

        ``max_tokens`` (None = no bound) bounds the capacity this call
        releases, so the releases of several finished requests spread over
        several calls: caches close in order while their capacity fits the
        remaining budget. The first one that does not fit is shrunk by the
        remaining budget when its history allows it (the core never lowers a
        history, so a finished request's cache cannot shrink and closes whole
        in a later call). The call always makes progress: the head cache
        closes even when it alone exceeds the budget. Every other caller
        passes no bound and drains the queue.
        """
        if max_tokens is None or max_tokens <= 0:
            pending, self._deferred_closes = self._deferred_closes, ()
            closer = self._close_async
            if (
                pending
                and closer is not None
                and self._close_async_mode == 2
                and (closer.owner is None or closer.owner == threading.get_ident())
            ):
                # TRTLLM_KV_CLOSE_ASYNC=2 (order-only, as DEFER_CLOSE itself): the closer runs them; the follow-up
                # (no IndexMapper step: the deferral already released the slot) waits for the next settle.
                if closer.owner is None:
                    closer.owner = threading.get_ident()
                for request_id, kv_cache in pending:
                    closer.submit(request_id, kv_cache, "done", discard_stats=False)
                return len(pending)
            for request_id, kv_cache in pending:
                self._close_deferred(request_id, kv_cache)
            return len(pending)
        budget = max_tokens
        closed = 0
        queue = list(self._deferred_closes)
        while queue:
            request_id, kv_cache = queue[0]
            capacity = kv_cache.capacity
            if capacity <= budget or (closed == 0 and budget < self.tokens_per_block):
                queue.pop(0)
                self._close_deferred(request_id, kv_cache)
                budget -= capacity
                closed += 1
                continue
            if budget >= self.tokens_per_block and self._shrink_deferred(kv_cache, budget):
                budget = 0
            elif closed == 0:
                # No shrink possible: close the head so every call progresses.
                queue.pop(0)
                self._close_deferred(request_id, kv_cache)
                closed += 1
            break
        self._deferred_closes = tuple(queue)
        return closed

    def _shrink_deferred(self, kv_cache: _KVCache, tokens: int) -> bool:
        """Release about ``tokens`` of a deferred cache's capacity ahead of its close."""
        new_cap = (kv_cache.capacity - tokens) // self.tokens_per_block * self.tokens_per_block
        if new_cap <= 0 or kv_cache.history_length > new_cap:
            # The core never lowers the history, so a cache whose history
            # reaches past the new capacity (a finished request) closes whole.
            return False
        try:
            return bool(kv_cache.resize(new_cap, min(kv_cache.history_length, new_cap)))
        except (RuntimeError, ValueError, AssertionError) as exc:
            logger.debug(f"deferred close: shrink to {new_cap} refused ({exc}); closing whole")
            return False

    def _close_deferred(self, request_id: int, kv_cache: _KVCache) -> None:
        kv_cache.close()
        self._note_swa_demote(kv_cache)
        self.impl.clear_stats_excluded(request_id)

    def _note_swa_demote(self, kv_cache) -> None:
        """Account the superseded-anchor demotion of a just-closed cache (opt-in)."""
        if (
            not getattr(self, "_swa_demote_anchors", False)
            or kv_cache.superseded_anchor_priority is None
        ):
            return
        stats = self._swa_demote_stats
        stats[0] += 1
        n = kv_cache.num_demoted_anchor_pages
        if n:
            stats[1] += 1
            stats[2] += n
        if stats[0] in (1, 10, 100) or stats[0] % 1000 == 0:
            logger.info(
                f"KVCacheManagerV2 SWA anchor demotion: {stats[1]} of {stats[0]} closed requests "
                f"demoted superseded window pages; pages demoted so far {stats[2]}"
            )

    def free_resources(self, request: LlmRequest, pin_on_release: bool = False):
        _f = getattr(self, "_rt_forget", None)  # rt_post_budget
        if _f is not None:
            _f(request.py_request_id)
        # A request awaiting preemption can still be cancelled or fail while
        # its saves drain, and a dead entry here would block every later
        # preemption through has_pending_preemption.
        self._pending_preemption.pop(request.py_request_id, None)
        if self.kv_connector_manager is not None and not self.is_draft:
            self.kv_connector_manager.release_unstarted_prefix_loads(request)
            if self.kv_connector_manager.has_pending_load(request):
                raise RuntimeError(
                    f"Cannot release KV cache while request {request.request_id} is loading"
                )
            self.kv_connector_manager.release_prefix_reservation(request)
        # Replay obtains fresh connector metadata for its new destination pages.
        request.py_connector_allocation_reported = False
        # Same allocation, same lifetime. The pages the served position vouches
        # for are gone, so a replay recomputes from its own reuse match.
        request.py_connector_served_position = 0
        if self.kv_connector_manager is not None and not self.is_draft:
            # The scheduler-output deltas are keyed to the allocation too. Left
            # behind, the replay lands in `cached_requests` carrying a block-id
            # delta against pages that no longer exist, and a connector that
            # walks only `new_requests` issues no load at all.
            self.kv_connector_manager.reset_request_state(request)
        if self.conversation_manager is not None:
            self.conversation_manager.finish_request(request)
        self._allocated_draft_lens.pop(request.py_request_id, None)
        self._step_draft_lens.pop(request.py_request_id, None)
        self._request_stats_enabled_ids.discard(request.py_request_id)
        # The next owner of these pages fills them again; keeping the set would
        # both leak and let a recycled page skip its fill.
        self._fresh_pages_filled.pop(request.py_request_id, None)
        self._disagg_receive_ready.pop(request.py_request_id, None)
        if request.py_request_id in self._on_allocation_stream:
            self._on_allocation_stream.discard(request.py_request_id)
        if request.py_request_id in self._allocation_ready:
            del self._allocation_ready[request.py_request_id]
        kv_cache = self.kv_cache_map.pop(request.py_request_id, None)
        hooks = (
            None if getattr(self, "is_draft", False) else _kv_hooks()
        )  # (managers built without __init__)
        if kv_cache is None:
            if hooks is not None:
                hooks.take_over(
                    request, None, kv_cache_manager=self
                )  # a request the pool admitted that never ran
            self.impl.clear_stats_excluded(request.py_request_id)
            return
        if self._close_async is not None:
            if not request.is_dummy:
                self._free_cache_async(request, kv_cache)
                return
            self._close_async_settle(
                "free_resources:dummy"
            )  # the synchronous tail below sees the settled pool
        kv_cache.discard_pending_stats()
        if hooks is not None and hooks.take_over(request, kv_cache, kv_cache_manager=self):
            # the external KV pool keeps the cache (holder of the request's pages): detached, not closed
            if request.py_request_id in self._early_freed_index_requests:
                self._early_freed_index_requests.discard(request.py_request_id)
            else:
                self._detach_index_slot(kv_cache)
                self.index_mapper.remove_sequence(request.py_request_id)
            return
        if (
            self._kv_round_trip is not None
            and not self.is_draft
            and not request.is_dummy
            and self._kv_round_trip.gen_park(request, kv_cache)
        ):
            # KV round trip parked the cache: it closes once every context rank answered.
            if request.py_request_id in self._early_freed_index_requests:
                self._early_freed_index_requests.discard(request.py_request_id)
            else:
                self._detach_index_slot(kv_cache)
                self.index_mapper.remove_sequence(request.py_request_id)
            self.impl.clear_stats_excluded(request.py_request_id)
            return
        if self._session_leases is not None:
            cell = self._lease_cells.pop(request.py_request_id, None)
            if self._session_leases.can_lease(
                request, kv_cache, None if self.is_draft else kv_cache.num_committed_tokens
            ):
                if request.py_request_id in self._early_freed_index_requests:
                    self._early_freed_index_requests.discard(request.py_request_id)
                else:
                    self._detach_index_slot(kv_cache)
                    self.index_mapper.remove_sequence(request.py_request_id)
                self._session_leases.put(request, kv_cache, self._reuse_token_source(request), cell)
                return
        # Dummy requests reuse their ids, which the stats-exclusion bookkeeping
        # done after close() is keyed on, so they always close at once.
        if self._defer_close_armed and self._defer_close_scope and not request.is_dummy:
            if request.py_request_id in self._early_freed_index_requests:
                self._early_freed_index_requests.discard(request.py_request_id)
            else:
                self._detach_index_slot(kv_cache)
                self.index_mapper.remove_sequence(request.py_request_id)
            self._deferred_closes = (*self._deferred_closes, (request.py_request_id, kv_cache))
            return
        if self._kvcm_timer is None:
            self._close_kv_cache(kv_cache)
        else:
            self._kvcm_timer.call("close", kv_cache, self._close_kv_cache, kv_cache)
        self._note_swa_demote(kv_cache)
        self.impl.clear_stats_excluded(request.py_request_id)
        if request.py_request_id in self._early_freed_index_requests:
            self._early_freed_index_requests.discard(request.py_request_id)
        else:
            self.index_mapper.remove_sequence(request.py_request_id)
        if self._kv_round_trip is not None and not self.is_draft:
            self._kv_round_trip.on_ctx_closed(request)

    def _close_kv_cache(self, kv_cache: _KVCache) -> None:
        """The synchronous release's native close (its own method so the NVTX probe can split kv_free_resources)."""
        kv_cache.close()

    def _free_cache_async(self, request: LlmRequest, kv_cache: _KVCache) -> None:
        """free_resources' cache release under TRTLLM_KV_CLOSE_ASYNC (EXACT; see _AsyncCloser).

        The lease decision runs here as in the synchronous path (Python state plus the cache's own lock-free getters;
        the stats discard it no longer precedes touches only this cache's stats). A lease, a deferred close, or a
        release from a thread other than the closer's owner takes the synchronous tail after settling the queue, so
        it sees the pool and the IndexMapper as the synchronous path would. Otherwise the cache's stats discard and
        close go to the closer and the Python follow-up waits for the next settle.
        """
        closer = self._close_async
        rid = request.py_request_id
        me = threading.get_ident()
        if closer.owner is None:
            closer.owner = me
        sync = closer.owner != me
        cell = self._lease_cells.pop(rid, None) if self._session_leases is not None else None
        lease = self._session_leases is not None and self._session_leases.can_lease(
            request, kv_cache, None if self.is_draft else kv_cache.num_committed_tokens
        )
        defer = self._defer_close_armed and self._defer_close_scope
        if sync or lease or defer:
            self._close_async_settle(
                "free_resources:" + ("lease" if lease else "defer" if defer else "foreign")
            )
            kv_cache.discard_pending_stats()
            if lease:
                if rid in self._early_freed_index_requests:
                    self._early_freed_index_requests.discard(rid)
                else:
                    self._detach_index_slot(kv_cache)
                    self.index_mapper.remove_sequence(rid)
                self._session_leases.put(request, kv_cache, self._reuse_token_source(request), cell)
                return
            if defer:
                if rid in self._early_freed_index_requests:
                    self._early_freed_index_requests.discard(rid)
                else:
                    self._detach_index_slot(kv_cache)
                    self.index_mapper.remove_sequence(rid)
                self._deferred_closes = (*self._deferred_closes, (rid, kv_cache))
                return
            self._close_kv_cache(kv_cache)
            self._note_swa_demote(kv_cache)
            self.impl.clear_stats_excluded(rid)
            if rid in self._early_freed_index_requests:
                self._early_freed_index_requests.discard(rid)
            else:
                self.index_mapper.remove_sequence(rid)
            return
        closer.submit(
            rid, kv_cache, "early" if rid in self._early_freed_index_requests else "remove"
        )

    def _close_async_settle(self, who: str = "?") -> None:
        """TRTLLM_KV_CLOSE_ASYNC barrier: wait for the queued closes; on the owner thread also run their follow-up
        (SWA-demote accounting, stats exclusion, IndexMapper slot) in release order."""
        closer = self._close_async
        if closer is None:
            return
        if closer.owner is not None and threading.get_ident() != closer.owner:
            closer.wait_idle(who)
            return
        for rid, kv_cache, follow, _ in closer.join(who):
            self._note_swa_demote(kv_cache)
            self.impl.clear_stats_excluded(rid)
            if follow == "early":
                self._early_freed_index_requests.discard(rid)
            elif follow == "remove":
                self.index_mapper.remove_sequence(rid)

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
            pool_id = self.layer_to_pool_mapping_dict[self.layer_offsets[layer_idx]]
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
            pool_id = self.layer_to_pool_mapping_dict[self.layer_offsets[layer_idx]]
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

        return sum(
            self.get_layer_bytes_per_token(local_layer_idx=local_layer_idx, data_role=data_role)
            for local_layer_idx in range(self.num_local_layers)
            for data_role in data_roles
        )

    def get_layer_bytes_per_token(self, local_layer_idx: int, data_role: Role):
        if self.layer_specs is not None:
            layer = self.layer_specs[local_layer_idx]
            if data_role == Role.ALL:
                return layer.bytes_per_token()
            return layer.bytes_per_token(data_role)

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

    def _iter_cache_buffers_for_invalid_check(self) -> Iterable[Tuple[int, torch.Tensor]]:
        pool_handled = set()
        for layer_id, layer_offset in self.layer_offsets.items():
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
            pool_id = self.layer_to_pool_mapping_dict[layer_offset]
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
            # process in chunks of 256 pages to avoid OoM
            for i in range(0, buffer.shape[0], 256):
                buffer_slice = buffer[i : i + 256]
                try:
                    has_invalid_values.logical_or_(torch.isnan(buffer_slice).any())
                    has_invalid_values.logical_or_(torch.isinf(buffer_slice).any())
                except NotImplementedError:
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

    def shutdown(self):
        if self._close_async is not None:
            self._close_async_settle("shutdown")
            self._close_async.stop()
            self._close_async = None
        if self._kv_round_trip is not None:
            # Parked generation caches and the return slot reserve go before the pools.
            self._kv_round_trip.shutdown()
        self._defer_close_armed = False
        self.flush_deferred_closes()
        if self._session_leases is not None:
            self._session_leases.close_all()
        if self.sparse_metadata_batch is not None:
            self.sparse_metadata_batch.record_read(self._stream.cuda_stream)
            self.sparse_metadata_batch.close()
            self.sparse_metadata_batch = None
        for kv_cache in self.kv_cache_map.values():
            kv_cache.close()
        self.kv_cache_map.clear()
        self._disagg_receive_ready.clear()
        if self._on_allocation_stream:
            self._on_allocation_stream.clear()
        if self._allocation_ready:
            self._allocation_ready.clear()
        self._request_stats_enabled_ids.clear()
        self._fresh_pages_filled.clear()
        if self._longchain_protect is not None:
            # Logs, then closes every pin without demoting: the manager refuses to shut down
            # while a KV cache is open.
            self._longchain_protect.clear()
        # Drop the outstanding plans before the manager shuts down: discarding a handle applies
        # its plan, which mutates manager state.
        if self.conversation_manager is not None:
            self.conversation_manager.clear()
        if self._subagent_idle_drop is not None:
            # Logs, then releases every handle without demoting.
            self._subagent_idle_drop.clear()
        if self._swa_stale_endpoints is not None:
            self._swa_stale_endpoints.log_stats()
            self._swa_stale_endpoints.clear()
        if self._draft_context_guard is not None:
            self._draft_context_guard.log_stats(with_fill=True)
        if self._disagg_gen_fit_gate is not None:
            self._disagg_gen_fit_gate.log_stats()
        try:
            self.impl.shutdown()
        finally:
            if self._store_tier is not None:
                # After the runtime's shutdown, which drained the store IO and detached it; if the
                # shutdown raised with the IO still attached, close() keeps what it needs.
                self._store_tier.close()
        # Shut the streaming event manager down last so removals emitted during
        # cache / impl teardown (via the radix tree's own event-manager
        # reference) are still flushed before the publisher stops. Do not null
        # event_manager: get_latest_events/flush snapshot it and operate safely
        # on a closed manager, so there is no teardown-time None race.
        if isinstance(self.event_manager, StreamingKVCacheEventManager):
            self.event_manager.shutdown()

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
        _, generation_capacity_headroom = _get_generation_kv_capacity(
            spec_config, is_draft=is_draft, layer_specs=layer_specs, mapping=mapping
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
        fixed_cost = (
            swa_size_per_request * max_batch_size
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
                            layer_size * max_num_tokens + retained_bytes * max_batch_size,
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
        joint_kv_cache_reuse: bool = False,
        layer_specs: Optional[Sequence[KVCacheLayerSpec]] = None,
    ) -> Optional[tuple[List[tuple[int, int, int]], int]]:
        """Per-local-layer ``(layer_size, retained_tokens, intercept_tokens)``
        plus the block-rounded full-sequence token count.

        ``retained_tokens`` is the block-rounded token count one max-length
        request pins in this layer's pool: the full sequence for growing
        layers and every unpaired draft mirror (reserved at the request's full
        context length regardless of the drafter's own windows — resize with
        ``history = full token count`` is the cache's contract, see
        ``update_resources``), the retention window otherwise. A joint-reuse
        draft is paired: it is prepared and committed with the target, so its
        windows bound retention the same way.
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
            )
        if not layer_sizes:
            return None
        # ``covered_windows`` are the windows ``get_cache_size_per_token``
        # charges as fixed per-request retention in the affine intercept; keep
        # them in lockstep with its accounting (reuse backoff included).
        if (
            kv_cache_config is not None
            and kv_cache_config.enable_block_reuse
            and cls._supports_reuse_match_backoff
        ):
            from tensorrt_llm._torch.speculative import draft_prompt_lookahead

            backoff = draft_prompt_lookahead(spec_config) or 0
            covered_windows = _extend_swa_windows_for_reuse(covered_windows, backoff, max_seq_len)
        if is_draft and not joint_kv_cache_reuse:
            # Unpaired draft mirrors are reserved at the request's full context
            # length (measured: a 41k-token context charges 41k tokens per
            # mirror against the draft pool), so the drafter's own windows do
            # not bound per-request retention.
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
            spec_config, is_draft=is_draft, layer_specs=layer_specs, mapping=mapping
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
        joint_kv_cache_reuse: bool = False,
        layer_specs: Optional[Sequence[KVCacheLayerSpec]] = None,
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
        slope budget. A draft manager always reports: unpaired mirrors are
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
            joint_kv_cache_reuse=joint_kv_cache_reuse,
            layer_specs=layer_specs,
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
        joint_kv_cache_reuse: bool = False,
        layer_specs: Optional[Sequence[KVCacheLayerSpec]] = None,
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
            joint_kv_cache_reuse=joint_kv_cache_reuse,
            layer_specs=layer_specs,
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
        granularity = _gpu_alloc_granularity(sum(layer_bytes))
        quota = sum(math.ceil(bytes_ / granularity) * granularity for bytes_ in layer_bytes)
        return quota if quota > 0 else None

    def enable_draft_context_window(self, read_tokens: int) -> int:
        """Keep only a window of the drafter context in this cache's draft layers.

        A context server whose drafter reads ``read_tokens`` context rows below a request's
        prompt end writes the draft rows of the last ``read_tokens +
        swa_endpoint_rewind_tokens + tokens_per_block`` prompt positions only: a later turn that
        resumes up to the rewind (and one block) before an earlier prompt's end still finds its
        window written. Returns that count (``draft_context_keep_tokens``), which the model
        engine hands to the drafter context write. With block reuse on, every reuse claim is
        capped by a ``DraftContextWindowGuard`` built here, so the two cannot be enabled apart.
        Call once, after construction, on every stage of the context server.

        Raises:
            ValueError: for a non-positive window, or with a KV connector, which can serve
                pages another instance wrote without the guard's marks.
        """
        read_tokens = int(read_tokens)
        if read_tokens < 1:
            raise ValueError(f"the drafter context window must be positive, got {read_tokens}")
        if self.kv_connector_manager is not None:
            raise ValueError(
                "a window-bounded drafter context cannot be served with a KV connector: a "
                "connector can load draft pages whose unwritten rows no reuse guard here knows"
            )
        keep = read_tokens + int(self._swa_endpoint_rewind) + int(self.tokens_per_block)
        self.draft_context_keep_tokens = keep
        if self.enable_block_reuse:
            self._draft_context_guard = DraftContextWindowGuard(
                tokens_per_block=self.tokens_per_block,
                read_tokens=read_tokens,
                keep_tokens=keep,
                name=f" rank={mpi_rank()}",
            )
            self._draft_context_held_keys = draft_context_held_keys_enabled()
        logger.info(
            f"[draft-context-window] the drafter context keeps the last {keep} prompt positions "
            f"(window {read_tokens} + rewind {self._swa_endpoint_rewind} + block "
            f"{self.tokens_per_block}); reuse guard "
            f"{'on' if self._draft_context_guard is not None else 'off (block reuse is off)'}; "
            f"{DRAFT_CONTEXT_HELD_KEYS_ENV}={int(self._draft_context_held_keys)}"
        )
        return keep

    def _draft_context_scope(self, req: LlmRequest) -> Tuple[Sequence[int], int]:
        """The request's reuse tokens and the seed of its reuse scope."""
        seed = swa_stale_endpoint_scope_seed(
            req.lora_task_id, self._derive_reuse_salt(req.cache_salt)
        )
        return self._reuse_token_source(req), seed

    def _draft_context_claim_limit(
        self, req: LlmRequest, guard: DraftContextWindowGuard, count: bool = True
    ) -> Optional[int]:
        """The guard's claim limit; a multimodal prompt (keyed by content digests) reuses
        nothing, and its claim is still noted (``_note_draft_context_claim``). ``count`` as in
        ``DraftContextWindowGuard.claim_limit``; ``count`` False is the store prefetch's call.

        With ``TLLM_KV_DRAFT_CONTEXT_HELD_KEYS=1`` the request owns its prefix keys (the first
        call of the prompt hashes it, later ones reuse the keys). With the opt-in context-path
        counters' guard timing (``TRTLLM_PP_CTX_DIAG_GUARD=1``) the host time of the call is
        counted (``PPCtxDiag.guard_call``)."""
        if req.multimodal_hashes is not None:
            return 0
        diag = self.ctx_diag
        start = time.perf_counter() if diag is not None and diag.guard_timing else None
        tokens, seed = self._draft_context_scope(req)
        owner = req if self._draft_context_held_keys else None
        limit = guard.claim_limit(tokens, req.prompt_len, seed, count=count, owner=owner)
        if start is not None:
            diag.guard_call(
                "claim" if count else "prefetch",
                time.perf_counter() - start,
                guard.stats["prefix_hashes"],
            )
        return limit

    def _prefetch_claim_limit(self, req: LlmRequest) -> Optional[int]:
        """The opt-in caps a first chunk's reuse claim will apply: the pipeline stage
        agreement's ``py_pp_reuse_cap`` and the drafter context window guard (asked without
        counting a claim). A prefetch sized by them moves no page the claim then drops. None
        when neither is on."""
        limit = getattr(req, "py_pp_reuse_cap", None)
        guard = self._draft_context_guard if req.is_first_context_chunk else None
        if guard is not None:
            window_cap = self._draft_context_claim_limit(req, guard, count=False)
            if window_cap is not None:
                limit = window_cap if limit is None else min(limit, window_cap)
        return limit

    def _note_draft_context_claim(
        self, req: LlmRequest, guard: DraftContextWindowGuard, start: int
    ) -> None:
        """Mark what a request computing from ``start`` leaves unwritten.

        A multimodal prompt is marked too, from its raw tokens. It reuses nothing, but it
        commits its blocks: those ahead of its first multimodal token carry the same keys as a
        text prompt's, so a text prompt with that prefix can reuse them. Its later blocks are
        keyed by content digests, which no raw-token prefix matches, so their marks can only
        cap a claim that was safe.

        With ``TLLM_KV_DRAFT_CONTEXT_HELD_KEYS=1`` the request object holds its prefix keys from
        its first claim of the prompt until its first chunk is resumed
        (``DraftContextWindowGuard.release``). Timed like ``_draft_context_claim_limit``.
        """
        diag = self.ctx_diag
        timed = diag is not None and diag.guard_timing
        begin = time.perf_counter() if timed else 0.0
        tokens, seed = self._draft_context_scope(req)
        owner = req if self._draft_context_held_keys else None
        guard.note_claim(tokens, req.prompt_len, seed, start, owner=owner)
        if timed:
            diag.guard_call("note", time.perf_counter() - begin, guard.stats["prefix_hashes"])

    def _make_swa_stale_endpoint_tracker(self) -> Optional[SwaStaleEndpointTracker]:
        """Build the stale SWA endpoint tracker when TLLM_KV_SWA_STALE_ENDPOINT_KEEP is set."""
        keep = parse_swa_stale_endpoint_keep()
        if keep == 0:
            return None
        windows = [
            int(window)
            for window in self.max_attention_window_vec
            if window is not None and 0 < int(window) < self.max_seq_len
        ]
        reasons = []
        if not self.enable_block_reuse:
            reasons.append("block reuse is off")
        if self.block_reuse_policy != BlockReusePolicy.ALL_REUSABLE:
            reasons.append(f"block reuse policy is {self.block_reuse_policy}, not all_reusable")
        if self._swa_endpoint_rewind <= 0:
            reasons.append("swa_endpoint_rewind_tokens is 0 (no endpoint priority)")
        if self.is_draft:
            reasons.append("this is the draft KV cache manager")
        if not self._can_publish_block_reuse:
            reasons.append("this manager does not publish reusable blocks")
        if self._has_cp_helix:
            reasons.append("helix context parallelism is on")
        if not windows:
            reasons.append("no sliding-window layer on this rank")
        if reasons:
            logger.info(
                f"[swa-stale-endpoint] {SWA_STALE_ENDPOINT_KEEP_ENV}={keep} ignored: "
                + "; ".join(reasons)
            )
            return None
        max_nodes = parse_swa_stale_endpoint_max_nodes()
        tracker = SwaStaleEndpointTracker(
            keep=keep,
            tokens_per_block=self.tokens_per_block,
            window_size=max(windows),
            rewind_tokens=self._swa_endpoint_rewind,
            max_nodes=max_nodes,
            name=f" rank={mpi_rank()}",
            # A failed plan or drop costs only reuse; never let it stop the executor.
            errors=(RuntimeError, KVCacheLogicError, KVCacheCorruptedError),
        )
        logger.info(
            f"[swa-stale-endpoint] enabled: keep={keep} rewind={self._swa_endpoint_rewind} "
            f"window={max(windows)} tokens_per_block={self.tokens_per_block} "
            f"max_nodes={max_nodes}"
        )
        return tracker

    def _make_subagent_idle_drop_tracker(self) -> Optional[SubagentIdleDropTracker]:
        """Build the idle child-chain drop tracker when TLLM_KV_SUBAGENT_IDLE_DROP_S or
        TLLM_KV_SUBAGENT_PARENT_RESUME_DROP_S is set."""
        idle_s, parent_resume_s = parse_subagent_idle_drop_triggers()
        if idle_s == 0:
            return None
        from ..pp_stage_agree import PP_STAGE_AGREE_ENV, pp_stage_agree_requested

        mapping = self.mapping
        has_full_attention = any(
            window is None or int(window) >= self.max_seq_len
            for window in self.max_attention_window_vec
        )
        layers = self.kv_cache_manager_py_config.layers
        reasons = []
        if not self.enable_block_reuse:
            reasons.append("block reuse is off")
        if self.block_reuse_policy != BlockReusePolicy.ALL_REUSABLE:
            reasons.append(f"block reuse policy is {self.block_reuse_policy}, not all_reusable")
        if not self._can_publish_block_reuse:
            reasons.append("this manager does not publish reusable blocks")
        if self.is_draft:
            reasons.append("this is the draft KV cache manager")
        if self._has_cp_helix:
            reasons.append("helix context parallelism is on")
        if not has_full_attention:
            reasons.append("no full-attention layer on this rank")
        # The C++ planner returns no plan for a manager with an SSM or sparse life cycle, which
        # would leave an enabled tracker with only empty plans.
        if any(isinstance(layer, SsmLayerConfig) for layer in layers):
            reasons.append("an SSM layer is on this rank")
        if any(buffer.is_sparse for layer in layers for buffer in layer.buffers):
            reasons.append("a sparse-attention layer is on this rank")
        if mapping.enable_attention_dp:
            reasons.append("attention DP is on")
        if mapping.tp_size > 1 or mapping.cp_size > 1:
            reasons.append("tensor or context parallelism is on")
        if mapping.pp_size == 1:
            reasons.append("pipeline parallelism is off (only the PP loop is wired)")
        if not pp_stage_agree_requested(self._pp_context_server_environ()):
            reasons.append(f"{PP_STAGE_AGREE_ENV} is not 1")
        if reasons:
            logger.info(
                f"[subagent_idle_drop] {SUBAGENT_IDLE_DROP_S_ENV}={idle_s:g} ignored: "
                + "; ".join(reasons)
            )
            return None
        max_refs = parse_subagent_idle_drop_max_refs()
        rank = mpi_rank()
        tracker = SubagentIdleDropTracker(
            idle_s=idle_s,
            tokens_per_block=self.tokens_per_block,
            rank=rank,
            max_refs=max_refs,
            # A failed plan or demote costs only reuse; never let it stop the executor.
            errors=(RuntimeError, KVCacheLogicError, KVCacheCorruptedError),
            stats_fn=self.impl.chain_demote_stats,
            parent_resume_s=parent_resume_s,
        )
        logger.info(
            f"[subagent_idle_drop] enabled: rank={rank} idle_s={idle_s:g} "
            f"tokens_per_block={self.tokens_per_block} max_refs={max_refs}"
            + (f" parent_resume_s={parent_resume_s:g}" if parent_resume_s > 0 else "")
        )
        return tracker

    @property
    def subagent_idle_drop_enabled(self) -> bool:
        """Whether this manager tracks idle child chains (TLLM_KV_SUBAGENT_IDLE_DROP_S)."""
        return self._subagent_idle_drop is not None

    @property
    def subagent_parent_resume_enabled(self) -> bool:
        """Whether the tracker also demotes on parent resume (TLLM_KV_SUBAGENT_PARENT_RESUME_DROP_S)."""
        return self._subagent_idle_drop is not None and self._subagent_idle_drop.parent_resume_on

    def subagent_idle_drop_decide(
        self,
        pass_idx: int,
        busy_fn: Callable[[], Iterable[str]],
        parent_busy_fn: Optional[Callable[[], Iterable[str]]] = None,
    ) -> Optional[List[str]]:
        """First PP rank: demote the chains idle long enough at this schedule pass.

        ``parent_busy_fn`` gives the conversation ids of the active and queued requests, for the
        parent-resume trigger. Returns the demoted keys for the other stages, or None when off or
        nothing was picked.
        """
        tracker = self._subagent_idle_drop
        if tracker is None:
            return None
        keys = tracker.decide(pass_idx, time.monotonic(), busy_fn, parent_busy_fn)
        return keys or None

    def apply_subagent_idle_drops(
        self, keys: Iterable[str], pass_idx: Optional[int] = None
    ) -> None:
        """Other PP ranks: demote the chains the first rank demoted at this pass."""
        if self._subagent_idle_drop is not None:
            self._subagent_idle_drop.apply(keys, pass_idx)

    def disable_subagent_idle_drop(self) -> None:
        """Release every tracked chain without demoting and stop tracking."""
        if self._subagent_idle_drop is not None:
            self._subagent_idle_drop.clear()
            self._subagent_idle_drop = None

    def _make_longchain_protector(self) -> Optional[LongChainProtector]:
        """Build the long-chain protector when TLLM_KV_LONGCHAIN_PROTECT_ISL is set."""
        config = parse_longchain_protect_config()
        if config is None:
            return None
        from ..pp_stage_agree import PP_STAGE_AGREE_ENV, pp_stage_agree_requested

        mapping = self.mapping
        has_full_attention = any(
            window is None or int(window) >= self.max_seq_len
            for window in self.max_attention_window_vec
        )
        has_window = any(
            window is not None and int(window) < self.max_seq_len
            for window in self.max_attention_window_vec
        )
        layers = self.kv_cache_manager_py_config.layers
        reasons = []
        if not self.enable_block_reuse:
            reasons.append("block reuse is off")
        if self.block_reuse_policy != BlockReusePolicy.ALL_REUSABLE:
            reasons.append(f"block reuse policy is {self.block_reuse_policy}, not all_reusable")
        if not self._can_publish_block_reuse:
            reasons.append("this manager does not publish reusable blocks")
        if self.is_draft:
            reasons.append("this is the draft KV cache manager")
        if self._has_cp_helix:
            reasons.append("helix context parallelism is on")
        if not has_full_attention:
            reasons.append("no full-attention layer on this rank")
        # The C++ planner returns no demotion plan for a manager with an SSM or sparse life cycle.
        if any(isinstance(layer, SsmLayerConfig) for layer in layers):
            reasons.append("an SSM layer is on this rank")
        if any(buffer.is_sparse for layer in layers for buffer in layer.buffers):
            reasons.append("a sparse-attention layer is on this rank")
        if mapping.enable_attention_dp:
            reasons.append("attention DP is on")
        if mapping.tp_size > 1 or mapping.cp_size > 1:
            reasons.append("tensor or context parallelism is on")
        if mapping.pp_size == 1:
            reasons.append("pipeline parallelism is off (only the PP loop is wired)")
        if not pp_stage_agree_requested(self._pp_context_server_environ()):
            reasons.append(f"{PP_STAGE_AGREE_ENV} is not 1")
        tiers = list(self.impl.cache_tier_list)
        if not self._last_tier_can_hold_pins(tiers):
            # A held page is never evicted from the last tier: on the GPU it would pin memory.
            reasons.append("the last cache tier is neither host memory nor the store tier")
        if not hasattr(self.impl, "chain_demote_stats"):
            reasons.append("the chain-demote binding is missing")
        if reasons:
            logger.info(
                f"[longchain_protect] {LONGCHAIN_PROTECT_ISL_ENV}={config.isl} ignored: "
                + "; ".join(reasons)
            )
            return None
        rewind = max(0, int(self._swa_endpoint_rewind))
        if has_window and rewind == 0:
            logger.warning(
                "[longchain_protect] swa_endpoint_rewind_tokens is 0: one pin per chain, so a "
                "return that backs off from the endpoint loses its sliding window"
            )
        impl = self.impl
        last_level = CacheLevel(len(tiers) - 1)

        def stats_fn() -> List[Tuple[int, int]]:
            return [
                (int(stats.available), int(stats.total))
                for stats in impl.get_storage_statistics(last_level)
            ]

        rank = mpi_rank()
        protector = LongChainProtector(
            config,
            tokens_per_block=self.tokens_per_block,
            rewind_tokens=rewind,
            rank=rank,
            create_pin=lambda scope, tokens, pin_id: impl.create_kv_cache(scope, tokens, id=pin_id),
            stats_fn=stats_fn,
            mark_excluded=impl.mark_stats_excluded,
            clear_excluded=impl.clear_stats_excluded,
            id_in_use=lambda pin_id: pin_id in self.kv_cache_map,
            # A failed pin, close or demote costs only reuse; never let it stop the executor.
            errors=(RuntimeError, KVCacheLogicError, KVCacheCorruptedError, OutOfPagesError),
        )
        # Which level the pins and the host-availability guard watch: the last one, which is the
        # remote host level when that tier is on.
        watched_tier = self._stats_cache_level_tier_names()[-1]
        logger.info(
            f"[longchain_protect] enabled: rank={rank} isl={config.isl} "
            f"watched_level={len(tiers) - 1} watched_tier={watched_tier} "
            f"pin_after_s={config.pin_after_s:g} idle_s={config.idle_s:g} "
            f"min_host_avail={config.min_host_avail:g} floor={config.floor:g} "
            f"tokens_per_block={self.tokens_per_block} rewind={rewind} "
            f"pins_per_chain={len(protector.pin_lengths(1 << 30))}"
        )
        return protector

    def _last_tier_can_hold_pins(self, tiers: Sequence[CacheTier]) -> bool:
        """Whether the last cache tier may hold the long-chain pins' pages: host memory (local or
        remote), or the attached store tier (DISK in the tier list)."""
        if len(tiers) < 2:
            return False
        return tiers[-1] == CacheTier.HOST_MEM or self.store_level == len(tiers) - 1

    @property
    def longchain_protect_enabled(self) -> bool:
        """Whether this manager protects long idle chains (TLLM_KV_LONGCHAIN_PROTECT_ISL)."""
        return self._longchain_protect is not None

    def longchain_protect_decide(
        self, pass_idx: int, busy_fn: Callable[[], Iterable[str]]
    ) -> Optional[List[Tuple[str, str, int]]]:
        """First PP rank: pin and release chains at this schedule pass, locally.

        Returns the operations for the other stages, or None when off or there are none.
        """
        protector = self._longchain_protect
        if protector is None:
            return None
        ops = protector.decide(pass_idx, time.monotonic(), busy_fn)
        return ops or None

    def apply_longchain_protect_ops(
        self, ops: Iterable[Tuple[str, str, int]], pass_idx: Optional[int] = None
    ) -> None:
        """Other PP ranks: apply the operations the first rank applied at this pass."""
        if self._longchain_protect is not None:
            self._longchain_protect.apply(ops, pass_idx)

    def longchain_protect_floor(self) -> int:
        """Every PP rank: release the oldest pins while the host tier is below the floor."""
        protector = self._longchain_protect
        return 0 if protector is None else protector.floor()

    def longchain_protected_keys(self) -> Set[str]:
        """Keys of the pending and pinned chains (empty when off)."""
        protector = self._longchain_protect
        return set() if protector is None else protector.protected_keys()

    def disable_longchain_protect(self) -> None:
        """Close every pin without demoting and stop protecting."""
        if self._longchain_protect is not None:
            self._longchain_protect.clear()
            self._longchain_protect = None

    def _commit_swa_stale_endpoint(self, req: LlmRequest, kv_cache: _KVCache) -> None:
        """Record a finished context's endpoint and drop the windows it makes stale."""
        tracker = self._swa_stale_endpoints
        if req.multimodal_hashes is not None:
            tracker.note_skipped_multimodal()
            return
        prompt_end = req.context_current_position + req.context_remaining_length
        tracker.commit(
            tokens=self._reuse_token_source(req),
            num_tokens=prompt_end,
            seed=swa_stale_endpoint_scope_seed(
                req.lora_task_id, self._derive_reuse_salt(req.cache_salt)
            ),
            num_committed_tokens=kv_cache.num_committed_tokens,
            plan_drop=kv_cache.plan_committed_block_drop,
            reused_tokens=req.prepopulated_prompt_len,
        )

    def update_context_resources(
        self,
        scheduled_batch: ScheduledRequests,
        context_ends: Optional[Dict[int, int]] = None,
    ):
        """Update KV cache for context requests in the current batch.

        This is separated from update_resources (which handles generation
        requests only) because the overlap executor needs context KV cache
        updates to happen before next batch scheduling. Otherwise, the scheduler
        would under-estimate available KV cache for sliding-window attention
        layer. In non-overlap scheduler, you should call it together with
        update_resources().

        Args:
            scheduled_batch: the executed batch.
            context_ends: request id -> end position of the chunk this batch ran.
                When given, history and commits stop there instead of at the
                live cursor (``TLLM_PP_STAGE_AGREE=1``: under PP the cursor is
                already past chunks still queued on this stage).
        """
        hooks = (
            None if getattr(self, "is_draft", False) else _kv_hooks()
        )  # (managers built without __init__)
        for req in scheduled_batch.context_requests:
            if req.py_request_id not in self.kv_cache_map:
                continue
            kv_cache = self.kv_cache_map[req.py_request_id]
            # In the overlap scheduler, iteration N+1's eviction may
            # suspend a ctx request's KV cache while iteration N's
            # update still needs to process it. The request will be resumed by
            # the scheduler next iteration.
            if not kv_cache.is_active:
                continue
            if hooks is not None and not req.is_dummy_request:
                # Before the history advances and the commit unlocks stale window pages (an external KV pool copies
                # the window pages it keeps now, behind the forward on this stream).
                hooks.before_commit(
                    req,
                    kv_cache,
                    position=req.context_current_position,
                    last_chunk=req.context_remaining_length == 0,
                )
            should_block_reuse = (
                self.enable_block_reuse
                and self._can_publish_block_reuse
                and not req.is_dummy_request
            )
            is_all_reusable = self.block_reuse_policy == BlockReusePolicy.ALL_REUSABLE
            if context_ends is None:
                handled_end = req.context_current_position
                context_done = req.context_remaining_length == 0
            else:
                prompt_end = req.context_current_position + req.context_remaining_length
                handled_end = min(
                    context_ends.get(req.py_request_id, req.context_current_position),
                    req.context_current_position,
                )
                context_done = handled_end >= prompt_end
            should_resize = not should_block_reuse or not is_all_reusable
            should_commit = is_all_reusable or context_done

            if should_resize:
                self._resize_context_history(req, kv_cache, handled_end)
            if should_commit and not self.commit_held(req):
                if context_ends is None:
                    self.try_commit_blocks(req)
                else:
                    self.try_commit_blocks(req, commit_end=handled_end)
            # Held (commit_held): its blocks are not offered for reuse until every holder let go and called
            # commit_held_context; a failed load or a bad read-back verdict never does.
            if context_done:
                if hooks is not None and not req.is_dummy_request:
                    hooks.after_prefill(req, kv_cache)
                if self.conversation_manager is not None:
                    self.conversation_manager.save_drop_plan(req, kv_cache)
                if self._longchain_protect is not None and should_block_reuse and is_all_reusable:
                    # Before the SWA stale-endpoint drop: a replaced pin must not hold the
                    # windows that drop removes.
                    self._longchain_protect.commit(
                        req, kv_cache, self._reuse_token_source(req), time.monotonic()
                    )
                if self._swa_stale_endpoints is not None and should_block_reuse and is_all_reusable:
                    self._commit_swa_stale_endpoint(req, kv_cache)
                idle_drop_from_block = None
                if (
                    self._subagent_idle_drop is not None
                    and should_block_reuse
                    and is_all_reusable
                    and subagent_idle_drop_chain_key(req) is not None
                ):
                    if self._kv_round_trip is None:
                        self._subagent_idle_drop.commit(
                            req, kv_cache.plan_committed_chain_demote, time.monotonic()
                        )
                    else:
                        idle_drop_seen = []

                        def idle_drop_plan(from_block, _kv_cache=kv_cache, _seen=idle_drop_seen):
                            _seen.append(from_block)
                            return _kv_cache.plan_committed_chain_demote(from_block)

                        self._subagent_idle_drop.commit(req, idle_drop_plan, time.monotonic())
                        idle_drop_from_block = idle_drop_seen[-1] if idle_drop_seen else None
                if (
                    self._kv_round_trip is not None
                    and not self.is_draft
                    and should_block_reuse
                    and is_all_reusable
                ):
                    self._kv_round_trip.on_context_done(
                        req,
                        kv_cache,
                        idle_drop_from_block,
                        idle_drop_key=(
                            subagent_idle_drop_chain_key(req)
                            if idle_drop_from_block is not None
                            else None
                        ),
                    )
                # Scratch blocks are only for prefill chunks. Disable them at
                # the context/generation boundary so generation uses normal KV
                # pages before the first generation allocation.
                kv_cache.enable_swa_scratch_reuse = False

    @staticmethod
    def commit_held(req: LlmRequest) -> bool:
        """Whether ``update_context_resources`` holds back ``req``'s block commits: its in-pass prefix load has not
        settled (``py_landing_ticket``, connectors/landing_gate.py), or a holder named in ``py_commit_holds`` (a set
        of reasons; e.g. the unified pool's read-back verdict, still pending under TRTLLM_KV_POOL_LANDED_AFTER_H2D)
        has not let go. Neither attribute is set unless one of those switches is on."""
        return getattr(req, "py_landing_ticket", None) is not None or bool(
            getattr(req, "py_commit_holds", None)
        )

    def commit_held_context(self, req: LlmRequest) -> None:
        """The commit ``update_context_resources`` held back, once its last holder let go (the executor's settle of
        an in-pass load, the pool's good verdict): what the request computed so far, as that call would have
        committed it; nothing while another holder remains, or once the request's cache is gone."""
        if self.commit_held(req):
            return
        kv_cache = self.kv_cache_map.get(req.py_request_id)
        if kv_cache is None or not kv_cache.is_active:
            return
        if (
            self.block_reuse_policy == BlockReusePolicy.ALL_REUSABLE
            or req.context_remaining_length == 0
        ):
            self.try_commit_blocks(req)

    def _resize_context_history(self, req: LlmRequest, kv_cache, history_length: int) -> None:
        """Advance a context cache's history marker, or raise."""
        if self._kvcm_timer is None:
            advanced = kv_cache.resize(None, history_length)
        else:
            advanced = self._kvcm_timer.call(
                "ctx_history", kv_cache, kv_cache.resize, None, history_length
            )
        if not advanced:
            raise ValueError(
                "Failed to resize history length of KV cache for request "
                f"{req.py_request_id} to {history_length} tokens at context update"
            )

    def update_resources(
        self,
        scheduled_batch: ScheduledRequests,
        attn_metadata: "AttentionMetadata" = None,
        kv_cache_dtype_byte_size: float = None,
    ):
        if not self.is_draft:
            _update_kv_cache_draft_token_location(
                self, scheduled_batch, attn_metadata, kv_cache_dtype_byte_size
            )
        # Context request KV cache updates are handled by
        # update_context_resources, called separately from the executor loop.
        for req in scheduled_batch.generation_requests:
            if req.py_request_id not in self.kv_cache_map:
                continue
            kv_cache = self.kv_cache_map[req.py_request_id]
            # This step's own width: under the overlap scheduler
            # _allocated_draft_lens already holds step N+1's, and reclaiming
            # with it double-counts whenever consecutive widths differ.
            step_widths = self._step_draft_lens.get(req.py_request_id)
            step_draft_slots = step_widths.popleft() if step_widths else None
            # In the overlap scheduler, the scheduler for iteration N+1
            # may suspend a gen request's KV cache (via self-eviction or
            # victim eviction) while iteration N's update_resources still
            # needs to process it. Skip suspended caches — the request
            # will be resumed by the scheduler on the next iteration.
            if not kv_cache.is_active:
                continue
            accepted_draft_len = req.py_num_accepted_draft_tokens
            runtime_draft_len = req.py_rewind_len + accepted_draft_len
            # No entry: this manager did not grow through the scheduler (e.g.
            # disagg), so fall back to _generation_draft_slots' width.
            allocated_draft_slots = (
                step_draft_slots
                if step_draft_slots is not None
                else self._allocated_draft_lens.get(
                    req.py_request_id,
                    max(runtime_draft_len, self._kv_reserve_draft_tokens)
                    if self.is_draft
                    else runtime_draft_len,
                )
            )
            # Reclaim every reserved slot that was not occupied by an accepted
            # draft token.
            rewind_len = max(allocated_draft_slots - accepted_draft_len, 0)
            new_capacity = (
                None
                if req.state in (LlmRequestState.GENERATION_COMPLETE, LlmRequestState.CONTEXT_INIT)
                else kv_cache.capacity - rewind_len
            )
            history_length = (
                None
                # Reuse (history's consumer) is disabled under helix, and
                # max_beam_num_tokens mixes rank-local and global counts.
                if self.kv_compression_manages_history or self._has_cp_helix
                else req.max_beam_num_tokens - 1
            )
            if self._kvcm_timer is None:
                success = kv_cache.resize(new_capacity, history_length)
            else:
                success = self._kvcm_timer.call(
                    "rewind", kv_cache, kv_cache.resize, new_capacity, history_length
                )
            if not success:
                raise ValueError(
                    f"Failed to resize KV cache for request {req.py_request_id} "
                    f"to capacity {new_capacity} and history length "
                    f"{history_length} tokens at generation update"
                )
            self._allocated_draft_lens.pop(req.py_request_id, None)

    def copy_batch_block_offsets(
        self,
        dst_tensor: torch.Tensor,
        request_ids: List[int],
        beam_width: int,
        num_contexts: int,
        num_seqs: int,
        max_blocks: Optional[int] = None,
    ):
        self._publish_sparse_metadata()
        # Sparse history can remain on GPU while offload is deferred. Check all
        # mapped pages after publication, which can retry the deferred offload.
        if self.sparse_metadata_batch is not None and any(
            level is not None and level != GPU_LEVEL
            for req_id in request_ids
            for layer_group_id in self._sparse_layer_group_ids
            for level in self.kv_cache_map[req_id]
            .get_page_storage_snapshot(layer_group_id)
            .cache_levels
        ):
            raise RuntimeError(
                "Offloaded sparse history requires Batch metadata and sparse fetch; "
                "dense attention offsets cannot address host slots"
            )
        # max_blocks is accepted for signature parity with KVCacheManager; the
        # device-side copy op here already scales with allocated blocks only.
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

        if self._use_per_layer_page_tables:
            self._copy_batch_block_offsets_per_layer(
                dst_tensor, request_ids, copy_idx, num_contexts, num_seqs
            )
            return
        if self._attention_op_pool_groups is not None:
            self._copy_batch_block_offsets_by_op_pool(dst_tensor, request_ids, copy_idx, num_seqs)
            return
        if self._snapshot_block_offsets:
            self._copy_batch_block_offsets_snapshot(dst_tensor, copy_idx, num_seqs)
            return

        copy_batch_block_offsets_to_device(
            self.host_kv_cache_block_offsets,
            dst_tensor,
            copy_idx,
            self.index_scales,
            self.kv_offset,
            self._stream.cuda_stream,
        )

    def _copy_batch_block_offsets_snapshot(
        self, dst_tensor: torch.Tensor, copy_idx: torch.Tensor, num_seqs: int
    ) -> None:
        """The default dense copy, from a snapshot taken now (TLLM_KV_BLOCK_OFFSETS_SNAPSHOT=1).

        ``copy_batch_block_offsets_to_device`` reads its source rows and the
        IndexMapper copy index (one persistent pinned buffer that every
        ``get_copy_index`` rewrites) when the kernel runs, not when it is
        enqueued. If the next copy is prepared before this one ran -- the
        stream is held up behind the step's page onboarding, or a PP stage's
        host runs ahead of its GPU -- this copy reads the next batch's copy
        index. Here the batch's rows are gathered on the host now, staged
        through the caching host allocator (which keeps the block until the H2D
        has run), and the same kernel converts them from device memory with an
        identity copy index. Values are the host rows at enqueue time.
        """
        if num_seqs == 0:
            return
        host = self.host_kv_cache_block_offsets
        rows = torch.empty(
            (host.shape[0], num_seqs) + tuple(host.shape[2:]),
            dtype=host.dtype,
            pin_memory=prefer_pinned(),
        )
        torch.index_select(host, 1, copy_idx[:num_seqs], out=rows)
        with torch.cuda.stream(self._stream):
            device_rows = rows.to(dst_tensor.device, non_blocking=True)
            device_idx = torch.arange(num_seqs, dtype=torch.int32, device=dst_tensor.device)
            copy_batch_block_offsets_to_device(
                device_rows,
                dst_tensor,
                device_idx,
                self.index_scales,
                self.kv_offset,
                self._stream.cuda_stream,
            )

    @staticmethod
    def _derive_reuse_salt(cache_salt: str | None) -> int | None:
        """Derive ``ReuseScope.salt`` (int|None) from the ``cache_salt`` string.

        Deterministic so the same string yields the same reuse namespace across
        processes (matches C++ blockKey hashing on cacheSalt). Shared by cache
        creation, prefetch, and the cache-aware router probe so they all hit the
        same radix-tree namespace.
        """
        if cache_salt is None:
            return None
        digest = hashlib.sha256(cache_salt.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "little")

    def _set_swa_fork_point(
        self, kv_cache, fork_point: List[int], expected_prompt_length: int
    ) -> None:
        """Fill the fork cell of a new request from its raw vs pruned prefix match.

        Runs before the first resize, so every page the callback prices sees it.
        The raw match is the token-path depth in the radix tree before the
        page-coverage pruning; when it exceeds the committed (pruned) match by at
        least one block, the prompt shares a prefix with some earlier request up
        to that depth but no window pages were resident there. The cell is left
        at 0 when the divergence lies inside the endpoint-protected tail, which
        the endpoint priority already covers.
        """
        stats = self._swa_fork_stats
        stats[0] += 1
        if kv_cache is None:
            return
        try:
            raw = int(kv_cache._get_num_reusable_tokens_before_pruning())
            matched = int(kv_cache.num_committed_tokens)
        except AttributeError:
            return
        tpb = self.tokens_per_block
        if raw - matched < tpb or raw >= expected_prompt_length - self._swa_endpoint_rewind:
            return
        fork_point[0] = raw
        stats[1] += 1
        stats[2] += raw - matched
        if stats[1] in (1, 10, 100) or stats[1] % 1000 == 0:
            logger.info(
                f"KVCacheManagerV2 SWA fork anchor: {stats[1]} of {stats[0]} requests anchored "
                f"a divergence point (last: raw match {raw}, pruned {matched}, prompt "
                f"{expected_prompt_length}); pruned-away tokens so far {stats[2]}"
            )

    def pp_fork_cell_value(self, request_id: int) -> Optional[int]:
        """The fork point the cache of ``request_id`` holds (0: none), or None when no
        fork cell is kept for it (TLLM_PP_STAGE_AGREE_FORK_COHERENT, pp_fork_coherent.py)."""
        cells = getattr(self, "_pp_fork_cells", None)
        cell = None if cells is None else cells.get(request_id)
        return None if cell is None else int(cell[0])

    def pp_apply_fork_point(self, req, fork: int) -> str:
        """Set the first PP rank's fork point on ``req``'s claimed cache (pp_fork_coherent.py).

        Same conditions as ``_set_swa_fork_point``: at least one block past the
        claimed depth and before the endpoint-protected tail. Eviction priority
        of pages not created yet only. Returns the outcome (applied / same /
        cond / nocell).
        """
        from ..pp_fork_coherent import APPLIED, COND, NO_CELL, SAME, fork_point_applies

        cells = getattr(self, "_pp_fork_cells", None)
        request_id = req.py_request_id
        cell = None if cells is None else cells.get(request_id)
        kv_cache = self.kv_cache_map.get(request_id)
        if cell is None or kv_cache is None:
            return NO_CELL
        prompt_length = req.total_input_len_cp if self._has_cp_helix else req.prompt_len
        if not fork_point_applies(
            int(fork),
            int(kv_cache.num_committed_tokens),
            int(prompt_length),
            int(self.tokens_per_block),
            int(self._swa_endpoint_rewind),
        ):
            return COND
        if int(cell[0]) == int(fork):
            return SAME
        cell[0] = int(fork)
        return APPLIED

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
    ):
        assert request_id not in self.kv_cache_map, (
            f"KV cache for request {request_id} already exists"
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
        salt_int = self._derive_reuse_salt(cache_salt)
        enable_request_stats = enable_request_stats and not is_dummy and not self.is_draft
        priority_kwargs = {}
        fork_point = None
        if (
            self._swa_endpoint_rewind > 0
            and self.enable_block_reuse
            and self.block_reuse_policy == BlockReusePolicy.ALL_REUSABLE
            and not is_dummy
            and not self.is_draft
            and expected_prompt_length is not None
        ):
            native_cls = getattr(self, "_native_swa_priority", None)
            if native_cls is not None:
                # TRTLLM_KV_NATIVE_SWA_PRIORITY: the same policy, evaluated by the bindings without the GIL.
                native = native_cls(
                    int(expected_prompt_length),
                    int(self.tokens_per_block),
                    int(self._swa_endpoint_rewind),
                    has_fork=bool(getattr(self, "_swa_fork_anchor", False)),
                    has_branch=self._swa_retirer is not None,
                )
                if getattr(self, "_swa_fork_anchor", False):
                    fork_point = _NativeForkCell(native)
                if self._swa_retirer is not None:
                    branch = _NativeBranchCell(native)
                    self._swa_pending_branch = (request_id, branch)
                priority_kwargs["custom_priority_callback"] = native
                if self._session_leases is not None:
                    # A takeover retargets the same object (see _adopt_leased_cache).
                    self._lease_cells[request_id] = [native]
                _PRIO_STATS.caches_native += 1
                if not _PRIO_STATS.native_logged:
                    _PRIO_STATS.native_logged = True
                    logger.warning(
                        f"KVCM2 native SWA endpoint priority on ({NATIVE_SWA_PRIORITY_ENV}=1) "
                        f"rank={getattr(self, '_prio_rank', -1)} pid={os.getpid()}"
                    )
            else:
                if getattr(self, "_swa_fork_anchor", False):
                    fork_point = [0]
                branch = None
                if self._swa_retirer is not None:
                    # Set by _record_branch_snapshot_point after the match, before any page exists.
                    branch = _SwaBranchCell()
                    self._swa_pending_branch = (request_id, branch)
                priority_kwargs["custom_priority_callback"] = _swa_endpoint_priority(
                    expected_prompt_length,
                    self.tokens_per_block,
                    self._swa_endpoint_rewind,
                    fork_point,
                    branch,
                )
                if self._session_leases is not None:
                    # A taken-over cache's new pages are prioritized for the new prompt's endpoint.
                    cell = [priority_kwargs["custom_priority_callback"]]
                    self._lease_cells[request_id] = cell
                    priority_kwargs["custom_priority_callback"] = lambda o, lc: cell[0](o, lc)
                if getattr(self, "_prio_cb_stats", False):
                    priority_kwargs["custom_priority_callback"] = _PRIO_STATS.counted(
                        priority_kwargs["custom_priority_callback"]
                    )
                _PRIO_STATS.caches_python += 1
            if self._kvcm_timer is not None and not isinstance(
                priority_kwargs["custom_priority_callback"], _SwaEndpointPriorityType
            ):
                timed_cb = self._kvcm_timer.wrap_priority_callback(
                    priority_kwargs["custom_priority_callback"]
                )
                priority_kwargs["custom_priority_callback"] = timed_cb
        create_args = (ReuseScope(lora_id=lora_task_id, salt=salt_int), input_tokens)
        create_kwargs = dict(
            id=request_id,
            enable_request_stats=enable_request_stats,
            expected_prompt_length=expected_prompt_length,
            **priority_kwargs,
        )
        if self._kvcm_timer is None:
            kv_cache = self.impl.create_kv_cache(*create_args, **create_kwargs)
        else:
            kv_cache = self._kvcm_timer.call(
                "create", None, lambda: self.impl.create_kv_cache(*create_args, **create_kwargs)
            )
        if fork_point is not None:
            self._set_swa_fork_point(kv_cache, fork_point, expected_prompt_length)
            cells = getattr(self, "_pp_fork_cells", None)
            if cells is not None:
                if len(cells) >= 8192:
                    for stale in [r for r in cells if r not in self.kv_cache_map]:
                        del cells[stale]
                cells[request_id] = fork_point
        if priority_kwargs and getattr(self, "_swa_demote_anchors", False):
            kv_cache.set_superseded_anchor_priority(self._swa_demote_prio)
        self.kv_cache_map[request_id] = kv_cache
        if enable_request_stats and not self.enable_stats:
            self._request_stats_enabled_ids.add(request_id)
        if is_dummy:
            self.impl.mark_stats_excluded(request_id)
            kv_cache.discard_pending_stats()
        index = self.index_mapper.add_new_sequence(request_id)
        if self.sparse_metadata_batch is not None:
            self.sparse_metadata_batch.add(kv_cache, index)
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
        salt_int = self._derive_reuse_salt(cache_salt)
        return self.impl.probe_reuse(
            ReuseScope(lora_id=lora_task_id, salt=salt_int),
            input_tokens,
        )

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

        Returns None when block reuse is off, when the request has no tokens, or
        when the first contributed block is not full -- there is no committed
        block to key on yet.
        """
        if not self.enable_block_reuse:
            return None
        if (
            self._session_leases is not None
            and req.py_request_id not in self.kv_cache_map
            and self._session_leases.peek(req, self._reuse_token_source(req)) is not None
        ):
            # Session lease: a take-over commits past its own leased blocks; no block to deduplicate.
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
        """Prefetch radix-tree blocks from disk→host for upcoming context requests.

        Returns True if all prefetches succeeded, False if any failed.
        """
        if not self.enable_block_reuse:
            return False
        # Prefetch via a transient KV cache that holds the reuse-matched blocks,
        # prefetches disk->host, then closes. Holding blocks costs no GPU space
        # (never resumed) and close() needs no stream sync. The transient cache
        # is NOT registered in kv_cache_map / IndexMapper.
        success = True
        for req in requests:
            # Only as deep as the claim will reach under the opt-in claim caps.
            limit = self._prefetch_claim_limit(req)
            if limit is not None and limit <= 0:
                continue
            tokens = self._context_reuse_tokens(req, limit)
            # Use the same salt derivation as _create_kv_cache so the transient
            # cache hits the same radix-tree blocks.
            salt_int = self._derive_reuse_salt(req.cache_salt)
            kv_cache = self.impl.create_kv_cache(
                ReuseScope(lora_id=req.lora_task_id, salt=salt_int), tokens
            )
            try:
                # Prefetch to the first tier below GPU (host if present,
                # otherwise disk). prefetch() is a best-effort hint.
                prefetched = kv_cache.prefetch(CACHE_LEVEL1)
                if not prefetched:
                    logger.warning("prefetch failed for request %s", req.py_request_id)
                    success = False
            finally:
                kv_cache.close()
        return success

    def prefetch_held_context(self, request_id: int) -> bool:
        """Prefetch, to the first tier below the GPU, the pages a suspended KV cache in the map holds
        (a stage-agreement reservation of a waiting first chunk). False when there is no such cache
        or the prefetch failed; it is a best-effort hint like ``prefetch_for_context_tokens``."""
        kv_cache = self.kv_cache_map.get(request_id)
        if kv_cache is None or kv_cache.status.name != "SUSPENDED":
            return False
        if not kv_cache.prefetch(CACHE_LEVEL1):
            logger.warning("prefetch failed for held request %s", request_id)
            return False
        return True

    def reset_reuse_state(self):
        if self._kv_round_trip is not None:
            # Before the reuse state is cleared: stop every return and drop every away record.
            self._kv_round_trip.reset()
        if self._longchain_protect is not None:
            # Pins are open KV caches: clear_reusable_blocks() refuses while one is open, and
            # their blocks would survive the reset.
            self._longchain_protect.clear()
        if self._session_leases is not None:
            self._session_leases.close_all()
        self.impl.clear_reusable_blocks()
        if self.conversation_manager is not None:
            self.conversation_manager.clear()
        if self._subagent_idle_drop is not None:
            self._subagent_idle_drop.clear()
        if self._swa_stale_endpoints is not None:
            self._swa_stale_endpoints.clear()
        if self._draft_context_guard is not None:
            # No committed block is left, so no page holds an unwritten draft row.
            self._draft_context_guard.clear()
