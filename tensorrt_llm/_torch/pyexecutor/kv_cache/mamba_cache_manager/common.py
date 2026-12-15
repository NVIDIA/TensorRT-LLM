# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from __future__ import annotations

import math
import os
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING, Any, List, Literal, Optional, Protocol, Tuple

import torch

if sys.version_info[:2] >= (3, 12):
    from typing import override
else:
    from typing_extensions import override
import triton
import triton.language as tl

from tensorrt_llm._torch.pyexecutor.config_utils import mamba_effective_tp_size
from tensorrt_llm._torch.pyexecutor.device_copy import CopySite, upload
from tensorrt_llm._torch.pyexecutor.kv_cache.checkpoint import CheckpointPolicy, estimate_snapshots
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._torch.pyexecutor.resource_manager import (
    BaseResourceManager,
    KVCacheManager,
    SpeculativeAcceptance,
    SpeculativeAcceptancePhase,
    get_pp_layers,
)
from tensorrt_llm._torch.recurrent_state_spec import (
    RecurrentStateSpec,
    _extract_standard_base_planes,
    _mamba_base_planes,
    build_mamba_layer_masks,
)
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import DataRole

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams
    from tensorrt_llm._torch.pyexecutor.device_copy import DeviceCopyBuffer
    from tensorrt_llm._torch.pyexecutor.kv_cache.regions import Region
    from tensorrt_llm._torch.recurrent_state_spec import StatePlaneSpec
    from tensorrt_llm.llmapi.llm_args import DecodingBaseConfig


GB = 1 << 30
_mamba_effective_tp_size = mamba_effective_tp_size


@dataclass(frozen=True, kw_only=True)
class MambaLayerCache:
    """Persistent recurrent-state views for one local layer."""

    conv: torch.Tensor
    temporal: torch.Tensor

    def at_layer_idx(self, layer: int) -> "MambaLayerCache":
        """Return a per-layer view while preserving shared slot metadata."""
        values = {}
        for cache_field in fields(self):
            value = getattr(self, cache_field.name)
            values[cache_field.name] = (
                value
                if value is None or cache_field.metadata.get("slot_shared", False)
                else value[layer]
            )
        return type(self)(**values)


def _plane_bytes(shape: tuple[int, ...], dtype: torch.dtype | None) -> int:
    """Return total byte size of one plane slot, or 0 if empty/untyped."""
    if not shape or dtype is None:
        return 0
    return math.prod(shape) * dtype.itemsize


@dataclass(frozen=True, kw_only=True)
class MambaBaseGeometry:
    """Single-rank per-layer base recurrent-state geometry derived from a declaration."""

    conv_state_shape: tuple[int, ...]
    ssm_state_shape: tuple[int, ...]
    conv_section_dims: tuple[int, ...]
    conv_state_dtype: torch.dtype | None
    ssm_state_dtype: torch.dtype
    global_n_groups: int
    n_groups_per_rank: int
    conv_state_layout: Literal["x_b_c", "q_k_v"] | None = None
    ssm_state_encoding: str | None = None
    ssm_logical_shape: tuple[int, ...] | None = None

    @property
    def effective_ssm_logical_shape(self) -> tuple[int, ...]:
        """Logical (unpacked) per-slot SSM shape on one rank."""
        return (
            self.ssm_logical_shape if self.ssm_logical_shape is not None else self.ssm_state_shape
        )

    @property
    def conv_bytes(self) -> int:
        return _plane_bytes(self.conv_state_shape, self.conv_state_dtype)

    @property
    def ssm_bytes(self) -> int:
        return _plane_bytes(self.ssm_state_shape, self.ssm_state_dtype)

    @property
    def base_state_bytes_per_layer(self) -> int:
        return self.conv_bytes + self.ssm_bytes

    def to_layout(
        self,
        *,
        layer_mask: Sequence[bool],
        pp_layers: Sequence[int],
        mamba_pp_layers: Sequence[int],
        mapping: "Mapping",
        max_batch_size: int = 0,
        state_index_capacity: int = 0,
        num_reserved_index_slots: int = 0,
        spec_config: object | None = None,
        conv_state_layout: Literal["x_b_c", "q_k_v"] | None = None,
        attention_layer_mask: Sequence[bool] | None = None,
    ) -> "MambaStateLayout":
        """Build a pre-allocation :class:`MambaStateLayout` carrying this geometry."""
        conv_state_dtype = (
            self.conv_state_dtype if self.conv_state_dtype is not None else self.ssm_state_dtype
        )
        return MambaStateLayout(
            layer_mask=tuple(layer_mask),
            attention_layer_mask=(
                tuple(attention_layer_mask) if attention_layer_mask is not None else None
            ),
            pp_layers=tuple(pp_layers),
            mamba_pp_layers=tuple(mamba_pp_layers),
            mapping=mapping,
            conv_state_shape=self.conv_state_shape,
            ssm_state_shape=self.ssm_state_shape,
            conv_state_dtype=conv_state_dtype,
            ssm_state_dtype=self.ssm_state_dtype,
            n_groups_per_rank=self.n_groups_per_rank,
            max_batch_size=max_batch_size,
            state_index_capacity=state_index_capacity,
            slot_capacity=None,
            spec_config=spec_config,
            conv_section_dims=self.conv_section_dims,
            conv_state_layout=(
                conv_state_layout if conv_state_layout is not None else self.conv_state_layout
            ),
            global_n_groups=self.global_n_groups,
            ssm_state_encoding=self.ssm_state_encoding,
            num_reserved_index_slots=num_reserved_index_slots,
        )

    def to_estimation_layout(
        self,
        local_layers: int,
        mapping: "Mapping",
        *,
        spec_config: object | None = None,
        conv_state_layout: Literal["x_b_c", "q_k_v"] | None = None,
    ) -> "MambaStateLayout":
        """Build a minimal :class:`MambaStateLayout` for pre-allocation cost estimation."""
        layer_ids = tuple(range(local_layers))
        return self.to_layout(
            layer_mask=(True,) * local_layers,
            pp_layers=layer_ids,
            mamba_pp_layers=layer_ids,
            mapping=mapping,
            spec_config=spec_config,
            conv_state_layout=conv_state_layout,
        )


@dataclass(frozen=True, kw_only=True)
class MambaStateLayout:
    """Resolved recurrent geometry; slot capacity is filled after pool allocation."""

    layer_mask: tuple[bool, ...]
    pp_layers: tuple[int, ...]
    mamba_pp_layers: tuple[int, ...]
    mapping: "Mapping"
    conv_state_shape: tuple[int, ...]
    ssm_state_shape: tuple[int, ...]
    conv_state_dtype: torch.dtype
    ssm_state_dtype: torch.dtype
    n_groups_per_rank: int
    max_batch_size: int
    state_index_capacity: int
    slot_capacity: int | None
    spec_config: object | None
    attention_layer_mask: tuple[bool, ...] | None = None
    conv_section_dims: tuple[int, ...] = field(default_factory=tuple)
    conv_state_layout: Literal["x_b_c", "q_k_v"] | None = "x_b_c"
    global_n_groups: int | None = None
    ssm_state_encoding: str | None = None
    # The caller's explicit reservation, kept apart from the padding dummies that
    # ``state_index_capacity`` also counts and that depend on ``max_batch_size``.
    num_reserved_index_slots: int = 0

    @property
    def conv_bytes(self) -> int:
        return _plane_bytes(self.conv_state_shape, self.conv_state_dtype)

    @property
    def ssm_bytes(self) -> int:
        return _plane_bytes(self.ssm_state_shape, self.ssm_state_dtype)

    @property
    def base_state_bytes_per_layer(self) -> int:
        return self.conv_bytes + self.ssm_bytes

    def with_slot_capacity(self, slot_capacity: int) -> "MambaStateLayout":
        """Return the post-allocation context for tensor-view binding."""
        return replace(self, slot_capacity=slot_capacity)


@dataclass(frozen=True, kw_only=True)
class MambaAcceptanceBatch:
    """Accepted-token inputs for model-specific recurrent updates."""

    attention_metadata: object
    num_contexts: int
    num_generations: int
    num_accepted_tokens: torch.Tensor
    accepted_positions: torch.Tensor
    source_state_indices: torch.Tensor
    destination_state_indices: torch.Tensor
    is_dummy_request: torch.Tensor | None


class MambaState(Protocol):
    """Model-selected recurrent state; persistent views remain pool-owned."""

    @property
    def intermediate_indices(self) -> torch.Tensor | None: ...

    @property
    def intermediate_ssm(self) -> torch.Tensor | None: ...

    @property
    def intermediate_conv(self) -> torch.Tensor | None: ...

    def bind(
        self,
        context: MambaStateLayout,
        ssm_states: list[torch.Tensor],
        conv_states: list[torch.Tensor],
    ) -> None: ...

    def reset_slots(self, slots: torch.Tensor, host_slots: list[int]) -> None:
        """Reset the state of the context requests in recurrent-state ``slots``."""

    def update(self, batch: MambaAcceptanceBatch) -> None: ...

    def shutdown(self) -> None: ...

    def make_layer_cache(
        self, layer_offset: int, conv: torch.Tensor, temporal: torch.Tensor
    ) -> MambaLayerCache: ...


class BaseMambaCacheManager(ABC):
    """Abstract interface for accessing Mamba/recurrent state caches."""

    @abstractmethod
    def get_state_indices(self, *args, **kwargs) -> torch.Tensor:
        """Return slot indices of each request with shape ``[max_batch_size]``."""

    @abstractmethod
    def get_conv_states(self, layer_idx: int) -> torch.Tensor:
        """Return conv states with shape ``[slot_size, conv_dim, d_conv - 1]``."""

    @abstractmethod
    def get_ssm_states(self, layer_idx: int) -> torch.Tensor:
        """Return SSM states with shape ``[slot_size, heads, head_dim, d_state]``."""

    @abstractmethod
    def is_speculative(self) -> bool:
        """Whether speculative state is allocated."""

    @abstractmethod
    def mamba_layer_cache(self, layer_idx: int) -> MambaLayerCache | None:
        """Return the typed recurrent cache payload for one layer."""


class _PrefixReuseDiagnostics(Protocol):
    def _get_num_reusable_tokens_before_hybrid_pruning(self) -> int: ...

    def _get_num_reusable_tokens_before_pruning(self) -> int: ...


def _is_disagg_context_server(is_disagg: bool) -> bool:
    """Whether this worker only serves the context phase of disagg requests."""
    return is_disagg and os.getenv("TRTLLM_DISAGG_ROLE") == "context"


def _get_num_cuda_graph_padding_dummy_slots(
    spec_config: Optional["DecodingBaseConfig"],
    max_batch_size: int,
) -> int:
    """Return the number of persistent CUDA-graph padding dummy IDs.

    This is computed before ``ModelEngine`` exists and covers draft lengths
    reachable at every batch size, including the zero-length acceptance-rate
    fallback. ``compute_dynamic_draft_len_mapping`` is created
    later and covers only configured CUDA-graph batch sizes, so it cannot size
    this persistent ID set. DSpark confidence scheduling doubles the count: a
    ragged graph is padded with a second dummy per draft length.
    """
    if spec_config is None:
        return 1

    draft_len_schedule = getattr(spec_config, "draft_len_schedule", None)
    spec_dec_mode = getattr(spec_config, "spec_dec_mode", None)
    supports_dynamic_draft_len = (
        spec_dec_mode is not None
        and hasattr(spec_dec_mode, "support_dynamic_draft_len")
        and spec_dec_mode.support_dynamic_draft_len()
    )
    if draft_len_schedule and supports_dynamic_draft_len:
        runtime_draft_lengths = set()
        first_uncovered_batch_size = 1
        for batch_size_threshold, draft_len in draft_len_schedule.items():
            if first_uncovered_batch_size > max_batch_size:
                break
            if batch_size_threshold >= first_uncovered_batch_size:
                runtime_draft_lengths.add(draft_len)
                first_uncovered_batch_size = batch_size_threshold + 1
        if first_uncovered_batch_size <= max_batch_size:
            runtime_draft_lengths.add(0)
    else:
        max_draft_len = getattr(spec_config, "max_draft_len", 0) or 0
        max_total_draft_tokens = getattr(spec_config, "max_total_draft_tokens", 0) or 0
        is_linear_tree = getattr(
            spec_config,
            "is_linear_tree",
            max_draft_len == max_total_draft_tokens,
        )
        static_draft_len = max_draft_len if is_linear_tree else max_total_draft_tokens
        runtime_draft_lengths = {static_draft_len or 0}

    if (getattr(spec_config, "acceptance_rate_window_size", 0) or 0) > 0 and (
        getattr(spec_config, "acceptance_rate_threshold", None) is not None
    ):
        runtime_draft_lengths.add(0)
    # The second dummy of a ragged graph verifies a window one token longer.
    variants = 2 if getattr(spec_config, "enable_confidence_scheduling", False) else 1
    return variants * len(runtime_draft_lengths)


def _num_reserved_dummy_slots(
    spec_config: DecodingBaseConfig | None,
    max_batch_size: int,
    mapping: Mapping,
    num_reserved_index_slots: int = 0,
) -> int:
    """Return the reserved recurrent-state dummy slot count for one rank."""
    return max(
        _get_num_cuda_graph_padding_dummy_slots(spec_config, max_batch_size)
        + int(mapping.enable_attention_dp),
        num_reserved_index_slots,
    )


class MambaRole:
    """V2 buffer roles owned only by the hybrid Mamba manager."""

    SSM_STATE = DataRole("ssm_state")
    CONV_STATE = DataRole("conv_state")


def get_tensor_size_bytes(tensor):
    """Calculate tensor size in bytes."""
    if isinstance(tensor, torch.Tensor):
        return tensor.element_size() * tensor.nelement()
    elif isinstance(tensor, list):
        return sum(get_tensor_size_bytes(t) for t in tensor)
    return 0


def use_py_mamba_cache_manager() -> bool:
    """Check if PythonMambaCacheManager should be forced (agg mode override).

    Returns True if TRTLLM_USE_PY_MAMBA='1' is set, False otherwise.

    Agg-mode-only override: forces the V1-route MixedMambaHybridCacheManager
    with PythonMambaCacheManager inside instead of the configured manager.
    Disagg mode is unaffected — its compatibility routing selects Mixed or
    Cpp based on the transceiver configuration.
    """
    return os.environ.get("TRTLLM_USE_PY_MAMBA", "0") == "1"


class MambaHybridCacheManager(BaseResourceManager, BaseMambaCacheManager):
    """Common recurrent views and snapshot planning, independent of algorithms."""

    keeps_recurrent_state = True
    _supports_additional_snapshot_offsets = False

    if TYPE_CHECKING:
        _state_indices_buffer: DeviceCopyBuffer
        _dummy_request_mask_buffer: DeviceCopyBuffer | None
        enable_block_reuse: bool
        kv_cache_config: KvCacheConfig
        spec_config: DecodingBaseConfig | None
        mamba_layer_offsets: dict[int, int]
        all_ssm_states: torch.Tensor | list[torch.Tensor] | None
        all_conv_states: torch.Tensor | list[torch.Tensor] | None

        def update_mamba_states(
            self,
            attn_metadata: AttentionMetadata,
            num_accepted_tokens: torch.Tensor,
            state_indices: torch.Tensor,
            accepted_leaf_positions: torch.Tensor | None = None,
        ) -> None: ...

    @property
    def cuda_state_indices(self) -> torch.Tensor:
        return self._state_indices_buffer.tensor

    @property
    def _dummy_request_mask(self) -> Optional[torch.Tensor]:
        if self._dummy_request_mask_buffer is None:
            return None
        return self._dummy_request_mask_buffer.tensor

    @override
    def prepare_expect_snapshot_points(self, requests: List[LlmRequest]) -> None:
        """Set reusable Mamba snapshot boundaries before scheduling."""
        if not self.enable_block_reuse:
            for request in requests:
                request.expect_snapshot_points = []
            return

        state_config = self.kv_cache_config.mamba_state_config
        interval = state_config.periodic_snapshot_interval
        for request in requests:
            snapshot_points = set()
            if interval is not None and interval > 0:
                snapshot_points.update(range(interval, request.prompt_len + 1, interval))
            if self._supports_additional_snapshot_offsets:
                for offset in state_config.additional_snapshot_offsets_from_start:
                    if offset <= request.prompt_len:
                        snapshot_points.add(offset)
                for offset in state_config.additional_snapshot_offsets_from_end:
                    point = request.prompt_len - offset
                    if point > 0:
                        snapshot_points.add(point)
            request.expect_snapshot_points = sorted(snapshot_points)

    @override
    def on_speculative_acceptance(
        self, acceptance: SpeculativeAcceptance, phase: SpeculativeAcceptancePhase
    ) -> None:
        if phase is SpeculativeAcceptancePhase.BASE_STATE:
            attn_metadata = acceptance.attn_metadata
            state_indices = attn_metadata.mamba_metadata.state_indices
            if acceptance.leaf_positions is None:
                # Overrides of update_mamba_states that take no leaf positions
                # still serve linear acceptance.
                self.update_mamba_states(
                    attn_metadata=attn_metadata,
                    num_accepted_tokens=acceptance.num_accepted_tokens,
                    state_indices=state_indices,
                )
            else:
                self.update_mamba_states(
                    attn_metadata=attn_metadata,
                    num_accepted_tokens=acceptance.num_accepted_tokens,
                    state_indices=state_indices,
                    accepted_leaf_positions=acceptance.leaf_positions(),
                )
        else:
            self._commit_auxiliary_speculative_state(acceptance)

    def _commit_auxiliary_speculative_state(self, acceptance: SpeculativeAcceptance) -> None:
        """Commit state this manager keeps beside the declared recurrent state."""

    @override
    def is_speculative(self) -> bool:
        return self.spec_config is not None

    @override
    def get_ssm_states(self, layer_idx: int) -> torch.Tensor:
        return self.all_ssm_states[self.mamba_layer_offsets[layer_idx]]

    @override
    def get_conv_states(self, layer_idx: int) -> torch.Tensor:
        return self.all_conv_states[self.mamba_layer_offsets[layer_idx]]


_MAMBA_SSM_SEED_MASK = (1 << 62) - 1
_MAMBA_SSM_UINT64_MASK = (1 << 64) - 1
_MAMBA_SSM_SEED_BASE = 0x6A09E667F3BCC908
_MAMBA_SSM_SEED_MIX_COUNTER = 0x2545F4914F6CDD1D
_MAMBA_SSM_SEED_MIX_SLOT = 0x1B873593CC9E2D51
_MAMBA_SSM_SEED_MIX_RANK = 0x9E3779B97F4A7C15


def _splitmix64(value: int) -> int:
    """Return the SplitMix64 finalizer for ``value``."""
    value = (value + 0x9E3779B97F4A7C15) & _MAMBA_SSM_UINT64_MASK
    value ^= value >> 30
    value = (value * 0xBF58476D1CE4E5B9) & _MAMBA_SSM_UINT64_MASK
    value ^= value >> 27
    value = (value * 0x94D049BB133111EB) & _MAMBA_SSM_UINT64_MASK
    value ^= value >> 31
    return value & _MAMBA_SSM_UINT64_MASK


def compute_deterministic_mamba_seed(counter: int, slot: int, rank_offset: int) -> int:
    """Return a reproducible, nonzero int64 Philox seed."""
    folded = (
        _MAMBA_SSM_SEED_BASE
        + counter * _MAMBA_SSM_SEED_MIX_COUNTER
        + slot * _MAMBA_SSM_SEED_MIX_SLOT
        + rank_offset * _MAMBA_SSM_SEED_MIX_RANK
    ) & _MAMBA_SSM_UINT64_MASK
    seed = _splitmix64(folded) & _MAMBA_SSM_SEED_MASK
    return seed or 1


def allocate_mamba_seed_buffer(
    cache_size: int, rank_offset: int, device: torch.device
) -> torch.Tensor:
    """Allocate the graph-stable per-slot Philox seed buffer."""
    seeds = [compute_deterministic_mamba_seed(0, slot, rank_offset) for slot in range(cache_size)]
    return torch.tensor(seeds, dtype=torch.int64, device=device)


def _reset_mamba_seed_buffer(
    seed_buffer: torch.Tensor,
    slots: torch.Tensor,
    host_slots: list[int],
    *,
    counter: int,
    rank_offset: int,
) -> None:
    """Refresh selected slots in the graph-stable int64 Philox buffer."""
    seeds = [compute_deterministic_mamba_seed(counter, slot, rank_offset) for slot in host_slots]
    seed_buffer[slots] = upload(
        CopySite.RECURRENT_SLOT_SEEDS, seeds, dtype=torch.int64, device=seed_buffer.device
    )


def _host_slots_to_device(slots: list[int], device: torch.device) -> torch.Tensor:
    """Upload the slots needed immediately for reset, relocation or snapshot handling."""
    return upload(CopySite.RECURRENT_SLOT_IDS, slots, dtype=torch.long, device=device)


def _get_mamba_hybrid_pool_size(max_batch_size: int, mapping: Mapping) -> int:
    """Return the internal Mamba state pool size for MixedMambaHybridCacheManager."""
    pool_size = max_batch_size
    # One permanent slot is shared by every CUDA-graph padding sentinel.
    pool_size += 1
    if mapping.enable_attention_dp:
        # Attention-DP can insert a transient dummy request on an otherwise
        # idle rank. Keep this headroom internal so scheduler-visible
        # max_batch_size still limits real requests.
        pool_size += 1
    return pool_size


@triton.jit
def _promote_mamba_state_kernel(
    src_ptr,
    dst_ptr,
    src_idx_ptr,
    accepted_position_source_ptr,
    blk_ptr,
    num_gens,
    count,
    src_s_layer,
    src_s_row,
    src_s_step,
    dst_s_layer,
    dst_s_block,
    POSITION_SOURCE_IS_TOKEN_COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program copies a BLOCK-sized tile of the contiguous inner state for a
    # single (layer, gen) pair. grid = (num_layers * num_gens, ceil(count/BLOCK)).
    pair = tl.program_id(0)
    tile = tl.program_id(1)
    layer = (pair // num_gens).to(tl.int64)
    g = pair % num_gens
    row = tl.load(src_idx_ptr + g).to(tl.int64)
    accepted_position = tl.load(accepted_position_source_ptr + g)
    if POSITION_SOURCE_IS_TOKEN_COUNT:
        accepted_position -= 1
    acc = accepted_position.to(tl.int64)
    blk = tl.load(blk_ptr + g).to(tl.int64)

    # int64 throughout: per-layer strides are O(1e8), so layer*stride overflows
    # int32 and would corrupt addresses / fault.
    src_base = layer * src_s_layer + row * src_s_row + acc * src_s_step
    dst_base = layer * dst_s_layer + blk * dst_s_block
    offs = tile * BLOCK + tl.arange(0, BLOCK)
    mask = offs < count
    v = tl.load(src_ptr + src_base + offs, mask=mask)
    tl.store(dst_ptr + dst_base + offs, v, mask=mask)


def _promote_mamba_state_triton(
    dst: torch.Tensor,
    intermediate: torch.Tensor,
    src_state_indices: torch.Tensor,
    accepted_position_source: torch.Tensor,
    dst_state_indices: torch.Tensor,
    position_source_is_token_count: bool = False,
    BLOCK: int = 2048,
) -> None:
    """Scatter each generation request's accepted draft-step recurrent state
    from the per-request intermediate buffer into the unified C++ pool view.

    Args:
        dst: ``[num_layers, num_blocks, *state_shape]`` view of the C++ pool.
            The block dim (dim 1) is strided (the pool interleaves
            ``ssm_bytes | conv_bytes`` per block), so ``dst`` is non-contiguous.
            The kernel writes through ``dst``'s real strides, touching only this
            state's bytes -- the case that defeats torch.compile / aot_autograd
            (dtype-view mutation) and Inductor codegen (``XBLOCK`` on the uint8
            pool).
        intermediate: ``[num_layers, max_batch_size, T, *state_shape]`` dense.
        src_state_indices, accepted_position_source, dst_state_indices:
            ``[num_gens]`` int.
        position_source_is_token_count: Whether ``accepted_position_source``
            contains accepted-token counts instead of zero-based intermediate
            state positions. When true, the kernel subtracts one while
            computing the source position.

    For each gen ``g``::

        accepted_position = (
            accepted_position_source[g] - 1
            if position_source_is_token_count
            else accepted_position_source[g]
        )
        dst[:, dst_state_indices[g]] = intermediate[:, src_state_indices[g], accepted_position]

    Pure gather->scatter copy; bandwidth-bound (~85% of HBM peak), one launch.
    """
    num_layers = dst.shape[0]
    num_gens = src_state_indices.shape[0]
    if num_gens == 0:
        return
    count = 1
    for s in dst.shape[2:]:
        count *= s
    # Grid dim order matters: dim 0 -> CUDA grid.x (limit 2^31-1), dim 1 ->
    # grid.y (limit 65535). Put the (layer, gen) pairs in dim 0 since that is
    # what grows with batch size (num_layers*num_gens stays far below 2^31 for
    # any real config); the tile count in dim 1 is small (~count/BLOCK). Do NOT
    # swap them: pairs would hit the 65535 y-limit at num_layers*num_gens>65535.
    grid = (num_layers * num_gens, triton.cdiv(count, BLOCK))
    _promote_mamba_state_kernel[grid](
        intermediate,
        dst,
        src_state_indices,
        accepted_position_source,
        dst_state_indices,
        num_gens,
        count,
        intermediate.stride(0),
        intermediate.stride(1),
        intermediate.stride(2),
        dst.stride(0),
        dst.stride(1),
        POSITION_SOURCE_IS_TOKEN_COUNT=position_source_is_token_count,
        BLOCK=BLOCK,
    )


def _mamba_snapshot_rule_counts(
    kv_cache_config: KvCacheConfig,
    max_seq_len: Optional[int],
    tokens_per_block: int,
) -> Tuple[int, int]:
    """Return reachable fixed rules and their partial-block upper bound."""
    if not kv_cache_config.enable_block_reuse:
        return 0, 0

    num_rules = 0
    num_unaligned_rules = 0
    state_config = kv_cache_config.mamba_state_config
    for offset in set(state_config.additional_snapshot_offsets_from_start):
        if max_seq_len is not None and offset > max_seq_len:
            continue
        num_rules += 1
        num_unaligned_rules += int(offset % tokens_per_block != 0)
    for offset in set(state_config.additional_snapshot_offsets_from_end):
        # A from-end offset is reachable iff some valid prompt is longer than
        # the offset. Its absolute alignment depends on that prompt.
        if max_seq_len is not None and offset >= max_seq_len:
            continue
        num_rules += 1
        num_unaligned_rules += 1
    return num_rules, num_unaligned_rules


def _mamba_regular_snapshot_interval(
    kv_cache_config: KvCacheConfig,
    max_seq_len: Optional[int],
) -> Optional[int]:
    if not kv_cache_config.enable_block_reuse:
        return None
    interval = kv_cache_config.mamba_state_config.periodic_snapshot_interval
    if interval is None or interval <= 0:
        return None
    if max_seq_len is not None and interval > max_seq_len:
        return None
    return interval


def _conv_state_layout_from_plane(
    conv: "StatePlaneSpec",
    ssm: "StatePlaneSpec",
) -> Literal["x_b_c", "q_k_v"] | None:
    """Infer ``'x_b_c'`` or ``'q_k_v'`` from the convolution plane's section sizes.

    Returns ``None`` when all three sections are equal (symmetric layout) or when the plane
    declares explicit multi-section widths outside the two three-section orders.
    """
    ssm_logical = ssm.effective_logical_shape
    inner_dim = ssm_logical[0] * ssm_logical[1]
    sections = conv.shard.sections
    if len(sections) == 3:
        is_xbc = sections[0] == inner_dim and sections[1] == sections[2]
        is_qkv = sections[2] == inner_dim and sections[0] == sections[1]
        if is_xbc and is_qkv:
            return None
        if is_xbc:
            return "x_b_c"
        if is_qkv:
            return "q_k_v"
    if sections and all(width > 0 for width in sections) and sum(sections) == conv.shape[0]:
        return None
    raise ValueError(
        f"Cannot infer convolution state layout from sections {sections} and inner_dim {inner_dim}"
    )


def _resolve_conv_state_layout(
    conv: StatePlaneSpec,
    ssm: StatePlaneSpec,
    conv_state_layout: Literal["x_b_c", "q_k_v"] | None = None,
) -> Literal["x_b_c", "q_k_v"] | None:
    """Resolve and validate ``conv_state_layout`` against the convolution plane's sections."""
    inferred_conv_layout = _conv_state_layout_from_plane(conv, ssm)
    if conv_state_layout is None:
        return inferred_conv_layout
    if conv_state_layout not in ("x_b_c", "q_k_v"):
        raise ValueError(f"Unsupported convolution state layout: {conv_state_layout!r}")
    if inferred_conv_layout is not None and inferred_conv_layout != conv_state_layout:
        raise ValueError(
            f"Convolution plane sections {conv.shard.sections} do not match "
            f"conv_state_layout={conv_state_layout!r}"
        )
    return conv_state_layout


def _global_n_groups_from_planes(conv: StatePlaneSpec, ssm: StatePlaneSpec) -> int:
    """Derive global group count from the total convolution width and SSM geometry."""
    num_heads, head_dim, state_size = ssm.effective_logical_shape
    grouped_width = conv.shape[0] - num_heads * head_dim
    n_groups, remainder = divmod(grouped_width, 2 * state_size)
    if n_groups < 0 or remainder:
        raise ValueError(
            f"Convolution width ({conv.shape[0]}) minus inner_dim ({num_heads * head_dim}) "
            f"is not an even non-negative multiple of state_size ({state_size})"
        )
    return n_groups


def _resolve_base_geometry_from_planes(
    conv: StatePlaneSpec,
    ssm: StatePlaneSpec,
    mapping: Mapping,
    *,
    conv_state_layout: Literal["x_b_c", "q_k_v"] | None = None,
    is_disagg: bool = False,
) -> MambaBaseGeometry:
    """Compute single-rank per-layer base geometry from convolution and SSM planes."""
    resolved_conv_layout = _resolve_conv_state_layout(conv, ssm, conv_state_layout)
    tp_size = _mamba_effective_tp_size(mapping)
    conv_local_shape = conv.local_shape(tp_size)
    ssm_local_shape = ssm.local_shape(tp_size)
    ssm_logical_shape = ssm.local_logical_shape(tp_size) if ssm.logical_shape is not None else None
    if is_disagg and any(section % tp_size != 0 for section in conv.shard.sections):
        raise ValueError(
            "Disaggregated Mamba transfer requires each convolution "
            "state section to be divisible by tp_size"
        )
    conv_section_dims = conv.local_sections(tp_size)
    global_n_groups = _global_n_groups_from_planes(conv, ssm)
    n_groups_per_rank = global_n_groups // tp_size
    return MambaBaseGeometry(
        conv_state_shape=conv_local_shape,
        ssm_state_shape=ssm_local_shape,
        conv_section_dims=conv_section_dims,
        conv_state_dtype=conv.dtype,
        ssm_state_dtype=ssm.dtype,
        global_n_groups=global_n_groups,
        n_groups_per_rank=n_groups_per_rank,
        conv_state_layout=resolved_conv_layout,
        ssm_state_encoding=ssm.encoding,
        ssm_logical_shape=ssm_logical_shape,
    )


def resolve_mamba_base_geometry(
    spec: RecurrentStateSpec,
    mapping: Mapping,
    *,
    conv_state_layout: Literal["x_b_c", "q_k_v"] | None = None,
    is_disagg: bool = False,
) -> MambaBaseGeometry:
    """Compute single-rank per-layer base state geometry from ``spec``."""
    conv, ssm = _extract_standard_base_planes(spec)
    return _resolve_base_geometry_from_planes(
        conv,
        ssm,
        mapping,
        conv_state_layout=conv_state_layout,
        is_disagg=is_disagg,
    )


def resolve_mamba_layer_masks(
    spec: RecurrentStateSpec,
    *,
    spec_config: DecodingBaseConfig | None = None,
    num_draft_layers: int | None = None,
    is_draft: bool = False,
    use_separate_draft_kv_cache: bool = False,
) -> tuple[list[bool], list[bool]]:
    """Return ``(mamba_layer_mask, full_attention_layer_mask)`` for one manager."""
    if num_draft_layers is None:
        num_draft_layers = 0
        if spec_config is not None:
            from tensorrt_llm._torch.speculative.utils import get_num_spec_layers

            num_draft_layers = get_num_spec_layers(spec_config) or 0
    return build_mamba_layer_masks(
        spec.recurrent_layer_mask,
        spec.attention_layer_mask,
        num_draft_layers,
        is_draft=is_draft,
        use_separate_draft_kv_cache=use_separate_draft_kv_cache,
    )


def _resolve_layout_from_base_planes(
    conv: StatePlaneSpec,
    ssm: StatePlaneSpec,
    mapping: Mapping,
    *,
    mamba_layer_mask: Sequence[bool],
    full_attention_layer_mask: Sequence[bool],
    max_batch_size: int,
    spec_config: DecodingBaseConfig | None = None,
    num_reserved_index_slots: int = 0,
    conv_state_layout: Literal["x_b_c", "q_k_v"] | None = None,
    is_disagg: bool = False,
    pp_layers: Sequence[int] | None = None,
    mamba_pp_layers: Sequence[int] | None = None,
    num_appended_attention_layers: int = 0,
) -> MambaStateLayout:
    """Build a pre-allocation :class:`MambaStateLayout` from standard base planes."""
    if len(mamba_layer_mask) != len(full_attention_layer_mask):
        raise ValueError(
            f"layer_mask length ({len(full_attention_layer_mask)}) must match "
            f"mamba_layer_mask length ({len(mamba_layer_mask)})"
        )
    if num_appended_attention_layers < 0:
        raise ValueError(
            f"num_appended_attention_layers must be non-negative (got {num_appended_attention_layers})"
        )
    if pp_layers is None:
        combined_mask = [
            is_mamba or is_attn
            for is_mamba, is_attn in zip(mamba_layer_mask, full_attention_layer_mask)
        ] + [True] * num_appended_attention_layers
        pp_layers, _ = get_pp_layers(
            sum(combined_mask),
            mapping,
            spec_config=spec_config,
            layer_mask=combined_mask,
        )
    if mamba_pp_layers is None:
        mamba_pp_layers = [
            idx for idx in pp_layers if idx < len(mamba_layer_mask) and mamba_layer_mask[idx]
        ]
    num_reserved_dummy_slots = _num_reserved_dummy_slots(
        spec_config, max_batch_size, mapping, num_reserved_index_slots
    )
    if mamba_pp_layers:
        geometry = _resolve_base_geometry_from_planes(
            conv,
            ssm,
            mapping,
            conv_state_layout=conv_state_layout,
            is_disagg=is_disagg,
        )
    else:
        geometry = MambaBaseGeometry(
            conv_state_shape=(),
            ssm_state_shape=(),
            conv_section_dims=(),
            conv_state_dtype=conv.dtype,
            ssm_state_dtype=ssm.dtype,
            global_n_groups=_global_n_groups_from_planes(conv, ssm),
            n_groups_per_rank=0,
            conv_state_layout=_resolve_conv_state_layout(conv, ssm, conv_state_layout),
            ssm_state_encoding=ssm.encoding,
        )

    return geometry.to_layout(
        layer_mask=mamba_layer_mask,
        attention_layer_mask=full_attention_layer_mask,
        pp_layers=pp_layers,
        mamba_pp_layers=mamba_pp_layers,
        mapping=mapping,
        max_batch_size=max_batch_size,
        state_index_capacity=max_batch_size + num_reserved_dummy_slots,
        num_reserved_index_slots=num_reserved_index_slots,
        spec_config=spec_config,
    )


def resolve_mamba_state_layout(
    spec: RecurrentStateSpec,
    mapping: Mapping,
    *,
    mamba_layer_mask: Sequence[bool],
    full_attention_layer_mask: Sequence[bool],
    max_batch_size: int,
    spec_config: DecodingBaseConfig | None = None,
    num_reserved_index_slots: int = 0,
    conv_state_layout: Literal["x_b_c", "q_k_v"] | None = None,
    is_disagg: bool = False,
    num_appended_attention_layers: int = 0,
) -> MambaStateLayout:
    """Resolve the pre-allocation :class:`MambaStateLayout` for one rank from ``spec``."""
    conv, ssm = _extract_standard_base_planes(spec)
    return _resolve_layout_from_base_planes(
        conv,
        ssm,
        mapping,
        mamba_layer_mask=mamba_layer_mask,
        full_attention_layer_mask=full_attention_layer_mask,
        max_batch_size=max_batch_size,
        spec_config=spec_config,
        num_reserved_index_slots=num_reserved_index_slots,
        conv_state_layout=conv_state_layout,
        is_disagg=is_disagg,
        num_appended_attention_layers=num_appended_attention_layers,
    )


def _resolve_base_geometry_from_source(
    source: RecurrentStateSpec | MambaKVCacheParams | Any,
    mapping: Mapping,
    *,
    conv_state_layout: Literal["x_b_c", "q_k_v"] = "x_b_c",
    default_ssm_dtype: torch.dtype | None = None,
    is_disagg: bool = False,
) -> MambaBaseGeometry:
    """Resolve single-rank base geometry from a spec, ``MambaKVCacheParams``, or test stub."""
    if isinstance(source, RecurrentStateSpec):
        return resolve_mamba_base_geometry(
            source,
            mapping,
            conv_state_layout=conv_state_layout,
            is_disagg=is_disagg,
        )
    from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams

    if isinstance(source, MambaKVCacheParams):
        if source.mamba_ssm_cache_dtype is None and default_ssm_dtype is not None:
            source = replace(source, mamba_ssm_cache_dtype=default_ssm_dtype)
        conv, ssm = _mamba_base_planes(source, conv_state_layout)
        return _resolve_base_geometry_from_planes(
            conv,
            ssm,
            mapping,
            conv_state_layout=conv_state_layout,
            is_disagg=is_disagg,
        )
    # Lightweight test stubs monkeypatched into ``_get_local_mamba_cache_layout``.
    tp_size = _mamba_effective_tp_size(mapping)
    conv_dtype: torch.dtype | None = getattr(source, "dtype", None)
    ssm_dtype: torch.dtype = source.mamba_ssm_cache_dtype or (
        default_ssm_dtype if default_ssm_dtype is not None else conv_dtype
    )
    ssm_shape = (source.num_heads // tp_size, source.head_dim, source.state_size)
    conv_kernel = getattr(source, "conv_kernel", None)
    global_n_groups = getattr(source, "n_groups", 0)
    n_groups_per_rank = global_n_groups // tp_size
    if conv_kernel is not None:
        inner_dim = source.head_dim * source.num_heads
        grouped_dim = global_n_groups * source.state_size
        conv_shape: tuple[int, ...] = ((inner_dim + 2 * grouped_dim) // tp_size, conv_kernel - 1)
    else:
        conv_shape = ()
    return MambaBaseGeometry(
        conv_state_shape=conv_shape,
        ssm_state_shape=ssm_shape,
        conv_section_dims=(),
        conv_state_dtype=conv_dtype,
        ssm_state_dtype=ssm_dtype,
        global_n_groups=global_n_groups,
        n_groups_per_rank=n_groups_per_rank,
        conv_state_layout=conv_state_layout,
    )


def _get_local_mamba_cache_layout(
    model_config: ModelConfig,
    mapping: Mapping,
    *,
    spec_config: DecodingBaseConfig | None = None,
    is_draft: bool = False,
    use_separate_draft_kv_cache: bool = False,
) -> tuple[RecurrentStateSpec | MambaKVCacheParams, int, int]:
    """Return the recurrent declaration and rank-local layer counts."""
    source, layers, attention_count = _local_state_layers(
        model_config,
        mapping,
        spec_config=spec_config,
        is_draft=is_draft,
        use_separate_draft_kv_cache=use_separate_draft_kv_cache,
    )
    return source, len(layers), attention_count


def _local_state_layers(
    model_config: ModelConfig,
    mapping: Mapping,
    *,
    spec_config: DecodingBaseConfig | None = None,
    is_draft: bool = False,
    use_separate_draft_kv_cache: bool = False,
) -> tuple[RecurrentStateSpec | MambaKVCacheParams, dict[int, int], int]:
    """Resolve layer positions before an estimator or manager declares its local state.

    Cache construction and affine sizing must follow the model's PP layout:
    partition base layers first, then place appended speculative layers on the
    last PP rank. When ``model_config`` resolves a :class:`RecurrentStateSpec`,
    layer masks are computed directly from it without converting through
    :class:`MambaKVCacheParams`.
    """
    from tensorrt_llm._torch.models.modeling_utils import get_model_config_recurrent_state_spec

    source: RecurrentStateSpec | MambaKVCacheParams | None = get_model_config_recurrent_state_spec(
        model_config
    )
    if source is not None:
        mamba_layer_mask, full_attention_layer_mask = resolve_mamba_layer_masks(
            source,
            spec_config=spec_config,
            is_draft=is_draft,
            use_separate_draft_kv_cache=use_separate_draft_kv_cache,
        )
    else:
        from tensorrt_llm._torch.pyexecutor.config_utils import extract_mamba_kv_cache_params

        source = extract_mamba_kv_cache_params(model_config, spec_config=spec_config)
        mamba_layer_mask, full_attention_layer_mask = source.get_layer_masks(
            is_draft=is_draft,
            use_separate_draft_kv_cache=use_separate_draft_kv_cache,
        )
    combined_layer_mask = [
        is_mamba or is_attention
        for is_mamba, is_attention in zip(mamba_layer_mask, full_attention_layer_mask)
    ]
    local_layer_indices, _ = get_pp_layers(
        sum(combined_layer_mask),
        mapping,
        spec_config=spec_config,
        layer_mask=combined_layer_mask,
    )
    local_mamba_layers = {
        layer_idx: offset
        for offset, layer_idx in enumerate(local_layer_indices)
        if mamba_layer_mask[layer_idx]
    }
    local_attention_layers = sum(
        full_attention_layer_mask[layer_idx] for layer_idx in local_layer_indices
    )
    return source, local_mamba_layers, local_attention_layers


def _estimate_mamba_hybrid_cache_cost(
    model_config: ModelConfig,
    mapping: Mapping,
    *,
    max_batch_size: int,
    kv_cache_config: KvCacheConfig,
    tokens_per_block: int,
    max_seq_len: int | None,
    num_reserved_dummy_slots: int,
    include_explicit_snapshots: bool,
    cap_partial_attention_snapshots: bool,
    extra_state_bytes_per_rank: int = 0,
    states_bytes_per_layer: Callable[[RecurrentStateSpec | MambaKVCacheParams], int | None]
    | None = None,
    checkpoint_policies: dict[str, CheckpointPolicy] | None = None,
    checkpoint_provider: Callable[[MambaBaseGeometry, dict[int, int]], Sequence[Region]]
    | None = None,
    is_draft: bool = False,
    use_separate_draft_kv_cache: bool = False,
    attention_slope_override: int | None = None,
    attention_page_bytes_override: int = 0,
    draft_scratch_tokens: int = 0,
    **kwargs: Any,
) -> tuple[int, int]:
    """Return the hybrid cache's (bytes per token, fixed bytes) estimate.

    ``draft_scratch_tokens`` is the capacity each request holds beyond its
    history for a drafter whose layers share the manager; it is charged to the
    attention layers here, and the caller charges the draft layers.
    A checkpoint provider declares physical planes for both live state and snapshots.
    Managers with layer buffers can override their size through ``states_bytes_per_layer``.
    """
    spec_config = kwargs.get("spec_config")
    state_bytes_per_rank = 0
    fixed_region_bytes = 0
    regions: Sequence[Region] = ()
    if checkpoint_provider is None:
        source, local_mamba_layers, local_attention_layers = _get_local_mamba_cache_layout(
            model_config,
            mapping,
            spec_config=spec_config,
            is_draft=is_draft,
            use_separate_draft_kv_cache=use_separate_draft_kv_cache,
        )
        if local_mamba_layers:
            bytes_per_layer = states_bytes_per_layer(source) if states_bytes_per_layer else None
            if bytes_per_layer is None:
                if isinstance(source, RecurrentStateSpec):
                    bytes_per_layer = resolve_mamba_base_geometry(
                        source, mapping
                    ).base_state_bytes_per_layer
                else:
                    bytes_per_layer = source.get_states_bytes_per_layer(mapping)
            state_bytes_per_rank = local_mamba_layers * bytes_per_layer
    else:
        source, offsets, local_attention_layers = _local_state_layers(
            model_config,
            mapping,
            spec_config=spec_config,
            is_draft=is_draft,
            use_separate_draft_kv_cache=use_separate_draft_kv_cache,
        )
        if offsets:
            geometry = (
                resolve_mamba_base_geometry(source, mapping)
                if isinstance(source, RecurrentStateSpec)
                else _resolve_base_geometry_from_source(source, mapping)
            )
            declared = checkpoint_provider(geometry, offsets)
            fixed_region_bytes = sum(region.fixed_bytes() for region in declared)
            regions = tuple(region for region in declared if region.fixed_slot_count is None)
            state_bytes_per_rank = sum(region.bytes_per_slot() for region in regions)
    attention_slope = attention_slope_override
    if attention_slope is None:
        attention_slope = (
            KVCacheManager.get_cache_size_per_token(
                model_config,
                mapping,
                num_layers=local_attention_layers,
                **kwargs,
            )
            if local_attention_layers > 0
            else 0
        )
    state_bytes_per_rank += extra_state_bytes_per_rank
    max_resident_sequences = max_batch_size * mapping.pp_size + int(
        kwargs.get("gen_preemption_headroom", 0)
    )

    if include_explicit_snapshots:
        fixed_rules, unaligned_fixed_rules = _mamba_snapshot_rule_counts(
            kv_cache_config, max_seq_len, tokens_per_block
        )
    else:
        fixed_rules = 0
        unaligned_fixed_rules = 0
    live_slots = max_resident_sequences + num_reserved_dummy_slots
    live_bytes = live_slots * state_bytes_per_rank + fixed_region_bytes
    attention_block_bytes = attention_slope * tokens_per_block

    interval = _mamba_regular_snapshot_interval(kv_cache_config, max_seq_len)
    has_unaligned_periodic_snapshot = interval is not None and interval % tokens_per_block != 0
    # A custom policy prices retained copies of its own planes. Keep live memory independent.
    policy_bytes = 0
    if checkpoint_policies and kv_cache_config.enable_block_reuse and max_seq_len:
        capacity = max_resident_sequences * max_seq_len
        default = max_resident_sequences * fixed_rules + (capacity // interval if interval else 0)
        for region in regions:
            policy = checkpoint_policies.get(region.name)
            if policy is not None:
                count = estimate_snapshots(policy, capacity, max_resident_sequences, default)
                policy_bytes += count * region.bytes_per_slot()
                state_bytes_per_rank -= region.bytes_per_slot()
    if cap_partial_attention_snapshots:
        # Snapshot alignment is unknown while estimating cache cost. Once a
        # snapshot is possible, reserve one retained partial attention page
        # per resident lineage. Dummy requests carry no attention capacity.
        has_non_live_ssm_capacity = fixed_rules > 0 or interval is not None or policy_bytes > 0
        partial_attention_slots = max_resident_sequences if has_non_live_ssm_capacity else 0
    else:
        partial_attention_slots = max_resident_sequences * unaligned_fixed_rules
    # attention_page_bytes_override adds the per-sequence attention state
    # that a retained partial page also pins (an attention layout's ring of
    # recent tokens).
    intercept = (
        live_bytes + policy_bytes + max_resident_sequences * fixed_rules * state_bytes_per_rank
    )
    intercept += partial_attention_slots * (attention_block_bytes + attention_page_bytes_override)

    if interval is None:
        regular_slope = 0
    else:
        regular_slope = math.ceil(state_bytes_per_rank / interval)
        if has_unaligned_periodic_snapshot and not cap_partial_attention_snapshots:
            regular_slope += math.ceil(attention_block_bytes / interval)
    intercept += max_batch_size * draft_scratch_tokens * attention_slope
    return attention_slope + regular_slope, intercept


# The split legacy modules import the original implementation helpers as a
# group. Keep private helpers in this internal export list while the package
# facade exposes only its compatibility surface.
__all__ = [
    "BaseMambaCacheManager",
    "MambaBaseGeometry",
    "MambaHybridCacheManager",
    "MambaLayerCache",
    "MambaStateLayout",
    "MambaAcceptanceBatch",
    "MambaRole",
    "resolve_mamba_base_geometry",
    "resolve_mamba_layer_masks",
    "resolve_mamba_state_layout",
    "use_py_mamba_cache_manager",
    "get_tensor_size_bytes",
]


def _stack_state_views(states: List[torch.Tensor]) -> Optional[torch.Tensor]:
    """Returns one ``[num_layers, num_slots, *state_shape]`` view of ``states``.

    A stacked view collapses per-layer promotion loop into a single launch of _promote_mamba_state_triton.
    This requires per-layer pool views to be *affine*: identical dtype/device/shape/strides, and base
    pointers spaced by a constant. returns ``None`` otherwise.
    """
    if not states:
        return None
    ref = states[0]
    # TensorWrapper exposes CUDA pointers; CPU contract tests use per-layer views.
    if ref.device.type != "cuda":
        return None
    if len(states) == 1:
        return ref.unsqueeze(0)
    for state in states[1:]:
        if (
            state.dtype != ref.dtype
            or state.device != ref.device
            or state.shape != ref.shape
            or state.stride() != ref.stride()
        ):
            return None
    itemsize = ref.element_size()
    layer_stride_bytes = states[1].data_ptr() - states[0].data_ptr()
    if layer_stride_bytes <= 0 or layer_stride_bytes % itemsize != 0:
        return None
    base = states[0].data_ptr()
    if any(
        state.data_ptr() != base + layer * layer_stride_bytes for layer, state in enumerate(states)
    ):
        return None
    layer_stride = layer_stride_bytes // itemsize
    # Highest element one layer's view can reach, so the flat wrapper below
    # covers every byte the stacked view addresses and no more.
    layer_extent = 1 + sum((size - 1) * stride for size, stride in zip(ref.shape, ref.stride()))
    total_elems = (len(states) - 1) * layer_stride + layer_extent
    flat = convert_to_torch_tensor(TensorWrapper(base, ref.dtype, [total_elems]))
    return flat.as_strided([len(states)] + list(ref.shape), [layer_stride] + list(ref.stride()))


def _promote_intermediate_states(
    destination_states: tuple[torch.Tensor, ...],
    intermediate_states: torch.Tensor,
    batch: MambaAcceptanceBatch,
    stacked: torch.Tensor | None = None,
) -> None:
    """Copy accepted positions from [layer, batch, step, ...] into per-layer pools."""
    # Preserve the established kernel monkeypatch point without coupling the
    # model-owned recurrent states through inheritance.
    from tensorrt_llm._torch.pyexecutor.kv_cache import mamba_cache_manager

    if stacked is not None:
        mamba_cache_manager._promote_mamba_state_triton(
            stacked,
            intermediate_states,
            batch.source_state_indices,
            batch.accepted_positions,
            batch.destination_state_indices,
        )
        return
    for layer_offset, destination in enumerate(destination_states):
        mamba_cache_manager._promote_mamba_state_triton(
            destination.unsqueeze(0),
            intermediate_states[layer_offset : layer_offset + 1],
            batch.source_state_indices,
            batch.accepted_positions,
            batch.destination_state_indices,
        )
