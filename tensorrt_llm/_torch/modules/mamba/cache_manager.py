# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mamba2-owned speculative and replay cache state."""

from __future__ import annotations

import math
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import torch

if sys.version_info[:2] >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

from tensorrt_llm._torch.pyexecutor.config_utils import is_speculation_gate_enabled
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
    MambaAcceptanceBatch,
    MambaLayerCache,
    MambaStateLayout,
    _get_local_mamba_cache_layout,
    _is_disagg_context_server,
    _promote_intermediate_states,
    _reachable_draft_lengths,
    _reset_mamba_seed_buffer,
    _resolve_base_geometry_from_source,
    _stack_state_views,
    allocate_mamba_seed_buffer,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
    compute_deterministic_mamba_seed as compute_deterministic_mamba_seed,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.mamba_cache_manager_v2 import (
    MambaHybridCacheManagerV2,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.page_table import PageTableSpec
from tensorrt_llm._torch.pyexecutor.kv_cache.regions import RegionProvider
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import DataRole

from .replay_metadata import Mamba2VerifyMode, ReplayMamba2Metadata
from .replay_region import REPLAY_STATE_REGION, Mamba2ReplayRegion, ReplayLayout

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig

MIN_REPLAY_HISTORY_SIZE = 16
# Per-layer replay history roles, in ReplayHistory attribute order.
_REPLAY_HISTORY_ROLES = {
    "old_x": DataRole("mamba2_old_x"),
    "old_B": DataRole("mamba2_old_B"),
    "old_dt": DataRole("mamba2_old_dt"),
    "old_dA_cumsum": DataRole("mamba2_old_dA_cumsum"),
}
# Held by the first local layer. KVCM copies 16-byte payloads; a row holds
# [prev_num_accepted_tokens, cache_buf_idx, padding, padding] as int32.
_REPLAY_META_ROLE = DataRole("mamba2_replay_meta")
_REPLAY_META_BYTES = 16
_REPLAY_META_PNAT = 0
_REPLAY_META_CACHE_BUF_IDX = 1


class ReplayStateUpdateMetadata(NamedTuple):
    """Shared tensors and fixed sizes for replay state updates."""

    prev_num_accepted_tokens: torch.Tensor
    cache_buf_idx: torch.Tensor
    replay_step_width: int
    replay_history_size: int


def _advance_replay_state(
    replay_metadata: ReplayStateUpdateMetadata,
    replay_indices: torch.Tensor,
    accepted_tokens: torch.Tensor,
    is_dummy_request: torch.Tensor | None = None,
) -> None:
    """Advance double-buffered replay bookkeeping of ``replay_indices`` after a verify step."""
    slots = replay_indices.long()
    accepted_tokens = accepted_tokens.to(replay_metadata.prev_num_accepted_tokens.dtype)
    previous = replay_metadata.prev_num_accepted_tokens[slots]
    wrote_checkpoint = (
        previous + replay_metadata.replay_step_width > replay_metadata.replay_history_size
    )
    next_accepted = torch.where(wrote_checkpoint, accepted_tokens, previous + accepted_tokens)
    cache_buffer = replay_metadata.cache_buf_idx[slots]
    next_cache_buffer = torch.where(wrote_checkpoint, 1 - cache_buffer, cache_buffer)
    if is_dummy_request is not None:
        next_accepted = torch.where(is_dummy_request, previous, next_accepted)
        next_cache_buffer = torch.where(is_dummy_request, cache_buffer, next_cache_buffer)
    replay_metadata.prev_num_accepted_tokens[slots] = next_accepted
    replay_metadata.cache_buf_idx[slots] = next_cache_buffer


def uses_mamba_ssm_stochastic_rounding(
    requested: bool, ssm_cache_dtype: torch.dtype | None
) -> bool:
    """Single Philox stochastic-rounding predicate shared by Mamba2 cache managers and mixer."""
    return bool(requested and ssm_cache_dtype == torch.float16)


@dataclass(frozen=True, kw_only=True)
class _PlainMamba2LayerCache(MambaLayerCache):
    """Non-speculative two-tensor Mamba2 layer view."""

    @property
    def mamba2_verify_mode(self) -> Mamba2VerifyMode:
        return Mamba2VerifyMode.INTERMEDIATE


@dataclass(frozen=True, kw_only=True)
class Mamba2LayerCache(MambaLayerCache):
    """Per-layer Mamba2 intermediate or replay views consumed by its mixer."""

    verify_mode: Mamba2VerifyMode = field(
        default=Mamba2VerifyMode.INTERMEDIATE,
        metadata={"slot_shared": True},
    )
    intermediate_conv_window: torch.Tensor | None = None
    intermediate_ssm: torch.Tensor | None = None
    mamba_ssm_rand_seed: torch.Tensor | None = field(
        default=None,
        metadata={"slot_shared": True},
    )
    prev_num_accepted_tokens: torch.Tensor | None = field(
        default=None,
        metadata={"slot_shared": True},
    )
    cache_buf_idx: torch.Tensor | None = field(
        default=None,
        metadata={"slot_shared": True},
    )
    old_x: torch.Tensor | None = None
    old_B: torch.Tensor | None = None
    old_dt: torch.Tensor | None = None
    old_dA_cumsum: torch.Tensor | None = None

    @property
    def mamba2_verify_mode(self) -> Mamba2VerifyMode:
        return self.verify_mode


def mamba_seed_rank_offset(mapping: Mapping) -> int:
    """Return a distinct deterministic seed offset for this parallel rank."""
    return mapping.tp_rank * 1_000_003 + mapping.pp_rank * 1_000_033 + mapping.rank * 1_009


class Mamba2State:
    """Intermediate promotion plus Mamba2 stochastic-rounding seeds."""

    uses_replay = False
    verify_mode: ClassVar[Mamba2VerifyMode] = Mamba2VerifyMode.INTERMEDIATE

    def __init__(self, *, stochastic_rounding: bool = False) -> None:
        self._stochastic_rounding = stochastic_rounding
        self._ssm_states: tuple[torch.Tensor, ...] = ()
        self._conv_states: tuple[torch.Tensor, ...] = ()
        self._stacked_ssm: torch.Tensor | None = None
        self._stacked_conv: torch.Tensor | None = None
        self.intermediate_ssm: torch.Tensor | None = None
        self.intermediate_conv: torch.Tensor | None = None
        self.intermediate_indices: torch.Tensor | None = None
        self.rand_seed: torch.Tensor | None = None
        self._seed_request_counter = 0
        self._seed_rank_offset = 0

    def bind(
        self,
        context: MambaStateLayout,
        ssm_states: list[torch.Tensor],
        conv_states: list[torch.Tensor],
    ) -> None:
        self._ssm_states = tuple(ssm_states)
        self._conv_states = tuple(conv_states)
        self._stacked_ssm = _stack_state_views(ssm_states)
        self._stacked_conv = _stack_state_views(conv_states)
        if not context.mamba_pp_layers:
            return

        device = ssm_states[0].device

        if context.spec_config is not None:
            tokens_per_step = context.spec_config.tokens_per_gen_step
            common_shape = [
                len(context.mamba_pp_layers),
                context.max_batch_size,
                tokens_per_step,
            ]
            self.intermediate_ssm = torch.zeros(
                common_shape + list(context.ssm_state_shape),
                dtype=context.ssm_state_dtype,
                device=device,
            )
            self.intermediate_conv = torch.zeros(
                common_shape + list(context.conv_state_shape),
                dtype=context.conv_state_dtype,
                device=device,
            )
            self.intermediate_indices = torch.arange(
                context.max_batch_size, dtype=torch.int32, device=device
            )
        self._seed_rank_offset = (
            context.mapping.tp_rank * 1_000_003
            + context.mapping.pp_rank * 1_000_033
            + context.mapping.rank * 1_009
        )
        if self._stochastic_rounding and ssm_states:
            states = ssm_states[0]
            self.rand_seed = allocate_mamba_seed_buffer(
                states.shape[0], self._seed_rank_offset, states.device
            )

    def reset_slots(self, slots: torch.Tensor, host_slots: list[int]) -> None:
        if self.rand_seed is None:
            return
        self._seed_request_counter += 1
        _reset_mamba_seed_buffer(
            self.rand_seed,
            slots,
            host_slots,
            counter=self._seed_request_counter,
            rank_offset=self._seed_rank_offset,
        )

    def _layer_cache_fields(self, layer_offset: int) -> dict[str, torch.Tensor | None]:
        fields: dict[str, torch.Tensor | None] = {}
        if self.intermediate_conv is not None:
            fields["intermediate_conv_window"] = self.intermediate_conv[layer_offset]
        if self.intermediate_ssm is not None:
            fields["intermediate_ssm"] = self.intermediate_ssm[layer_offset]
        if self.rand_seed is not None:
            fields["mamba_ssm_rand_seed"] = self.rand_seed
        return fields

    def shutdown(self) -> None:
        self._ssm_states = ()
        self._conv_states = ()
        self._stacked_ssm = None
        self._stacked_conv = None
        self.intermediate_ssm = None
        self.intermediate_conv = None
        self.intermediate_indices = None
        self.rand_seed = None

    def update(self, batch: MambaAcceptanceBatch) -> None:
        if self.intermediate_indices is None:
            return
        _promote_intermediate_states(
            self._ssm_states, self.intermediate_ssm, batch, self._stacked_ssm
        )
        _promote_intermediate_states(
            self._conv_states, self.intermediate_conv, batch, self._stacked_conv
        )

    def make_layer_cache(
        self, layer_offset: int, conv: torch.Tensor, temporal: torch.Tensor
    ) -> Mamba2LayerCache:
        return Mamba2LayerCache(
            conv=conv,
            temporal=temporal,
            verify_mode=self.verify_mode,
            **self._layer_cache_fields(layer_offset),
        )


class ReplayHistory:
    """Own Mamba2 replay history, seeds, bookkeeping, and conv promotion."""

    verify_mode: ClassVar[Mamba2VerifyMode] = Mamba2VerifyMode.REPLAY

    @property
    def intermediate_ssm(self) -> torch.Tensor | None:
        return None

    def __init__(self, tokens_per_gen_step: int) -> None:
        self._ssm_states: tuple[torch.Tensor, ...] = ()
        self._conv_states: tuple[torch.Tensor, ...] = ()
        self._stacked_conv: torch.Tensor | None = None
        self.intermediate_conv: torch.Tensor | None = None
        self.intermediate_indices: torch.Tensor | None = None
        self.rand_seed: torch.Tensor | None = None
        self._seed_request_counter = 0
        self._seed_rank_offset = 0
        self.replay_step_width = tokens_per_gen_step
        self.replay_history_size = max(MIN_REPLAY_HISTORY_SIZE, tokens_per_gen_step)
        self.prev_num_accepted_tokens: torch.Tensor | None = None
        self.cache_buf_idx: torch.Tensor | None = None
        # Stacked [layer, slot, ...] tensors, or per-layer views of PRIVATE
        # pool buffers that are not evenly spaced across layers.
        self.old_x: torch.Tensor | list[torch.Tensor] | None = None
        self.old_B: torch.Tensor | list[torch.Tensor] | None = None
        self.old_dt: torch.Tensor | list[torch.Tensor] | None = None
        self.old_dA_cumsum: torch.Tensor | list[torch.Tensor] | None = None
        self._replay_meta: torch.Tensor | None = None
        self._pool_layers: list[dict[DataRole, torch.Tensor]] | None = None

    @property
    def uses_replay(self) -> bool:
        return True

    @property
    def replay_shares_state_slot(self) -> bool:
        """The replay kernels address the history by its own replay slot."""
        return False

    def replay_layout(self, context: MambaStateLayout, layer_id: int) -> ReplayLayout:
        """Per-slot shapes of one layer's replay history.

        The first local layer also holds the replay metadata row.
        """
        if not context.mamba_pp_layers:
            return {}
        num_heads, head_dim, d_state = context.ssm_state_shape
        history = self.replay_history_size
        layout = {
            _REPLAY_HISTORY_ROLES["old_x"]: (
                context.conv_state_dtype,
                [2, history, num_heads, head_dim],
            ),
            _REPLAY_HISTORY_ROLES["old_B"]: (
                context.conv_state_dtype,
                [2, history, context.n_groups_per_rank, d_state],
            ),
            _REPLAY_HISTORY_ROLES["old_dt"]: (torch.float32, [2, num_heads, history]),
            _REPLAY_HISTORY_ROLES["old_dA_cumsum"]: (torch.float32, [2, num_heads, history]),
        }
        if layer_id == context.mamba_pp_layers[0]:
            layout[_REPLAY_META_ROLE] = (
                torch.int32,
                [_REPLAY_META_BYTES // torch.int32.itemsize],
            )
        return layout

    def bind_replay_pool(self, layers: list[dict[DataRole, torch.Tensor]]) -> None:
        """Use the manager's per-layer pool views instead of allocating history.

        Each view's first dimension is a replay slot.
        """
        self._pool_layers = layers

    def validate(self, context: MambaStateLayout) -> None:
        if context.spec_config is None:
            raise ValueError("Mamba2 replay requires speculative decoding")
        if context.n_groups_per_rank <= 0 and context.mamba_pp_layers:
            raise ValueError("Mamba2 replay requires at least one state group per rank")

    def bind(
        self,
        context: MambaStateLayout,
        ssm_states: list[torch.Tensor],
        conv_states: list[torch.Tensor],
    ) -> None:
        self._ssm_states = tuple(ssm_states)
        self._conv_states = tuple(conv_states)
        self._stacked_conv = _stack_state_views(conv_states)
        self._seed_rank_offset = (
            context.mapping.tp_rank * 1_000_003
            + context.mapping.pp_rank * 1_000_033
            + context.mapping.rank * 1_009
        )
        if not context.mamba_pp_layers:
            return

        states = ssm_states
        cache_size = states[0].shape[0]
        device = states[0].device
        tokens_per_step = context.spec_config.tokens_per_gen_step
        common_intermediate_shape = [
            len(context.mamba_pp_layers),
            context.max_batch_size,
            tokens_per_step,
        ]
        self.intermediate_conv = torch.zeros(
            common_intermediate_shape + list(context.conv_state_shape),
            dtype=context.conv_state_dtype,
            device=device,
        )
        self.intermediate_indices = torch.arange(
            context.max_batch_size, dtype=torch.int32, device=device
        )
        self.rand_seed = allocate_mamba_seed_buffer(cache_size, self._seed_rank_offset, device)

        if self._pool_layers is not None:
            self._bind_pool_history()
            return

        num_heads, head_dim, d_state = context.ssm_state_shape
        common_replay_shape = [len(context.mamba_pp_layers), cache_size, 2]
        self.prev_num_accepted_tokens = torch.zeros(cache_size, dtype=torch.int32, device=device)
        self.cache_buf_idx = torch.zeros(cache_size, dtype=torch.int32, device=device)
        self.old_x = torch.zeros(
            common_replay_shape + [self.replay_history_size, num_heads, head_dim],
            dtype=context.conv_state_dtype,
            device=device,
        )
        self.old_B = torch.zeros(
            common_replay_shape + [self.replay_history_size, context.n_groups_per_rank, d_state],
            dtype=context.conv_state_dtype,
            device=device,
        )
        self.old_dt = torch.zeros(
            common_replay_shape + [num_heads, self.replay_history_size],
            dtype=torch.float32,
            device=device,
        )
        self.old_dA_cumsum = torch.zeros_like(self.old_dt)

    def _bind_pool_history(self) -> None:
        layers = self._pool_layers
        self._replay_meta = layers[0][_REPLAY_META_ROLE]
        self.prev_num_accepted_tokens = self._replay_meta[:, _REPLAY_META_PNAT]
        self.cache_buf_idx = self._replay_meta[:, _REPLAY_META_CACHE_BUF_IDX]
        for name, role in _REPLAY_HISTORY_ROLES.items():
            views = [layer[role] for layer in layers]
            stacked = _stack_state_views(views)
            setattr(self, name, stacked if stacked is not None else views)

    def _layer_cache_fields(self, layer_offset: int) -> dict[str, torch.Tensor | None]:
        return {
            "mamba_ssm_rand_seed": self.rand_seed,
            "intermediate_conv_window": self.intermediate_conv[layer_offset],
            "prev_num_accepted_tokens": self.prev_num_accepted_tokens,
            "cache_buf_idx": self.cache_buf_idx,
            "old_x": self.old_x[layer_offset],
            "old_B": self.old_B[layer_offset],
            "old_dt": self.old_dt[layer_offset],
            "old_dA_cumsum": self.old_dA_cumsum[layer_offset],
        }

    def make_layer_cache(
        self,
        layer_offset: int,
        conv: torch.Tensor,
        temporal: torch.Tensor,
    ) -> Mamba2LayerCache:
        return Mamba2LayerCache(
            conv=conv,
            temporal=temporal,
            verify_mode=self.verify_mode,
            **self._layer_cache_fields(layer_offset),
        )

    def reset_replay_slots(self, replay_slots: torch.Tensor) -> None:
        """Clear the replay history and bookkeeping of ``replay_slots``."""
        if self.prev_num_accepted_tokens is None:
            return
        if self._replay_meta is not None:
            self._replay_meta.index_fill_(0, replay_slots, 0)
        else:
            self.prev_num_accepted_tokens.index_fill_(0, replay_slots, 0)
            self.cache_buf_idx.index_fill_(0, replay_slots, 0)
        for buffer in (self.old_x, self.old_B, self.old_dt, self.old_dA_cumsum):
            if isinstance(buffer, torch.Tensor):
                buffer.index_fill_(1, replay_slots, 0)
            else:
                for layer_buffer in buffer:
                    layer_buffer.index_fill_(0, replay_slots, 0)

    def reset_slots(
        self,
        slots: torch.Tensor,
        host_slots: list[int],
        replay_slots: torch.Tensor | None = None,
    ) -> None:
        """Reset context requests' replay history and refresh their state-slot seeds."""
        if self.prev_num_accepted_tokens is None:
            return
        self.reset_replay_slots(slots if replay_slots is None else replay_slots)
        if self.rand_seed is not None:
            self._seed_request_counter += 1
            _reset_mamba_seed_buffer(
                self.rand_seed,
                slots,
                host_slots,
                counter=self._seed_request_counter,
                rank_offset=self._seed_rank_offset,
            )

    def update(self, batch: MambaAcceptanceBatch, replay_slots: torch.Tensor | None = None) -> None:
        """Advance the bookkeeping of ``replay_slots`` and promote the accepted conv windows.

        ``replay_slots`` are the generation rows' replay slots; ``None`` means
        their destination state slots.
        """
        metadata = self.get_replay_metadata()
        if metadata is None:
            raise RuntimeError("Mamba2 replay buffers are not bound")
        _advance_replay_state(
            metadata,
            batch.destination_state_indices if replay_slots is None else replay_slots,
            batch.num_accepted_tokens,
            batch.is_dummy_request,
        )
        _promote_intermediate_states(
            self._conv_states, self.intermediate_conv, batch, self._stacked_conv
        )

    def get_replay_metadata(self) -> ReplayStateUpdateMetadata | None:
        if self.prev_num_accepted_tokens is None or self.cache_buf_idx is None:
            return None
        return ReplayStateUpdateMetadata(
            prev_num_accepted_tokens=self.prev_num_accepted_tokens,
            cache_buf_idx=self.cache_buf_idx,
            replay_step_width=self.replay_step_width,
            replay_history_size=self.replay_history_size,
        )

    def shutdown(self) -> None:
        self._ssm_states = ()
        self._conv_states = ()
        self._stacked_conv = None
        self.intermediate_conv = None
        self.intermediate_indices = None
        self.rand_seed = None
        self.prev_num_accepted_tokens = None
        self.cache_buf_idx = None
        self.old_x = None
        self.old_B = None
        self.old_dt = None
        self.old_dA_cumsum = None
        self._replay_meta = None
        self._pool_layers = None


def mamba2_has_variable_draft_width(
    spec_config: object | None, max_batch_size: int | None = None
) -> bool:
    """Replay needs a full verify window on every subsequent generation step."""
    schedule = getattr(spec_config, "draft_len_schedule", None)
    if schedule is None and getattr(spec_config, "max_concurrency", None) is None:
        return is_speculation_gate_enabled(spec_config)

    # A schedule is only proven safe for linear one-engine MTP-Eagle. Do not
    # infer a cap from CUDA graph sizes: eager batches can exceed those sizes.
    mode = getattr(spec_config, "spec_dec_mode", None)
    if mode is None or not mode.is_mtp_eagle_one_model():
        return True
    width = spec_config.max_draft_len
    if width is None or not spec_config.is_linear_tree:
        return True
    allocated = spec_config.tokens_per_gen_step - 1
    widths = _reachable_draft_lengths(spec_config, max_batch_size or 1)
    if schedule and max(schedule.values()) > min(width, allocated):
        raise ValueError("Mamba2 draft length exceeds the allocated verify window")
    return not max_batch_size or allocated != width or widths != {allocated}


def create_mamba2_state(
    *,
    spec_config: object | None,
    use_replay: bool,
    stochastic_rounding: bool = False,
    max_batch_size: int | None = None,
) -> Mamba2State | ReplayHistory:
    """Build Mamba2 intermediate state or compact replay history."""
    variable_width = mamba2_has_variable_draft_width(spec_config, max_batch_size)
    if use_replay:
        if spec_config is None:
            raise ValueError("Mamba replay requires speculative decoding")
        if variable_width:
            raise ValueError("Mamba2 replay requires a fixed draft width")
        return ReplayHistory(spec_config.tokens_per_gen_step)
    return Mamba2State(stochastic_rounding=stochastic_rounding)


def _mamba2_replay_gate(
    spec_config: object | None,
    ssm_cache_dtype: torch.dtype,
    stochastic_rounding: bool,
    max_batch_size: int | None = None,
) -> tuple[bool, list[str]]:
    """Return whether Mamba2 replay is selected, with the reasons it is not."""
    sm = get_sm_version()
    use_replay = spec_config is not None and sm >= 80
    reasons = []
    if spec_config is None:
        reasons.append("Replay kernel requires speculative decoding; using non-replay path")
    if spec_config is not None and (getattr(spec_config, "use_dynamic_tree", False)):
        reasons.append("Replay kernel incompatible with tree attention; using legacy MTP path")
        use_replay = False
    if mamba2_has_variable_draft_width(spec_config, max_batch_size):
        # Replay commits an accepted prefix on the next fixed-width verify launch.
        # A draft-free step needs that state already materialized in the pool.
        reasons.append("Dynamic draft length requires intermediate Mamba states")
        use_replay = False
    if stochastic_rounding and ssm_cache_dtype == torch.float16 and not (100 <= sm < 120):
        reasons.append(
            "Replay kernel Philox requires 100 <= sm < 120; "
            "using legacy MTP path for stochastic rounding support"
        )
        use_replay = False
    if os.environ.get("TRTLLM_USE_MAMBA_REPLAY", "1") == "0":
        reasons.append("Replay kernel is disabled by TRTLLM_USE_MAMBA_REPLAY=0")
        use_replay = False
    return use_replay, reasons


def select_mamba2_state(
    *,
    spec_config: object | None,
    ssm_cache_dtype: torch.dtype,
    stochastic_rounding: bool,
    max_batch_size: int | None = None,
) -> Mamba2State | ReplayHistory:
    """Apply Mamba2 replay gates and return its selected update policy."""
    use_replay, reasons = _mamba2_replay_gate(
        spec_config, ssm_cache_dtype, stochastic_rounding, max_batch_size
    )
    for reason in reasons:
        logger.info(reason)
    if os.environ.get("TRTLLM_USE_MAMBA_REPLAY", "1") != "0":
        logger.info("Replay kernel is not changed since TRTLLM_USE_MAMBA_REPLAY=1")
    return create_mamba2_state(
        spec_config=spec_config,
        use_replay=use_replay,
        stochastic_rounding=stochastic_rounding,
        max_batch_size=max_batch_size,
    )


class NemotronHybridCacheManager(MambaHybridCacheManagerV2):
    """Nemotron/Mamba2 geometry, replay selection and seed ownership.

    The replay history lives in a region of its own, declared and indexed by
    ``Mamba2ReplayRegion``.
    """

    _speculative_state: Mamba2State | ReplayHistory
    mamba_metadata_cls = ReplayMamba2Metadata
    _replay_region: Mamba2ReplayRegion | None = None
    _context_only = False

    @override
    def __init__(
        self,
        *,
        use_replay_state_update: bool | None = None,
        mamba_ssm_stochastic_rounding: bool | None = None,
        model_config: ModelConfig | None = None,
        model: torch.nn.Module | None = None,
        sparse_attention_config: object = None,
        **pool_args,
    ) -> None:
        if mamba_ssm_stochastic_rounding is None:
            if model_config is not None:
                mamba_params = pool_args.get("mamba_params")
                state_layout = pool_args.get("state_layout")
                if mamba_params is not None:
                    ssm_cache_dtype = mamba_params.mamba_ssm_cache_dtype
                elif state_layout is not None:
                    ssm_cache_dtype = state_layout.ssm_state_dtype
                else:
                    ssm_cache_dtype = None
                mamba_ssm_stochastic_rounding = uses_mamba_ssm_stochastic_rounding(
                    getattr(model_config.quant_config, "mamba_ssm_stochastic_rounding", False),
                    ssm_cache_dtype,
                )
            else:
                mamba_ssm_stochastic_rounding = False
        if model_config is not None:
            # Only the selected target can opt in. The built-in implementation
            # shares this manager and keeps explicit conversation boundaries.
            target = getattr(model_config, "modeling_v2_target", None)
            self._supports_periodic_conversation_snapshots = (
                getattr(target, "supports_periodic_conversation_snapshots", False) is True
            )
            # The manager tells its draft layers apart by the model's layer count.
            pool_args.setdefault("pretrained_config", model_config.pretrained_config)
        self._mamba_ssm_stochastic_rounding = mamba_ssm_stochastic_rounding
        self._requested_replay = use_replay_state_update
        # A disaggregated context server never decodes and keeps no replay history.
        self._context_only = _is_disagg_context_server(pool_args.get("is_disagg", False))
        self._replay_region = None
        pool_args.setdefault("conv_state_layout", "x_b_c")
        super().__init__(**pool_args)

    @property
    @override
    def is_context_only_cache(self) -> bool:
        """Every rank of a context worker omits generation-only Mamba buffers."""
        return self._context_only

    @override
    def _initialize_spec_state(self) -> Mamba2State | ReplayHistory:
        if self._requested_replay is not None:
            state = create_mamba2_state(
                spec_config=self.spec_config,
                use_replay=self._requested_replay,
                stochastic_rounding=self._mamba_ssm_stochastic_rounding,
                max_batch_size=self._state_layout.max_batch_size,
            )
        else:
            state = select_mamba2_state(
                spec_config=self.spec_config,
                ssm_cache_dtype=self.ssm_state_dtype,
                stochastic_rounding=self._mamba_ssm_stochastic_rounding,
                max_batch_size=self._state_layout.max_batch_size,
            )

        if self._context_only:
            # No verify step can follow a disaggregated prefill. Keep ordinary
            # state and seeds, without histories indexed by physical pool slot.
            self._state_layout = replace(self._state_layout, spec_config=None)
            return Mamba2State(stochastic_rounding=self._mamba_ssm_stochastic_rounding)

        if isinstance(state, ReplayHistory):
            from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
                _mamba_effective_tp_size,
            )

            if self.local_num_mamba_layers and self._global_n_groups % _mamba_effective_tp_size(
                self._state_layout.mapping
            ):
                raise ValueError("Replay state groups must be divisible by the effective TP size")
            state.validate(self._state_layout)
        return state

    @override
    def _region_providers(self) -> Sequence[RegionProvider]:
        providers = super()._region_providers()
        if (
            not isinstance(self._speculative_state, ReplayHistory)
            or self._context_only
            or not self.mamba_pp_layers
        ):
            return providers
        self._replay_region = Mamba2ReplayRegion(
            self._speculative_state,
            self._state_layout,
            self.layer_offsets,
            self._index_mapper_capacity,
            self.kv_cache_config.max_util_for_resume,
        )
        return (*providers, self._replay_region)

    @override
    def page_table_spec(self) -> PageTableSpec:
        """The generation worker starts the replay history afresh."""
        spec = super().page_table_spec()
        if self._replay_region is None:
            return spec
        return replace(
            spec, untransferred_roles=spec.untransferred_roles | self._replay_region.roles
        )

    @override
    def get_disagg_ignored_roles(self) -> frozenset[DataRole]:
        """The generation worker starts the replay history afresh."""
        roles = super().get_disagg_ignored_roles()
        if self._replay_region is not None:
            roles |= self._replay_region.roles
        return roles

    @override
    def _setup_model_state(self) -> None:
        region = self._replay_region
        if region is not None:
            region.bind(
                self._get_state_buffer,
                self.layer_offsets,
                self.get_region_group_ids(REPLAY_STATE_REGION),
                self._host_state_indices.shape[0],
                self.cuda_state_indices.device,
            )
        super()._setup_model_state()

    @property
    def replay_layer_group_id(self) -> int | None:
        """Layer group of the replay history's own slots; None without replay."""
        region = self._replay_region
        return region.group_id if region is not None else None

    @property
    def cuda_replay_state_indices(self) -> torch.Tensor:
        region = self._replay_region
        return (
            region.cuda_indices(self.cuda_state_indices)
            if region is not None
            else self.cuda_state_indices
        )

    def get_replay_state_indices(
        self, request_ids: list[int] | None = None
    ) -> torch.Tensor | list[int]:
        """Replay slots like get_state_indices(), without touching the dummy mask."""
        if request_ids is None:
            return self.cuda_replay_state_indices
        region = self._replay_region
        if region is None or region.group_id is None:
            return [self._request_id_to_state_index[rid] for rid in request_ids]
        return region.request_indices(request_ids)

    @override
    def _restore_memory_bindings(self) -> None:
        super()._restore_memory_bindings()
        if self._replay_region is not None and self.local_num_mamba_layers:
            self._replay_region.restore_indices(self.kv_cache_map)

    @override
    def _setup_state_indices(self, requests, num_contexts: int = 0) -> None:
        super()._setup_state_indices(requests, num_contexts)
        if self._replay_region is not None and self.local_num_mamba_layers:
            self._replay_region.prepare(
                requests,
                self.kv_cache_map,
                self.cuda_state_indices,
                self._host_state_indices,
                num_contexts,
                self._skips_steady_state_index_upload,
            )

    @override
    def _reset_context_mamba_slots(self, num_contexts: int) -> None:
        if self._replay_region is None:
            super()._reset_context_mamba_slots(num_contexts)
        else:
            self._replay_region.reset_context(
                num_contexts, self.cuda_state_indices, self._host_state_indices
            )

    @override
    def _update_model_state(self, batch: MambaAcceptanceBatch) -> None:
        if self._replay_region is None:
            super()._update_model_state(batch)
        else:
            self._replay_region.update(batch, self.cuda_state_indices)

    @override
    def free_resources(self, request, pin_on_release: bool = False) -> None:
        if self._replay_region is not None:
            self._replay_region.release(request.py_request_id)
        super().free_resources(request, pin_on_release)

    @override
    def shutdown(self) -> None:
        if self._replay_region is not None:
            self._replay_region.shutdown()
        super().shutdown()

    @override
    def _largest_max_batch_size_for_gpu_quota(self, gpu_quota: int) -> int | None:
        # The base search keeps the original replay region. Below a schedule
        # cutoff it may need a different layout, invalidating the fit estimate.
        if (
            self._requested_replay is None
            and not self._context_only
            and mamba2_has_variable_draft_width(self.spec_config, self.max_batch_size)
            and not mamba2_has_variable_draft_width(self.spec_config, 1)
        ):
            return None
        return super()._largest_max_batch_size_for_gpu_quota(gpu_quota)

    @classmethod
    @override
    def _estimate_fixed_region_bytes(
        cls,
        model_config,
        mapping: Mapping,
        *,
        max_batch_size: int,
        kv_cache_config,
        **kwargs,
    ) -> int:
        if _is_disagg_context_server(kwargs.get("is_disagg", False)):
            return 0
        return Mamba2ReplayRegion.estimate_fixed_bytes(
            cls._estimate_replay_bytes_per_slot(
                model_config, mapping, max_batch_size=max_batch_size, **kwargs
            ),
            mapping,
            max_batch_size,
            kv_cache_config.max_util_for_resume,
            **kwargs,
        )

    @classmethod
    def _estimate_replay_bytes_per_slot(
        cls, model_config: ModelConfig, mapping: Mapping, **kwargs: Any
    ) -> int:
        """Bytes of one replay slot across the local Mamba2 layers; 0 without replay."""
        spec_config = kwargs.get("spec_config")
        if spec_config is None:
            return 0
        source, local_layers, _ = _get_local_mamba_cache_layout(
            model_config,
            mapping,
            spec_config=spec_config,
            is_draft=kwargs.get("is_draft", False),
            use_separate_draft_kv_cache=kwargs.get("use_separate_draft_kv_cache", False),
        )
        if not local_layers:
            return 0
        geometry = _resolve_base_geometry_from_source(source, mapping, conv_state_layout="x_b_c")
        if geometry.ssm_state_encoding is not None:
            return 0
        ssm_cache_dtype = geometry.ssm_state_dtype
        quant_config = getattr(model_config, "quant_config", None)
        stochastic_rounding = kwargs.get(
            "mamba_ssm_stochastic_rounding",
            uses_mamba_ssm_stochastic_rounding(
                getattr(quant_config, "mamba_ssm_stochastic_rounding", False),
                ssm_cache_dtype,
            ),
        )
        use_replay = kwargs.get("use_replay_state_update")
        cap = kwargs.get("max_batch_size")
        if use_replay is None:
            use_replay, _ = _mamba2_replay_gate(
                spec_config, ssm_cache_dtype, stochastic_rounding, cap
            )
        elif mamba2_has_variable_draft_width(spec_config, cap) and use_replay:
            raise ValueError("Mamba2 replay requires a fixed draft width")
        if not use_replay:
            return 0
        context = geometry.to_estimation_layout(
            local_layers,
            mapping,
            spec_config=spec_config,
            conv_state_layout="x_b_c",
        )
        state = ReplayHistory(spec_config.tokens_per_gen_step)
        return sum(
            dtype.itemsize * math.prod(shape)
            for layer_id in context.mamba_pp_layers
            for dtype, shape in state.replay_layout(context, layer_id).values()
        )

    @property
    def mamba2_verify_mode(self) -> Mamba2VerifyMode | None:
        if self.spec_config is None or self._speculative_state is None:
            return None
        return self._speculative_state.verify_mode

    @override
    def mamba_layer_cache(self, layer_idx: int) -> MambaLayerCache:
        if self._speculative_state is not None and self.spec_config is not None:
            return self._speculative_state.make_layer_cache(
                self.mamba_layer_offsets[layer_idx],
                self.get_conv_states(layer_idx),
                self.get_ssm_states(layer_idx),
            )
        return _PlainMamba2LayerCache(
            conv=self.get_conv_states(layer_idx),
            temporal=self.get_ssm_states(layer_idx),
        )

    def get_replay_state_update_metadata(self) -> ReplayStateUpdateMetadata | None:
        state = self._speculative_state
        return state.get_replay_metadata() if isinstance(state, ReplayHistory) else None

    def get_mamba_ssm_rand_seed(self) -> torch.Tensor | None:
        return self._speculative_state.rand_seed


def get_nemotron_cache_params(config, *, spec_config=None, quant_config=None):
    """Derive Mamba2 state geometry from the Nemotron hybrid pattern."""
    from tensorrt_llm._torch.pyexecutor.config_utils import build_mamba_kv_cache_params

    pattern = config.hybrid_override_pattern
    return build_mamba_kv_cache_params(
        config,
        state_size=config.ssm_state_size,
        conv_kernel=config.conv_kernel,
        num_heads=config.mamba_num_heads,
        n_groups=config.n_groups,
        head_dim=config.mamba_head_dim,
        mamba_mask=[layer == "M" for layer in pattern],
        target_full_attn_mask=[layer == "*" for layer in pattern],
        spec_config=spec_config,
        quant_config=quant_config,
    )


__all__ = [
    "Mamba2LayerCache",
    "Mamba2State",
    "Mamba2VerifyMode",
    "ReplayHistory",
    "NemotronHybridCacheManager",
    "create_mamba2_state",
    "select_mamba2_state",
    "uses_mamba_ssm_stochastic_rounding",
    "get_nemotron_cache_params",
    "mamba_seed_rank_offset",
]
