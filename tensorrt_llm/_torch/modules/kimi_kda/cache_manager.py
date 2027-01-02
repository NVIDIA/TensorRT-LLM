# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kimi K3 cache manager: KDA fused-verify replay state, FP4 MLA layout and drafter layers."""

from __future__ import annotations

import math
import sys
from collections import Counter
from collections.abc import Sequence
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

import torch

if sys.version_info[:2] >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

from tensorrt_llm._torch.kda_prefill_schedule import KdaCopySite
from tensorrt_llm._torch.pyexecutor.device_copy import upload
from tensorrt_llm._torch.pyexecutor.kv_cache.fp4_mla_layout_hooks import Fp4MlaLayoutHooks
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheLayerOwner,
    KVCacheLayerSpec,
    Role,
    _gpu_alloc_granularity,
    _max_admissible_sequences,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
    MambaAcceptanceBatch,
    MambaBaseGeometry,
    MambaLayerCache,
    MambaRole,
    MambaStateLayout,
    _get_local_mamba_cache_layout,
    _host_slots_to_device,
    _is_disagg_context_server,
    _num_reserved_dummy_slots,
    _promote_intermediate_states,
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
from tensorrt_llm._torch.pyexecutor.kv_cache.regions import Region, RegionProvider, TensorPlane
from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp, DataType
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.virtual_memory import RestoreMode
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.math_utils import ceil_div
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttnLifeCycle,
    BufferConfig,
    DataRole,
    KVCacheManagerConfig,
    RegionAllocationUnit,
    RegionConfig,
    RemoteCacheTierConfig,
    ReusePolicy,
    SsmLayerConfig,
)

from .kimi_k3_mamba_metadata import KDAVerifyMode
from .recurrent_region import RECURRENT_STATE_REGION, KDARecurrentRegion
from .replay_region import REPLAY_STATE_REGION, KDA2Fp4LiveHistory, KDAReplayRegion, ReplayLayout

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams
    from tensorrt_llm._torch.recurrent_state_spec import RecurrentStateSpec
    from tensorrt_llm.llmapi.llm_args import DecodingBaseConfig

    from .kda_2fp4 import ReplayHistory


@dataclass(frozen=True, kw_only=True)
class _PlainKDALayerCache(MambaLayerCache):
    """Non-speculative two-tensor KDA layer view."""

    @property
    def kda_verify_mode(self) -> KDAVerifyMode:
        return KDAVerifyMode.INTERMEDIATE

    @property
    def uniform_verify_steps(self) -> int:
        raise RuntimeError(
            "ragged speculative verification requires the KDA replay caches or the "
            "cache manager's intermediate verification buffers"
        )


@dataclass(frozen=True, kw_only=True)
class KDAReplayLayerCache(MambaLayerCache):
    """Per-layer KDA replay tensors consumed by fused multi-token verify."""

    verify_mode: KDAVerifyMode = field(
        default=KDAVerifyMode.FUSED_REPLAY,
        metadata={"slot_shared": True},
    )
    prev_num_accepted_tokens: torch.Tensor | None = field(
        default=None,
        metadata={"slot_shared": True},
    )
    kda_conv_q: torch.Tensor | None = None
    kda_conv_k: torch.Tensor | None = None
    kda_conv_v: torch.Tensor | None = None
    kda_k_cache: torch.Tensor | None = None
    kda_g_cache: torch.Tensor | None = None
    kda_v_cache: torch.Tensor | None = None
    kda_beta_cache: torch.Tensor | None = None
    # [slots, 3, num_spec, heads, head_dim]: fp32 vn, beta * k, and decay.
    kda_state_tok: torch.Tensor | None = None

    @property
    def kda_verify_mode(self) -> KDAVerifyMode:
        if self.kda_conv_q is None:
            return KDAVerifyMode.INTERMEDIATE
        return self.verify_mode

    @property
    def uniform_verify_steps(self) -> int:
        if self.kda_k_cache is not None:
            return 1 + self.kda_k_cache.shape[1]
        if self.kda_state_tok is not None:
            return 1 + self.kda_state_tok.shape[2]
        raise RuntimeError(
            "ragged speculative verification requires the KDA replay caches or the "
            "cache manager's intermediate verification buffers"
        )

    def commit_conv_window(
        self,
        slot_indices: torch.Tensor,
        conv_pool: torch.Tensor,
        replay_slot_indices: torch.Tensor | None = None,
    ) -> None:
        """Seed the replay convolution windows from the live pool.

        Args:
            slot_indices: ``[n]`` recurrent-state slots of the conv pool rows.
            conv_pool: ``[slots, 3D, W - 1]`` live convolution pool.
            replay_slot_indices: ``[n]`` replay slots of the same requests;
                ``slot_indices`` when ``None``.
        """
        from ._kda_kernels import copy_kda_replay_conv_window

        copy_kda_replay_conv_window(
            conv_pool,
            self.kda_conv_q,
            self.kda_conv_k,
            self.kda_conv_v,
            slot_indices,
            replay_slot_indices,
        )


_KDA_BETA_CACHE_ALIGNMENT_BYTES = 16
# KVCM copies 16-byte payloads; the replay kernel reads only the first int32.
# The first local KDA layer holds this per-request row for every layer.
_KDA_REPLAY_COUNT_BYTES = 16
_KDA_REPLAY_COUNT_ROLE = DataRole("prev_num_accepted_tokens")
_KDA_REPLAY_CONV_ROLES = ("kda_conv_q", "kda_conv_k", "kda_conv_v")
# Replay buffers a transferred slot is seeded or cleared in. The drafts'
# records (_KDA_DRAFT_RECORDS_ROLE) need no reset.
_KDA_SEEDED_ROLES = (
    *_KDA_REPLAY_CONV_ROLES,
    "kda_k_cache",
    "kda_g_cache",
    "kda_v_cache",
    "kda_beta_cache",
)
_KDA_DRAFT_RECORDS_ROLE = "kda_state_tok"


def _kda_replay_layout(
    num_spec: int, num_heads: int, head_dim: int, conv_window: int, draft_records: bool = False
) -> dict[str, tuple[torch.dtype, list[int]]]:
    """Per-slot physical shapes of one layer's KDA replay caches.

    Conv caches hold raw bf16 projection inputs (exact in bf16); k / v / beta
    are bf16 and the gate stays fp32 because it feeds the cumulative-gate
    exponents of the replayed chunk. Beta rows keep the 16-byte CuTe
    alignment by padding the head dimension.

    With ``draft_records``, the records of every draft of the last verify
    round (``kda_state_tok``: per draft, the row innovations vn, then beta * k
    and the decay, each fp32 [H, K] with V = K = ``head_dim``) take the place
    of the k / g / v / beta caches.
    """
    dim = num_heads * head_dim
    layout = {
        "kda_conv_q": (torch.bfloat16, [conv_window + num_spec, dim]),
        "kda_conv_k": (torch.bfloat16, [conv_window + num_spec, dim]),
        "kda_conv_v": (torch.bfloat16, [conv_window + num_spec, dim]),
    }
    if draft_records:
        layout[_KDA_DRAFT_RECORDS_ROLE] = (torch.float32, [3, num_spec, num_heads, head_dim])
        return layout
    heads_per_alignment = _KDA_BETA_CACHE_ALIGNMENT_BYTES // torch.bfloat16.itemsize
    aligned_heads = (
        (num_heads + heads_per_alignment - 1) // heads_per_alignment
    ) * heads_per_alignment
    layout.update(
        {
            "kda_k_cache": (torch.bfloat16, [num_spec, dim]),
            "kda_g_cache": (torch.float32, [num_spec, dim]),
            "kda_v_cache": (torch.bfloat16, [num_spec, dim]),
            "kda_beta_cache": (torch.bfloat16, [num_spec, aligned_heads]),
        }
    )
    return layout


def _kda_replay_bytes_per_slot(
    layout: dict[str, tuple[torch.dtype, list[int]]], num_local_layers: int
) -> int:
    """Replay bytes one replay slot holds across local layers."""
    if not layout or num_local_layers == 0:
        return 0
    layer_bytes = sum(
        TensorPlane(DataRole(name), tuple(shape), dtype).page_bytes
        for name, (dtype, shape) in layout.items()
    )
    return num_local_layers * layer_bytes + _KDA_REPLAY_COUNT_BYTES


def _kda_beta_cache_padded_heads(num_heads: int) -> int:
    heads_per_alignment = _KDA_BETA_CACHE_ALIGNMENT_BYTES // torch.bfloat16.itemsize
    return (num_heads + heads_per_alignment - 1) // heads_per_alignment * heads_per_alignment


def _allocate_kda_beta_cache(shape: tuple[int, ...], device: torch.device | None) -> torch.Tensor:
    """Keep logical head count while aligning each physical row for CuTe."""
    return torch.zeros(
        *shape[:-1],
        _kda_beta_cache_padded_heads(shape[-1]),
        dtype=torch.bfloat16,
        device=device,
    )[..., : shape[-1]]


def allocate_kda_replay_fields(
    *,
    num_local_layers: int,
    cache_size: int,
    num_speculative_tokens: int,
    conv_dim: int,
    conv_kernel_size: int,
    num_heads: int,
    device: torch.device,
    draft_records: bool = False,
) -> tuple[dict[str, torch.Tensor], list[torch.Tensor]]:
    """Allocate the complete KDA fused-verify replay payload."""
    if conv_dim % 3 != 0:
        raise ValueError("KDA replay caches require q/k/v convolution sections of equal width")
    section_dim = conv_dim // 3
    extended_window = conv_kernel_size - 1 + num_speculative_tokens

    def allocate_conv_cache() -> torch.Tensor:
        return torch.zeros(
            num_local_layers,
            cache_size,
            extended_window,
            section_dim,
            dtype=torch.bfloat16,
            device=device,
        ).transpose(-1, -2)

    fields = {
        "prev_num_accepted_tokens": torch.zeros(cache_size, dtype=torch.int32, device=device),
        "kda_conv_q": allocate_conv_cache(),
        "kda_conv_k": allocate_conv_cache(),
        "kda_conv_v": allocate_conv_cache(),
    }
    if draft_records:
        fields["kda_state_tok"] = torch.zeros(
            num_local_layers,
            cache_size,
            3,
            num_speculative_tokens,
            num_heads,
            section_dim // num_heads,
            dtype=torch.float32,
            device=device,
        )
        return fields, [
            value for name, value in fields.items() if name != "prev_num_accepted_tokens"
        ]
    fields.update(
        {
            "kda_k_cache": torch.zeros(
                num_local_layers,
                cache_size,
                num_speculative_tokens,
                section_dim,
                dtype=torch.bfloat16,
                device=device,
            ),
            "kda_g_cache": torch.zeros(
                num_local_layers,
                cache_size,
                num_speculative_tokens,
                section_dim,
                dtype=torch.float32,
                device=device,
            ),
            "kda_v_cache": torch.zeros(
                num_local_layers,
                cache_size,
                num_speculative_tokens,
                section_dim,
                dtype=torch.bfloat16,
                device=device,
            ),
            "kda_beta_cache": _allocate_kda_beta_cache(
                (num_local_layers, cache_size, num_speculative_tokens, num_heads), device
            ),
        }
    )
    scratch = [
        fields["kda_conv_q"],
        fields["kda_conv_k"],
        fields["kda_conv_v"],
        fields["kda_k_cache"],
        fields["kda_g_cache"],
        fields["kda_v_cache"],
        fields["kda_beta_cache"],
    ]
    return fields, scratch


@dataclass(frozen=True, kw_only=True)
class KDAIntermediateLayerCache(MambaLayerCache):
    """Generic intermediate-state view used during speculative decoding."""

    verify_mode: KDAVerifyMode = field(
        default=KDAVerifyMode.INTERMEDIATE,
        metadata={"slot_shared": True},
    )
    intermediate_conv_window: torch.Tensor | None = None
    intermediate_ssm: torch.Tensor | None = None

    @property
    def kda_verify_mode(self) -> KDAVerifyMode:
        return self.verify_mode

    @property
    def uniform_verify_steps(self) -> int:
        if self.intermediate_ssm is None:
            raise RuntimeError(
                "ragged speculative verification requires the KDA replay caches or the "
                "cache manager's intermediate verification buffers"
            )
        return self.intermediate_ssm.shape[1]


class KDAIntermediateState:
    """Own conventional speculative intermediate states and promotion."""

    verify_mode = KDAVerifyMode.INTERMEDIATE

    def __init__(self) -> None:
        self._ssm_states: tuple[torch.Tensor, ...] = ()
        self._conv_states: tuple[torch.Tensor, ...] = ()
        self._stacked_ssm: torch.Tensor | None = None
        self._stacked_conv: torch.Tensor | None = None
        self.intermediate_ssm: torch.Tensor | None = None
        self.intermediate_conv: torch.Tensor | None = None
        self.intermediate_indices: torch.Tensor | None = None

    def bind(
        self,
        context: MambaStateLayout,
        ssm_states: list[torch.Tensor],
        conv_states: list[torch.Tensor],
    ) -> None:
        """Borrow persistent per-layer views until shutdown; allocate owned scratch."""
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

    def _layer_cache_fields(self, layer_offset: int) -> dict[str, torch.Tensor | None]:
        fields: dict[str, torch.Tensor | None] = {}
        if self.intermediate_conv is not None:
            fields["intermediate_conv_window"] = self.intermediate_conv[layer_offset]
        if self.intermediate_ssm is not None:
            fields["intermediate_ssm"] = self.intermediate_ssm[layer_offset]
        return fields

    def reset_slots(self, slots: torch.Tensor, host_slots: list[int]) -> None:
        """Plain intermediate buffers have no request-persistent bookkeeping."""

    def update(self, batch: MambaAcceptanceBatch) -> None:
        if self.intermediate_indices is None:
            return
        _promote_intermediate_states(
            self._ssm_states, self.intermediate_ssm, batch, self._stacked_ssm
        )
        _promote_intermediate_states(
            self._conv_states, self.intermediate_conv, batch, self._stacked_conv
        )

    def shutdown(self) -> None:
        self._ssm_states = ()
        self._conv_states = ()
        self._stacked_ssm = None
        self._stacked_conv = None
        self.intermediate_ssm = None
        self.intermediate_conv = None
        self.intermediate_indices = None

    def make_layer_cache(
        self, layer_offset: int, conv: torch.Tensor, temporal: torch.Tensor
    ) -> KDAIntermediateLayerCache:
        return KDAIntermediateLayerCache(
            conv=conv,
            temporal=temporal,
            verify_mode=self.verify_mode,
            **self._layer_cache_fields(layer_offset),
        )


class KDAReplayState:
    """Own all V2 state used by the KDA fused multi-token verifier."""

    verify_mode = KDAVerifyMode.FUSED_REPLAY

    @property
    def intermediate_ssm(self) -> torch.Tensor | None:
        return None

    @property
    def intermediate_conv(self) -> torch.Tensor | None:
        return None

    def __init__(
        self,
        num_speculative_tokens: int,
        *,
        stochastic_rounding: bool = False,
        draft_records: bool = False,
        replay_shares_state_slot: bool = False,
    ) -> None:
        """Use the recurrent index for replay buffers when ``replay_shares_state_slot`` is set."""
        self._replay_shares_state_slot = replay_shares_state_slot
        self._stochastic_rounding = stochastic_rounding
        self.draft_records = draft_records
        # Kernel-facing per-layer views of the manager's replay buffers, by role
        # name; each view's first dimension is a replay slot.
        self.pool_layers: list[dict[str, torch.Tensor]] | None = None
        self._pool_views: list[dict[DataRole, torch.Tensor]] | None = None
        self.num_speculative_tokens = num_speculative_tokens
        # Disaggregated generation requests suspended before their transferred
        # state seeded the replay caches; they are seeded when they resume.
        self.seed_on_resume: set[int] = set()
        self.acceptance_pending: set[int] = set()
        self.unseeded_requests: set[int] = set()
        self._conv_states: tuple[torch.Tensor, ...] = ()
        self._committed_window = 0
        self.prev_num_accepted_tokens: torch.Tensor | None = None
        self.kda_conv_q: torch.Tensor | None = None
        self.kda_conv_k: torch.Tensor | None = None
        self.kda_conv_v: torch.Tensor | None = None
        self.kda_k_cache: torch.Tensor | None = None
        self.kda_g_cache: torch.Tensor | None = None
        self.kda_v_cache: torch.Tensor | None = None
        self.kda_beta_cache: torch.Tensor | None = None
        self.kda_state_tok: torch.Tensor | None = None
        self.intermediate_indices: torch.Tensor | None = None
        self.rand_seed: torch.Tensor | None = None
        self._seed_request_counter = 0
        self._seed_rank_offset = 0
        self._conv_section_dims: tuple[int, ...] = ()
        # ``[num_layers, num_slots, ...]`` views of the conv states and of the
        # seeded replay buffers when the per-layer views are affine (see
        # _stack_state_views); None otherwise.
        self._stacked_seed_conv: torch.Tensor | None = None
        self._stacked_seed_replay: dict[str, torch.Tensor] | None = None

    @property
    def replay_shares_state_slot(self) -> bool:
        """Whether the verify kernels address replay buffers by the recurrent-state slot."""
        return self._replay_shares_state_slot

    def validate(self, context: MambaStateLayout) -> None:
        if context.spec_config is None:
            raise ValueError("KDA replay caches require speculative decoding")
        expected_num_spec = context.spec_config.tokens_per_gen_step - 1
        if self.num_speculative_tokens != expected_num_spec:
            raise ValueError(
                "KDA replay cache width "
                f"({self.num_speculative_tokens}) must match the draft length "
                f"({expected_num_spec})"
            )
        if not context.mamba_pp_layers:
            return
        if context.conv_state_layout != "q_k_v":
            raise ValueError("KDA replay requires conv_state_layout='q_k_v'")
        if len(context.conv_section_dims) != 3 or len(set(context.conv_section_dims)) != 1:
            raise ValueError(
                "KDA replay caches require equal [Q | K | V] convolution-state sections"
            )

    def pool_layout(self, context: MambaStateLayout) -> dict[str, tuple[torch.dtype, list[int]]]:
        if not context.mamba_pp_layers:
            return {}
        if len(context.conv_section_dims) != 3 or len(set(context.conv_section_dims)) != 1:
            raise ValueError(
                "KDA replay caches require equal [Q | K | V] convolution-state sections"
            )
        if self.draft_records and context.ssm_state_shape[1] != context.ssm_state_shape[-1]:
            raise ValueError("KDA draft records require equal value and key head dimensions")
        return _kda_replay_layout(
            self.num_speculative_tokens,
            context.ssm_state_shape[0],
            context.ssm_state_shape[1],
            context.conv_state_shape[1],
            draft_records=self.draft_records,
        )

    @staticmethod
    def replay_slot_count(max_living_caches: int, max_util_for_resume: float) -> int:
        """GPU replay slots for every living KV cache, with the headroom ``KvCache.resume`` needs.

        Every living KV cache keeps its replay slot while it is suspended. ``KvCache.resume``
        fails when a pool group is above ``max_util_for_resume``, so all owners fit only in
        ``ceil(owners / max_util_for_resume)`` slots: 4 owners at 0.8 need 5.

        The count assumes beam width 1, which ``_create_kv_cache_manager`` enforces for KDA
        models. Under beam search each beam holds its own replay state, so the owners become
        ``max_living_caches * max_beam_width``; the fixed-pool estimate and the region's
        allocation both take their count from here.
        """
        if not 0.0 < max_util_for_resume <= 1.0:
            raise ValueError(f"max_util_for_resume must be in (0, 1], got {max_util_for_resume}")
        return max(1, math.ceil(max_living_caches / max_util_for_resume))

    def replay_layout(self, context: MambaStateLayout, layer_id: int) -> ReplayLayout:
        """Per-slot shapes of one local KDA layer's replay buffers.

        The first local layer also holds the accepted-draft count row that all
        layers share.
        """
        layout = {DataRole(name): spec for name, spec in self.pool_layout(context).items()}
        if layout and layer_id == context.mamba_pp_layers[0]:
            layout[_KDA_REPLAY_COUNT_ROLE] = (
                torch.int32,
                [_KDA_REPLAY_COUNT_BYTES // torch.int32.itemsize],
            )
        return layout

    def bind_replay_pool(self, layers: list[dict[DataRole, torch.Tensor]]) -> None:
        """Use the manager's views of the ``replay_layout()`` roles instead of allocating.

        Args:
            layers: Per local KDA layer, ``{role: [replay_slots, *slot_shape]}``
                views. ``bind()`` turns them into the kernels' layouts.
        """
        self._pool_views = layers

    def _layer_bytes_per_slot(self, section_dim: int, committed_window: int, num_heads: int) -> int:
        extended_window = committed_window + self.num_speculative_tokens
        if self.draft_records:
            return (
                3 * section_dim * extended_window * torch.bfloat16.itemsize
                + 3 * self.num_speculative_tokens * section_dim * torch.float32.itemsize
            )
        bf16_elements = (
            3 * section_dim * extended_window
            + self.num_speculative_tokens * 2 * section_dim
            + self.num_speculative_tokens * _kda_beta_cache_padded_heads(num_heads)
        )
        gate_elements = self.num_speculative_tokens * section_dim
        return bf16_elements * torch.bfloat16.itemsize + gate_elements * torch.float32.itemsize

    def bytes_per_slot(self, context: MambaStateLayout, layer_id: int) -> int:
        if not context.mamba_pp_layers:
            return 0
        shared_bytes = 0
        if layer_id == context.mamba_pp_layers[0]:
            shared_bytes = 4
            if self._stochastic_rounding:
                shared_bytes += 8
        return (
            self._layer_bytes_per_slot(
                context.conv_section_dims[0],
                context.conv_state_shape[1],
                context.ssm_state_shape[0],
            )
            + shared_bytes
        )

    @classmethod
    def estimate_bytes_per_slot(cls, model_config, mapping: Mapping, **kwargs) -> int:
        """Estimate the rank-local bytes of one replay slot.

        Uses the runtime replay gate and geometry; the count row is included.
        """
        selected = cls._estimate_selected_replay(model_config, mapping, **kwargs)
        if selected is None:
            return 0
        layout, local_layers, _ = selected
        return _kda_replay_bytes_per_slot(layout, local_layers)

    @classmethod
    def estimate_seed_bytes_per_slot(cls, model_config, mapping: Mapping, **kwargs) -> int:
        """Estimate the stochastic-rounding seed bytes of one recurrent-state slot."""
        selected = cls._estimate_selected_replay(model_config, mapping, **kwargs)
        if selected is None or not selected[2]:
            return 0
        return torch.int64.itemsize

    @classmethod
    def _estimate_selected_replay(
        cls, model_config: ModelConfig, mapping: Mapping, **kwargs: Any
    ) -> tuple[dict[str, tuple[torch.dtype, list[int]]], int, bool] | None:
        """Return the replay layout, local layer count and stochastic rounding, or ``None``."""
        if _is_disagg_context_server(kwargs.get("is_disagg", False)):
            return None
        spec_config = kwargs.get("spec_config")
        num_spec = kwargs.get("kda_replay_num_spec")
        if num_spec is None and spec_config is None:
            return None
        source, local_layers, _ = _get_local_mamba_cache_layout(
            model_config,
            mapping,
            spec_config=spec_config,
            is_draft=kwargs.get("is_draft", False),
            use_separate_draft_kv_cache=kwargs.get("use_separate_draft_kv_cache", False),
        )
        if not local_layers:
            return None
        # Kimi K3 keeps an fp32 recurrent state unless the cache configuration
        # opts in to bf16 (resolve_kimi_ssm_cache_dtype).
        geometry = _resolve_base_geometry_from_source(
            source,
            mapping,
            conv_state_layout="q_k_v",
            default_ssm_dtype=torch.float32,
        )
        if geometry.ssm_state_encoding is not None:
            return None
        num_heads, head_v_dim, head_k_dim = geometry.effective_ssm_logical_shape
        conv_window = geometry.conv_state_shape[1]
        if num_spec is None:
            num_spec = get_kda_replay_num_spec(
                spec_config,
                manager_supports_replay=True,
                head_k_dim=head_k_dim,
                head_dim=head_v_dim,
                conv_kernel=conv_window + 1,
            )
        if num_spec is None:
            return None
        model_dtype = geometry.conv_state_dtype
        ssm_cache_dtype = geometry.ssm_state_dtype
        quant_config = model_config.quant_config
        stochastic_rounding = kwargs.get(
            "mamba_ssm_stochastic_rounding",
            getattr(quant_config, "mamba_ssm_stochastic_rounding", False)
            and ssm_cache_dtype == torch.float16,
        )
        draft_records, kda_mtp_replay = resolve_kda_spec_options(
            spec_config,
            kwargs.get("model"),
            kda_draft_records=kwargs.get("kda_draft_records"),
            kda_mtp_replay=kwargs.get("kda_mtp_replay"),
        )
        state = cls(
            num_spec,
            draft_records=draft_records,
            replay_shares_state_slot=kwargs.get("replay_shares_state_slot", False),
        )
        if kda_mtp_replay and not state.replay_shares_state_slot:
            reason = kda_mtp_replay_unsupported_reason(
                tokens_per_gen_step=num_spec + 1,
                decoding_type=getattr(spec_config, "decoding_type", None),
                num_heads=num_heads,
                head_k_dim=head_k_dim,
                head_v_dim=head_v_dim,
                conv_window=conv_window,
                model_dtype=model_dtype,
                ssm_cache_dtype=ssm_cache_dtype,
                stochastic_rounding=stochastic_rounding,
                draft_records=state.draft_records,
            )
            if reason is None:
                layout = _kda_mtp_replay_layout(num_spec + 1, num_heads, head_v_dim)
                return layout, local_layers, False
        layout = _kda_replay_layout(
            num_spec,
            num_heads,
            head_v_dim,
            conv_window,
            draft_records=state.draft_records,
        )
        return layout, local_layers, stochastic_rounding

    def bind(
        self,
        context: MambaStateLayout,
        ssm_states: list[torch.Tensor],
        conv_states: list[torch.Tensor],
    ) -> None:
        """Borrow persistent views and bind bookkeeping; standalone use allocates replay storage."""
        self._seed_rank_offset = (
            context.mapping.tp_rank * 1_000_003
            + context.mapping.pp_rank * 1_000_033
            + context.mapping.rank * 1_009
        )
        self._conv_section_dims = context.conv_section_dims
        self._conv_states = tuple(conv_states)
        self._committed_window = context.conv_state_shape[1] if conv_states else 0
        states = ssm_states
        if not states:
            return

        cache_size = context.slot_capacity
        if cache_size is None:
            raise RuntimeError("KDA replay requires the allocated V2 slot capacity")
        device = states[0].device
        if self._pool_views is not None:
            self._bind_pool_views(context)
        elif self.pool_layers is None:
            fields, _ = allocate_kda_replay_fields(
                num_local_layers=len(context.mamba_pp_layers),
                cache_size=cache_size,
                num_speculative_tokens=self.num_speculative_tokens,
                conv_dim=context.conv_state_shape[0],
                conv_kernel_size=context.conv_state_shape[1] + 1,
                num_heads=context.ssm_state_shape[0],
                device=device,
                draft_records=self.draft_records,
            )
            for name, value in fields.items():
                setattr(self, name, value)
        self.intermediate_indices = torch.arange(
            context.max_batch_size,
            dtype=torch.int32,
            device=device,
        )
        if self._stochastic_rounding:
            self.rand_seed = allocate_mamba_seed_buffer(
                cache_size,
                self._seed_rank_offset,
                device,
            )
        self._stack_seed_views()
        logger.info(
            f"Mamba Cache (kda-replay) holds {self.prev_num_accepted_tokens.shape[0]} replay "
            f"slots for {cache_size} state slots"
        )

    def _bind_pool_views(self, context: MambaStateLayout) -> None:
        num_heads = context.ssm_state_shape[0]
        self.pool_layers = []
        for views in self._pool_views:
            layer = {}
            for role, view in views.items():
                if role == _KDA_REPLAY_COUNT_ROLE:
                    continue
                if role in _KDA_REPLAY_CONV_ROLES:
                    view = view.transpose(-1, -2)
                elif role == "kda_beta_cache":
                    view = view[..., :num_heads]
                layer[str(role)] = view
            self.pool_layers.append(layer)
        self.prev_num_accepted_tokens = self._pool_views[0][_KDA_REPLAY_COUNT_ROLE][..., 0]
        # One replay index addresses every buffer.
        if len({view.shape[0] for views in self._pool_views for view in views.values()}) != 1:
            raise RuntimeError("KDA replay buffers must share one replay slot capacity")

    def _stack_seed_views(self) -> None:
        """Stack what seed_transferred_slots writes, so it runs on all layers at once."""
        self._stacked_seed_conv = _stack_state_views(list(self._conv_states))
        self._stacked_seed_replay = None
        if self._stacked_seed_conv is None:
            return
        layers = [self._layer_cache_fields(layer) for layer in range(len(self._conv_states))]
        stacked = {}
        for name in _KDA_SEEDED_ROLES:
            if layers[0].get(name) is None:
                continue
            stacked[name] = _stack_state_views([layer[name] for layer in layers])
            if stacked[name] is None:
                return
        self._stacked_seed_replay = stacked

    def _layer_cache_fields(self, layer_offset: int) -> dict[str, torch.Tensor | None]:
        if self.pool_layers is not None:
            return {
                **self.pool_layers[layer_offset],
                "prev_num_accepted_tokens": self.prev_num_accepted_tokens,
            }
        return {
            "prev_num_accepted_tokens": self.prev_num_accepted_tokens,
            "kda_conv_q": None if self.kda_conv_q is None else self.kda_conv_q[layer_offset],
            "kda_conv_k": None if self.kda_conv_k is None else self.kda_conv_k[layer_offset],
            "kda_conv_v": None if self.kda_conv_v is None else self.kda_conv_v[layer_offset],
            "kda_k_cache": None if self.kda_k_cache is None else self.kda_k_cache[layer_offset],
            "kda_g_cache": None if self.kda_g_cache is None else self.kda_g_cache[layer_offset],
            "kda_v_cache": None if self.kda_v_cache is None else self.kda_v_cache[layer_offset],
            "kda_beta_cache": (
                None if self.kda_beta_cache is None else self.kda_beta_cache[layer_offset]
            ),
            "kda_state_tok": None
            if self.kda_state_tok is None
            else self.kda_state_tok[layer_offset],
        }

    def make_layer_cache(
        self,
        layer_offset: int,
        conv: torch.Tensor,
        temporal: torch.Tensor,
    ) -> KDAReplayLayerCache | KDAMtpReplayLayerCache | Kda2Fp4LayerCache:
        return KDAReplayLayerCache(
            conv=conv,
            temporal=temporal,
            verify_mode=self.verify_mode,
            **self._layer_cache_fields(layer_offset),
        )

    def reset_replay_slots(self, replay_slots: torch.Tensor) -> None:
        """Clear the accepted-draft count of ``replay_slots``: nothing is pending there."""
        if self.prev_num_accepted_tokens is None or replay_slots.numel() == 0:
            return
        self.prev_num_accepted_tokens.index_fill_(0, replay_slots, 0)

    def refresh_seeds(self, host_slots: list[int]) -> None:
        """Give the recurrent-state slots ``host_slots`` new stochastic-rounding seeds."""
        if self.rand_seed is None or not host_slots:
            return
        self._seed_request_counter += 1
        _reset_mamba_seed_buffer(
            self.rand_seed,
            _host_slots_to_device(host_slots, self.rand_seed.device),
            host_slots,
            counter=self._seed_request_counter,
            rank_offset=self._seed_rank_offset,
        )

    def reset_slots(
        self,
        slots: torch.Tensor,
        host_slots: list[int],
        replay_slots: torch.Tensor | None = None,
    ) -> None:
        """Reset context requests' accepted-draft counts and refresh their state-slot seeds.

        Args:
            slots: ``[n]`` recurrent-state slots of the context requests.
            host_slots: The same slots on the host.
            replay_slots: ``[n]`` replay slots of the requests; the state slots
                when ``None``.
        """
        if self.prev_num_accepted_tokens is None or slots.numel() == 0:
            return
        if replay_slots is None:
            replay_slots = _host_slots_to_device(host_slots, self.prev_num_accepted_tokens.device)
        self.reset_replay_slots(replay_slots)
        self.refresh_seeds(host_slots)

    def relocate_slots(self, old_slots: list[int], new_slots: list[int]) -> None:
        """Move state-slot-indexed buffers after the requests' state slots changed.

        Views of the manager's replay pool follow their requests on their own,
        so only the seeds move then.
        """
        if self.prev_num_accepted_tokens is None:
            return
        if self.pool_layers is not None and self.rand_seed is None:
            return
        moves = [(old, new) for old, new in zip(old_slots, new_slots) if old >= 0 and old != new]
        if not moves:
            return
        device = self.prev_num_accepted_tokens.device
        source_slots = _host_slots_to_device([old for old, _ in moves], device)
        destination_slots = _host_slots_to_device([new for _, new in moves], device)
        if self.pool_layers is None:
            for replay_buffer in self._layer_replay_buffers():
                replay_buffer.index_copy_(
                    1,
                    destination_slots,
                    replay_buffer.index_select(1, source_slots),
                )
            self.prev_num_accepted_tokens.index_copy_(
                0,
                destination_slots,
                self.prev_num_accepted_tokens.index_select(0, source_slots),
            )
        if self.rand_seed is not None:
            self.rand_seed.index_copy_(
                0,
                destination_slots,
                self.rand_seed.index_select(0, source_slots),
            )

    def update(self, batch: MambaAcceptanceBatch, replay_slots: torch.Tensor | None = None) -> None:
        """Record the batch's accepted drafts.

        Args:
            batch: The generation rows' acceptance.
            replay_slots: ``[num_generations]`` replay slots of the generation rows;
                ``batch.destination_state_indices`` when ``None``.
        """
        self._record_acceptance(
            batch.destination_state_indices if replay_slots is None else replay_slots,
            batch.num_accepted_tokens,
            batch.is_dummy_request,
            num_bonus_tokens=1,
        )

    @torch.inference_mode()
    def seed_transferred_slots(
        self, state_indices: torch.Tensor, replay_indices: torch.Tensor | None = None
    ) -> None:
        """Seed completed-transfer requests' replay caches from borrowed persistent conv views.

        Args:
            state_indices: ``[n]`` recurrent-state slots holding the transferred conv states.
            replay_indices: ``[n]`` replay slots of the same requests; ``state_indices``
                when ``None``.
        """
        if self.prev_num_accepted_tokens is None or state_indices.numel() == 0:
            return
        if replay_indices is None:
            replay_indices = state_indices
        committed_window = self._committed_window
        section_offsets = [0]
        for section_dim in self._conv_section_dims:
            section_offsets.append(section_offsets[-1] + section_dim)

        self.prev_num_accepted_tokens.index_fill_(0, replay_indices, 0)
        stacked_replay = self._stacked_seed_replay
        if stacked_replay is not None:
            # All layers at once: one launch per replay buffer and section.
            for buffer in stacked_replay.values():
                buffer.index_fill_(1, replay_indices, 0)
            selected_conv = self._stacked_seed_conv.index_select(1, state_indices)
            for section_idx, name in enumerate(_KDA_REPLAY_CONV_ROLES):
                buffer = stacked_replay[name]
                section = selected_conv[
                    :, :, section_offsets[section_idx] : section_offsets[section_idx + 1], :
                ]
                buffer[..., :committed_window].index_copy_(
                    1, replay_indices, section.to(buffer.dtype)
                )
            return
        for layer_offset, conv_state in enumerate(self._conv_states):
            replay = self._layer_cache_fields(layer_offset)
            for name in _KDA_SEEDED_ROLES:
                buffer = replay.get(name)
                if buffer is not None:
                    buffer.index_fill_(0, replay_indices, 0)
            selected_conv = conv_state.index_select(0, state_indices)
            for section_idx, name in enumerate(_KDA_REPLAY_CONV_ROLES):
                buffer = replay[name]
                section = selected_conv[
                    :, section_offsets[section_idx] : section_offsets[section_idx + 1], :
                ]
                buffer[:, :, :committed_window].index_copy_(
                    0, replay_indices, section.to(buffer.dtype)
                )

    def record_acceptance(
        self,
        replay_indices: torch.Tensor,
        num_accepted_draft_tokens: torch.Tensor,
        is_dummy_request: torch.Tensor | None,
    ) -> None:
        """Record accepted drafts, preserving dummy rows; each input has shape [batch]."""
        self._record_acceptance(
            replay_indices, num_accepted_draft_tokens, is_dummy_request, num_bonus_tokens=0
        )

    def _record_acceptance(
        self,
        replay_indices: torch.Tensor,
        num_accepted: torch.Tensor,
        is_dummy_request: torch.Tensor | None,
        *,
        num_bonus_tokens: int,
    ) -> None:
        """Store ``max(num_accepted - num_bonus_tokens, 0)`` per non-dummy slot in one launch."""
        from ._kda_kernels import record_kda_replay_acceptance

        if self.prev_num_accepted_tokens is None:
            raise RuntimeError("KDA replay acceptance requires replay bookkeeping")
        record_kda_replay_acceptance(
            self.prev_num_accepted_tokens,
            replay_indices,
            num_accepted,
            is_dummy_request,
            num_bonus_tokens,
        )

    @staticmethod
    @contextmanager
    def on_cache_stream(stream):
        """Order replay seeding against V2 page migration."""
        current = torch.cuda.current_stream()
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            yield
        current.wait_stream(stream)

    def _layer_replay_buffers(self) -> tuple[torch.Tensor, ...]:
        buffers = (
            self.kda_conv_q,
            self.kda_conv_k,
            self.kda_conv_v,
            self.kda_k_cache,
            self.kda_g_cache,
            self.kda_v_cache,
            self.kda_beta_cache,
            self.kda_state_tok,
        )
        if any(buffer is None for buffer in buffers[:3]):
            raise RuntimeError("KDA replay buffers are not bound")
        return tuple(buffer for buffer in buffers if buffer is not None)

    def external_gpu_bytes(self, context: MambaStateLayout) -> int:
        """GPU bytes ``bind`` allocates outside the KV cache pools for ``context``."""
        return 0

    def shutdown(self) -> None:
        self.pool_layers = None
        self._pool_views = None
        self._conv_states = ()
        self._stacked_seed_conv = None
        self._stacked_seed_replay = None
        self.seed_on_resume.clear()
        self.acceptance_pending.clear()
        self.unseeded_requests.clear()
        self.prev_num_accepted_tokens = None
        self.kda_conv_q = None
        self.kda_conv_k = None
        self.kda_conv_v = None
        self.kda_k_cache = None
        self.kda_g_cache = None
        self.kda_v_cache = None
        self.kda_beta_cache = None
        self.kda_state_tok = None
        self.intermediate_indices = None
        self.rand_seed = None


# Per-layer planes of the KDA MTP replay (KDAMtpReplayState): one
# [heads, capacity, head_dim] history per replay slot, holding the accepted
# window followed by the step's candidates: normalized K and the delta-rule
# update U in BF16, the cumulative per-channel decay G in FP32.
_KDA_MTP_HISTORY_ROLES = ("kda_mtp_k", "kda_mtp_u", "kda_mtp_g")
KDA_MTP_REPLAY_HISTORY_SIZE = 16


def _kda_mtp_replay_layout(
    tokens_per_gen_step: int, num_heads: int, head_dim: int
) -> dict[str, tuple[torch.dtype, list[int]]]:
    shape = [num_heads, KDA_MTP_REPLAY_HISTORY_SIZE + tokens_per_gen_step, head_dim]
    return {
        "kda_mtp_k": (torch.bfloat16, shape),
        "kda_mtp_u": (torch.bfloat16, shape),
        "kda_mtp_g": (torch.float32, shape),
    }


@dataclass(frozen=True, kw_only=True)
class KDAMtpReplayLayerCache(MambaLayerCache):
    """Per-layer KDA MTP replay histories and candidate Conv inputs."""

    verify_mode: KDAVerifyMode = field(
        default=KDAVerifyMode.MTP_REPLAY,
        metadata={"slot_shared": True},
    )
    # Accepted history length per replay slot, shared by every layer.
    prev_num_accepted_tokens: torch.Tensor | None = field(
        default=None,
        metadata={"slot_shared": True},
    )
    # [replay_slots, heads, capacity, head_dim]
    history_k: torch.Tensor | None = None
    history_u: torch.Tensor | None = None
    history_G: torch.Tensor | None = None
    # [max_batch_size, tokens_per_gen_step, 3 * heads * head_dim] raw q|k|v rows
    candidate_x: torch.Tensor | None = None

    @property
    def kda_verify_mode(self) -> KDAVerifyMode:
        if self.history_k is None:
            return KDAVerifyMode.INTERMEDIATE
        return self.verify_mode

    @property
    def uniform_verify_steps(self) -> int:
        if self.candidate_x is None:
            raise RuntimeError("KDA MTP replay requires candidate_x for ragged verification")
        return self.candidate_x.shape[1]


class KDAMtpReplayState(KDAReplayState):
    """KDA MTP replay: Conv4 fused into a history replay, one all-layer commit.

    Every layer keeps one history per replay slot: the accepted window of
    ``KDA_MTP_REPLAY_HISTORY_SIZE`` rows followed by the step's candidate rows.
    The replay-count row holds the accepted history length. Verification
    (``kda_mtp_replay``) rebuilds each request's state from its recurrent
    checkpoint and history without changing either checkpoint, and keeps the
    raw candidate Conv inputs. After sampling, one ``kda_mtp_commit`` launch
    advances every layer's Conv window and history length and, when the
    history fills, folds it into the recurrent checkpoint.
    """

    verify_mode = KDAVerifyMode.MTP_REPLAY

    def __init__(self, num_speculative_tokens: int) -> None:
        super().__init__(num_speculative_tokens)
        self.replay_history_size = KDA_MTP_REPLAY_HISTORY_SIZE
        self.replay_step_width = num_speculative_tokens + 1
        self._ssm_states: tuple[torch.Tensor, ...] = ()
        self._num_heads = 0
        self._owns_history = False
        self.candidate_x: torch.Tensor | None = None
        self._work_items: torch.Tensor | None = None
        self._history_descriptors: torch.Tensor | None = None
        self._state_descriptors: torch.Tensor | None = None
        self._conv_descriptors: torch.Tensor | None = None

    @override
    def pool_layout(self, context: MambaStateLayout) -> dict[str, tuple[torch.dtype, list[int]]]:
        if not context.mamba_pp_layers:
            return {}
        num_heads, _, head_dim = context.ssm_state_shape
        return _kda_mtp_replay_layout(self.replay_step_width, num_heads, head_dim)

    @override
    def bytes_per_slot(self, context: MambaStateLayout, layer_id: int) -> int:
        if not context.mamba_pp_layers:
            return 0
        shared_bytes = _KDA_REPLAY_COUNT_BYTES if layer_id == context.mamba_pp_layers[0] else 0
        return shared_bytes + sum(
            dtype.itemsize * math.prod(shape) for dtype, shape in self.pool_layout(context).values()
        )

    def _candidate_shape(self, context: MambaStateLayout) -> list[int]:
        """``candidate_x``: every local layer's raw Conv inputs of a full verify batch."""
        return [
            len(context.mamba_pp_layers),
            context.max_batch_size,
            self.replay_step_width,
            context.conv_state_shape[0],
        ]

    @override
    def external_gpu_bytes(self, context: MambaStateLayout) -> int:
        """``candidate_x`` and the commit's work items live outside the pools."""
        if not context.mamba_pp_layers:
            return 0
        from tensorrt_llm._torch.custom_ops.cute_dsl_kimi_k3_kda_mtp_commit import WI_MIN_WIDTH

        candidate_bytes = math.prod(self._candidate_shape(context)) * torch.bfloat16.itemsize
        work_item_bytes = context.max_batch_size * WI_MIN_WIDTH * torch.int32.itemsize
        return candidate_bytes + work_item_bytes

    @override
    def bind(
        self,
        context: MambaStateLayout,
        ssm_states: list[torch.Tensor],
        conv_states: list[torch.Tensor],
    ) -> None:
        self._ssm_states = tuple(ssm_states)
        if ssm_states and self._pool_views is None and self.pool_layers is None:
            self._allocate_history(context, ssm_states[0].device)
        super().bind(context, ssm_states, conv_states)
        if not ssm_states:
            return
        device = ssm_states[0].device
        self._num_heads = context.ssm_state_shape[0]
        self.candidate_x = torch.zeros(
            self._candidate_shape(context), dtype=torch.bfloat16, device=device
        )
        from tensorrt_llm._torch.custom_ops.cute_dsl_kimi_k3_kda_mtp_commit import (
            WI_MIN_WIDTH,
            build_kda_mtp_history_descriptors,
        )

        self._work_items = torch.zeros(
            [context.max_batch_size, WI_MIN_WIDTH], dtype=torch.int32, device=device
        )

        self._history_descriptors = build_kda_mtp_history_descriptors(
            *([layer[role] for layer in self.pool_layers] for role in _KDA_MTP_HISTORY_ROLES)
        )
        self._state_descriptors = _kda_mtp_state_descriptors(
            self._ssm_states, tuple(context.ssm_state_shape), "SSM state"
        )
        self._conv_descriptors = _kda_mtp_state_descriptors(
            self._conv_states, tuple(context.conv_state_shape), "Conv state"
        )
        logger.info_once(
            "Configured KDA MTP replay: fused Conv4 replay and all-layer commit",
            key="kda_mtp_replay_layout",
        )

    def _allocate_history(self, context: MambaStateLayout, device: torch.device) -> None:
        """Allocate standalone histories with one replay slot per recurrent-state slot."""
        cache_size = context.slot_capacity
        if cache_size is None:
            raise RuntimeError("KDA replay requires the allocated V2 slot capacity")
        layout = self.pool_layout(context)
        self.pool_layers = [
            {
                role: torch.zeros([cache_size, *shape], dtype=dtype, device=device)
                for role, (dtype, shape) in layout.items()
            }
            for _ in context.mamba_pp_layers
        ]
        self.prev_num_accepted_tokens = torch.zeros(cache_size, dtype=torch.int32, device=device)
        self._owns_history = True

    @override
    def _layer_cache_fields(self, layer_offset: int) -> dict[str, torch.Tensor | None]:
        layer = self.pool_layers[layer_offset]
        return {
            "prev_num_accepted_tokens": self.prev_num_accepted_tokens,
            "history_k": layer["kda_mtp_k"],
            "history_u": layer["kda_mtp_u"],
            "history_G": layer["kda_mtp_g"],
            "candidate_x": None if self.candidate_x is None else self.candidate_x[layer_offset],
        }

    @override
    def make_layer_cache(
        self,
        layer_offset: int,
        conv: torch.Tensor,
        temporal: torch.Tensor,
    ) -> KDAMtpReplayLayerCache:
        return KDAMtpReplayLayerCache(
            conv=conv,
            temporal=temporal,
            verify_mode=self.verify_mode,
            **self._layer_cache_fields(layer_offset),
        )

    @override
    def relocate_slots(self, old_slots: list[int], new_slots: list[int]) -> None:
        """Move standalone histories after the requests' state slots changed.

        Views of the manager's replay pool follow their requests on their own.
        """
        if not self._owns_history or self.prev_num_accepted_tokens is None:
            return
        moves = [(old, new) for old, new in zip(old_slots, new_slots) if old >= 0 and old != new]
        if not moves:
            return
        device = self.prev_num_accepted_tokens.device
        source = _host_slots_to_device([old for old, _ in moves], device)
        destination = _host_slots_to_device([new for _, new in moves], device)
        for buffer in (
            self.prev_num_accepted_tokens,
            *(layer[role] for layer in self.pool_layers for role in _KDA_MTP_HISTORY_ROLES),
        ):
            buffer.index_copy_(0, destination, buffer.index_select(0, source))

    @override
    @torch.inference_mode()
    def seed_transferred_slots(
        self, state_indices: torch.Tensor, replay_indices: torch.Tensor | None = None
    ) -> None:
        """Start transferred requests' replay from their transferred checkpoints.

        The transferred Conv and recurrent checkpoints are current, so only the
        history length is cleared.
        """
        if self.prev_num_accepted_tokens is None or state_indices.numel() == 0:
            return
        self.reset_replay_slots(state_indices if replay_indices is None else replay_indices)

    @override
    def record_acceptance(
        self,
        replay_indices: torch.Tensor,
        num_accepted_draft_tokens: torch.Tensor,
        is_dummy_request: torch.Tensor | None,
    ) -> None:
        raise NotImplementedError("KDA MTP replay commits acceptance in update()")

    @override
    def update(self, batch: MambaAcceptanceBatch, replay_slots: torch.Tensor | None = None) -> None:
        """Commit the accepted Conv windows and histories of every layer in one launch.

        Args:
            batch: The generation rows' acceptance.
            replay_slots: ``[num_generations]`` replay slots of the generation rows;
                ``batch.destination_state_indices`` when ``None``.
        """
        from tensorrt_llm._torch.custom_ops.cute_dsl_kimi_k3_kda_mtp_commit import kda_mtp_commit

        from ._kda_kernels import build_kda_mtp_replay_work_items

        num_generations = batch.num_generations
        if num_generations == 0 or not self._ssm_states:
            return
        if self._history_descriptors is None or self._work_items is None:
            raise RuntimeError("KDA MTP replay buffers are not bound")
        if batch.is_dummy_request is None:
            raise RuntimeError("KDA MTP replay commit requires the dummy-request mask")
        state_slots = batch.destination_state_indices
        if replay_slots is None:
            replay_slots = state_slots
        work_items = self._work_items[:num_generations]
        build_kda_mtp_replay_work_items(
            state_slots, replay_slots, self.prev_num_accepted_tokens, work_items
        )
        kda_mtp_commit(
            ssm_states=self._ssm_states[0],
            conv_states=self._conv_states[0],
            candidate_x=self.candidate_x,
            history_descriptors=self._history_descriptors,
            history_len=self.prev_num_accepted_tokens,
            replay_work_items=work_items,
            accepted_tokens=batch.num_accepted_tokens.to(torch.int32),
            is_dummy=batch.is_dummy_request,
            heads=self._num_heads,
            history_window=self.replay_history_size,
            ssm_state_descriptors=self._state_descriptors,
            conv_state_descriptors=self._conv_descriptors,
        )

    @override
    def shutdown(self) -> None:
        super().shutdown()
        self._ssm_states = ()
        self._owns_history = False
        self.candidate_x = None
        self._work_items = None
        self._history_descriptors = None
        self._state_descriptors = None
        self._conv_descriptors = None


_KDA_2FP4_LENGTH_ROLE = "kda_2fp4_len"


def _kda_2fp4_replay_layout(
    tokens_per_gen_step: int | None, num_heads: int, head_dim: int
) -> dict[str, tuple[torch.dtype, list[int]]]:
    """Per-slot planes of one KDA layer's 2FP4 replay history.

    The history holds ``HISTORY_SIZE`` accepted rows, plus the verified
    candidates with speculative decoding. Every layer keeps its own length:
    ordinary decode advances it inside that layer's replay launch.
    """
    from .kda_2fp4 import HISTORY_SIZE

    capacity = HISTORY_SIZE + (tokens_per_gen_step or 0)
    shape = [num_heads, capacity, head_dim]
    return {
        "kda_2fp4_k": (torch.bfloat16, shape),
        "kda_2fp4_u": (torch.bfloat16, shape),
        "kda_2fp4_g": (torch.float32, shape),
        _KDA_2FP4_LENGTH_ROLE: (torch.int32, [_KDA_REPLAY_COUNT_BYTES // torch.int32.itemsize]),
    }


def _kda_2fp4_ssm_plane(heads: int) -> TensorPlane:
    """Each local head stores one packed checkpoint, including its scales."""
    from .kda_2fp4 import STATE_BYTES_PER_HEAD

    return TensorPlane(MambaRole.SSM_STATE, (heads, 1, STATE_BYTES_PER_HEAD), torch.uint8)


def apply_kda_2fp4_state_layout(manager: MambaHybridCacheManagerV2) -> None:
    """Set the physical checkpoint layout before the manager declares its pools."""
    context = manager._state_layout
    if not context.mamba_pp_layers:
        return
    heads, value_dim, key_dim = context.ssm_state_shape
    if (value_dim, key_dim) != (128, 128):
        raise ValueError("KDA 2FP4 replay requires K=V=128.")
    if context.conv_state_dtype != torch.bfloat16 or context.conv_state_shape[-1] != 3:
        raise ValueError("KDA 2FP4 replay requires BF16 activations and Conv4.")
    if context.conv_state_layout != "q_k_v" or context.n_groups_per_rank != heads:
        raise ValueError("KDA 2FP4 replay requires equal Q/K/V heads.")
    plane = _kda_2fp4_ssm_plane(heads)
    manager.ssm_state_shape = list(plane.shape)
    manager.ssm_state_dtype = plane.dtype
    manager.ssm_bytes = plane.page_bytes
    manager._state_layout = replace(
        context, ssm_state_shape=plane.shape, ssm_state_dtype=plane.dtype
    )


@dataclass(frozen=True, kw_only=True)
class Kda2Fp4LayerCache(MambaLayerCache):
    """Packed 2FP4 checkpoint views and the layer's replay history, if any.

    A disaggregated context worker keeps no history (``history is None``).
    """

    history: ReplayHistory | None = field(default=None, metadata={"slot_shared": True})

    @property
    def kda_verify_mode(self) -> Literal[KDAVerifyMode.REPLAY_2FP4]:
        return KDAVerifyMode.REPLAY_2FP4


class KDA2Fp4ReplayState(KDAReplayState):
    """Replay of packed 2FP4 KDA checkpoints for ordinary decode and DSpark verification.

    Each resident request owns one row of a history table beside the KV cache
    pools (``KDA2Fp4LiveHistory``), holding every layer's K/U/G history and its
    length (see ``_kda_2fp4_replay_layout``). Suspension commits the pending
    entries into the checkpoint (``flush``) and frees the row. Ordinary decode
    replays and, when the window fills, commits inside each layer's launch.
    DSpark verification leaves the checkpoints untouched; after sampling one
    ``commit_verified`` launch commits every layer's accepted prefix.
    """

    verify_mode = KDAVerifyMode.REPLAY_2FP4

    def __init__(self, tokens_per_gen_step: int | None) -> None:
        super().__init__(0 if tokens_per_gen_step is None else tokens_per_gen_step - 1)
        self.tokens_per_gen_step = tokens_per_gen_step
        # Rows of the live history table; None addresses the histories by state slot.
        self.live_capacity: int | None = None
        self._stacked_history: dict[str, torch.Tensor] | None = None
        self._flush_flags: torch.Tensor | None = None
        self._ssm_states: tuple[torch.Tensor, ...] = ()
        self._num_heads = 0
        self._owns_history = False
        self.histories: list[ReplayHistory] = []
        self.candidate_x: torch.Tensor | None = None
        self.old_lengths: torch.Tensor | None = None
        self.arrivals: torch.Tensor | None = None
        self.workspace: torch.Tensor | None = None
        self._commit_descriptors: torch.Tensor | None = None

    @property
    def verifies_drafts(self) -> bool:
        return self.tokens_per_gen_step is not None

    @override
    def validate(self, context: MambaStateLayout) -> None:
        from .kda_2fp4 import validate_speculative_config

        validate_speculative_config(context.spec_config)
        spec_tokens = (
            None if context.spec_config is None else context.spec_config.tokens_per_gen_step
        )
        if spec_tokens != self.tokens_per_gen_step:
            raise ValueError(
                f"KDA 2FP4 replay width ({self.tokens_per_gen_step}) must match the "
                f"tokens per generation step ({spec_tokens})"
            )

    @override
    def pool_layout(self, context: MambaStateLayout) -> dict[str, tuple[torch.dtype, list[int]]]:
        if not context.mamba_pp_layers:
            return {}
        num_heads, _, _ = context.ssm_state_shape
        return _kda_2fp4_replay_layout(self.tokens_per_gen_step, num_heads, 128)

    @override
    def replay_layout(self, context: MambaStateLayout, layer_id: int) -> ReplayLayout:
        return {DataRole(name): spec for name, spec in self.pool_layout(context).items()}

    @override
    def bytes_per_slot(self, context: MambaStateLayout, layer_id: int) -> int:
        return sum(
            dtype.itemsize * math.prod(shape) for dtype, shape in self.pool_layout(context).values()
        )

    @override
    def _candidate_shape(self, context: MambaStateLayout) -> list[int]:
        """DSpark's ``candidate_x``: every local layer's raw Conv inputs of a full batch."""
        return [
            len(context.mamba_pp_layers),
            context.max_batch_size,
            self.tokens_per_gen_step,
            context.conv_state_shape[0],
        ]

    @staticmethod
    def _batch_buffer_bytes(
        layers: int, max_batch_size: int, tokens_per_gen_step: int | None, conv_dim: int
    ) -> int:
        """DSpark's candidate rows, saved lengths and commit descriptors, or the
        decode arrival counters and scratch."""
        if tokens_per_gen_step is None:
            from tensorrt_llm._torch.custom_ops.cute_dsl_kda_2fp4_replay import (
                REPLAY_WORKSPACE_INT32,
            )

            return (max_batch_size + REPLAY_WORKSPACE_INT32) * torch.int32.itemsize
        from tensorrt_llm._torch.custom_ops.cute_dsl_kda_2fp4_mtp_commit import DESC_FIELDS

        return (
            layers * max_batch_size * tokens_per_gen_step * conv_dim * torch.bfloat16.itemsize
            + layers * max_batch_size * torch.int32.itemsize
            + layers * DESC_FIELDS * torch.int64.itemsize
        )

    @staticmethod
    def _history_capacity(
        max_batch_size: int,
        mapping: Mapping,
        *,
        is_disagg: bool,
        enable_block_reuse: bool,
        gen_preemption_headroom: int,
        dummy_slots: int,
    ) -> int:
        """Rows for requests and reserved dummies, excluding the shared context scratch row."""
        # With block reuse, disaggregated PP retains finished requests until every
        # stage votes to release them. New admissions can already own history rows.
        wait_for_vote = is_disagg and mapping.has_pp() and enable_block_reuse
        return dummy_slots + _max_admissible_sequences(
            max_batch_size,
            mapping,
            is_disagg=wait_for_vote,
            # Ordinary overlap and transfers retain KV indices, not live histories.
            disable_overlap_scheduler=True,
            gen_preemption_headroom=gen_preemption_headroom,
        )

    def make_live_history(self, manager: MambaHybridCacheManagerV2) -> KDA2Fp4LiveHistory:
        """Build the generation-local history table before the V2 pools are sized."""
        capacity = self._history_capacity(
            manager.max_batch_size,
            manager.mapping,
            is_disagg=manager.is_disagg,
            enable_block_reuse=manager.kv_cache_config.enable_block_reuse,
            gen_preemption_headroom=manager.gen_preemption_headroom,
            dummy_slots=manager._num_reserved_dummy_slots,
        )
        return KDA2Fp4LiveHistory(
            self, manager._state_layout, capacity, scratch_row=manager.is_disagg
        )

    def reserved_gpu_bytes(self, context: MambaStateLayout) -> int:
        """The live history table and the per-batch buffers ``bind`` allocates beside the pools."""
        if not context.mamba_pp_layers:
            return 0
        layers = len(context.mamba_pp_layers)
        table = (self.live_capacity or 0) * layers * self.bytes_per_slot(context, 0)
        return table + self._batch_buffer_bytes(
            layers, context.max_batch_size, self.tokens_per_gen_step, context.conv_state_shape[0]
        )

    @staticmethod
    def estimate_reserved_bytes(
        model_config: ModelConfig,
        mapping: Mapping,
        max_batch_size: int,
        *,
        kv_cache_config: KvCacheConfig,
        **kwargs,
    ) -> int:
        """Estimated ``reserved_gpu_bytes`` of a 2FP4 manager not yet built.

        Disaggregated serving adds a scratch row for context-only requests.
        A dedicated context worker keeps no history.
        """
        if _is_disagg_context_server(kwargs.get("is_disagg", False)):
            return 0
        spec_config = kwargs.get("spec_config")
        params, local_layers, _ = _get_local_mamba_cache_layout(
            model_config,
            mapping,
            spec_config=spec_config,
            is_draft=kwargs.get("is_draft", False),
            use_separate_draft_kv_cache=kwargs.get("use_separate_draft_kv_cache", False),
        )
        if not local_layers:
            return 0
        geometry = _resolve_base_geometry_from_source(params, mapping, conv_state_layout="q_k_v")
        heads, head_dim, _ = geometry.effective_ssm_logical_shape
        tokens_per_gen_step = None if spec_config is None else spec_config.tokens_per_gen_step
        row_bytes = sum(
            dtype.itemsize * math.prod(shape)
            for dtype, shape in _kda_2fp4_replay_layout(
                tokens_per_gen_step, heads, head_dim
            ).values()
        )
        is_disagg = bool(kwargs.get("is_disagg", False))
        rows = KDA2Fp4ReplayState._history_capacity(
            max_batch_size,
            mapping,
            is_disagg=is_disagg,
            enable_block_reuse=kv_cache_config.enable_block_reuse,
            gen_preemption_headroom=int(kwargs.get("gen_preemption_headroom", 0)),
            dummy_slots=_num_reserved_dummy_slots(spec_config, max_batch_size, mapping),
        ) + int(is_disagg)
        return rows * local_layers * row_bytes + KDA2Fp4ReplayState._batch_buffer_bytes(
            local_layers, max_batch_size, tokens_per_gen_step, 3 * heads * head_dim
        )

    def flush(self, slots: list[int], rows: list[int]) -> None:
        """Commit the pending history of ``rows`` into the checkpoints at ``slots`` and empty it."""
        from .kda_2fp4 import flush_histories

        if not self.histories or not rows:
            return
        if self._stacked_history is None:
            raise RuntimeError("KDA 2FP4 flush requires the histories this state allocates")
        device = self._ssm_states[0].device
        flush_histories(
            list(self._ssm_states),
            self._stacked_history["kda_2fp4_k"],
            self._stacked_history["kda_2fp4_u"],
            self._stacked_history["kda_2fp4_g"],
            self._stacked_history[_KDA_2FP4_LENGTH_ROLE][..., 0],
            _host_slots_to_device(slots, device).to(torch.int32),
            _host_slots_to_device(rows, device).to(torch.int32),
            self._flush_flags,
        )

    def bind(
        self,
        context: MambaStateLayout,
        ssm_states: list[torch.Tensor],
        conv_states: list[torch.Tensor],
    ) -> None:
        from .kda_2fp4 import ReplayHistory, commit_descriptor, replay_workspace

        self._ssm_states = tuple(ssm_states)
        self._conv_states = tuple(conv_states)
        if not ssm_states:
            return
        device = ssm_states[0].device
        self._num_heads = context.ssm_state_shape[0]
        if self._pool_views is not None:
            self.pool_layers = [
                {str(role): view for role, view in views.items()} for views in self._pool_views
            ]
        elif self.pool_layers is None:
            self._allocate_history(context, device)
        layers = len(context.mamba_pp_layers)
        if self.verifies_drafts:
            self.candidate_x = torch.zeros(
                self._candidate_shape(context), dtype=torch.bfloat16, device=device
            )
            self.old_lengths = torch.zeros(
                [layers, context.max_batch_size], dtype=torch.int32, device=device
            )
        else:
            # Shared by the layers: a row's last CTA resets its counter, and every
            # replay returns the scratch counters to zero.
            self.arrivals = torch.zeros(context.max_batch_size, dtype=torch.int32, device=device)
            self.workspace = replay_workspace(device)
        self.histories = [
            ReplayHistory(
                k=layer["kda_2fp4_k"],
                u=layer["kda_2fp4_u"],
                g=layer["kda_2fp4_g"],
                length=layer[_KDA_2FP4_LENGTH_ROLE][:, 0],
                candidate_x=None if self.candidate_x is None else self.candidate_x[offset],
                old_lengths=None if self.old_lengths is None else self.old_lengths[offset],
                arrivals=self.arrivals,
                workspace=self.workspace,
            )
            for offset, layer in enumerate(self.pool_layers)
        ]
        # The region pages and the persistent pools keep their addresses for
        # the manager's lifetime (it refuses KV pool rebalancing).
        if self.verifies_drafts:
            self._commit_descriptors = torch.tensor(
                [
                    commit_descriptor(state, conv, history)
                    for state, conv, history in zip(ssm_states, conv_states, self.histories)
                ],
                dtype=torch.int64,
                device=device,
            )
        # The manager's replay bookkeeping (transfer seeding) keys on this
        # vector; reset_replay_slots clears every layer's length.
        self.prev_num_accepted_tokens = self.histories[0].length
        self.intermediate_indices = torch.arange(
            context.max_batch_size, dtype=torch.int32, device=device
        )
        if self.live_capacity is not None:
            # Compile and load the flush now rather than at the first suspension: every
            # length is still zero, so nothing is committed.
            self.flush([0], [0])
        logger.info(
            "Configured KDA 2FP4 replay: "
            + ("DSpark verification" if self.verifies_drafts else "ordinary decode")
        )

    def _allocate_history(self, context: MambaStateLayout, device: torch.device) -> None:
        """Allocate the live history table, or standalone one row per recurrent-state slot."""
        cache_size = self.live_capacity
        if cache_size is None:
            cache_size = context.slot_capacity
        if cache_size is None:
            raise RuntimeError("KDA 2FP4 replay requires the allocated V2 slot capacity")
        layout = self.pool_layout(context)
        layers = len(context.mamba_pp_layers)
        # One tensor per plane over all layers: a flush gathers every layer at once.
        self._stacked_history = {
            role: torch.zeros([layers, cache_size, *shape], dtype=dtype, device=device)
            for role, (dtype, shape) in layout.items()
        }
        self.pool_layers = [
            {role: plane[layer] for role, plane in self._stacked_history.items()}
            for layer in range(layers)
        ]
        self._owns_history = True
        if self.live_capacity is not None:
            from tensorrt_llm._torch.custom_ops.cute_dsl_kda_2fp4_replay import CK_MAX_ROWS

            self._flush_flags = torch.zeros((layers, CK_MAX_ROWS), dtype=torch.int32, device=device)

    @override
    def make_layer_cache(
        self,
        layer_offset: int,
        conv: torch.Tensor,
        temporal: torch.Tensor,
    ) -> Kda2Fp4LayerCache:
        return Kda2Fp4LayerCache(
            conv=conv,
            temporal=temporal,
            history=self.histories[layer_offset] if self.histories else None,
        )

    @override
    def reset_replay_slots(self, replay_slots: torch.Tensor) -> None:
        """Empty every layer's history at ``replay_slots``.

        Only the lengths are reset: no kernel reads a history row at or past
        the length, and candidate rows are written before they are committed.
        """
        if not self.histories or replay_slots.numel() == 0:
            return
        if self._stacked_history is not None:
            # Every layer's lengths are one [L, R] plane: one launch resets them all.
            self._stacked_history[_KDA_2FP4_LENGTH_ROLE][..., 0].index_fill_(1, replay_slots, 0)
            return
        for history in self.histories:
            history.length.index_fill_(0, replay_slots, 0)

    @override
    def reset_slots(
        self,
        slots: torch.Tensor,
        host_slots: list[int],
        replay_slots: torch.Tensor | None = None,
    ) -> None:
        if not self.histories or slots.numel() == 0:
            return
        if replay_slots is None:
            replay_slots = _host_slots_to_device(host_slots, slots.device)
        self.reset_replay_slots(replay_slots)

    @override
    def relocate_slots(self, old_slots: list[int], new_slots: list[int]) -> None:
        """Move standalone histories after the requests' state slots changed.

        Live history rows belong to their requests, not to state slots.
        """
        if not self._owns_history or self.live_capacity is not None:
            return
        moves = [(old, new) for old, new in zip(old_slots, new_slots) if old >= 0 and old != new]
        if not moves:
            return
        device = self._ssm_states[0].device
        source = _host_slots_to_device([old for old, _ in moves], device)
        destination = _host_slots_to_device([new for _, new in moves], device)
        for layer in self.pool_layers:
            for buffer in layer.values():
                buffer.index_copy_(0, destination, buffer.index_select(0, source))

    @override
    @torch.inference_mode()
    def seed_transferred_slots(
        self, state_indices: torch.Tensor, replay_indices: torch.Tensor | None = None
    ) -> None:
        """Start transferred requests' replay from their transferred checkpoints."""
        self.reset_replay_slots(state_indices if replay_indices is None else replay_indices)

    @override
    def record_acceptance(
        self,
        replay_indices: torch.Tensor,
        num_accepted_draft_tokens: torch.Tensor,
        is_dummy_request: torch.Tensor | None,
    ) -> None:
        raise NotImplementedError("KDA 2FP4 replay commits acceptance in update()")

    @override
    def update(self, batch: MambaAcceptanceBatch, replay_slots: torch.Tensor | None = None) -> None:
        """Commit the accepted prefix of every layer's DSpark verification in one launch."""
        from .kda_2fp4 import commit_verified

        if batch.num_generations == 0 or not self._ssm_states:
            return
        if not self.verifies_drafts:
            raise RuntimeError("KDA 2FP4 ordinary decode commits inside its replay")
        if batch.is_dummy_request is None:
            raise RuntimeError("KDA 2FP4 commit requires the dummy-request mask")
        commit_verified(
            self._commit_descriptors,
            batch.destination_state_indices,
            batch.destination_state_indices if replay_slots is None else replay_slots,
            batch.num_accepted_tokens,
            batch.is_dummy_request,
            self._num_heads,
            self.histories[0].k.shape[2],
            self.tokens_per_gen_step,
        )

    @override
    def shutdown(self) -> None:
        super().shutdown()
        self._ssm_states = ()
        self._owns_history = False
        self._stacked_history = None
        self._flush_flags = None
        self.histories = []
        self.candidate_x = None
        self.old_lengths = None
        self.arrivals = None
        self.workspace = None
        self._commit_descriptors = None


def _kda_mtp_state_descriptors(
    states: tuple[torch.Tensor, ...], inner_shape: tuple[int, ...], name: str
) -> torch.Tensor:
    """``[L, 2]`` int64 rows (base address, slot stride), both in bytes, of the layer views."""
    reference = states[0]
    dense = tuple(math.prod(inner_shape[i + 1 :]) for i in range(len(inner_shape)))
    for state in states:
        if (
            state.dtype != reference.dtype
            or state.device != reference.device
            or tuple(state.shape[1:]) != inner_shape
            or state.stride()[1:] != dense
        ):
            raise RuntimeError(
                f"KDA MTP replay requires {name} layers with matching dtype, device, "
                "shape and dense inner dimensions"
            )
    return torch.tensor(
        [(state.data_ptr(), state.stride(0) * state.element_size()) for state in states],
        dtype=torch.int64,
        device=reference.device,
    )


def kda_mtp_replay_unsupported_reason(
    *,
    tokens_per_gen_step: int,
    decoding_type: str | None,
    num_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    conv_window: int,
    model_dtype: torch.dtype,
    ssm_cache_dtype: torch.dtype,
    stochastic_rounding: bool,
    draft_records: bool,
) -> str | None:
    """Why the KDA MTP replay kernels cannot serve this configuration, or None."""
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
    from tensorrt_llm._utils import get_sm_version, is_sm_100f

    from ._kda_kernels import is_kda_verify_shape_supported

    if draft_records:
        return "does not keep the drafts' records"
    if decoding_type == "NGram":
        return "requires a one-model drafter"
    if not is_sm_100f(get_sm_version()):
        return "requires an SM100/SM103 GPU"
    if not IS_CUTLASS_DSL_AVAILABLE:
        return "requires CUTLASS DSL"
    if model_dtype != torch.bfloat16:
        return "requires a bf16 model"
    if ssm_cache_dtype not in (torch.bfloat16, torch.float32):
        return "requires a bf16 or fp32 recurrent state"
    if stochastic_rounding:
        return "rounds the committed state to nearest"
    if not is_kda_verify_shape_supported(head_k_dim, head_v_dim):
        return "requires key and value head size 128"
    if num_heads <= 0:
        return "requires KDA heads on this rank"
    if conv_window != 3:
        return "requires a 4-tap convolution"
    if not 1 <= tokens_per_gen_step <= 8:
        return "supports at most 8 tokens per generation step"
    return None


def validate_kda_replay_sleep(state: KDAReplayState | None) -> None:
    """Reject KV sleep when the replay state keeps state the sleep does not restore.

    The fused MTP replay state and the 2FP4 replay state, whose histories live
    beside the KV cache pools, are rejected.
    """
    if isinstance(state, KDAMtpReplayState):
        raise ValueError(
            "KV_CACHE sleep does not support KDA MTP replay. Exclude KV_CACHE from the release."
        )
    if isinstance(state, KDA2Fp4ReplayState):
        raise ValueError(
            "KV_CACHE sleep does not support KDA 2FP4 replay. Exclude KV_CACHE from the release."
        )


def kda_2fp4_states_bytes_per_layer(
    params: RecurrentStateSpec | MambaKVCacheParams, mapping: Mapping
) -> int:
    """One KDA layer's Conv state and packed 2FP4 checkpoints on this rank."""
    geometry = _resolve_base_geometry_from_source(params, mapping, conv_state_layout="q_k_v")
    plane = _kda_2fp4_ssm_plane(geometry.effective_ssm_logical_shape[0])
    return geometry.conv_bytes + plane.page_bytes


def uses_kda_mtp_replay(model: torch.nn.Module) -> bool:
    """Whether ``model``'s KDA layers can verify drafts with the KDA MTP replay kernels.

    They must be the PyTorch KDA mixer with a 4-tap convolution and the -5
    gate lower bound the kernels fold in. A modeling_v2 target runs its own
    KDA verify and speculative step, so it keeps the fused verify, as does any
    model when ``TRTLLM_USE_KDA_MTP_REPLAY=0``. The cache manager applies the
    configuration gates (``kda_mtp_replay_unsupported_reason``).
    """
    from tensorrt_llm._torch.utils import is_kda_mtp_replay_enabled

    from .kimi_kda_mixer import KimiKDALinearAttention

    if not isinstance(model, torch.nn.Module) or not is_kda_mtp_replay_enabled():
        return False
    if getattr(getattr(model, "model_config", None), "modeling_v2_target", None) is not None:
        return False
    layers = [module for module in model.modules() if isinstance(module, KimiKDALinearAttention)]
    return bool(layers) and all(
        layer.conv_size == 4 and layer.gate_lower_bound == -5.0 for layer in layers
    )


def create_kda_replay_state(
    num_spec: int,
    layout: MambaStateLayout,
    *,
    kda_mtp_replay: bool,
    stochastic_rounding: bool = False,
    draft_records: bool = False,
    replay_shares_state_slot: bool = False,
) -> KDAReplayState:
    """The KDA MTP replay when the model and configuration allow it, else the fused verify."""
    if kda_mtp_replay and not replay_shares_state_slot:
        num_heads, head_v_dim, head_k_dim = layout.ssm_state_shape
        reason = kda_mtp_replay_unsupported_reason(
            tokens_per_gen_step=num_spec + 1,
            decoding_type=getattr(layout.spec_config, "decoding_type", None),
            num_heads=num_heads,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            conv_window=layout.conv_state_shape[1],
            model_dtype=layout.conv_state_dtype,
            ssm_cache_dtype=layout.ssm_state_dtype,
            stochastic_rounding=stochastic_rounding,
            draft_records=draft_records,
        )
        if reason is None:
            logger.info("KDA replay kernel: KDA MTP replay")
            return KDAMtpReplayState(num_spec)
        logger.info(f"KDA MTP replay {reason}; using the fused verify")
    return KDAReplayState(
        num_spec,
        stochastic_rounding=stochastic_rounding,
        draft_records=draft_records,
        replay_shares_state_slot=replay_shares_state_slot,
    )


def select_kda_replay_state(
    *,
    spec_config: object | None,
    manager_cls: type,
    head_k_dim: int | None = None,
    head_dim: int | None = None,
    conv_kernel: int | None = None,
) -> KDAReplayState | None:
    """Apply KDA fused-verify and manager gates at the feature owner."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
        MambaHybridCacheManagerV2,
        MixedMambaHybridCacheManager,
    )

    manager_supports_replay = issubclass(
        manager_cls,
        (MambaHybridCacheManagerV2, MixedMambaHybridCacheManager),
    )
    num_spec = get_kda_replay_num_spec(
        spec_config,
        manager_supports_replay=manager_supports_replay,
        head_k_dim=head_k_dim,
        head_dim=head_dim,
        conv_kernel=conv_kernel,
    )
    if num_spec is None:
        return None
    return KDAReplayState(num_spec)


def get_kda_replay_num_spec(
    spec_config: object | None,
    *,
    manager_supports_replay: bool,
    head_k_dim: int | None = None,
    head_dim: int | None = None,
    conv_kernel: int | None = None,
) -> int | None:
    """Return the fused-verify replay width when its complete gate passes."""
    if spec_config is None or not manager_supports_replay:
        return None
    from ._kda_kernels import kda_mtp_replay_num_spec

    return kda_mtp_replay_num_spec(
        spec_config.tokens_per_gen_step - 1,
        head_k_dim=head_k_dim,
        head_dim=head_dim,
        conv_kernel=conv_kernel,
    )


def _uses_fp4_mla_cache_layout(
    dtype: DataType, kv_cache_type: CacheTypeCpp, pretrained_config: object
) -> bool:
    """Whether a hybrid V2 manager stores its MLA latent cache as FP4 MLA."""
    return (
        dtype == DataType.NVFP4
        and kv_cache_type == CacheTypeCpp.SELFKONLY
        and getattr(pretrained_config, "kv_lora_rank", None) is not None
        and getattr(pretrained_config, "qk_rope_head_dim", None) is not None
    )


def _insert_draft_pool_ratio(
    target_ratio: Sequence[float],
    life_cycle_block_bytes: Sequence[int],
    full_history: Sequence[bool],
    draft_life_cycle: int,
) -> list[float]:
    """Pool ratio per lifecycle with the drafter's share inserted.

    ``target_ratio`` lists the other lifecycles' shares in registration order.
    The drafter keeps one context entry per target token, so its share is
    solved for as many blocks as the scarcest full-history target lifecycle
    holds: ``d / B_draft == (1 - d) * min_i(r_i / B_i)``. The target shares
    keep their split of ``1 - d``.
    """
    target_ids = [i for i in range(len(life_cycle_block_bytes)) if i != draft_life_cycle]
    if len(target_ratio) != len(target_ids):
        raise ValueError(
            f"pool_ratio has {len(target_ratio)} entries for {len(target_ids)} target layer groups"
        )
    blocks_per_byte = [
        ratio / life_cycle_block_bytes[i]
        for ratio, i in zip(target_ratio, target_ids)
        if full_history[i]
    ]
    if not blocks_per_byte:
        raise ValueError("the drafter's pool share needs a full-history target layer group")
    draft_blocks = life_cycle_block_bytes[draft_life_cycle] * min(blocks_per_byte)
    draft_share = draft_blocks / (1 + draft_blocks)
    ratio = [share * (1 - draft_share) for share in target_ratio]
    ratio.insert(draft_life_cycle, draft_share)
    return ratio


KDAVerificationLayerCache = KDAIntermediateLayerCache | KDAReplayLayerCache | KDAMtpReplayLayerCache


def _split_kda_pool_weight(
    combined_weight: float,
    config: KVCacheManagerConfig,
    replay: RegionConfig,
    recurrent_slot_bytes: int,
) -> tuple[float, float]:
    """Split the KDA byte budget between the recurrent state and its fixed replay pools."""
    gpu_tier = config.cache_tiers[0]
    grain = _gpu_alloc_granularity(gpu_tier.quota)
    # Native storage coalesces equal-sized buffers in the same group and rounds each pool separately.
    buffers = Counter(
        (entry.buffer.coalescing_group, entry.buffer.size) for entry in replay.buffers
    )
    slot_sizes = [size * count for (_, size), count in buffers.items()]
    assert replay.fixed_slot_count is not None
    replay_grains = sum(ceil_div(replay.fixed_slot_count * size, grain) for size in slot_sizes)
    replay_bytes = replay_grains * grain
    quota = ceil_div(gpu_tier.quota, grain) * grain
    # Keep a positive recurrent weight even when replay exhausts the KDA budget.
    # Storage enforces the live recurrent-slot floor when it allocates the pools.
    recurrent_bytes = max(recurrent_slot_bytes, combined_weight * quota - replay_bytes)
    weight_per_byte = combined_weight / (recurrent_bytes + replay_bytes)
    return recurrent_bytes * weight_per_byte, replay_bytes * weight_per_byte


_PoolKey = str | tuple[str, ReusePolicy] | tuple[int | None, int, ReusePolicy]


@dataclass
class _KimiPoolLayout:
    """The operator's layer order and the native allocation order for this rank."""

    configured_order: list[_PoolKey]
    block_bytes: dict[_PoolKey, int]
    full_history: set[_PoolKey]
    draft_key: _PoolKey | None
    replay: RegionConfig | None
    combined_kda: bool

    def name(self, key: _PoolKey) -> str:
        if isinstance(key, str):
            return key
        if len(key) == 2:
            return f"ssm({key[1].name})"
        window, sinks, policy = key
        kind = "drafter" if key == self.draft_key else "attention"
        return f"{kind}(window={window},sinks={sinks},{policy.name})"

    def resolve(
        self, ratio: list[float], config: KVCacheManagerConfig, *, remote: bool
    ) -> list[float]:
        field = "remote_cache_config.level.pool_ratio" if remote else "kv_cache_config.pool_ratio"
        size = len(self.configured_order)
        # A remote list has always specified every target and drafter group.
        infer_draft = (
            not remote
            and self.draft_key is not None
            and any(key != self.draft_key for key in self.full_history)
        )
        minimum = size - int(infer_draft) - int(self.combined_kda)
        if not minimum <= len(ratio) <= size:
            lengths = ", ".join(str(count) for count in range(minimum, size + 1))
            names = ", ".join(self.name(key) for key in self.configured_order)
            raise ValueError(
                f"{field} has {len(ratio)} entries. Accepted lengths: {lengths}. Groups: {names}"
            )

        order = self.configured_order.copy()
        readings = []
        combine_replay = self.combined_kda and len(ratio) < size
        if combine_replay:
            order.remove(REPLAY_STATE_REGION)
            readings.append("combined recurrent and replay weight")
        if len(ratio) < len(order):
            assert self.draft_key is not None
            ratio = _insert_draft_pool_ratio(
                ratio,
                [self.block_bytes[key] for key in order],
                [key in self.full_history for key in order],
                order.index(self.draft_key),
            )
            readings.append("inferred drafter weight")
        weights = dict(zip(order, ratio, strict=True))
        if combine_replay:
            combined = weights[RECURRENT_STATE_REGION]
            state_bytes = self.block_bytes[RECURRENT_STATE_REGION]
            if remote:
                # The former shared slot stored one copy of both payloads in the remote tier.
                replay_bytes = self.block_bytes[REPLAY_STATE_REGION]
                weight_per_byte = combined / (state_bytes + replay_bytes)
                weights[REPLAY_STATE_REGION] = weight_per_byte * replay_bytes
                weights[RECURRENT_STATE_REGION] = weight_per_byte * state_bytes
            else:
                assert self.replay is not None
                weights[RECURRENT_STATE_REGION], weights[REPLAY_STATE_REGION] = (
                    _split_kda_pool_weight(combined, config, self.replay, state_bytes)
                )
        assignments = []
        for group, key in enumerate(self.block_bytes):
            value = f"weight={weights[key]:.6g}"
            if key == REPLAY_STATE_REGION and self.replay is not None and not remote:
                value += f", fixed_slots={self.replay.fixed_slot_count}"
            assignments.append(f"{group} {self.name(key)} ({value})")
        reading = ", ".join(readings) or "explicit weights"
        message = f"Kimi {field} ({reading}): " + ", ".join(assignments)
        logger.info_once(message, key=message)
        return [weights[key] for key in self.block_bytes]


if TYPE_CHECKING:
    _KDAReplayHostBase = MambaHybridCacheManagerV2
else:
    _KDAReplayHostBase = object


class KDAReplayHost(_KDAReplayHostBase):
    """Shared KDA replay lifecycle, region hooks, and variant-mode queries."""

    supports_kda_2fp4_replay = True
    spec_config: object | None = None
    kda_context_only = False
    _kda_replay: KDAReplayState | None = None
    _kda_replay_region: KDAReplayRegion | KDA2Fp4LiveHistory | None = None
    _kda_mtp_replay = False
    _kda_2fp4 = False
    _requested_num_spec: int | None = None
    _mamba_ssm_stochastic_rounding: bool = False
    _requested_draft_records: bool = False
    _replay_shares_state_slot = False

    @classmethod
    def _uses_shared_replay_slots(cls, draft_records: bool) -> bool:
        """Select the same replay placement for allocation and memory estimates."""
        return cls._replay_shares_state_slot

    @staticmethod
    def kda_2fp4_replay_options(
        model_config: ModelConfig,
        model: torch.nn.Module | None,
        spec_config: DecodingBaseConfig | None,
        state_layout: MambaStateLayout,
    ) -> dict[str, bool]:
        """Validate the packed replay kernels and select their cache options."""
        from tensorrt_llm._utils import is_blackwell_datacenter

        from .kda_2fp4 import validate_speculative_config

        validate_speculative_config(spec_config)
        if not is_blackwell_datacenter():
            raise ValueError("Native KDA 2FP4 replay requires Blackwell SM100/SM103.")
        if spec_config is not None and model is not None:
            # DSpark multiplies two exponentials, and the inverse decay overflows FP32 above about 88.
            from .kimi_kda_mixer import KimiKDALinearAttention

            bounds = {
                module.gate_lower_bound
                for module in model.modules()
                if isinstance(module, KimiKDALinearAttention)
            }
            if bounds - {-5.0}:
                raise ValueError(
                    "KDA 2FP4 DSpark verification requires the -5 KDA "
                    f"gate lower bound, got {sorted(map(str, bounds))}."
                )
        if getattr(model_config.quant_config, "mamba_ssm_stochastic_rounding", False):
            raise ValueError("KDA 2FP4 replay uses round-to-nearest-even, not stochastic rounding.")
        if state_layout.mamba_pp_layers:
            if state_layout.ssm_state_shape[1:] != (128, 128):
                raise ValueError("KDA 2FP4 replay requires K=V=128.")
            if state_layout.conv_state_dtype != torch.bfloat16:
                raise ValueError("KDA 2FP4 replay requires BF16 activations.")
            if state_layout.conv_state_shape[-1] != 3:
                raise ValueError("KDA 2FP4 replay requires Conv4.")
        # Packed checkpoints and their history replace both draft records and MTP replay caches.
        return dict(kda_2fp4_replay=True, kda_draft_records=False, kda_mtp_replay=False)

    def _initialize_spec_state(self) -> KDAIntermediateState | KDAReplayState | None:
        if self._kda_2fp4:
            return self._initialize_kda_2fp4_state()
        num_spec = self._requested_num_spec
        if num_spec is None:
            layout = self._state_layout
            if layout is not None and len(layout.ssm_state_shape) == 3:
                _, head_v_dim, head_k_dim = layout.ssm_state_shape
            else:
                head_v_dim = head_k_dim = None
            conv_kernel = (
                layout.conv_state_shape[1] + 1
                if layout is not None and len(layout.conv_state_shape) >= 2
                else None
            )
            num_spec = get_kda_replay_num_spec(
                self.spec_config,
                manager_supports_replay=True,
                head_k_dim=head_k_dim,
                head_dim=head_v_dim,
                conv_kernel=conv_kernel,
            )
        self.kda_context_only = self.kda_context_only and num_spec is not None
        if self.kda_context_only:
            return None
        if num_spec is not None:
            self._kda_replay = create_kda_replay_state(
                num_spec,
                self._state_layout,
                kda_mtp_replay=self._kda_mtp_replay,
                stochastic_rounding=self._mamba_ssm_stochastic_rounding,
                draft_records=self._requested_draft_records,
                replay_shares_state_slot=self._uses_shared_replay_slots(
                    self._requested_draft_records
                ),
            )
            self._kda_replay.validate(self._state_layout)
            return self._kda_replay
        return KDAIntermediateState()

    def _initialize_kda_2fp4_state(self) -> KDA2Fp4ReplayState | None:
        """Pack the recurrent states as 2FP4 checkpoints and select their replay state.

        A disaggregated context worker keeps no replay history.
        """
        apply_kda_2fp4_state_layout(self)
        if self.kda_context_only:
            return None
        spec_config = self.spec_config
        self._kda_replay = KDA2Fp4ReplayState(
            None if spec_config is None else spec_config.tokens_per_gen_step
        )
        self._kda_replay.validate(self._state_layout)
        return self._kda_replay

    @property
    def kda_verify_mode(self) -> KDAVerifyMode:
        if self._kda_2fp4:
            return KDAVerifyMode.REPLAY_2FP4
        replay = self._kda_replay
        if replay is None:
            return KDAVerifyMode.INTERMEDIATE
        return replay.verify_mode

    def mamba_layer_cache(
        self, layer_idx: int
    ) -> _PlainKDALayerCache | KDAVerificationLayerCache | Kda2Fp4LayerCache:
        state: KDAIntermediateState | KDAReplayState | None = self._speculative_state
        if state is not None and (self._kda_2fp4 or self.spec_config is not None):
            return state.make_layer_cache(
                self.mamba_layer_offsets[layer_idx],
                self.get_conv_states(layer_idx),
                self.get_ssm_states(layer_idx),
            )
        cache_cls = Kda2Fp4LayerCache if self._kda_2fp4 else _PlainKDALayerCache
        return cache_cls(
            conv=self.get_conv_states(layer_idx),
            temporal=self.get_ssm_states(layer_idx),
        )

    def get_replay_dummy_request_mask(self) -> torch.Tensor | None:
        """The batch-ordered dummy-request mask of the last state-index setup.

        The KDA MTP replay skips dummy rows; the buffer address stays fixed.
        """
        return self._dummy_request_mask

    def validate_sleep_config(self, mode: RestoreMode) -> None:
        validate_kda_replay_sleep(self._kda_replay)
        super().validate_sleep_config(mode)

    @property
    def promotes_final_contexts(self) -> bool:
        # Prefill writes the packed checkpoint and resets the history for 2FP4 decode.
        return not self._kda_2fp4

    @property
    def commits_every_generation_step(self) -> bool:
        """Whether every generation step, drafts or not, needs ``update_mamba_states``.

        KDA MTP and 2FP4 DSpark verify one-token steps and commit them after sampling.
        """
        replay = self._kda_replay
        return self.kda_verify_mode is KDAVerifyMode.MTP_REPLAY or (
            isinstance(replay, KDA2Fp4ReplayState) and replay.verifies_drafts
        )

    @property
    def keeps_kda_draft_records(self) -> bool:
        return self.kda_state_tok is not None

    @property
    def kda_state_tok(self) -> list[torch.Tensor] | None:
        replay = self._kda_replay
        if replay is None or not replay.pool_layers:
            return None
        if _KDA_DRAFT_RECORDS_ROLE not in replay.pool_layers[0]:
            return None
        return [layer[_KDA_DRAFT_RECORDS_ROLE] for layer in replay.pool_layers]

    def _kda_replay_layout(self) -> dict[str, tuple[torch.dtype, list[int]]]:
        if self._kda_replay is None:
            return {}
        return self._kda_replay.pool_layout(self._state_layout)

    def _region_providers(self) -> Sequence[RegionProvider]:
        providers = super()._region_providers()
        if self._kda_replay is None or not self.mamba_pp_layers:
            return providers
        if isinstance(self._kda_replay, KDA2Fp4ReplayState):
            self._kda_replay_region = self._kda_replay.make_live_history(self)
            return providers
        self._kda_replay_region = KDAReplayRegion(
            self._kda_replay,
            self._state_layout,
            self.layer_offsets,
            self._index_mapper_capacity,
            self.kv_cache_config.max_util_for_resume,
        )
        return (*providers, self._kda_replay_region)

    def _get_recurrent_buffer_configs(self, global_layer_id: int) -> list[BufferConfig]:
        buffers = super()._get_recurrent_buffer_configs(global_layer_id)
        if self._kda_replay_region is not None:
            buffers += self._kda_replay_region.shared_buffers(global_layer_id)
        return buffers

    def page_table_spec(self) -> PageTableSpec:
        """The KDA replay caches are generation-local and never move."""
        spec = super().page_table_spec()
        if self._kda_replay_region is None:
            return spec
        return replace(
            spec,
            untransferred_roles=spec.untransferred_roles | self._kda_replay_region.roles,
        )

    def get_disagg_ignored_roles(self) -> frozenset[DataRole]:
        roles = super().get_disagg_ignored_roles()
        if self._kda_replay_region is not None:
            roles |= self._kda_replay_region.roles
        return roles

    def _setup_model_state(self) -> None:
        region = self._kda_replay_region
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
        region = self._kda_replay_region
        return region.group_id if region is not None else None

    @property
    def uses_replay_slots(self) -> bool:
        """Return whether replay uses slots independent of the recurrent state."""
        region = self._kda_replay_region
        return region is not None and region.has_own_slots

    @property
    def cuda_replay_state_indices(self) -> torch.Tensor:
        region = self._kda_replay_region
        return (
            region.cuda_indices(self.cuda_state_indices)
            if region is not None
            else self.cuda_state_indices
        )

    def get_replay_state_indices(
        self, request_ids: list[int] | None = None
    ) -> torch.Tensor | list[int]:
        if request_ids is None:
            return self.cuda_replay_state_indices
        region = self._kda_replay_region
        if region is None or not region.has_own_slots:
            # The replay buffers share the recurrent-state slots.
            return [self._request_id_to_state_index[rid] for rid in request_ids]
        return region.request_indices(request_ids)

    def _restore_memory_bindings(self) -> None:
        super()._restore_memory_bindings()
        if isinstance(self._kda_replay_region, KDAReplayRegion) and self.local_num_mamba_layers:
            self._kda_replay_region.restore_indices(self.kv_cache_map)

    def _reset_context_mamba_slots(self, num_contexts: int) -> None:
        if self._kda_replay_region is None:
            super()._reset_context_mamba_slots(num_contexts)
        else:
            self._kda_replay_region.reset_context(
                num_contexts, self.cuda_state_indices, self._host_state_indices
            )

    def _update_model_state(self, batch: MambaAcceptanceBatch) -> None:
        if self._kda_replay_region is None:
            super()._update_model_state(batch)
        else:
            self._kda_replay_region.update(batch, self.cuda_state_indices)

    def shutdown(self) -> None:
        if self._kda_replay_region is not None:
            self._kda_replay_region.shutdown()
        super().shutdown()

    def _build_cache_config(self, config):
        if (
            self._kda_replay is not None
            and self.local_num_mamba_layers > 0
            and self.kv_cache_config.enable_kv_pool_rebalance
        ):
            raise ValueError(
                "KDA replay state binds its pool views and per-slot buffers once, "
                "and a rebalance can resize the pools past them: set "
                "kv_cache_config.enable_kv_pool_rebalance=False."
            )
        return super()._build_cache_config(config)

    def suspend_request(self, request) -> None:
        """Flush live histories and defer transfer seeding until the request resumes."""
        replay = self._kda_replay
        request_id = request.py_request_id
        cache = self.kv_cache_map.get(request_id)
        if (
            replay is not None
            and request_id in self._request_id_to_state_index
            and cache is not None
            and cache.is_active
        ):
            if request_id in replay.acceptance_pending:
                raise RuntimeError(
                    f"Request {request_id} is being suspended before update_resources "
                    "recorded the acceptance of its last verify in its KDA replay state"
                )
            if self._kda_replay_region is not None:
                self._kda_replay_region.suspend(
                    request_id, self._request_id_to_state_index[request_id], self._stream
                )
            if request_id in replay.unseeded_requests:
                # Its replay caches have not been seeded from the transferred
                # state. Forget its slot so a transfer completion does not seed
                # it while suspended; it is seeded when it resumes.
                replay.unseeded_requests.remove(request_id)
                replay.seed_on_resume.add(request_id)
                self._forget_state_index(request_id)
        super().suspend_request(request)

    def _setup_state_indices(self, requests, num_contexts: int = 0) -> None:
        super()._setup_state_indices(requests, num_contexts)
        if self._kda_replay_region is not None:
            self._kda_replay_region.prepare(
                requests,
                self.kv_cache_map,
                self.cuda_state_indices,
                self._host_state_indices,
                num_contexts,
                self._skips_steady_state_index_upload,
            )
        replay = self._kda_replay
        if replay is None or self.local_num_mamba_layers == 0:
            return
        replay.seed_on_resume.difference_update(
            request.py_request_id for request in requests[:num_contexts]
        )
        resumed = [
            request.py_request_id
            for request in requests[num_contexts:]
            if request.py_request_id in replay.seed_on_resume
        ]
        if resumed:
            replay.seed_on_resume.difference_update(resumed)
            with replay.on_cache_stream(self._stream):
                self._seed_kda_replay_slots(resumed)

    def _seed_kda_replay_slots(self, request_ids: list[int]) -> None:
        """Seed the replay state of requests whose recurrent state was transferred."""
        replay = self._kda_replay
        # Each request once, in state-slot order.
        request_ids = sorted(
            {
                request_id
                for request_id in request_ids
                if request_id in self._request_id_to_state_index
            },
            key=self._request_id_to_state_index.__getitem__,
        )
        if not request_ids:
            return
        device = replay.prev_num_accepted_tokens.device
        replay.seed_transferred_slots(
            _host_slots_to_device(
                [self._request_id_to_state_index[request_id] for request_id in request_ids],
                device,
            ),
            _host_slots_to_device(self.get_replay_state_indices(request_ids), device),
        )

    def prepare_resources(self, scheduled_batch) -> None:
        if self._kda_2fp4 and self.kda_context_only:
            # The packed-checkpoint forward reads no replay history here; only
            # attention-DP padding dummies may run as generation rows.
            if any(not request.is_dummy for request in scheduled_batch.generation_requests):
                raise ValueError(
                    "A KDA 2FP4 disaggregated context worker cannot run generation requests."
                )
        super().prepare_resources(scheduled_batch)
        replay = self._kda_replay
        if replay is None or self.local_num_mamba_layers == 0:
            return
        replay.unseeded_requests.update(
            request.py_request_id
            for request in scheduled_batch.context_requests
            if request.is_disagg_generation_init_state
        )
        if getattr(self.spec_config, "decoding_type", None) == "NGram":
            replay.acceptance_pending.update(
                request.py_request_id
                for request in scheduled_batch.generation_requests
                if not request.is_dummy
            )

    def _undo_generation_step(self, request) -> None:
        if self._kda_replay is not None:
            self._kda_replay.acceptance_pending.discard(request.py_request_id)
        super()._undo_generation_step(request)

    def free_resources(self, request, pin_on_release: bool = False) -> None:
        if self._kda_replay is not None:
            self._kda_replay.seed_on_resume.discard(request.py_request_id)
            self._kda_replay.acceptance_pending.discard(request.py_request_id)
            self._kda_replay.unseeded_requests.discard(request.py_request_id)
        if self._kda_replay_region is not None:
            self._kda_replay_region.release(request.py_request_id)
        super().free_resources(request, pin_on_release)

    def _extra_scratch_bytes_per_slot(self) -> int:
        if self._kda_replay is None or not self._kda_replay._stochastic_rounding:
            return 0
        return torch.int64.itemsize

    def _get_external_cache_bytes(self, cache) -> int:
        external = super()._get_external_cache_bytes(cache)
        if self._kda_replay is not None:
            external += self._kda_replay.external_gpu_bytes(self._state_layout)
        return external

    def _get_reserved_device_bytes(self) -> int:
        reserved = super()._get_reserved_device_bytes()
        if isinstance(self._kda_replay_region, KDA2Fp4LiveHistory):
            reserved += self._kda_replay_region.reserved_gpu_bytes()
        return reserved

    @classmethod
    def _estimate_fixed_region_bytes(
        cls,
        model_config,
        mapping: Mapping,
        *,
        max_batch_size: int,
        kv_cache_config: KvCacheConfig,
        **kwargs,
    ) -> int:
        if kv_cache_config.mamba_state_config.kda_2fp4_replay:
            # The 2FP4 histories live beside the pools (_estimate_reserved_device_bytes).
            return 0
        draft_records = _resolve_kda_draft_records(kwargs)
        if cls._uses_shared_replay_slots(draft_records):
            return 0
        kwargs["kda_draft_records"] = draft_records
        return KDAReplayRegion.estimate_fixed_bytes(
            model_config, mapping, max_batch_size, kv_cache_config.max_util_for_resume, **kwargs
        )

    @classmethod
    def _estimate_reserved_device_bytes(
        cls,
        model_config,
        mapping: Mapping,
        *,
        max_batch_size: int,
        kv_cache_config: KvCacheConfig,
        **kwargs,
    ) -> int:
        if not kv_cache_config.mamba_state_config.kda_2fp4_replay:
            return 0
        return KDA2Fp4ReplayState.estimate_reserved_bytes(
            model_config, mapping, max_batch_size, kv_cache_config=kv_cache_config, **kwargs
        )

    @classmethod
    def _states_bytes_per_layer(
        cls,
        params: RecurrentStateSpec | MambaKVCacheParams,
        mapping: Mapping,
        *,
        kv_cache_config: KvCacheConfig,
    ) -> int | None:
        if kv_cache_config.mamba_state_config.kda_2fp4_replay:
            return kda_2fp4_states_bytes_per_layer(params, mapping)
        return super()._states_bytes_per_layer(params, mapping, kv_cache_config=kv_cache_config)

    @classmethod
    def _extra_state_bytes_per_rank(cls, model_config, mapping: Mapping, **kwargs) -> int:
        draft_records = _resolve_kda_draft_records(kwargs)
        shared = cls._uses_shared_replay_slots(draft_records)
        kwargs["kda_draft_records"] = draft_records
        kwargs["replay_shares_state_slot"] = shared
        seed_bytes = KDAReplayState.estimate_seed_bytes_per_slot(model_config, mapping, **kwargs)
        if shared:
            return seed_bytes + KDAReplayState.estimate_bytes_per_slot(
                model_config, mapping, **kwargs
            )
        return seed_bytes

    def _on_state_slots_relocated(self, old_slots: list[int], new_slots: list[int]) -> None:
        if self._kda_replay is None:
            return
        self._kda_replay.relocate_slots(old_slots, new_slots)
        self._kda_replay.refresh_seeds([new for old, new in zip(old_slots, new_slots) if old < 0])

    def update_mamba_states(
        self, attn_metadata, num_accepted_tokens, state_indices=None, accepted_leaf_positions=None
    ) -> None:
        if self.kda_context_only:
            return
        if state_indices is not None and self.uses_replay_slots:
            metadata = getattr(attn_metadata, "mamba_metadata", None)
            if getattr(metadata, "replay_state_indices", None) is None:
                raise RuntimeError("PRIVATE replay state needs mamba_metadata.replay_state_indices")
        super().update_mamba_states(
            attn_metadata, num_accepted_tokens, state_indices, accepted_leaf_positions
        )

    def update_resources(
        self, scheduled_batch, attn_metadata=None, kv_cache_dtype_byte_size=None
    ) -> None:
        super().update_resources(scheduled_batch, attn_metadata, kv_cache_dtype_byte_size)
        if (
            self.local_num_mamba_layers
            and self._kda_replay is not None
            and getattr(self.spec_config, "decoding_type", None) == "NGram"
        ):
            self._record_replay_request_acceptance(scheduled_batch)

    def _record_replay_request_acceptance(self, scheduled_batch: ScheduledRequests) -> None:
        replay = self._kda_replay
        if replay is None or replay.prev_num_accepted_tokens is None:
            return
        generation_requests = scheduled_batch.generation_requests
        replay.acceptance_pending.difference_update(
            request.py_request_id for request in generation_requests
        )
        drafted_requests = [
            request
            for request in generation_requests
            if request.py_draft_tokens is not None and len(request.py_draft_tokens) > 0
        ]
        if not drafted_requests:
            return
        if len(drafted_requests) != len(generation_requests):
            raise RuntimeError(
                "Mixed drafted/undrafted generation batch is not supported "
                "for KDA replay bookkeeping"
            )
        state_index_map = self._request_id_to_state_index
        dummy_map = self._request_id_to_is_dummy
        active_requests = [
            request for request in generation_requests if request.py_request_id in state_index_map
        ]
        if not active_requests:
            return
        device = replay.prev_num_accepted_tokens.device
        request_ids = [request.py_request_id for request in active_requests]
        indices = self.get_replay_state_indices(request_ids)
        accepted = [request.py_num_accepted_draft_tokens for request in active_requests]
        replay_indices, accepted_drafts = (
            upload(
                KdaCopySite.DRAFT_ACCEPTANCE,
                [*indices, *accepted],
                dtype=torch.int32,
                device=device,
            )
            .view(2, len(request_ids))
            .unbind()
        )
        is_dummy_request = upload(
            KdaCopySite.DRAFT_ACCEPTANCE,
            [dummy_map.get(rid, False) for rid in request_ids],
            dtype=torch.bool,
            device=device,
        )
        replay.record_acceptance(replay_indices, accepted_drafts, is_dummy_request)

    def on_state_transfer_complete(self, request_ids: list[int]) -> None:
        replay = self._kda_replay
        if replay is None or replay.prev_num_accepted_tokens is None:
            return
        replay.unseeded_requests.difference_update(request_ids)
        if isinstance(self._kda_replay_region, KDA2Fp4LiveHistory):
            self._kda_replay_region.seed_transferred_rows(request_ids)
            return
        self._seed_kda_replay_slots(request_ids)

    def seed_kda_replay_caches_for_disagg_gen(self, request_ids: list[int]) -> None:
        """Compatibility entry point; the executor uses the generic transfer hook."""
        self.on_state_transfer_complete(request_ids)


class KimiK3HybridCacheManager(Fp4MlaLayoutHooks, KDAReplayHost, MambaHybridCacheManagerV2):
    """KDA/MLA cache layout and K3-only replay lifecycle handling.

    With an NVFP4 KV cache the MLA latent cache takes the FP4 MLA V2 layout
    (``Fp4MlaV2CacheLayoutPolicy``), which the ``Fp4MlaLayoutHooks`` base runs,
    and a standalone drafter (DSpark) can keep its context KV layers in this
    manager after the target layers.
    """

    # Draft-owned attention layers kept after the target layers (layer_specs).
    _draft_layer_specs: tuple[KVCacheLayerSpec, ...] = ()

    @staticmethod
    def validate_recurrent_transfer(backend: str | None, runtime: str | None) -> None:
        """Reject routes that would serve incorrect results by omitting the KDA recurrent state."""
        # Model loading resolves NIXL's auto runtime to Python, but some callers skip model defaults.
        if runtime != "PYTHON" or backend != "NIXL":
            raise ValueError(
                "Kimi K3 disaggregated serving requires the Python "
                "transceiver: set cache_transceiver_config "
                "backend='NIXL' with transceiver_runtime='PYTHON' (or "
                "leave transceiver_runtime='auto' with the NIXL "
                "backend). The C++ transceiver cannot transfer KDA "
                f"recurrent state (got backend={backend!r}, "
                f"transceiver_runtime={runtime!r})."
            )

    @property
    @override
    def is_context_only_cache(self) -> bool:
        return self.kda_context_only is True or self.fp4_mla_context_only_cache is True

    @classmethod
    @override
    def accepts_appended_draft_layers(cls) -> bool:
        # The DSpark MLA drafter keeps its context KV in this manager.
        return True

    @override
    def __init__(
        self,
        *,
        kda_replay_num_spec: int | None = None,
        kda_draft_records: bool | None = None,
        kda_mtp_replay: bool | None = None,
        kda_2fp4_replay: bool = False,
        use_replay_state_update: bool = False,
        layer_specs: Sequence[KVCacheLayerSpec] | None = None,
        model_config: ModelConfig | None = None,
        model: torch.nn.Module | None = None,
        sparse_attention_config: object = None,
        **pool_args,
    ) -> None:
        """See the class docstring.

        Args:
            kda_replay_num_spec: Draft tokens per KDA fused-verify replay step;
                taken from the speculative configuration when ``None``.
            kda_draft_records: Keep per-draft records for K3 verification. Read the model setting when omitted.
            use_replay_state_update: Mamba2 replay; rejected for KDA.
            layer_specs: Draft-owned attention layers a standalone drafter
                keeps in this manager, appended after the target layers that
                the mask arguments describe (see ``_append_draft_layers``).
            kda_mtp_replay: Whether the model's KDA layers can verify drafts
                with the KDA MTP replay kernels instead of the fused verify;
                resolved from ``model`` when ``None``.
            kda_2fp4_replay: Whether the recurrent states are packed 2FP4
                checkpoints replayed by ``KDA2Fp4ReplayState``
                (``kv_cache_config.mamba_state_config.kda_2fp4_replay``).
            model_config: Model config from ``_create_kv_cache_manager``. When
                provided, sets the absorbed MLA attention geometry (one key-only
                head of latent + RoPE width) and forwards ``pretrained_config``.
            model: Built model, used to resolve KDA speculative options when
                ``kda_draft_records`` or ``kda_mtp_replay`` is ``None``.
        """
        if use_replay_state_update:
            raise ValueError("KDA replay and Mamba2 replay are mutually exclusive")
        if model_config is not None:
            from tensorrt_llm._torch.pyexecutor.config_utils import unwrap_kimi_text_config

            text_config = unwrap_kimi_text_config(model_config.pretrained_config)
            # The MLA layers keep the absorbed latent cache: one head of the latent and RoPE widths.
            pool_args["kv_cache_type"] = CacheTypeCpp.SELFKONLY
            pool_args["num_kv_heads"] = 1
            pool_args["head_dim"] = text_config.kv_lora_rank + text_config.qk_rope_head_dim
            # The manager reads the MLA geometry and the per-layer KV dtype policy from the model
            # config when it composes the FP4 MLA cache layout.
            pool_args.setdefault("pretrained_config", model_config.pretrained_config)
        kda_draft_records, kda_mtp_replay = resolve_kda_spec_options(
            pool_args.get("spec_config"),
            model,
            kda_draft_records=kda_draft_records,
            kda_mtp_replay=kda_mtp_replay,
        )
        self._draft_layer_specs = tuple(layer_specs or ())
        self._mamba_ssm_stochastic_rounding = pool_args.pop("mamba_ssm_stochastic_rounding", False)
        self.kda_context_only = _is_disagg_context_server(pool_args.get("is_disagg", False))
        self._requested_num_spec = kda_replay_num_spec
        self._requested_draft_records = kda_draft_records
        self._kda_mtp_replay = kda_mtp_replay
        self._kda_2fp4 = kda_2fp4_replay
        self._kda_replay: KDAReplayState | None = None
        self._kda_replay_region: KDAReplayRegion | KDA2Fp4LiveHistory | None = None
        pool_args.setdefault("conv_state_layout", "q_k_v")
        super().__init__(**pool_args)

    @staticmethod
    def _append_draft_layers(
        draft_layer_specs: Sequence[KVCacheLayerSpec],
        mamba_layer_mask: list[bool],
        layer_mask: list[bool] | None,
        num_kv_heads: int | list[int | None],
        *,
        k_only: bool,
    ) -> tuple[list[bool], list[bool] | None, int | list[int | None]]:
        """Masks and KV heads with a standalone drafter's layers appended.

        The masks describe this manager's recurrent and target attention
        layers; the drafter's layers follow them in global layer id order and
        keep the storage of their specs.
        """
        if not draft_layer_specs:
            return mamba_layer_mask, layer_mask, num_kv_heads
        num_target_layers = len(mamba_layer_mask)
        expected_ids = list(range(num_target_layers, num_target_layers + len(draft_layer_specs)))
        if [layer.global_layer_id for layer in draft_layer_specs] != expected_ids:
            raise ValueError(
                "KimiK3HybridCacheManager layer_specs must be the drafter's layers "
                f"{expected_ids} after the target layers"
            )
        for layer in draft_layer_specs:
            if layer.owner is not KVCacheLayerOwner.DRAFT:
                raise ValueError(
                    "KimiK3HybridCacheManager describes its target layers itself; "
                    f"layer_specs may add only draft-owned layers (layer {layer.global_layer_id})"
                )
            if layer.kv_factor != (1 if k_only else 2):
                raise ValueError(
                    f"draft layer {layer.global_layer_id} has kv_factor {layer.kv_factor}, "
                    "unlike the target cache type"
                )
        if layer_mask is None:
            layer_mask = [False] * num_target_layers
        if isinstance(num_kv_heads, int):
            num_kv_heads = [num_kv_heads] * num_target_layers
        num_draft = len(draft_layer_specs)
        return (
            list(mamba_layer_mask) + [False] * num_draft,
            list(layer_mask) + [True] * num_draft,
            # Placeholders: the base manager takes the rank-local heads from the specs.
            list(num_kv_heads) + [layer.num_kv_heads for layer in draft_layer_specs],
        )

    @override
    def _append_layers(
        self,
        mamba_layer_mask: list[bool],
        layer_mask: list[bool] | None,
        num_kv_heads: int | list[int | None],
        *,
        k_only: bool,
    ) -> tuple[list[bool], list[bool] | None, int | list[int | None]]:
        return self._append_draft_layers(
            self._draft_layer_specs, mamba_layer_mask, layer_mask, num_kv_heads, k_only=k_only
        )

    @override
    def _bind_appended_layers(self) -> None:
        local_ids = {layer_idx: offset for offset, layer_idx in enumerate(self.pp_layers)}
        self._appended_draft_layer_specs = {
            local_ids[layer.global_layer_id]: layer
            for layer in self._draft_layer_specs
            if layer.global_layer_id in local_ids
        }

    @override
    def _configure_attention_cache_layout(
        self,
        kv_cache_config: KvCacheConfig,
        kv_cache_type: CacheTypeCpp,
        *,
        dtype: DataType,
        tokens_per_block: int,
        head_dim: int,
        spec_config: object | None,
        mapping: Mapping,
        **kwargs,
    ) -> KvCacheConfig:
        pretrained_config = kwargs.get("pretrained_config")
        if not _uses_fp4_mla_cache_layout(dtype, kv_cache_type, pretrained_config):
            return kv_cache_config
        # NVFP4 MLA latent cache: compose the FP4 MLA V2 layout (K, K scales,
        # V scales, BF16 HP ring) with the recurrent-state lifecycle. The
        # policy attaches the layout as fp4_mla_layout, which the layout hooks
        # run; the base manager forwards its other attention-layout operations
        # to the policy, and SSM operations stay on this manager.
        from tensorrt_llm._torch.attention.backends.fp4_mla.cache_manager import (
            Fp4MlaV2CacheLayoutPolicy,
        )

        return Fp4MlaV2CacheLayoutPolicy.configure_manager(
            self,
            kv_cache_config,
            kv_cache_type,
            dtype=dtype,
            tokens_per_block=tokens_per_block,
            head_dim=head_dim,
            pretrained_config=pretrained_config,
            spec_config=spec_config,
            is_disagg=kwargs.get("is_disagg", False),
            mapping=mapping,
        )

    @classmethod
    @override
    def get_cache_size_per_token(cls, model_config, mapping: Mapping, **kwargs):
        # Appended draft layers grow with every token like the target's pages.
        draft_layer_specs = kwargs.pop("layer_specs", None) or ()
        kwargs.pop("shared_draft_block_width", None)
        draft_slope = sum(layer.bytes_per_token() for layer in draft_layer_specs)
        # Appended draft layers reserve the next block in both the target and
        # draft layers. Otherwise the caller supplies the per-request scratch size.
        spec_config = kwargs.get("spec_config")
        draft_scratch_tokens = kwargs.pop("draft_scratch_tokens", 0)
        if draft_layer_specs and spec_config is not None:
            draft_scratch_tokens = spec_config.max_draft_len + 1
        if not cls._replay_shares_state_slot:
            kwargs["checkpoint_provider"] = (
                cls._packed_checkpoint_regions
                if kwargs["kv_cache_config"].mamba_state_config.kda_2fp4_replay
                else cls._checkpoint_regions
            )
        slope, intercept = super().get_cache_size_per_token(
            model_config, mapping, draft_scratch_tokens=draft_scratch_tokens, **kwargs
        )
        intercept += kwargs["max_batch_size"] * draft_scratch_tokens * draft_slope
        return slope + draft_slope, intercept

    @classmethod
    @override
    def _estimate_attention_cache_cost(
        cls,
        model_config,
        mapping: Mapping,
        *,
        max_batch_size: int,
        tokens_per_block: int,
        **kwargs,
    ) -> tuple[int | None, int, int]:
        # Estimator callers may pass a bare config stand-in; only an FP4 MLA
        # model (which always carries a pretrained_config) takes this branch.
        config = getattr(model_config, "pretrained_config", None)
        quant_config = getattr(model_config, "quant_config", None)
        if not (
            getattr(config, "kv_lora_rank", None) is not None
            and getattr(config, "qk_rope_head_dim", None) is not None
            and quant_config is not None
            and quant_config.quant_mode.has_fp4_kv_cache()
        ):
            return super()._estimate_attention_cache_cost(
                model_config,
                mapping,
                max_batch_size=max_batch_size,
                tokens_per_block=tokens_per_block,
                **kwargs,
            )
        # FP4 MLA pages carry K scales and V scales, and every resident
        # sequence pins one BF16 HP ring page per FP4 MLA layer.
        from tensorrt_llm._torch.attention.backends.fp4_mla.cache_manager import (
            Fp4MlaKVCacheManagerV2,
        )

        spec_config = kwargs.get("spec_config")
        gen_preemption_headroom = int(kwargs.get("gen_preemption_headroom", 0))
        _, _, local_attention_layers = _get_local_mamba_cache_layout(
            model_config,
            mapping,
            spec_config=spec_config,
            is_draft=kwargs.get("is_draft", False),
            use_separate_draft_kv_cache=kwargs.get("use_separate_draft_kv_cache", False),
        )
        attention_slope, attention_intercept = Fp4MlaKVCacheManagerV2.get_cache_size_per_token(
            model_config,
            mapping,
            num_layers=local_attention_layers,
            tokens_per_block=tokens_per_block,
            max_batch_size=max_batch_size,
            spec_config=spec_config,
            is_disagg=kwargs.get("is_disagg", False),
            gen_preemption_headroom=gen_preemption_headroom,
        )
        attention_page_bytes = 0
        # GEN slot preemption pauses residents in place, so the headroom keeps HP rings too.
        max_resident_sequences = max_batch_size * mapping.pp_size + gen_preemption_headroom
        if max_resident_sequences > 0:
            attention_page_bytes = attention_intercept // max_resident_sequences
        return attention_slope, attention_intercept, attention_page_bytes

    @override
    def _setup_states(self) -> None:
        if RECURRENT_STATE_REGION not in self.region_layout:
            super()._setup_states()
            return
        layer_ids = self.region_layout.region(RECURRENT_STATE_REGION).layer_ids
        self.all_ssm_states = [
            self.get_region_buffer(RECURRENT_STATE_REGION, layer_id, MambaRole.SSM_STATE)
            for layer_id in layer_ids
        ]
        self.all_conv_states = [
            self.get_region_buffer(RECURRENT_STATE_REGION, layer_id, MambaRole.CONV_STATE)
            for layer_id in layer_ids
        ]

    @classmethod
    def _packed_checkpoint_regions(
        cls, geometry: MambaBaseGeometry, offsets: dict[int, int]
    ) -> tuple[Region, ...]:
        """Estimate checkpoints with the same physical plane that the 2FP4 kernels access."""
        logical_shape = geometry.effective_ssm_logical_shape
        plane = _kda_2fp4_ssm_plane(logical_shape[0])
        packed = replace(
            geometry,
            ssm_logical_shape=logical_shape,
            ssm_state_shape=plane.shape,
            ssm_state_dtype=plane.dtype,
        )
        return cls._checkpoint_regions(packed, offsets)

    @staticmethod
    def _checkpoint_regions(
        geometry: MambaBaseGeometry | MambaStateLayout, offsets: dict[int, int]
    ) -> tuple[Region, ...]:
        """Declare the same rank-local checkpoint for estimation and allocation."""
        if not offsets:
            return ()
        return KDARecurrentRegion(tuple(offsets), offsets, geometry).declare_regions()

    @override
    def _region_providers(self) -> Sequence[RegionProvider]:
        """Declare recurrent state before MLA and replay so its ID is stable across worker roles."""
        providers = super()._region_providers()
        if self.fp4_mla_layout is not None:
            providers = (self.fp4_mla_layout, *providers)
        if not self.mamba_pp_layers:
            return providers
        if (
            self._kda_replay is not None
            and self._kda_replay.replay_shares_state_slot != self._replay_shares_state_slot
        ):
            raise ValueError(
                f"{type(self).__name__}._replay_shares_state_slot={self._replay_shares_state_slot} "
                f"conflicts with {type(self._kda_replay).__name__}.replay_shares_state_slot="
                f"{self._kda_replay.replay_shares_state_slot}."
            )
        if not self._replay_shares_state_slot:
            offsets = {layer: self.layer_offsets[layer] for layer in self.mamba_pp_layers}
            providers = (*self._checkpoint_regions(self._state_layout, offsets), *providers)
        return providers

    @override
    def _get_recurrent_buffer_configs(self, global_layer_id: int) -> list[BufferConfig]:
        if RECURRENT_STATE_REGION in self.region_layout:
            return []
        return super()._get_recurrent_buffer_configs(global_layer_id)

    @override
    def _lay_out_regions(self, config: KVCacheManagerConfig) -> KVCacheManagerConfig:
        return self._with_draft_pool_ratio(super()._lay_out_regions(config))

    def _with_draft_pool_ratio(self, config: KVCacheManagerConfig) -> KVCacheManagerConfig:
        """Map Kimi pool weights to native groups, inserting an omitted draft share for token parity."""
        ratio = config.initial_pool_ratio
        remote_levels = [
            (level, tier)
            for level, tier in enumerate(config.cache_tiers)
            if isinstance(tier, RemoteCacheTierConfig) and tier.pool_ratio
        ]
        if ratio is None and not remote_levels:
            return config

        block_bytes: dict[_PoolKey, int] = {}
        full_history: set[_PoolKey] = set()
        draft_keys: set[_PoolKey] = set()
        target_keys: set[_PoolKey] = set()
        # The configured order follows model layers, then the HP tail and replay pools.
        # Native group ids enumerate layer-backed buffers first and regions last.
        primary_regions = {
            entry.layer_id: region.name
            for region in config.regions
            for entry in region.buffers
            if entry.buffer.role in (Role.KEY, MambaRole.SSM_STATE)
        }
        configured_keys: dict[_PoolKey, None] = {}
        draft_layer_ids = {
            self.layer_offsets[spec.global_layer_id]
            for spec in self._draft_layer_specs
            if spec.global_layer_id in self.layer_offsets
        }
        for layer in config.layers:
            if layer.layer_id in primary_regions:
                configured_keys[primary_regions[layer.layer_id]] = None
            for buffer in layer.buffers:
                policy = (
                    buffer.reuse_policy if buffer.reuse_policy is not None else layer.reuse_policy
                )
                if isinstance(layer, SsmLayerConfig):
                    key = ("ssm", policy)
                else:
                    life_cycle = AttnLifeCycle.make(
                        layer.sliding_window_size,
                        layer.num_sink_tokens,
                        config.tokens_per_block,
                        policy,
                    )
                    key = (life_cycle.window_size, life_cycle.num_sink_blocks, policy)
                    if life_cycle.window_size is None or life_cycle.window_size >= self.max_seq_len:
                        full_history.add(key)
                configured_keys[key] = None
                block_bytes[key] = block_bytes.get(key, 0) + buffer.size
                (draft_keys if layer.layer_id in draft_layer_ids else target_keys).add(key)
        for region in config.regions:
            block_bytes[region.name] = sum(entry.buffer.size for entry in region.buffers)

            configured_keys[region.name] = None
            if (
                region.allocation_unit == RegionAllocationUnit.TOKEN_BLOCK
                and region.window_size is None
            ):
                full_history.add(region.name)

        replay = next((r for r in config.regions if r.name == REPLAY_STATE_REGION), None)
        layout = _KimiPoolLayout(
            configured_order=list(configured_keys),
            block_bytes=block_bytes,
            full_history=full_history,
            draft_key=next(iter(draft_keys))
            if len(draft_keys) == 1 and draft_keys.isdisjoint(target_keys)
            else None,
            replay=replay,
            combined_kda=(
                replay is not None
                and RECURRENT_STATE_REGION in block_bytes
                and self._kda_replay is not None
                and self._kda_replay.draft_records
            ),
        )
        hot = layout.resolve(ratio, config, remote=False) if ratio is not None else None
        tiers = list(config.cache_tiers)
        for level, tier in remote_levels:
            resolved = copy(tier)
            resolved.pool_ratio = layout.resolve(tier.pool_ratio, config, remote=True)
            tiers[level] = resolved
        if hot == ratio and not remote_levels:
            return config
        return replace(config, initial_pool_ratio=hot, cache_tiers=tiers)


def get_kimi_state_dtype(
    pretrained_config: Any, requested_dtype: torch.dtype | None, stochastic_rounding: bool
) -> torch.dtype | None:
    """Only the linear-attention variant stores KDA state."""
    from tensorrt_llm._torch.pyexecutor.config_utils import is_kimi_linear

    if not is_kimi_linear(pretrained_config):
        return requested_dtype
    return resolve_kda_state_dtype(pretrained_config, requested_dtype, stochastic_rounding)


def resolve_kda_state_dtype(
    pretrained_config: Any, requested_dtype: torch.dtype | None, stochastic_rounding: bool
) -> torch.dtype:
    """Choose and validate the cache dtype for a model with KDA layers."""
    dtype = requested_dtype or resolve_kimi_ssm_cache_dtype(pretrained_config)
    validate_kimi_state_cache_dtype(dtype, stochastic_rounding)
    return dtype


def resolve_kimi_ssm_cache_dtype(config) -> torch.dtype:
    """Default KDA state to FP32; BF16 requires an explicit cache configuration.

    BF16 prefill, decode and sequential verify stage state through FP32 and
    round the committed state back to BF16. Fused MTP verify reads and writes
    BF16 state directly, rounding the committed state to nearest.
    Checkpoint-declared state dtypes do not override this default.
    """
    from tensorrt_llm._torch.pyexecutor.config_utils import resolve_ssm_cache_dtype

    declared = resolve_ssm_cache_dtype(config)
    if declared is not None and declared != torch.float32:
        logger.info_once(
            "Kimi K3: the checkpoint declares "
            f"mamba_ssm_cache_dtype={declared}; keeping the fp32 "
            "recurrent-state pool (kv_cache_config.mamba_ssm_cache_dtype "
            "opts in to bfloat16).",
            key=f"kimi_k3_kda_ssm_cache_dtype_{declared}",
        )
    return torch.float32


def validate_kimi_state_cache_dtype(
    mamba_ssm_cache_dtype: torch.dtype, mamba_ssm_stochastic_rounding: bool = False
) -> None:
    """Reject cache dtypes and rounding modes unsupported by the KDA kernels."""
    if mamba_ssm_cache_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(
            "Kimi K3 KDA recurrent-state cache supports float32 (default) or "
            f"bfloat16; got mamba_ssm_cache_dtype={mamba_ssm_cache_dtype}."
        )
    if mamba_ssm_stochastic_rounding and mamba_ssm_cache_dtype != torch.float32:
        raise ValueError(
            "Kimi K3 KDA kernels round the committed recurrent state to "
            "nearest; mamba_ssm_stochastic_rounding is not supported with a "
            f"{mamba_ssm_cache_dtype} state cache."
        )


def _resolve_kda_draft_records(kwargs: dict[str, Any]) -> bool:
    """Resolve ``kda_draft_records`` from explicit kwargs or the built model."""
    draft_records = kwargs.get("kda_draft_records")
    if draft_records is not None:
        return bool(draft_records)
    resolved, _ = resolve_kda_spec_options(
        kwargs.get("spec_config"),
        kwargs.get("model"),
        kda_draft_records=None,
        kda_mtp_replay=False,
    )
    return resolved


def resolve_kda_spec_options(
    spec_config: object,
    model: torch.nn.Module | None,
    *,
    kda_draft_records: bool | None = None,
    kda_mtp_replay: bool | None = None,
) -> tuple[bool, bool]:
    """Resolve KDA speculative flags from the built model when not passed explicitly.

    Args:
        spec_config: Speculative decoding config, if any.
        model: The built model, or ``None`` when the manager is created without one.
        kda_draft_records: Explicit override, or ``None`` to read from ``model.model``.
        kda_mtp_replay: Explicit override, or ``None`` to inspect ``model``.
    """
    if kda_draft_records is None:
        backbone = getattr(model, "model", None)
        kda_draft_records = bool(
            spec_config is not None and getattr(backbone, "kda_draft_records", False)
        )
    if kda_mtp_replay is None:
        kda_mtp_replay = bool(
            spec_config is not None and model is not None and uses_kda_mtp_replay(model)
        )
    return kda_draft_records, kda_mtp_replay


def get_kimi_cache_params(config, *, spec_config=None, quant_config=None):
    """KDA uses equal Q/K/V sections and defaults to FP32 state alongside MLA."""
    from tensorrt_llm._torch.pyexecutor.config_utils import (
        build_mamba_kv_cache_params,
        get_kimi_linear_layer_masks,
        unwrap_kimi_text_config,
    )

    linear = unwrap_kimi_text_config(config).linear_attn_config
    attention, recurrent = get_kimi_linear_layer_masks(config)
    params = build_mamba_kv_cache_params(
        config,
        state_size=linear["head_dim"],
        conv_kernel=linear["short_conv_kernel_size"],
        num_heads=linear["num_heads"],
        n_groups=linear["num_heads"],
        head_dim=linear["head_dim"],
        mamba_mask=recurrent,
        target_full_attn_mask=attention,
        spec_config=spec_config,
        quant_config=quant_config,
    )
    return params


__all__ = [
    "KDA_MTP_REPLAY_HISTORY_SIZE",
    "KDAIntermediateLayerCache",
    "KDAIntermediateState",
    "KDAMtpReplayLayerCache",
    "KDAMtpReplayState",
    "KDAReplayHost",
    "KDAReplayLayerCache",
    "KDAReplayState",
    "KDAVerificationLayerCache",
    "KDAVerifyMode",
    "KimiK3HybridCacheManager",
    "allocate_kda_replay_fields",
    "create_kda_replay_state",
    "get_kda_replay_num_spec",
    "get_kimi_cache_params",
    "get_kimi_state_dtype",
    "kda_2fp4_states_bytes_per_layer",
    "kda_mtp_replay_unsupported_reason",
    "resolve_kda_spec_options",
    "resolve_kimi_ssm_cache_dtype",
    "select_kda_replay_state",
    "uses_kda_mtp_replay",
    "validate_kda_replay_sleep",
    "validate_kimi_state_cache_dtype",
]
