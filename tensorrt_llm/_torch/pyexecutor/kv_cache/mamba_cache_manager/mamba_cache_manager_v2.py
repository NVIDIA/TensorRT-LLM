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

import sys
from dataclasses import replace
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterable,
    List,
    Literal,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    cast,
    runtime_checkable,
)

import torch

if sys.version_info[:2] >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

from tensorrt_llm._torch.disaggregation.resource.page import MapperKind, RoleLayout
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.device_copy import CopySite, DeviceCopyBuffer
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    _RESERVED_REQUEST_IDS,
    BlockReusePolicy,
    KVCacheManagerV2,
    PagePriorityCallback,
    Role,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.page_table import ByHead, PageTableSpec, Sectioned
from tensorrt_llm._torch.pyexecutor.kv_cache_stats import KVCacheV2IterationStatsReport
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._torch.pyexecutor.resource_manager import (
    BaseResourceManager,
    CacheTypeCpp,
    DataType,
    get_pp_layers,
)
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor, prefer_pinned
from tensorrt_llm.bindings.executor import KvCacheRetentionConfig
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    BatchDesc,
    BufferConfig,
    DataRole,
    KVCacheDesc,
    LayerId,
    PageIndexMode,
    SsmLayerConfig,
    TokenIdExt,
    _KVCache,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import KVCacheManager as KVCacheManagerPy
from tensorrt_llm.runtime.kv_cache_manager_v2 import KVCacheManagerConfig as KVCacheManagerConfigPy

from .common import (
    MambaAcceptanceBatch,
    MambaHybridCacheManager,
    MambaLayerCache,
    MambaRole,
    MambaState,
    MambaStateLayout,
    _estimate_mamba_hybrid_cache_cost,
    _is_disagg_context_server,
    _mamba_effective_tp_size,
    _mamba_regular_snapshot_interval,
    _mamba_snapshot_rule_counts,
    _num_reserved_dummy_slots,
    _PrefixReuseDiagnostics,
    _resolve_layout_from_base_planes,
    has_non_last_pp_mamba_layers,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams
    from tensorrt_llm.llmapi.llm_args import DecodingBaseConfig
    from tensorrt_llm.sampling_params import SamplingParams

GB = 1 << 30


@runtime_checkable
class _BankedSpeculativeMambaState(Protocol):
    """Recurrent state providing per-microbatch intermediate scratch banks for PP."""

    def select_intermediate_bank(self, bank_id: int) -> None: ...

    def intermediate_indices_for_bank(self, bank_id: int) -> torch.Tensor: ...


def _equal_state_slices(capacity: int, num_states: int) -> List[KVCacheDesc]:
    """One typical request of ``capacity`` tokens holding ``num_states`` recurrent states.

    Each state is modeled as an equal slice of the sequence, so the slices' attention pages
    add up to the request's and each slice adds one recurrent-state slot.
    """
    capacity_per_state, capacity_remainder = divmod(capacity, num_states)
    capacities = [capacity_per_state + int(i < capacity_remainder) for i in range(num_states)]
    return [
        KVCacheDesc(
            capacity=state_capacity,
            history_length=max(0, state_capacity - 1),
        )
        for state_capacity in capacities
    ]


def format_insufficient_mamba_gpu_quota_error(
    gpu_quota: int,
    minimum_live_quota: int,
    max_batch_size: int,
    pp_size: int,
    feasible_max_batch_size: int,
) -> str:
    """Explain a too-small V2 Mamba GPU quota and how to shrink max_batch_size."""
    message = (
        "The V2 Mamba GPU cache quota is too small for live recurrent "
        f"states and attention pages: got {gpu_quota} bytes, need at "
        f"least {minimum_live_quota} bytes. This floor reserves recurrent "
        "state on each pipeline-parallel rank for max_batch_size * pp_size = "
        f"{max_batch_size * pp_size} sequences (max_batch_size={max_batch_size}, "
        f"pp_size={pp_size}), plus GEN preemption headroom and CUDA graph "
        "padding dummy slots."
    )
    if feasible_max_batch_size > 0:
        message += (
            " Reduce max_batch_size in the configuration (a value of "
            f"{feasible_max_batch_size} would fit this quota) or increase "
            "the GPU KV-cache budget."
        )
    else:
        message += (
            " Even max_batch_size=1 does not fit this quota. Increase the "
            "GPU KV-cache budget, for example by raising "
            "kv_cache_config.max_tokens or free GPU memory."
        )
    return message


class MambaHybridCacheManagerV2(KVCacheManagerV2, MambaHybridCacheManager):
    """Hybrid Mamba cache manager backed by KVCacheManagerV2.

    Attention KV pages and Mamba recurrent-state pages are both owned by the
    Python V2 cache manager.  Mamba layers are represented as V2 SSM layers,
    while this wrapper exposes the state tensors and slot indices expected by
    the PyTorch Mamba kernels.
    """

    _supports_additional_snapshot_offsets = True
    # Subclasses whose models capture interior periodic checkpoints in-forward
    # under `per_conversation` (e.g. Kimi K3.1 KdaMidchunkCacheMixin) opt in.
    _supports_periodic_conversation_snapshots = False
    # Families that need to rebuild slot mappings every step can opt out.
    _skips_steady_state_index_upload = True
    # Scheduled request IDs, SSM slots and dummy flags. A forward may reorder or pad the mask.
    _steady_state_index_key: tuple[list[int], list[int], list[bool]] | None = None
    _last_dummy_flags: list[bool] | None = None
    # Recurrent snapshots use their own commit/history endpoints without draft backoff.
    _supports_reuse_match_backoff = False
    # get_layer_masks() returns an all-False mamba mask for a draft pool, so
    # local_num_mamba_layers == 0 and the truncation above cannot apply to it.
    _supports_draft_reuse_match_backoff = True
    # It still applies to the paired target, which the scheduler caps at the
    # draft's claim; the trim can be waived so it cannot leave the snapshot grid.
    _drop_advisory_draft_lookahead = True

    @classmethod
    @override
    def accepts_appended_draft_layers(cls) -> bool:
        """Hybrid managers lay out their own target layers; subclasses
        validated with a standalone drafter override this to append its layers
        (see ``_append_layers``)."""
        return False

    describes_own_target_layers = True
    appended_draft_layers_use_target_kv_factor = True

    # The buffer role through which the manager addresses a recurrent layer's
    # state slots: their layer group, page index scale and page count. A
    # subclass whose recurrent layers declare other buffers
    # (`_get_recurrent_buffer_configs`) names one of them; every recurrent
    # layer declares it.
    _state_anchor_role: DataRole = MambaRole.SSM_STATE

    # Mixed-precision high layers are appended like any attention layer group.
    _supports_mixed_precision_kv = True
    # KVCacheManagerV2.__init__ sets this per instance; the class default
    # serves instances built without it.
    _has_cp_helix = False
    # Set per instance to the policy that lays out the attention layers when a
    # subclass selects one (see _configure_attention_cache_layout); the
    # manager forwards attention-layout operations to it.
    _attention_cache_layout_policy = None
    # Set per instance once a helix ledger snapshot move has been logged.
    _helix_snapshot_realignment_logged = False
    # Construction and cache configuration

    @override
    def __init__(
        self,
        *,
        mamba_params: MambaKVCacheParams | None = None,
        state_layout: MambaStateLayout | None = None,
        kv_cache_config: KvCacheConfig,
        kv_cache_type: CacheTypeCpp,
        num_kv_heads: int | list[int | None],
        head_dim: int | list[int],
        tokens_per_block: int,
        max_seq_len: int,
        max_batch_size: int,
        mapping: Mapping,
        dtype: DataType = DataType.HALF,
        spec_config: DecodingBaseConfig | None = None,
        mamba_layer_mask: list[bool] | None = None,
        layer_mask: list[bool] | None = None,
        is_estimating_kv_cache: bool = False,
        is_draft: bool = False,
        conv_state_layout: Literal["x_b_c", "q_k_v"] | None = None,
        conv_section_widths: Optional[List[int]] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the hybrid V2 cache manager.

        Args:
            mamba_params: Legacy recurrent geometry parameters. Mutually exclusive with
                ``state_layout``. When ``mamba_layer_mask`` is ``None``, target masks come from
                ``mamba_params`` (with ``layer_mask`` defaulting to
                ``mamba_params.target_full_attention_layer_mask``).
            state_layout: Pre-resolved rank-local recurrent layout from
                :func:`resolve_mamba_state_layout`. Mutually exclusive with ``mamba_params``.
                When ``layer_mask`` is omitted, defaults to ``state_layout.attention_layer_mask``
                if present; otherwise ``layer_mask`` is required.
            conv_state_layout: Convolution channel section order (``"x_b_c"`` or ``"q_k_v"``).
                When ``None``, uses ``state_layout.conv_state_layout`` if set, else ``"x_b_c"``.
            conv_section_widths: Optional explicit global convolution section widths. Each section
                must be positive, divide evenly over the effective TP size, and sum to the global
                convolution width.
        """
        if (state_layout is None) == (mamba_params is None):
            raise ValueError(
                "MambaHybridCacheManagerV2 requires exactly one of 'state_layout' or 'mamba_params'"
            )
        resolved_conv_layout: Literal["x_b_c", "q_k_v"]
        if conv_state_layout is None:
            resolved_conv_layout = (
                state_layout.conv_state_layout
                if state_layout is not None and state_layout.conv_state_layout is not None
                else "x_b_c"
            )
        else:
            resolved_conv_layout = conv_state_layout
        if resolved_conv_layout not in ("x_b_c", "q_k_v"):
            raise ValueError(f"Unsupported convolution state layout: {resolved_conv_layout!r}")
        if "model_type" in kwargs:
            # The V1 managers select the conv-state layout by model_type; this
            # class takes it explicitly. Silently absorbing model_type here
            # means a caller's layout request would be dropped on the floor.
            raise TypeError(
                "MambaHybridCacheManagerV2 does not accept 'model_type' "
                f"(got {kwargs['model_type']!r}); pass "
                "conv_state_layout='x_b_c' or 'q_k_v' instead"
            )
        if kwargs.pop("layer_specs", None):
            # The V2 base would take them for a description of every layer.
            raise ValueError(
                f"{type(self).__name__} describes its layers itself; layer_specs "
                "are accepted only by a manager that appends a drafter's layers"
            )
        if state_layout is not None:
            if state_layout.mapping != mapping:
                raise ValueError(
                    "state_layout.mapping must match mapping passed to MambaHybridCacheManagerV2"
                )
            if _mamba_effective_tp_size(state_layout.mapping) != _mamba_effective_tp_size(mapping):
                raise ValueError(
                    "state_layout.mapping and mapping must have the same mamba effective TP size"
                )
            if state_layout.max_batch_size != max_batch_size:
                raise ValueError(
                    f"state_layout.max_batch_size ({state_layout.max_batch_size}) must match "
                    f"max_batch_size ({max_batch_size})"
                )
            if mamba_layer_mask is not None and tuple(mamba_layer_mask) != state_layout.layer_mask:
                raise ValueError("mamba_layer_mask does not match state_layout.layer_mask")
            resolved_mamba_mask = list(state_layout.layer_mask)
            if layer_mask is not None:
                resolved_layer_mask = list(layer_mask)
            elif state_layout.attention_layer_mask is not None:
                resolved_layer_mask = list(state_layout.attention_layer_mask)
            else:
                raise ValueError(
                    "layer_mask is required when state_layout does not carry attention_layer_mask"
                )
        elif mamba_layer_mask is None:
            resolved_mamba_mask = list(mamba_params.mamba_layer_mask)
            resolved_layer_mask = (
                list(mamba_params.target_full_attention_layer_mask)
                if layer_mask is None
                else list(layer_mask)
            )
        else:
            resolved_mamba_mask = list(mamba_layer_mask)
            resolved_layer_mask = None if layer_mask is None else list(layer_mask)
        resolved_mamba_mask, resolved_layer_mask, num_kv_heads = self._append_layers(
            resolved_mamba_mask,
            resolved_layer_mask,
            num_kv_heads,
            k_only=kv_cache_type == CacheTypeCpp.SELFKONLY,
        )
        total_layers = len(resolved_mamba_mask)
        if resolved_layer_mask is None:
            full_attention_layer_mask = [False] * total_layers
        elif len(resolved_layer_mask) != total_layers:
            raise ValueError(
                f"layer_mask length ({len(resolved_layer_mask)}) must match "
                f"mamba_layer_mask length ({total_layers})"
            )
        else:
            full_attention_layer_mask = list(resolved_layer_mask)

        combined_layer_mask = [
            resolved_mamba_mask[i] or full_attention_layer_mask[i] for i in range(total_layers)
        ]
        num_combined_layers = sum(combined_layer_mask)

        self._mamba_layer_mask = list(resolved_mamba_mask)
        self.spec_config = spec_config
        self._recurrent_evicted_blocks_total = 0
        self._recurrent_onboarded_blocks_total = 0
        self._recurrent_dropped_blocks_total = 0
        self._recurrent_status_logged = False
        # Branch points keyed by request id. prepare_expect_snapshot_points()
        # overwrites the per-request list on every scheduler pass, so the point
        # has to be re-merged from here rather than stored only on the request.
        self._branch_snapshot_points: Dict[int, int] = {}
        # Fork depths a paired draft probe found past this pool's capped claim.
        self._context_fork_hints: Dict[int, int] = {}
        self._snapshot_pruned_tokens_total = 0
        self._page_pruned_tokens_total = 0
        self._branch_snapshots_taken_total = 0
        self._branch_snapshots_skipped_total: Dict[str, int] = {}
        num_reserved_index_slots = kwargs.pop("num_reserved_index_slots", 0)
        layout_reserved_slots = (
            max(0, state_layout.state_index_capacity - state_layout.max_batch_size)
            if state_layout is not None
            else 0
        )
        # Every reserved index slot holds a dummy request, which needs a recurrent
        # state: reserve the largest of this manager's dummies, the layout's
        # pre-resolved reservation, and the caller's explicit count.
        self._num_reserved_dummy_slots = _num_reserved_dummy_slots(
            spec_config,
            max_batch_size,
            mapping,
            max(num_reserved_index_slots, layout_reserved_slots),
        )
        # Only the explicit counts hold at every batch size; the padding dummies
        # the layout capacity also covers are recomputed per batch size.
        self._min_reserved_dummy_slots = max(
            num_reserved_index_slots,
            state_layout.num_reserved_index_slots if state_layout is not None else 0,
        )

        self.pp_layers, _ = get_pp_layers(
            num_combined_layers,
            mapping,
            spec_config=spec_config,
            layer_mask=combined_layer_mask,
        )
        self.mamba_pp_layers = [
            layer_idx for layer_idx in self.pp_layers if resolved_mamba_mask[layer_idx]
        ]
        self.local_num_mamba_layers = len(self.mamba_pp_layers)
        self._bind_appended_layers()

        if self.local_num_mamba_layers == 0:
            logger.info("No local mamba layers for this rank, skipping mamba state views")
        if state_layout is not None:
            if tuple(self.mamba_pp_layers) != state_layout.mamba_pp_layers:
                raise ValueError(
                    f"state_layout.mamba_pp_layers ({state_layout.mamba_pp_layers}) does not "
                    f"match local recurrent layers ({tuple(self.mamba_pp_layers)})"
                )
            if self.local_num_mamba_layers > 0:
                if not state_layout.conv_state_shape or not state_layout.ssm_state_shape:
                    raise ValueError(
                        "state_layout must carry conv_state_shape and ssm_state_shape when "
                        "this rank holds recurrent layers"
                    )
                if kwargs.get("is_disagg", False) and (
                    not state_layout.conv_section_dims
                    or sum(state_layout.conv_section_dims) != state_layout.conv_state_shape[0]
                ):
                    raise ValueError(
                        "Disaggregated Mamba transfer requires each convolution "
                        "state section to be divisible by tp_size"
                    )
                if len(state_layout.conv_section_dims) == 3 and conv_section_widths is None:
                    expected_equal = (
                        state_layout.conv_section_dims[1] == state_layout.conv_section_dims[2]
                        if resolved_conv_layout == "x_b_c"
                        else state_layout.conv_section_dims[0] == state_layout.conv_section_dims[1]
                    )
                    if not expected_equal:
                        raise ValueError(
                            f"state_layout.conv_section_dims {state_layout.conv_section_dims} "
                            f"does not match conv_state_layout={resolved_conv_layout!r}"
                        )
            if (
                state_layout.conv_state_layout is not None
                and state_layout.conv_state_layout != resolved_conv_layout
            ):
                raise ValueError(
                    f"state_layout.conv_state_layout ({state_layout.conv_state_layout!r}) "
                    f"does not match conv_state_layout ({resolved_conv_layout!r})"
                )
            resolved_section_dims = state_layout.conv_section_dims
            if conv_section_widths is not None and self.local_num_mamba_layers > 0:
                tp_size = _mamba_effective_tp_size(mapping)
                global_conv_width = state_layout.conv_state_shape[0] * tp_size
                if sum(conv_section_widths) != global_conv_width or any(
                    width <= 0 or width % tp_size for width in conv_section_widths
                ):
                    raise ValueError(
                        "Convolution sections must cover the global width and divide over TP"
                    )
                expected_sections = tuple(width // tp_size for width in conv_section_widths)
                if resolved_section_dims and resolved_section_dims != expected_sections:
                    raise ValueError(
                        f"state_layout.conv_section_dims ({resolved_section_dims}) does not match "
                        f"conv_section_widths ({conv_section_widths})"
                    )
                resolved_section_dims = expected_sections
            self._state_layout = replace(
                state_layout,
                layer_mask=tuple(self._mamba_layer_mask),
                attention_layer_mask=tuple(full_attention_layer_mask),
                pp_layers=tuple(self.pp_layers),
                mamba_pp_layers=tuple(self.mamba_pp_layers),
                state_index_capacity=(max_batch_size + self._num_reserved_dummy_slots),
                num_reserved_index_slots=self._min_reserved_dummy_slots,
                slot_capacity=None,
                spec_config=spec_config,
                conv_section_dims=resolved_section_dims,
                conv_state_layout=(
                    None if conv_section_widths is not None else resolved_conv_layout
                ),
                is_context_only=(
                    state_layout.is_context_only
                    or _is_disagg_context_server(kwargs.get("is_disagg", False))
                ),
            )
        else:
            from tensorrt_llm._torch.recurrent_state_spec import _mamba_base_planes

            if conv_section_widths is not None:
                tp_size = _mamba_effective_tp_size(mapping)
                if self.local_num_mamba_layers > 0 and (
                    not conv_section_widths
                    or any(width <= 0 or width % tp_size for width in conv_section_widths)
                ):
                    raise ValueError(
                        "Convolution sections must cover the global width and divide over TP"
                    )
                conv_sections: Literal["x_b_c", "q_k_v"] | tuple[int, ...] = tuple(
                    conv_section_widths
                )
            else:
                conv_sections = resolved_conv_layout
            conv_plane, ssm_plane = _mamba_base_planes(mamba_params, conv_sections)
            self._state_layout = _resolve_layout_from_base_planes(
                conv_plane,
                ssm_plane,
                mapping,
                mamba_layer_mask=resolved_mamba_mask,
                full_attention_layer_mask=full_attention_layer_mask,
                max_batch_size=max_batch_size,
                spec_config=spec_config,
                num_reserved_index_slots=num_reserved_index_slots,
                conv_state_layout=(
                    None if conv_section_widths is not None else resolved_conv_layout
                ),
                is_disagg=kwargs.get("is_disagg", False),
                pp_layers=self.pp_layers,
                mamba_pp_layers=self.mamba_pp_layers,
            )

        self.conv_state_dtype = self._state_layout.conv_state_dtype
        self.ssm_state_dtype = self._state_layout.ssm_state_dtype
        self.ssm_state_encoding = self._state_layout.ssm_state_encoding
        if self.local_num_mamba_layers > 0:
            if self.ssm_state_dtype == torch.int8 and self.ssm_state_encoding is None:
                raise ValueError("An int8 SSM pool requires a target-declared state encoding")
            if self.ssm_state_encoding is not None and (
                spec_config is not None
                or kwargs.get("is_disagg", False)
                or resolved_conv_layout != "q_k_v"
            ):
                raise NotImplementedError(
                    "Encoded SSM state storage (e.g. mamba_ssm_cache_dtype=int8) supports only "
                    "Gated-DeltaNet models without speculative decoding or disaggregated serving"
                )
        self._n_groups_per_rank = self._state_layout.n_groups_per_rank
        self._global_n_groups = (
            self._state_layout.global_n_groups
            if self._state_layout.global_n_groups is not None
            else self._n_groups_per_rank * _mamba_effective_tp_size(mapping)
        )
        self.conv_state_shape = list(self._state_layout.conv_state_shape)
        self.ssm_state_shape = list(self._state_layout.ssm_state_shape)
        self.conv_section_dims = list(self._state_layout.conv_section_dims)
        self.ssm_bytes = self._state_layout.ssm_bytes
        self.conv_bytes = self._state_layout.conv_bytes
        self._speculative_state: MambaState | None = self._initialize_spec_state()
        if isinstance(num_kv_heads, int):
            per_layer_kv_heads = [num_kv_heads] * total_layers
        else:
            if len(num_kv_heads) != total_layers:
                raise ValueError(
                    f"num_kv_heads list length ({len(num_kv_heads)}) does not "
                    f"match total layers ({total_layers})"
                )
            per_layer_kv_heads = list(num_kv_heads)
        for i, is_mamba in enumerate(resolved_mamba_mask):
            if is_mamba:
                per_layer_kv_heads[i] = 0

        kv_cache_config = kv_cache_config.model_copy(deep=True)
        if any(resolved_mamba_mask) and kv_cache_config.enable_block_reuse:
            block_reuse_config = kv_cache_config.block_reuse_config
            block_reuse_policy = BlockReusePolicy(block_reuse_config.policy)
            if block_reuse_policy == BlockReusePolicy.ALL_REUSABLE:
                # SSM reuse is valid only at explicit snapshot boundaries.
                kv_cache_config.block_reuse_config = block_reuse_config.model_copy(
                    update={"policy": str(BlockReusePolicy.PER_REQUEST)}
                )
            elif (
                block_reuse_policy == BlockReusePolicy.PER_CONVERSATION
                and kv_cache_config.mamba_state_config.periodic_snapshot_interval != 0
                and not self._supports_periodic_conversation_snapshots
            ):
                interval = kv_cache_config.mamba_state_config.periodic_snapshot_interval
                logger.warning(
                    f"'kv_cache_config.mamba_state_config.periodic_snapshot_interval={interval}' "
                    "is ignored because "
                    "'kv_cache_config.block_reuse_config.policy=per_conversation' disables "
                    "periodic Mamba snapshots; setting it to 0."
                )
                kv_cache_config.mamba_state_config = kv_cache_config.mamba_state_config.model_copy(
                    update={"periodic_snapshot_interval": 0}
                )
        self._attention_cache_layout_policy = None
        kv_cache_config = self._configure_attention_cache_layout(
            kv_cache_config,
            kv_cache_type,
            dtype=dtype,
            tokens_per_block=tokens_per_block,
            head_dim=head_dim,
            spec_config=spec_config,
            mapping=mapping,
            **kwargs,
        )
        self.kv_cache_config = kv_cache_config

        super().__init__(
            kv_cache_config,
            kv_cache_type,
            num_layers=num_combined_layers,
            num_kv_heads=per_layer_kv_heads,
            head_dim=head_dim,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            mapping=mapping,
            dtype=dtype,
            spec_config=spec_config,
            layer_mask=combined_layer_mask,
            is_draft=is_draft,
            is_estimating_kv_cache=is_estimating_kv_cache,
            num_reserved_index_slots=self._num_reserved_dummy_slots,
            **kwargs,
        )
        if self._attention_cache_layout_policy is not None:
            self._attention_cache_layout_policy.finalize_manager(self)

        self._setup_state_pool()

    def _append_layers(
        self,
        mamba_layer_mask: list[bool],
        layer_mask: list[bool] | None,
        num_kv_heads: int | list[int | None],
        *,
        k_only: bool,
    ) -> tuple[list[bool], list[bool] | None, int | list[int | None]]:
        """Masks and KV heads of every layer this manager keeps.

        The arguments describe the model's recurrent and attention layers. A
        subclass that keeps further attention layers after them returns the
        descriptions with those layers appended and binds their storage in
        ``_bind_appended_layers``; the default appends none.

        Args:
            mamba_layer_mask: Per model layer, whether it is a recurrent layer.
            layer_mask: Per model layer, whether it is an attention layer of
                this manager; ``None`` for none.
            num_kv_heads: The KV heads of every layer, or of each layer.
            k_only: Whether the attention cache keeps keys only (SELFKONLY).
        """
        return mamba_layer_mask, layer_mask, num_kv_heads

    def _bind_appended_layers(self) -> None:
        """Bind the layers ``_append_layers`` appended to their local layer ids.

        Runs once ``pp_layers`` is final, before the V2 manager is built.
        """

    def _configure_attention_cache_layout(
        self,
        kv_cache_config: KvCacheConfig,
        kv_cache_type: CacheTypeCpp,
        *,
        dtype: DataType,
        tokens_per_block: int,
        head_dim: int,
        spec_config: Optional["DecodingBaseConfig"],
        mapping: Mapping,
        **kwargs,
    ) -> KvCacheConfig:
        """Select the layout of the attention layers before the V2 manager is built.

        A subclass whose attention layers use a layout of their own installs
        its policy as ``_attention_cache_layout_policy`` and returns the cache
        configuration the layout needs; attention-layout operations are then
        forwarded to the policy, which ``finalize_manager`` completes once the
        pools exist. The default keeps the V2 manager's layout.

        Args:
            kv_cache_config: The manager's copy of the cache configuration.
            kv_cache_type: The attention cache type.
            dtype: The attention cache data type.
            tokens_per_block: Tokens per cache block.
            head_dim: The attention head dimension.
            spec_config: The speculative decoding configuration, if any.
            mapping: The parallel mapping.
            **kwargs: The other keyword arguments of the constructor
                (``pretrained_config``, ``is_disagg``, ...).
        """
        return kv_cache_config

    @override
    def _disagg_transfer_overwrites_whole_cached_prefix(self) -> bool:
        # A transferred recurrent state summarizes and overwrites the whole prefix.
        return (
            self.local_num_mamba_layers > 0
            or super()._disagg_transfer_overwrites_whole_cached_prefix()
        )

    def _initialize_spec_state(self) -> MambaState | None:
        """Return validated model-owned state before constructing the pool."""
        if self.spec_config is not None:
            raise NotImplementedError(
                "Speculative decoding requires a model-specific Mamba cache manager"
            )
        return None

    @classmethod
    @override
    def get_cache_size_per_token(
        cls,
        model_config: ModelConfig,
        mapping: Mapping,
        *,
        max_batch_size: int,
        kv_cache_config: KvCacheConfig,
        num_layers: int | None = None,
        tokens_per_block: int = 32,
        max_seq_len: int | None = None,
        draft_scratch_tokens: int = 0,
        **kwargs: Any,
    ) -> tuple[int, int]:
        """Return the (bytes per token, fixed bytes) estimate of a manager not yet built.

        ``draft_scratch_tokens`` is the capacity each request holds beyond its
        history for a drafter whose layers a subclass appends; the attention
        layers are charged for it here, and the subclass charges its draft layers.
        """
        spec_config = kwargs.get("spec_config")
        num_reserved_dummy_slots = _num_reserved_dummy_slots(spec_config, max_batch_size, mapping)
        attention_slope_override, attention_intercept, attention_page_bytes_override = (
            cls._estimate_attention_cache_cost(
                model_config,
                mapping,
                max_batch_size=max_batch_size,
                tokens_per_block=tokens_per_block,
                **kwargs,
            )
        )
        slope, intercept = _estimate_mamba_hybrid_cache_cost(
            model_config,
            mapping,
            max_batch_size=max_batch_size,
            kv_cache_config=kv_cache_config,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            num_reserved_dummy_slots=num_reserved_dummy_slots,
            extra_state_bytes_per_rank=cls._extra_state_bytes_per_rank(
                model_config, mapping, **kwargs
            ),
            include_explicit_snapshots=True,
            cap_partial_attention_snapshots=True,
            attention_slope_override=attention_slope_override,
            attention_page_bytes_override=attention_page_bytes_override,
            draft_scratch_tokens=draft_scratch_tokens,
            **kwargs,
        )
        fixed_region_bytes = cls._estimate_fixed_region_bytes(
            model_config,
            mapping,
            max_batch_size=max_batch_size,
            kv_cache_config=kv_cache_config,
            **kwargs,
        )
        return slope, intercept + attention_intercept + fixed_region_bytes

    @classmethod
    def _estimate_attention_cache_cost(
        cls,
        model_config,
        mapping: Mapping,
        *,
        max_batch_size: int,
        tokens_per_block: int,
        **kwargs,
    ) -> Tuple[Optional[int], int, int]:
        """Attention cost of a manager not yet built, for a layout of its own.

        The counterpart of ``_configure_attention_cache_layout`` for the cost
        estimate of a subclass whose attention layers use a layout of their
        own; the default leaves the attention layers to the generic estimate.

        Returns:
            The attention bytes per token, or ``None`` for the generic
            estimate; the fixed bytes the layout pins for the resident
            sequences; and the bytes of per-sequence attention state that a
            retained partial page also pins.
        """
        return None, 0, 0

    @classmethod
    @override
    def _get_per_request_layer_tokens(cls, *args, layer_specs=None, **kwargs):
        # A hybrid manager describes its recurrent and target layers itself, so
        # ``layer_specs`` lists at most layers appended after them; those keep
        # the base estimate (None for hybrids).
        return super()._get_per_request_layer_tokens(*args, layer_specs=None, **kwargs)

    @classmethod
    def _extra_state_bytes_per_rank(cls, model_config, mapping: Mapping, **kwargs) -> int:
        return 0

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
        """Estimated ``_fixed_region_quota()`` of a manager not yet built.

        A model manager whose providers declare fixed-size regions returns the
        bytes those regions will take; the cost estimate adds them to its fixed
        cost as they are, like the quota does.
        """
        return 0

    def _recurrent_role_geometry(self) -> tuple[tuple[int, ...], int]:
        """Return ``(conv_section_bytes, ssm_bytes_per_head)`` for this rank's recurrent layers."""
        d_conv_m1 = int(self.conv_state_shape[1])
        _, head_dim, d_state = self.ssm_state_shape
        section_bytes = tuple(
            int(dim) * d_conv_m1 * self.conv_state_dtype.itemsize for dim in self.conv_section_dims
        )
        bytes_per_head = int(head_dim) * int(d_state) * self.ssm_state_dtype.itemsize
        return section_bytes, bytes_per_head

    @override
    def page_table_spec(self) -> PageTableSpec:
        """Lay out the recurrent roles as well.

        Convolution state is sectioned: its flat per-layer buffer is a
        concatenation of sections (Mamba2 ``[x | B | C]``, GDN ``[Q | K | V]``)
        each split by byte over the ranks recurrent state splits over. SSM
        state is split by head. Both name their element types, which their
        dtypes configure apart from the KV cache's. An attention layout policy adds its own roles and layer names.
        """
        spec = super().page_table_spec()
        if self.local_num_mamba_layers > 0:
            section_bytes, bytes_per_head = self._recurrent_role_geometry()
            spec = replace(
                spec,
                role_layouts={
                    **spec.role_layouts,
                    MambaRole.CONV_STATE: Sectioned(
                        section_bytes,
                        dtype=self.conv_state_dtype,
                    ),
                    MambaRole.SSM_STATE: ByHead(
                        head_bytes=bytes_per_head,
                        dtype=self.ssm_state_dtype,
                    ),
                },
            )
        layout_policy = self._attention_cache_layout_policy
        if layout_policy is not None:
            spec = layout_policy.extend_page_table_spec(
                self, spec, recurrent=self.is_local_recurrent_layer
            )
        return spec

    @override
    def get_disagg_role_mapper_kinds(self) -> dict[DataRole, MapperKind]:
        """Convolution sections shard independently; SSM state shards by head.

        With an attention cache layout policy, the attention roles take the
        policy's explicit kinds. They are declared per role rather than
        through the ``Role.ALL`` fallback, which SSM state still needs for
        INDEXED.
        """
        kinds = {
            **super().get_disagg_role_mapper_kinds(),
            MambaRole.CONV_STATE: MapperKind.SECTIONED,
        }
        layout_policy = self._attention_cache_layout_policy
        if layout_policy is not None:
            kinds.update(layout_policy.DISAGG_ROLE_MAPPER_KINDS)
        return kinds

    def get_disagg_global_layer_ids(self, layer_group_id: int) -> List[int]:
        """Transfer IDs of a layer group's layers.

        Without an attention cache layout policy every layer uses its global
        model layer. With one, the attention layers use the policy's IDs,
        which give model layer ``L`` the IDs ``2 * L`` and ``2 * L + 1``, and
        recurrent layers use ``2 * L`` so that the IDs stay collision-free
        across all of the manager's layers and identical under any pipeline
        split.
        """
        layout_policy = self._attention_cache_layout_policy
        result = []
        # A recurrent layer split by buffer reuse policies is listed once per group.
        layer_ids = dict.fromkeys(
            int(buffer.layer_id) for buffer in self.impl.buffer_grouping[layer_group_id]
        )
        for internal_layer in layer_ids:
            if layout_policy is None:
                global_layer_id = int(self.pp_layers[internal_layer])
            elif self.is_local_recurrent_layer(internal_layer):
                global_layer_id = 2 * int(self.pp_layers[internal_layer])
            else:
                global_layer_id = layout_policy.disagg_global_layer_id(self, internal_layer)
                if global_layer_id is None:
                    raise ValueError(f"Unknown hybrid attention layout layer {internal_layer}.")
            result.append(global_layer_id)
        return result

    @override
    def get_disagg_ignored_roles(self) -> frozenset[DataRole]:
        """Exclude buffers rebuilt by the receiving worker."""
        roles = super().get_disagg_ignored_roles()
        layout_policy = self._attention_cache_layout_policy
        if layout_policy is not None:
            roles |= frozenset(layout_policy.DISAGG_IGNORED_ROLES)
        return roles

    @override
    def get_disagg_role_layouts(self) -> dict[DataRole, RoleLayout]:
        """Describe per-layer recurrent geometry for resharding across TP.

        With an attention cache layout policy, the policy's role geometry
        joins them.
        """
        layouts = super().get_disagg_role_layouts()
        layout_policy = self._attention_cache_layout_policy
        if layout_policy is not None:
            layouts.update(layout_policy.disagg_role_layouts(self))
        if self.local_num_mamba_layers == 0:
            return layouts
        section_bytes, bytes_per_head = self._recurrent_role_geometry()
        layouts.update(
            {
                MambaRole.CONV_STATE: RoleLayout(section_bytes=section_bytes),
                MambaRole.SSM_STATE: RoleLayout(bytes_per_head=bytes_per_head),
            }
        )
        return layouts

    def _extra_scratch_bytes_per_slot(self) -> int:
        return 0

    @override
    def _get_external_cache_bytes(self, cache: KVCacheManagerPy) -> int:
        bytes_per_slot = self._extra_scratch_bytes_per_slot()
        if not bytes_per_slot or not self.mamba_pp_layers:
            return 0
        layer_id = LayerId(self.layer_offsets[self.mamba_pp_layers[0]])
        return self._num_slots(cache, layer_id, self._state_anchor_role) * bytes_per_slot

    @staticmethod
    def _num_slots(cache: KVCacheManagerPy, layer_id: LayerId, role: DataRole) -> int:
        """The state slots of a recurrent buffer of one layer."""
        return MambaHybridCacheManagerV2._slots_of(
            cache.get_page_index_upper_bound(layer_id, role),
            cache.get_page_index_scale(layer_id, role),
        )

    @staticmethod
    def _slots_of(num_pages: int, page_index_scale: int) -> int:
        """The state slots that `num_pages` pages of a recurrent buffer hold.

        Same-size buffers of a layer share each slot, one page per buffer, so the buffer at
        offset j of the slot has `scale * N - j` pages for N slots: round up.
        """
        return -(-num_pages // page_index_scale)

    def _get_recurrent_buffer_configs(self, global_layer_id: int) -> list[BufferConfig]:
        """Declare all buffers sharing one recurrent layer's slot lifecycle."""
        return [
            BufferConfig(role=MambaRole.SSM_STATE, size=self.ssm_bytes),
            BufferConfig(role=MambaRole.CONV_STATE, size=self.conv_bytes),
        ]

    @override
    def is_local_recurrent_layer(self, local_layer_idx: int) -> bool:
        if local_layer_idx >= len(self.pp_layers):
            # Virtual layers past the model's own (those of an attention layout
            # policy and the mixed-precision high layers) are attention layers.
            return False
        return self._mamba_layer_mask[self.pp_layers[local_layer_idx]]

    @override
    def _get_pool_roles(self, pool_id: int) -> Tuple[DataRole, Optional[DataRole]]:
        buffers = self.impl.buffer_grouping[pool_id]
        layer_id = int(buffers[0].layer_id)
        if layer_id >= self.num_local_layers:
            layout_policy = self._attention_cache_layout_policy
            if layout_policy is not None:
                roles = layout_policy.virtual_layer_pool_roles(self, layer_id)
                if roles is not None:
                    return roles
            if layer_id in self.mixed_precision_high_layers.values():
                return super()._get_pool_roles(pool_id)
            raise ValueError(f"Unknown hybrid V2 virtual layer {layer_id}.")
        if not self.is_local_recurrent_layer(layer_id):
            return super()._get_pool_roles(pool_id)
        roles = [buffer.role for buffer in buffers]
        # A recurrent layer can span several groups when its buffers use
        # different reuse policies. A group without the anchor role is
        # described by one of its own roles.
        anchor = self._state_anchor_role
        return (anchor if anchor in roles else roles[0]), None

    @override
    def _get_layer_execution_group(self, layer_id: int) -> int:
        if self.is_local_recurrent_layer(int(layer_id)):
            return int(self.impl.get_buffer_group_id(LayerId(layer_id), self._state_anchor_role))
        return super()._get_layer_execution_group(layer_id)

    @property
    @override
    def recurrent_sequence_capacity(self) -> int:
        return self._max_resident_sequences()

    def _max_resident_sequences(self) -> int:
        # Plus the requests paused in place by GEN slot preemption.
        return self.max_batch_size * self.mapping.pp_size + self.gen_preemption_headroom

    def _mamba_state_bytes_per_slot(self) -> int:
        """Return persistent bytes per recurrent-state slot allocated by the native pools."""
        return sum(
            buffer.size
            for layer_id in self.mamba_pp_layers
            for buffer in self._get_recurrent_buffer_configs(layer_id)
        )

    def _num_ssm_snapshots_for_capacity(
        self,
        capacity: int,
        kv_cache_config: KvCacheConfig,
    ) -> int:
        if capacity <= 0 or not kv_cache_config.enable_block_reuse:
            return 0

        fixed_rules, _ = _mamba_snapshot_rule_counts(
            kv_cache_config, self.max_seq_len, self.tokens_per_block
        )
        interval = _mamba_regular_snapshot_interval(kv_cache_config, self.max_seq_len)
        regular_snapshots = capacity // interval if interval is not None else 0
        return self._max_resident_sequences() * fixed_rules + regular_snapshots

    def _num_ssm_states_per_typical_request(
        self,
        capacity: int,
        kv_cache_config: KvCacheConfig,
    ) -> int:
        """Estimate live state plus retained snapshots for the pool ratio.

        Periodic and from-start snapshot placement treats capacity (avg_seq_len, or its
        fallback) as prompt length. Each unique from-end offset below max_seq_len adds a
        snapshot independently of that estimate, since its actual position depends on the
        request's prompt length.

        Because avg_seq_len includes output tokens, periodic retention is an upper-bound
        estimate for decode-heavy workloads. Longer prompts can still exceed this estimate.

        Data-dependent divergence points are not modeled, only the branch prompt-end fallback.

        Args:
            capacity: Estimated total sequence length of one typical request, in tokens (prompt plus
                output). Serves as the estimated prompt length for snapshot placement.
            kv_cache_config: Cache configuration controlling block reuse and Mamba snapshot
                placement.
        """
        if not kv_cache_config.enable_block_reuse:
            return 1

        state_config = kv_cache_config.mamba_state_config
        # From-start positions are fixed, so model only those within the typical
        # length and deduplicate them against each other and periodic boundaries.
        fixed_points = {
            offset
            for offset in state_config.additional_snapshot_offsets_from_start
            if offset <= capacity
        }
        interval = _mamba_regular_snapshot_interval(kv_cache_config, capacity)
        if interval is None:
            num_snapshots = len(fixed_points)
        else:
            # Runtime includes the endpoint when it is a periodic boundary and deduplicates
            # coincident from-start / periodic points, whose alignment is length-independent.
            num_snapshots = capacity // interval + sum(
                point % interval != 0 for point in fixed_points
            )
        # From-end positions depend on the actual prompt length. Do not assume
        # they coincide with from-start or periodic points at the estimated length.
        # Include offsets beyond capacity when longer prompts can reach them.
        # Offsets at or above max_seq_len cannot produce a positive position.
        # Repeated identical offsets always coincide, so count each offset only once.
        num_snapshots += len(
            {
                offset
                for offset in state_config.additional_snapshot_offsets_from_end
                if offset < self.max_seq_len
            }
        )
        if kv_cache_config.block_reuse_config.enable_branch_snapshot and num_snapshots == 0:
            num_snapshots = 1
        return 1 + num_snapshots

    def _typical_request_descs(
        self,
        capacity: int,
        kv_cache_config: KvCacheConfig,
    ) -> List[KVCacheDesc]:
        """Model desired retention, independently of minimum live capacity.

        Each retained state is modeled as an equal slice of the sequence.
        """
        num_states = self._num_ssm_states_per_typical_request(capacity, kv_cache_config)
        return _equal_state_slices(capacity, num_states)

    def _cold_typical_step(
        self, kv_cache_config: KvCacheConfig, num_cache_tiers: int
    ) -> Optional[BatchDesc]:
        """Typical step for the cold tiers' pool split, or None to keep the GPU tier's split.

        One typical request with ``cold_tier_states_per_request`` states, instead of the GPU
        split's live state plus every retained snapshot: a released conversation mostly comes
        back through its latest endpoint, so the rest of the cold quota goes to attention pages.
        An explicit ``pool_ratio`` wins: the cold tiers keep its slot-count ratios.
        """
        if num_cache_tiers < 2:
            return None
        num_states = kv_cache_config.mamba_state_config.cold_tier_states_per_request
        if num_states is None or not kv_cache_config.enable_block_reuse:
            return None
        if kv_cache_config.pool_ratio is not None:
            logger.info(
                "[MambaHybridCacheManagerV2] kv_cache_config.pool_ratio is set, so the cold "
                "cache tiers keep its slot-count ratios and cold_tier_states_per_request is unused"
            )
            return None
        capacity = self._get_typical_request_capacity(kv_cache_config)
        logger.info(
            f"[MambaHybridCacheManagerV2] cold cache tiers sized for {num_states} recurrent "
            f"state(s) per {capacity}-token typical request"
        )
        return BatchDesc(_equal_state_slices(capacity, num_states))

    def _get_typical_request_capacity(
        self,
        kv_cache_config: KvCacheConfig,
    ) -> int:
        if kv_cache_config.avg_seq_len is not None:
            return kv_cache_config.avg_seq_len

        fallback_capacity = max(1, self.max_seq_len // 2)
        logger.warning(
            "'kv_cache_config.avg_seq_len' is not set for a hybrid Mamba "
            "model using KV cache manager V2. Falling back to "
            f"max_seq_len / 2={fallback_capacity} for cache-pool sizing. Set "
            "'kv_cache_config.avg_seq_len' in the YAML configuration to the "
            "workload's average total sequence length for KV/SSM pool sizing. "
            "This fallback also estimates snapshot retention using "
            "the total sequence length as a prompt-length upper bound."
        )
        return fallback_capacity

    @override
    def _get_quota_from_max_tokens(self, max_tokens: int) -> int:
        attention_quota = super()._get_quota_from_max_tokens(max_tokens)
        num_request_lineages = self._max_resident_sequences()
        snapshot_slots = self._num_ssm_snapshots_for_capacity(max_tokens, self.kv_cache_config)
        state_slots = num_request_lineages + self._num_reserved_dummy_slots + snapshot_slots
        state_quota = state_slots * self._mamba_state_bytes_per_slot()
        # Once the plan contains any non-live SSM capacity, reserve one partial
        # attention page per request lineage. This remains conservative when
        # the plan contains fewer than one non-live slot per lineage.
        extra_attention_quota = (
            num_request_lineages * self._attention_cache_bytes_per_token() * self.tokens_per_block
            if snapshot_slots > 0
            else 0
        )
        return attention_quota + state_quota + extra_attention_quota

    @override
    def _get_max_tokens_from_quota(self, quota: int) -> float:
        if self._get_quota_from_max_tokens(0) > quota:
            return 0

        low = 0
        high = 1
        while self._get_quota_from_max_tokens(high) <= quota:
            low = high
            high *= 2
            if high >= 1 << 62:
                return float("inf")

        while low + 1 < high:
            mid = (low + high) // 2
            if self._get_quota_from_max_tokens(mid) <= quota:
                low = mid
            else:
                high = mid
        return low

    def _largest_max_batch_size_for_gpu_quota(self, gpu_quota: int) -> int:
        """Largest max_batch_size whose live-state floor fits in gpu_quota.

        The live floor grows with max_batch_size (resident sequences scale
        with max_batch_size * pp_size). Search in [0, max_batch_size).
        The CUDA-graph padding dummy slots also depend on max_batch_size
        (draft_len_schedule), so each candidate uses its own count.
        """
        original = self.max_batch_size
        original_dummy_slots = self._num_reserved_dummy_slots
        if original <= 0:
            return 0
        try:
            low, high = 0, original
            while low + 1 < high:
                mid = (low + high) // 2
                self.max_batch_size = mid
                self._num_reserved_dummy_slots = _num_reserved_dummy_slots(
                    self.spec_config, mid, self.mapping, self._min_reserved_dummy_slots
                )
                if self._minimum_live_gpu_quota() <= gpu_quota:
                    low = mid
                else:
                    high = mid
            return low
        finally:
            self.max_batch_size = original
            self._num_reserved_dummy_slots = original_dummy_slots

    def _minimum_live_gpu_quota(self) -> int:
        """Return the minimum quota for live states, one attention page and the fixed regions."""
        attention_block_quota = self._attention_cache_bytes_per_token() * self.tokens_per_block
        num_state_slots = self._max_resident_sequences() + self._num_reserved_dummy_slots
        state_quota = num_state_slots * self._mamba_state_bytes_per_slot()
        live_quota = max(
            self._get_quota_from_max_tokens(0),
            state_quota + attention_block_quota,
        )
        return live_quota + self._fixed_region_quota()

    @override
    def _build_cache_config(self, config: KVCacheManagerConfigPy) -> KVCacheManagerConfigPy:
        kv_cache_config = self.kv_cache_config
        gpu_quota = config.cache_tiers[0].quota
        minimum_live_quota = self._minimum_live_gpu_quota()
        if minimum_live_quota > gpu_quota:
            raise ValueError(
                format_insufficient_mamba_gpu_quota_error(
                    gpu_quota,
                    minimum_live_quota,
                    self.max_batch_size,
                    self.mapping.pp_size,
                    self._largest_max_batch_size_for_gpu_quota(gpu_quota),
                )
            )
        # _build_base_config already constructed every attention layer,
        # including dtype-specific scale and subclass-provided side buffers.
        # Preserve those configs and replace only the local Mamba layers.
        layers = list(config.layers)
        # Register pool-owned roles here, then bind their typed views in
        # _get_state_buffer. Model scratch must not participate in warmup cleanup.
        self._recurrent_buffers: dict[tuple[int, DataRole], torch.Tensor | None] = {}
        for local_layer_idx, global_layer_idx in enumerate(self.pp_layers):
            if self._mamba_layer_mask[global_layer_idx]:
                layer_id = LayerId(local_layer_idx)
                buffers = self._get_recurrent_buffer_configs(global_layer_idx)
                roles = [buffer.role for buffer in buffers]
                if self._state_anchor_role not in roles:
                    raise ValueError(
                        f"{type(self).__name__}._state_anchor_role={self._state_anchor_role!r} "
                        f"is not declared by recurrent layer {global_layer_idx} "
                        f"(declared: {roles})"
                    )
                for buffer in buffers:
                    self._recurrent_buffers[local_layer_idx, buffer.role] = None
                layers[local_layer_idx] = SsmLayerConfig(
                    layer_id=layer_id,
                    buffers=buffers,
                )
        # The declared regions' buffers are bound the same way.
        for region in self.region_layout.regions:
            for region_layer in region.layers:
                for plane in region_layer.planes:
                    self._recurrent_buffers[region_layer.model_layer, plane.role] = None

        dummy_requests = [
            KVCacheDesc(capacity=0, history_length=0) for _ in range(self._num_reserved_dummy_slots)
        ]
        constraints = [
            replace(
                batch,
                kv_caches=[*batch.kv_caches, *dummy_requests],
            )
            for batch in config.constraints
        ]

        typical_step = config.typical_step
        if config.initial_pool_ratio is None:
            typical_capacity = self._get_typical_request_capacity(kv_cache_config)
            request_descs = self._typical_request_descs(typical_capacity, kv_cache_config)
            typical_step = BatchDesc(
                request_descs * self._max_resident_sequences() + dummy_requests
            )
        # The recurrent (SSM) state pool must hold one slot per resident
        # sequence plus every reserved dummy slot. Unlike attention pages, a
        # Mamba state is fixed-size per sequence, so this floor is independent
        # of sequence length. The base config only emits constraints when
        # ``avg_seq_len`` is set, and speculative decoding inflates the reserved
        # dummy slots (CUDA-graph padding), so without an explicit floor the SSM
        # pool can be undersized (see the live/dummy-slot check in _setup_states
        # / __init__). Add a min-slots constraint of zero-capacity requests:
        # these cost no attention pages but reserve one SSM slot each.
        if any(isinstance(layer, SsmLayerConfig) for layer in layers):
            ssm_floor_slots = self._max_resident_sequences() + self._num_reserved_dummy_slots
            constraints = [
                *constraints,
                BatchDesc(
                    [KVCacheDesc(capacity=0, history_length=0) for _ in range(ssm_floor_slots)]
                ),
            ]
        result = replace(
            config,
            layers=layers,
            typical_step=typical_step,
            cold_typical_step=self._cold_typical_step(kv_cache_config, len(config.cache_tiers)),
            constraints=constraints,
            # SSM lifecycles require minimum-snapshot commit semantics. The
            # flag is harmless when reuse is disabled because no commits are
            # attempted, while the runtime config still needs the invariant.
            commit_min_snapshot=True,
        )
        layout_policy = self._attention_cache_layout_policy
        if layout_policy is not None:
            # The policy adds its virtual layers and lifecycles; SSM layers are
            # left unchanged.
            result = layout_policy._build_cache_config(self, result)
        return result

    def _setup_state_pool(self) -> None:
        """Resolve logical slots, bind base views, then initialize model state."""
        self.mamba_layer_offsets = {
            layer_id: offset for offset, layer_id in enumerate(self.mamba_pp_layers)
        }
        self._request_id_to_state_index = {}
        self._request_id_to_is_dummy = {}
        self._steady_state_index_key = None
        self._last_dummy_flags = None

        state_index_capacity = self.max_batch_size + self._num_reserved_dummy_slots
        self._state_indices_buffer = DeviceCopyBuffer(
            torch.zeros([state_index_capacity], dtype=torch.int32, device="cuda"),
            site=CopySite.RECURRENT_STATE_INDICES,
            pin_memory=prefer_pinned(),
        )
        self._host_state_indices = torch.zeros(
            [state_index_capacity], dtype=torch.int32, pin_memory=prefer_pinned()
        )

        self._dummy_request_mask_buffer = DeviceCopyBuffer(
            torch.zeros(state_index_capacity, dtype=torch.bool, device="cuda"),
            site=CopySite.RECURRENT_DUMMY_MASK,
            pin_memory=prefer_pinned(),
        )
        self._dummy_request_mask_host = torch.zeros(
            state_index_capacity, dtype=torch.bool, pin_memory=prefer_pinned()
        )
        self._generation_state_indices = torch.arange(
            self.max_batch_size, dtype=torch.int32, device="cuda"
        )
        self._pp_commit_meta_buf: Optional[torch.Tensor] = None

        if self.local_num_mamba_layers > 0:
            first_mamba_local_layer = self.layer_offsets[self.mamba_pp_layers[0]]
            # The group and page index scale of `_state_anchor_role`, which is the SSM state
            # unless a subclass names another buffer: they address every recurrent state slot.
            self.ssm_layer_group_id = self.impl.get_buffer_group_id(
                LayerId(first_mamba_local_layer), self._state_anchor_role
            )
            self._ssm_page_index_scale = self.impl.get_page_index_scale(
                LayerId(first_mamba_local_layer), self._state_anchor_role
            )
            num_ssm_slots = self._num_slots(
                self.impl, LayerId(first_mamba_local_layer), self._state_anchor_role
            )
            required_live_slots = self._max_resident_sequences() + self._num_reserved_dummy_slots
            if num_ssm_slots < required_live_slots:
                KVCacheManagerV2.shutdown(self)
                raise ValueError(
                    "The V2 Mamba state pool has only "
                    f"{num_ssm_slots} slots but needs at least "
                    f"{required_live_slots} live/dummy slots. Increase the "
                    "KV cache budget or allocate a larger Mamba pool_ratio."
                )
            self._state_layout = self._state_layout.with_slot_capacity(num_ssm_slots)
            self._setup_states()
        else:
            self.ssm_layer_group_id = None
            self._ssm_page_index_scale = 1
            self.all_ssm_states = []
            self.all_conv_states = []
            self._state_layout = self._state_layout.with_slot_capacity(0)

        self._setup_model_state()

    def _get_state_buffer(
        self, local_layer_idx: int, role, dtype: torch.dtype, state_shape: List[int]
    ) -> torch.Tensor:
        key = (local_layer_idx, role)
        if key not in self._recurrent_buffers:
            raise ValueError(
                f"Recurrent buffer was not registered: layer={local_layer_idx}, role={role}"
            )
        addr = self.impl.get_mem_pool_base_address(
            LayerId(local_layer_idx), role, PageIndexMode.SHARED
        )
        num_pages = self.impl.get_page_index_upper_bound(LayerId(local_layer_idx), role)
        raw = convert_to_torch_tensor(TensorWrapper(addr, dtype, [num_pages] + state_shape))
        page_index_scale = self.impl.get_page_index_scale(LayerId(local_layer_idx), role)
        num_slots = self._num_slots(self.impl, LayerId(local_layer_idx), role)
        # V2 coalesces same-size per-layer buffers inside each slot.  Kernels
        # index Mamba states by logical slot id, so expose only this layer's
        # sub-page from each coalesced slot instead of the raw page-index view.
        view = raw.as_strided(
            [num_slots] + state_shape,
            [raw.stride(0) * page_index_scale] + list(raw.stride()[1:]),
        )
        self._recurrent_buffers[key] = view
        return view

    def _setup_states(self) -> None:
        local_layer_ids = [self.layer_offsets[layer_id] for layer_id in self.mamba_pp_layers]
        self.all_ssm_states = [
            self._get_state_buffer(
                local_layer_idx, MambaRole.SSM_STATE, self.ssm_state_dtype, self.ssm_state_shape
            )
            for local_layer_idx in local_layer_ids
        ]
        self.all_conv_states = [
            self._get_state_buffer(
                local_layer_idx, MambaRole.CONV_STATE, self.conv_state_dtype, self.conv_state_shape
            )
            for local_layer_idx in local_layer_ids
        ]

    def _setup_model_state(self) -> None:
        """Bind views only after layout, pool and slot capacity are final."""
        if self._speculative_state is not None:
            self._speculative_state.bind(
                self._state_layout, self.all_ssm_states, self.all_conv_states
            )

    @property
    def intermediate_state_indices(self) -> torch.Tensor | None:
        state = self._speculative_state
        return state.intermediate_indices if state is not None else None

    @property
    def intermediate_ssm_states(self) -> torch.Tensor | None:
        state = self._speculative_state
        return state.intermediate_ssm if state is not None else None

    @property
    def intermediate_conv_states(self) -> torch.Tensor | None:
        state = self._speculative_state
        return state.intermediate_conv if state is not None else None

    @override
    def mamba_layer_cache(self, layer_idx: int) -> MambaLayerCache:
        if self._speculative_state is not None and self.spec_config is not None:
            return self._speculative_state.make_layer_cache(
                self.mamba_layer_offsets[layer_idx],
                self.get_conv_states(layer_idx),
                self.get_ssm_states(layer_idx),
            )
        return MambaLayerCache(
            conv=self.get_conv_states(layer_idx), temporal=self.get_ssm_states(layer_idx)
        )

    def _attention_cache_bytes_per_token(self) -> int:
        layout_policy = self._attention_cache_layout_policy
        if layout_policy is not None:
            return layout_policy.get_cache_bytes_per_token(self)
        # Mamba layers have zero KV heads, so the generic calculation naturally
        # returns only bytes owned by local attention layers.
        return super().get_cache_bytes_per_token()

    @override
    def get_cache_bytes_per_token(self) -> int:
        cache_bytes = self._attention_cache_bytes_per_token()

        interval = self.kv_cache_config.mamba_state_config.periodic_snapshot_interval
        if self.kv_cache_config.enable_block_reuse and interval is not None and interval > 0:
            cache_bytes += self._mamba_state_bytes_per_slot() // interval
        if cache_bytes == 0 and self.local_num_mamba_layers > 0:
            cache_bytes = self._mamba_state_bytes_per_slot()
        return max(1, cache_bytes)

    @override
    def get_num_free_blocks(self) -> int:
        reserved = set(self.kv_cache_map) & _RESERVED_REQUEST_IDS
        assert not set(self.kv_cache_map) - reserved, (
            "get_num_free_blocks is only used when the kv cache manager is empty"
        )
        if self._attention_cache_layout_policy is not None:
            return self.blocks_in_primary_pool
        return self._get_num_free_blocks_for_layers(range(self.num_local_layers))

    def _get_num_free_blocks_for_layers(self, local_layer_ids: Iterable[int]) -> int:
        """Count warmup blocks from the attention pools and the state slots of the selected
        local layers."""
        attention_pages = []
        state_slots = []
        for local_layer_idx in local_layer_ids:
            layer_id = LayerId(local_layer_idx)
            if self.is_local_recurrent_layer(local_layer_idx):
                # Every recurrent layer has the page index scale read at construction.
                num_pages = self.impl.get_page_index_upper_bound(layer_id, self._state_anchor_role)
                state_slots.append(self._slots_of(num_pages, self._ssm_page_index_scale))
            else:
                attention_pages.append(
                    self.impl.get_page_index_upper_bound(layer_id, Role.KEY) // self.kv_factor
                )
        if attention_pages:
            return max(attention_pages)
        return max(state_slots) if state_slots else 0

    @property
    @override
    def blocks_in_primary_pool(self) -> int:
        layout_policy = self._attention_cache_layout_policy
        if layout_policy is not None:
            return layout_policy.blocks_in_primary_pool.fget(self)
        for local_layer_idx in range(self.num_local_layers):
            if self.is_local_recurrent_layer(local_layer_idx):
                continue
            return self.impl.get_page_index_upper_bound(LayerId(local_layer_idx), Role.KEY)
        return 0

    @override
    def get_buffers(
        self, layer_idx: int, kv_layout: str = "NHD", **kwargs
    ) -> Optional[torch.Tensor]:
        local_layer_idx = self.layer_offsets[layer_idx]
        if self.is_local_recurrent_layer(local_layer_idx):
            return None
        return super().get_buffers(layer_idx, kv_layout, **kwargs)

    @override
    def _create_kv_cache(
        self,
        request_id: int,
        lora_task_id: Optional[int],
        input_tokens: Optional[Sequence[TokenIdExt]],
        *,
        cache_salt: Optional[str] = None,
        is_dummy: bool = False,
        enable_request_stats: bool = False,
        expected_prompt_length: Optional[int] = None,
        kv_cache_retention_config: Optional[KvCacheRetentionConfig] = None,
        custom_priority_callback: Optional[PagePriorityCallback] = None,
        locality_domain_id: Optional[int] = None,
    ) -> Optional[_KVCache]:
        kv_cache = super()._create_kv_cache(
            request_id,
            lora_task_id,
            input_tokens,
            cache_salt=cache_salt,
            is_dummy=is_dummy,
            enable_request_stats=enable_request_stats,
            expected_prompt_length=expected_prompt_length,
            kv_cache_retention_config=kv_cache_retention_config,
            custom_priority_callback=custom_priority_callback,
            locality_domain_id=locality_domain_id,
        )
        if (
            self.mapping.rank == 0
            and kv_cache is not None
            and input_tokens is not None
            and not is_dummy
            and self.local_num_mamba_layers > 0
        ):
            # Prefix lookup excludes the final prompt token because it must be
            # recomputed by prefill. Restore it for the request-length metric.
            request_total_tokens = len(input_tokens) + 1
            prefix_reuse_diagnostics = cast(_PrefixReuseDiagnostics, kv_cache)
            logger.debug(
                f"[MambaHybridCacheManagerV2] prefix reuse rank={self.mapping.rank} "
                f"request_id={request_id} "
                f"request_total_tokens={request_total_tokens} "
                f"longest_attention_match_tokens="
                f"{prefix_reuse_diagnostics._get_num_reusable_tokens_before_hybrid_pruning()} "
                f"content_divergence_tokens="
                f"{prefix_reuse_diagnostics._get_num_reusable_tokens_before_pruning()} "
                f"latest_recurrent_snapshot_tokens="
                f"{kv_cache.num_committed_tokens}"
            )
        return kv_cache

    @override
    def add_dummy_requests(
        self,
        request_ids: List[int],
        token_nums: Optional[List[int]] = None,
        is_gen: bool = False,
        max_num_draft_tokens: int = 0,
        kv_reserve_draft_tokens: Optional[int] = None,
        use_mrope: bool = False,
        max_beam_width: int = 1,
        encoder_output_lens: Optional[List[int]] = None,
        draft_kv_cache_manager: Optional[BaseResourceManager] = None,
        capture_sampling_params: Optional["SamplingParams"] = None,
        locality_domain_ids: Optional[List[Optional[int]]] = None,
    ) -> List[LlmRequest]:
        requests = super().add_dummy_requests(
            request_ids=request_ids,
            token_nums=token_nums,
            is_gen=is_gen,
            max_num_draft_tokens=max_num_draft_tokens,
            kv_reserve_draft_tokens=kv_reserve_draft_tokens,
            use_mrope=use_mrope,
            max_beam_width=max_beam_width,
            encoder_output_lens=encoder_output_lens,
            draft_kv_cache_manager=draft_kv_cache_manager,
            capture_sampling_params=capture_sampling_params,
            locality_domain_ids=locality_domain_ids,
        )
        if requests:
            self._setup_state_indices(
                requests,
                num_contexts=0 if is_gen else len(requests),
            )
            if not is_gen:
                self._reset_context_mamba_slots(len(requests))
        return requests

    @override
    def prepare_resources(self, scheduled_batch: ScheduledRequests):
        super().prepare_resources(scheduled_batch)
        if self.local_num_mamba_layers == 0:
            return
        requests = scheduled_batch.context_requests + scheduled_batch.generation_requests
        num_contexts = len(scheduled_batch.context_requests)
        self._setup_state_indices(requests, num_contexts=num_contexts)
        self._reset_context_mamba_slots(num_contexts)

    @override
    def _restore_memory_bindings(self) -> None:
        """Refresh SSM slots after wakeup or recovery from a failed release."""
        super()._restore_memory_bindings()
        if self.local_num_mamba_layers == 0:
            return
        # Padding requests can bypass prepare_resources() after wakeup. Refresh
        # their slot mapping before metadata preparation uploads it for graph replay.
        request_ids = [
            request_id
            for request_id, cache in self.kv_cache_map.items()
            if cache.is_active and request_id in self._request_id_to_state_index
        ]
        new_slots = [
            self.kv_cache_map[request_id].get_ssm_block_base_index(self.ssm_layer_group_id)
            for request_id in request_ids
        ]
        old_slots = [self._request_id_to_state_index[request_id] for request_id in request_ids]
        if old_slots != new_slots:
            with torch.cuda.stream(self._stream):
                self._on_state_slots_relocated(old_slots, new_slots)
            self._stream.synchronize()
            self._request_id_to_state_index.update(zip(request_ids, new_slots))
        self._steady_state_index_key = None
        self._last_dummy_flags = None

    def _setup_state_indices(
        self,
        requests: List[LlmRequest],
        num_contexts: int = 0,
    ) -> None:
        if self.local_num_mamba_layers == 0:
            return
        n = len(requests)
        assert n <= self._host_state_indices.shape[0], (
            f"State-index batch size {n} exceeds max_batch_size {self._host_state_indices.shape[0]}"
        )
        request_ids = [req.py_request_id for req in requests]
        scratch_view = None
        if n > 0:
            caches = []
            for rid in request_ids:
                kv_cache = self.kv_cache_map.get(rid)
                if kv_cache is None:
                    raise RuntimeError(f"Missing V2 KV cache for request {rid}")
                caches.append(kv_cache)
            scratch = getattr(self, "_ssm_indices_scratch", None)
            if scratch is None or scratch.shape[0] < n:
                capacity = max(n, self._host_state_indices.shape[0])
                scratch = torch.empty(capacity, dtype=torch.int32)
                self._ssm_indices_scratch = scratch
            scratch_view = scratch[:n].numpy()
            self._read_ssm_block_base_indices(caches, scratch_view)
            if bool((scratch_view < 0).any()):
                for rid, slot in zip(request_ids, scratch_view.tolist()):
                    if slot < 0:
                        raise RuntimeError(
                            f"Invalid SSM state block index {slot} for request {rid}"
                        )
            slots = scratch_view.tolist()
        else:
            slots = []

        is_dummy = [req.is_dummy for req in requests]
        key = (request_ids, slots, is_dummy)
        if (
            self._skips_steady_state_index_upload
            and n
            and key == self._steady_state_index_key
            and self._state_indices_buffer.holds_last_upload(self._host_state_indices)
            and self._dummy_request_mask_buffer.holds_last_upload(self._dummy_request_mask_host)
        ):
            return

        old_slots = [
            self._request_id_to_state_index.get(rid, -1) for rid in request_ids[num_contexts:]
        ]
        self._steady_state_index_key = None
        host = self._host_state_indices.numpy()
        if scratch_view is not None:
            host[:n] = scratch_view
        host[n:] = 0
        if self._upload_state_indices_and_dummy_mask(is_dummy):
            self._last_dummy_flags = is_dummy
        else:
            self._state_indices_buffer.update(self._host_state_indices)
            self._refresh_dummy_request_mask(is_dummy)
        self._request_id_to_state_index.update(zip(request_ids, slots))
        self._request_id_to_is_dummy.update(zip(request_ids, is_dummy))
        self._on_state_slots_relocated(old_slots, slots[num_contexts:])
        self._steady_state_index_key = key

    def _read_ssm_block_base_indices(self, caches: Sequence[_KVCache], out_view) -> None:
        impl = getattr(self, "impl", None)
        get_many = (
            getattr(impl, "get_ssm_block_base_indices", None)
            if isinstance(impl, KVCacheManagerPy)
            else None
        )
        if get_many is not None:
            # Native core: one nanobind call fills the host buffer in place
            # (no per-request GIL hand-off, no per-element tensor __setitem__).
            try:
                get_many(caches, self.ssm_layer_group_id, out_view)
                return
            except TypeError:
                pass
        for i, kv_cache in enumerate(caches):
            out_view[i] = kv_cache.get_ssm_block_base_index(self.ssm_layer_group_id)

    def _on_state_slots_relocated(self, old_slots: list[int], new_slots: list[int]) -> None:
        """Allow model-owned scratch state to follow the updated slot mapping."""

    def _reset_context_mamba_slots(self, num_contexts: int) -> None:
        if num_contexts and self._speculative_state is not None:
            self._speculative_state.reset_slots(
                self.cuda_state_indices[:num_contexts].long(),
                self._host_state_indices[:num_contexts].tolist(),
            )

    def _refresh_dummy_request_mask(self, is_dummy: list[bool]) -> None:
        self._fill_dummy_request_mask_host(is_dummy)
        self._dummy_request_mask_buffer.update(self._dummy_request_mask_host)
        self._last_dummy_flags = is_dummy

    def _fill_dummy_request_mask_host(self, is_dummy: list[bool]) -> None:
        self._last_dummy_flags = None
        count = len(is_dummy)
        if count > self._dummy_request_mask_host.shape[0]:
            raise ValueError("Dummy-request batch exceeds state-index capacity")
        host = self._dummy_request_mask_host.numpy()
        host[:count] = is_dummy
        host[count:] = False

    def _upload_state_indices_and_dummy_mask(self, is_dummy: list[bool]) -> bool:
        """Upload the state indices and the dummy-request mask another way.

        Called by ``_setup_state_indices`` after ``_host_state_indices`` is
        filled. A subclass that writes ``_state_indices_buffer`` and
        ``_dummy_request_mask_buffer`` itself (``_fill_dummy_request_mask_host``
        fills the mask's host side) returns True; False, the default, uploads
        both with ``DeviceCopyBuffer.update``.
        """
        return False

    @override
    def get_state_indices(
        self, request_ids: Optional[List[int]] = None, is_padding: Optional[List[bool]] = None
    ):
        if self.local_num_mamba_layers == 0:
            # Mamba metadata is still prepared on attention-only PP ranks,
            # but no local kernel consumes these indices. Return harmless
            # placeholders instead of consulting an intentionally empty map.
            if request_ids is not None:
                return [0] * len(request_ids)
            return self.cuda_state_indices
        if request_ids is not None:
            indices = [self._request_id_to_state_index[rid] for rid in request_ids]
            assert is_padding is None or len(request_ids) == len(is_padding)
            key = self._steady_state_index_key
            if (
                key is not None
                and isinstance(request_ids, list)
                and request_ids == key[0]
                and (is_padding is None or not any(is_padding))
            ):
                is_dummy = key[2]
            else:
                if is_padding is None:
                    is_padding = [False] * len(request_ids)
                is_dummy = [
                    self._request_id_to_is_dummy.get(rid, False) or padding
                    for rid, padding in zip(request_ids, is_padding)
                ]
            if (
                is_dummy != self._last_dummy_flags
                or not self._dummy_request_mask_buffer.holds_last_upload(
                    self._dummy_request_mask_host
                )
            ):
                self._refresh_dummy_request_mask(is_dummy)
            return indices
        return self.cuda_state_indices

    @override
    def get_max_resource_count(self) -> int:
        return self.max_batch_size

    def _forget_state_index(self, request_id: int) -> None:
        """A resumed request can reclaim the same slot before the next batch."""
        self._request_id_to_state_index.pop(request_id, None)
        self._steady_state_index_key = None

    @override
    def free_resources(self, request: LlmRequest, pin_on_release: bool = False):
        kv_cache = self.kv_cache_map.get(request.py_request_id)
        if kv_cache is not None and kv_cache.is_active:
            self.try_commit_blocks(request, kv_cache)
        self._forget_state_index(request.py_request_id)
        self._request_id_to_is_dummy.pop(request.py_request_id, None)
        self._branch_snapshot_points.pop(request.py_request_id, None)
        self._context_fork_hints.pop(request.py_request_id, None)
        super().free_resources(request, pin_on_release)

    def update_mamba_states(
        self,
        attn_metadata: "AttentionMetadata",
        num_accepted_tokens: torch.Tensor,
        state_indices: Optional[torch.Tensor] = None,
        accepted_leaf_positions: Optional[torch.Tensor] = None,
    ):
        if self.local_num_mamba_layers == 0:
            return
        batch_size = attn_metadata.num_seqs
        num_contexts = attn_metadata.num_contexts
        num_gens = batch_size - num_contexts
        num_accepted_draft_tokens = (
            num_accepted_tokens[num_contexts : num_contexts + num_gens] - 1
        ).to(torch.int32)
        # Dynamic tree selects a tree node rather than a linear draft depth.
        accepted_positions = (
            accepted_leaf_positions.to(torch.int32)
            if accepted_leaf_positions is not None
            else num_accepted_draft_tokens
        )
        if state_indices is None:
            state_indices = self.get_state_indices()
        state_indices_d = state_indices[num_contexts : num_contexts + num_gens].to(torch.int32)
        src_state_indices = self._generation_state_indices[:num_gens]
        is_dummy_request = self._dummy_request_mask[num_contexts : num_contexts + num_gens]
        if self._speculative_state is None:
            raise NotImplementedError("The model manager must provide speculative state")
        self._update_model_state(
            MambaAcceptanceBatch(
                attention_metadata=attn_metadata,
                num_contexts=num_contexts,
                num_generations=num_gens,
                num_accepted_tokens=num_accepted_tokens[num_contexts : num_contexts + num_gens],
                accepted_positions=accepted_positions,
                source_state_indices=src_state_indices,
                destination_state_indices=state_indices_d,
                is_dummy_request=is_dummy_request,
            ),
        )

    def _update_model_state(self, batch: MambaAcceptanceBatch) -> None:
        """Apply acceptance to the selected model state."""
        self._speculative_state.update(batch)

    def _banked_speculative_state(self) -> _BankedSpeculativeMambaState | None:
        state = self._speculative_state
        if isinstance(state, _BankedSpeculativeMambaState):
            return state
        return None

    def _is_context_only_layout(self) -> bool:
        layout = getattr(self, "_state_layout", None)
        return bool(getattr(self, "_context_only", False)) or (
            layout is not None and layout.is_context_only
        )

    def _has_non_last_pp_mamba_layers(self) -> bool:
        """Whether the global PP partition places any base Mamba layer before the last stage."""
        layout = getattr(self, "_state_layout", None)
        return layout is not None and has_non_last_pp_mamba_layers(layout)

    @property
    def supports_pp_speculative_state_commit(self) -> bool:
        """Whether this non-last PP rank uses multi-bank deferred Mamba commit."""
        layout = getattr(self, "_state_layout", None)
        return (
            layout is not None
            and layout.mapping.pp_size > 1
            and not layout.mapping.is_last_pp_rank()
            and not self._is_context_only_layout()
            and self.local_num_mamba_layers > 0
            and self.spec_config is not None
            and self._banked_speculative_state() is not None
        )

    @property
    def uses_pp_speculative_state_banks(self) -> bool:
        """Whether any non-last PP stage allocates pp_size-banked speculative Mamba scratch.

        Evaluated from the global layer mask and mapping so every PP rank reaches the
        same microbatch-bound decision, including the last stage and stages without local
        Mamba layers.
        """
        if (
            self._is_context_only_layout()
            or self.spec_config is None
            or self._banked_speculative_state() is None
        ):
            return False
        return self._has_non_last_pp_mamba_layers()

    @property
    def requires_context_only_requests(self) -> bool:
        """Whether this context-only worker omits multi-bank PP recurrent commit state.

        Non-last PP stages on disaggregated context workers disable deferred
        commit, so admission must reject multi-step decode requests before they
        enter speculative verification.
        """
        return (
            self._is_context_only_layout()
            and self.spec_config is not None
            and self._has_non_last_pp_mamba_layers()
        )

    def select_pp_speculative_bank(self, bank_id: int) -> None:
        """Select the intermediate scratch bank for an in-flight PP microbatch.

        Updates the fixed-address intermediate index buffer so subsequent
        forward kernels (including replayed CUDA graphs) write into the
        microbatch's isolated bank. No-op when deferred PP commit is inactive.

        Args:
            bank_id: Scratch bank index corresponding to the microbatch's
                ``microbatch_id`` in ``[0, pp_size)``.
        """
        if not self.supports_pp_speculative_state_commit:
            return
        state = self._banked_speculative_state()
        if state is not None:
            state.select_intermediate_bank(bank_id)

    def commit_pp_speculative_states(
        self,
        bank_id: int,
        generation_requests: Sequence[LlmRequest],
        num_accepted_tokens: Sequence[int],
        *,
        max_accepted_tokens: int | None = None,
    ) -> None:
        """Promote accepted intermediate states for a non-last PP microbatch.

        Args:
            bank_id: Scratch bank index selected when this microbatch ran forward.
            generation_requests: Generation requests in the exact scratch row order used
                during forward (including any dummy placeholder rows).
            num_accepted_tokens: 1-based accepted token counts aligned with
                ``generation_requests`` (including the golden token; reads scratch step
                ``accepted - 1``).
            max_accepted_tokens: Effective verification width executed for this microbatch
                (``runtime_draft_len + 1``); defaults to ``spec_config.tokens_per_gen_step``.
        """
        if not self.supports_pp_speculative_state_commit or not generation_requests:
            return
        state = self._banked_speculative_state()
        spec_config = self.spec_config
        if state is None or spec_config is None:
            return
        allocated_steps = spec_config.tokens_per_gen_step
        if max_accepted_tokens is None:
            max_steps = allocated_steps
        else:
            if not 1 <= max_accepted_tokens <= allocated_steps:
                raise ValueError(
                    f"PP speculative commit max_accepted_tokens={max_accepted_tokens} "
                    f"outside [1, {allocated_steps}]"
                )
            max_steps = max_accepted_tokens
        bank_indices = state.intermediate_indices_for_bank(bank_id)
        if len(generation_requests) > bank_indices.shape[0]:
            raise ValueError(
                f"PP speculative commit received {len(generation_requests)} generation "
                f"requests exceeding bank capacity {bank_indices.shape[0]}"
            )
        device = bank_indices.device
        src_rows: list[int] = []
        dst_slots: list[int] = []
        accepted_list: list[int] = []
        for row_idx, (req, accepted) in enumerate(
            zip(generation_requests, num_accepted_tokens, strict=True)
        ):
            if req.is_dummy:
                continue
            kv_cache = self.kv_cache_map.get(req.py_request_id)
            if kv_cache is None or not kv_cache.is_active:
                continue
            dst_slot = kv_cache.get_ssm_block_base_index(self.ssm_layer_group_id)
            if dst_slot < 0:
                continue
            if not 1 <= accepted <= max_steps:
                raise ValueError(
                    f"PP speculative commit received num_accepted_tokens={accepted} "
                    f"outside [1, {max_steps}] for request {req.py_request_id}"
                )
            src_rows.append(row_idx)
            dst_slots.append(dst_slot)
            accepted_list.append(int(accepted))
        if not src_rows:
            return
        n = len(src_rows)
        cap = bank_indices.shape[0]
        meta_buf = getattr(self, "_pp_commit_meta_buf", None)
        if meta_buf is None or meta_buf.device != device or meta_buf.numel() < 4 * cap:
            meta_buf = torch.empty(4 * cap, dtype=torch.int32, device=device)
            self._pp_commit_meta_buf = meta_buf
        meta_dev = meta_buf[: 4 * n].view(4, n)
        pin = device.type == "cuda" and prefer_pinned()
        meta_host = torch.tensor(
            [src_rows, dst_slots, accepted_list, [a - 1 for a in accepted_list]],
            dtype=torch.int32,
            pin_memory=pin,
        )
        device_copy.copy(device_copy.CopySite.MAMBA_PP_COMMIT_METADATA, meta_dev, meta_host)
        if device_copy.CHECK_MODE:
            device_copy.expect_landed(device_copy.CopySite.MAMBA_PP_COMMIT_METADATA, meta_dev)
        src_row_t, dst_state_indices, accepted_t, accepted_positions = meta_dev
        src_state_indices = bank_indices.index_select(0, src_row_t)
        self._update_model_state(
            MambaAcceptanceBatch(
                attention_metadata=None,
                num_contexts=0,
                num_generations=n,
                num_accepted_tokens=accepted_t,
                accepted_positions=accepted_positions,
                source_state_indices=src_state_indices,
                destination_state_indices=dst_state_indices,
                is_dummy_request=None,
            )
        )

    @override
    def try_commit_blocks(self, request: LlmRequest, kv_cache=None) -> None:
        if self.is_draft:
            # Attention-only pool: no recurrent state, so the snapshot-boundary
            # gate below does not apply. expect_snapshot_points is target
            # geometry. Commit on the base class's block cadence instead.
            return super().try_commit_blocks(request)
        should_block_reuse = (
            self.enable_block_reuse and not self.is_draft and not request.is_dummy_request
        )
        if not should_block_reuse:
            return

        if kv_cache is None:
            kv_cache = self.kv_cache_map.get(request.py_request_id)
        if kv_cache is None:
            return

        snapshot_points = request.expect_snapshot_points
        commit_limit = (
            min(max(snapshot_points), request.prompt_len) if snapshot_points else request.prompt_len
        )
        commit_end = min(request.context_current_position, commit_limit)
        if (
            request.context_current_position in request.expect_snapshot_points
            and commit_end > kv_cache.num_committed_tokens
        ):
            tokens = self._augment_tokens_for_block_reuse(
                self._reuse_token_source(request),
                request,
                start=kv_cache.num_committed_tokens,
                end=commit_end,
            )
            kv_cache.commit(tokens)
            if self.local_num_mamba_layers > 0:
                self._count_snapshot_commit(request, commit_end)
        if request.context_current_position >= commit_limit:
            self._mark_context_position_as_history(request, kv_cache)
        if request.context_remaining_length == 0:
            kv_cache.stop_committing()

    def _count_snapshot_commit(self, request: LlmRequest, point: int) -> None:
        """Count a recurrent-state snapshot committed at ``point`` of ``request``'s prompt."""
        if self._branch_snapshot_points.get(request.py_request_id) == point:
            self._branch_snapshots_taken_total += 1
        waiter_points = (self._waiter_snapshot_points or {}).get(request.py_request_id, ())
        if point in waiter_points:
            self._inflight_prefix_points_taken_total += 1

    def _mark_context_position_as_history(self, request: LlmRequest, kv_cache) -> None:
        """Advance history without making later recurrent state reusable."""
        history_length = request.context_current_position
        if history_length <= kv_cache.history_length:
            return
        capacity = max(kv_cache.capacity, history_length)
        if not kv_cache.resize(capacity, history_length=history_length):
            raise ValueError(
                "Failed to resize history length of V2 Mamba cache for "
                f"request {request.py_request_id} to {history_length} tokens"
            )

    def _context_history_follows_chunk(self) -> bool:
        """Whether attention storage requires the history watermark after every context chunk."""
        return self._attention_cache_layout_policy is not None

    @override
    def update_context_resources(self, scheduled_batch: ScheduledRequests) -> None:
        if self.is_draft:
            # Attention-only pool; see try_commit_blocks.
            return super().update_context_resources(scheduled_batch)
        for request in scheduled_batch.context_requests:
            kv_cache = self.kv_cache_map.get(request.py_request_id)
            if kv_cache is None or not kv_cache.is_active:
                continue

            should_block_reuse = (
                self.enable_block_reuse and not self.is_draft and not request.is_dummy_request
            )
            is_all_reusable = self.block_reuse_policy == BlockReusePolicy.ALL_REUSABLE
            is_snapshot_boundary = (
                request.context_current_position in request.expect_snapshot_points
            )
            has_pending_snapshot = any(
                point > request.context_current_position for point in request.expect_snapshot_points
            )
            # An attention cache layout policy positions per-sequence state by
            # the history length (a ring of recent tokens), so it needs each
            # completed chunk's watermark even while a later recurrent-state
            # snapshot is still pending.
            # commit_min_snapshot accepts a commit only if it starts or ends at
            # history_length. While a snapshot point is pending, history stays
            # at the committed end, so the next commit starts there. Once
            # history has passed it (chunks without a pending point, then a
            # waiter's point arrived, see request_prefix_snapshot), the next
            # commit can only end at history, so history follows the context.
            should_resize = (
                self._context_history_follows_chunk()
                or not should_block_reuse
                or (
                    not is_all_reusable
                    and (
                        not has_pending_snapshot
                        or kv_cache.history_length > kv_cache.num_committed_tokens
                    )
                )
            )
            should_commit = (
                is_all_reusable or is_snapshot_boundary or request.context_remaining_length == 0
            )

            if should_resize and not kv_cache.resize(None, request.context_current_position):
                raise ValueError(
                    "Failed to resize history length of V2 Mamba cache for "
                    f"request {request.py_request_id} to "
                    f"{request.context_current_position} tokens at context "
                    "update"
                )
            if should_commit:
                self.try_commit_blocks(request, kv_cache)
            if request.context_remaining_length == 0:
                if self.conversation_manager is not None:
                    self.conversation_manager.save_drop_plan(request, kv_cache)
                kv_cache.enable_swa_scratch_reuse = False

    @property
    @override
    def chunks_at_snapshot_points(self) -> bool:
        """With block reuse, outside a draft pool, the recurrent state is saved at the snapshot
        points, which FORCE_CHUNK places at chunk ends."""
        return self.enable_block_reuse and not self.is_draft and any(self._mamba_layer_mask)

    @override
    def prepare_expect_snapshot_points(self, requests: List[LlmRequest]) -> None:
        super().prepare_expect_snapshot_points(requests)
        for request in requests:
            self._align_snapshot_points(request)
        block_reuse_config = self.kv_cache_config.block_reuse_config
        if self.enable_block_reuse and block_reuse_config.enable_branch_snapshot:
            for request in requests:
                self._apply_branch_snapshot_point(request)
        if self.enable_block_reuse and self._waiter_snapshot_points:
            for request in requests:
                self._merge_waiter_snapshot_points(request)

    @override
    def _can_share_inflight_prefix(self) -> bool:
        """Snapshots requested for waiting requests need no branch snapshot config."""
        return self.enable_block_reuse and self._can_publish_block_reuse

    @override
    def request_prefix_snapshot(self, owner: LlmRequest, num_tokens: int) -> bool:
        """Snapshot ``owner`` at ``num_tokens`` for a request waiting for that prefix.

        The recurrent state reaches the radix tree only at snapshot points, so
        ``owner`` always needs one there; its context chunk ends there too. The
        point may arrive after ``owner``'s history has passed its committed
        tokens; update_context_resources then advances history to each chunk
        end, so the commit at the point ends at history as commit_min_snapshot
        requires. Under helix, the point is moved down onto a ledger block like
        every other snapshot point (see _align_snapshot_points).
        """
        block = self._snapshot_alignment_block()
        if block is not None:
            num_tokens = num_tokens // block * block
        return self._add_waiter_snapshot_point(owner, num_tokens)

    def _snapshot_alignment_block(self) -> Optional[int]:
        """Helix ledger-block granularity that snapshot points are moved down to, if any."""
        return self._ledger_tokens_per_block if self._has_cp_helix else None

    def _align_snapshot_points_to_attention_layout(self, request: LlmRequest) -> None:
        """Let the attention cache layout policy move the request's snapshot points."""
        layout_policy = self._attention_cache_layout_policy
        if layout_policy is not None:
            layout_policy.align_snapshot_points(self, request)

    def _align_snapshot_points(self, request: LlmRequest) -> None:
        """Move recurrent-state snapshots down onto the blocks a reused prefix ends on.

        Under helix context parallelism, a reused prefix ends on a whole ledger
        block (tokens_per_block * cp_size global tokens), since partial-block
        reuse is off. A snapshot inside a block would restore the recurrent
        state of a later token than the reused prefix ends at; one below the
        first block can never be reused. A ledger block is a whole number of
        cache blocks, so it also meets a layout policy that aligns to cache
        blocks. Without helix, the attention cache layout policy, if any, moves
        the points (``align_snapshot_points``).
        """
        if not self._has_cp_helix:
            self._align_snapshot_points_to_attention_layout(request)
            return
        block = self._ledger_tokens_per_block
        points = request.expect_snapshot_points
        # Points arrive sorted, so the floored points stay sorted.
        aligned = []
        for point in points:
            floored = point - point % block
            if floored and (not aligned or floored != aligned[-1]):
                aligned.append(floored)
        if not self._helix_snapshot_realignment_logged and aligned != points:
            self._helix_snapshot_realignment_logged = True
            logger.info(
                f"Moving Mamba snapshot points down to {block}-token helix "
                f"ledger blocks and dropping points below the first block "
                f"(logged once; request {request.py_request_id}: "
                f"{points} -> {aligned})."
            )
        request.expect_snapshot_points = aligned

    def _skip_branch_snapshot(self, reason: str) -> None:
        self._branch_snapshots_skipped_total[reason] = (
            self._branch_snapshots_skipped_total.get(reason, 0) + 1
        )

    @override
    def _record_branch_snapshot_point(
        self, req: LlmRequest, kv_cache: _KVCache, num_lookup_tokens: Optional[int]
    ) -> None:
        """Snapshot where this request leaves the reuse tree, for its siblings."""
        if not self.kv_cache_config.block_reuse_config.enable_branch_snapshot:
            return
        # Generation-only requests receive their prompt state from the context
        # worker and never prefill here, so they cannot take a snapshot.
        if req.is_dummy_request or req.is_disagg_generation_init_state:
            return
        if num_lookup_tokens is None:
            self._skip_branch_snapshot("no_fresh_match")
            # A fresh lookup can record a point before resume() fails. On the
            # next attempt, reapply that point against the cache's authoritative
            # reuse depth: the request cursor is not rewound until preparation
            # succeeds and may still describe a deeper, abandoned attempt.
            if req.py_request_id in self._branch_snapshot_points:
                self._apply_branch_snapshot_point(
                    req, context_current_position=kv_cache.num_committed_tokens
                )
            return

        diagnostics = cast(_PrefixReuseDiagnostics, kv_cache)
        divergence = diagnostics._get_num_reusable_tokens_before_pruning()
        reused = kv_cache.num_committed_tokens
        if self.local_num_mamba_layers > 0:
            hybrid_depth = diagnostics._get_num_reusable_tokens_before_hybrid_pruning()
            # Loss attributable to a missing recurrent snapshot, versus loss
            # attributable to attention pages having been evicted. These call
            # for different fixes, so they are counted apart.
            self._snapshot_pruned_tokens_total += max(0, hybrid_depth - reused)
            self._page_pruned_tokens_total += max(0, divergence - hybrid_depth)

        fork = self._context_fork_hints.pop(req.py_request_id, None)
        if fork is not None and fork - reused > self.tokens_per_block:
            # A paired claim stops the lookup at its depth, hiding a fork past
            # it. One within a block of the reuse is not worth a snapshot.
            divergence = max(divergence, fork)
            num_lookup_tokens = max(num_lookup_tokens, req.prompt_len - 1)

        # The whole lookup range matched, so there is no fork here.
        if divergence >= num_lookup_tokens:
            self._skip_branch_snapshot("no_divergence")
            return
        # Align down: tokens past a block boundary come from a partial-match
        # child rather than a confirmed shared prefix, and an unaligned commit
        # takes the partial-block snapshot path.
        point = (divergence // self.tokens_per_block) * self.tokens_per_block
        if point == 0:
            self._skip_branch_snapshot("aligned_to_zero")
            return
        # Reuse already reached the fork, so a snapshot there exists.
        if point <= reused:
            self._skip_branch_snapshot("already_reused")
            return
        # A branch point at or beyond the prompt end cannot improve sibling
        # reuse.
        if point >= req.prompt_len:
            self._skip_branch_snapshot("at_prompt_end")
            return

        self._branch_snapshot_points[req.py_request_id] = point
        self._apply_branch_snapshot_point(req, context_current_position=reused)

    @override
    def note_context_fork(self, req: LlmRequest, fork: int) -> None:
        if self.kv_cache_config.block_reuse_config.enable_branch_snapshot:
            self._context_fork_hints[req.py_request_id] = fork

    def _apply_branch_snapshot_point(
        self,
        request: LlmRequest,
        context_current_position: Optional[int] = None,
    ) -> None:
        points = set(request.expect_snapshot_points)
        # Keep the flag usable without any configured snapshot placement. If a
        # placement is configured, preserve it: adding prompt_len can replace a
        # nearby recurrent checkpoint in the same radix-tree block because a
        # block stores one recurrent page per life cycle.
        if not points:
            points.add(request.prompt_len)
        point = self._branch_snapshot_points.get(request.py_request_id)
        current_position = (
            request.context_current_position
            if context_current_position is None
            else context_current_position
        )
        if point is not None:
            block = self._snapshot_alignment_block()
            if block is not None:
                point = point // block * block
            if point > current_position:
                points.add(point)
        request.expect_snapshot_points = sorted(points)
        self._align_snapshot_points(request)

    def _format_branch_snapshot_counters(self) -> str:
        """Attribute reuse loss between missing snapshots and evicted pages.

        A flat cache hit rate means something different depending on whether
        branch points were never found or were found and not reused, so the
        skip reasons are reported alongside the totals.
        """
        skipped = self._branch_snapshots_skipped_total
        return (
            f"snapshot_pruned_tokens={self._snapshot_pruned_tokens_total} "
            f"page_pruned_tokens={self._page_pruned_tokens_total} "
            f"branch_snapshots_taken={self._branch_snapshots_taken_total} "
            f"branch_snapshots_skipped={sum(skipped.values())} "
            f"branch_snapshots_skipped_by_reason="
            f"{dict(sorted(skipped.items()))} "
            f"{self._format_inflight_prefix_counters()}"
        )

    @override
    def get_iteration_stats(self) -> Optional[KVCacheV2IterationStatsReport]:
        """Log recurrent-cache movement across V2 storage tiers."""
        report = super().get_iteration_stats()
        if report is None:
            return None

        region_groups = {
            group
            for region in self.region_layout.regions
            for group in self.get_region_group_ids(region.name)
        }
        pool_group_ids = sorted(
            {
                pool_group_id
                for life_cycle_id, (
                    pool_group_id,
                    _,
                    kind,
                ) in self._stats_life_cycle_metadata().items()
                if kind == "ssm" and life_cycle_id not in region_groups
            }
        )
        if not pool_group_ids:
            return report
        pool_group_reports = [
            report.by_pool_group[pool_group_id] for pool_group_id in pool_group_ids
        ]

        stats = [pool_group_report.stats for pool_group_report in pool_group_reports]
        evicted_blocks = sum(stat.iter_offload_blocks for stat in stats)
        evicted_bytes = sum(stat.iter_offload_bytes for stat in stats)
        onboarded_blocks = sum(stat.iter_onboard_blocks for stat in stats)
        onboarded_bytes = sum(stat.iter_onboard_bytes for stat in stats)
        dropped_blocks = sum(stat.iter_host_dropped_blocks for stat in stats)
        dropped_bytes = sum(stat.iter_host_dropped_bytes for stat in stats)
        has_movement = bool(evicted_blocks or onboarded_blocks or dropped_blocks)
        if has_movement:
            self._recurrent_evicted_blocks_total += evicted_blocks
            self._recurrent_onboarded_blocks_total += onboarded_blocks
            self._recurrent_dropped_blocks_total += dropped_blocks
        if self.mapping.rank == 0 and (has_movement or not self._recurrent_status_logged):
            logger.debug(
                f"[MambaHybridCacheManagerV2] recurrent cache status "
                f"rank={self.mapping.rank} pool_group_ids={pool_group_ids} "
                f"evicted_recurrent_blocks={evicted_blocks} "
                f"evicted_recurrent_bytes={evicted_bytes} "
                f"onboarded_recurrent_blocks={onboarded_blocks} "
                f"onboarded_recurrent_bytes={onboarded_bytes} "
                f"dropped_recurrent_blocks={dropped_blocks} "
                f"dropped_recurrent_bytes={dropped_bytes} "
                f"total_evicted_recurrent_blocks="
                f"{self._recurrent_evicted_blocks_total} "
                f"total_onboarded_recurrent_blocks="
                f"{self._recurrent_onboarded_blocks_total} "
                f"total_dropped_recurrent_blocks="
                f"{self._recurrent_dropped_blocks_total} "
                f"gpu_used_recurrent_blocks="
                f"{sum(stat.primary_used_num_blocks for stat in stats)} "
                f"gpu_free_recurrent_blocks="
                f"{sum(stat.primary_free_num_blocks for stat in stats)} "
                f"gpu_evictable_recurrent_blocks="
                f"{sum(stat.primary_evictable_num_blocks for stat in stats)} "
                f"host_used_recurrent_blocks="
                f"{sum(stat.secondary_used_num_blocks for stat in stats)} "
                f"host_free_recurrent_blocks="
                f"{sum(stat.secondary_free_num_blocks for stat in stats)} "
                f"{self._format_branch_snapshot_counters()}"
            )
            self._recurrent_status_logged = True
        return report

    @override
    def _iter_cache_buffers_for_invalid_check(self) -> Iterable[tuple[int, torch.Tensor]]:
        layout_policy = self._attention_cache_layout_policy
        if layout_policy is not None:
            # The policy's roles have role-specific dtypes and page geometries,
            # so scan each physical pool once through a page-major view instead
            # of a logical per-layer KV view.
            for buffer in layout_policy.iter_physical_pool_views(self):
                yield -1, buffer
        else:
            for global_layer_id, local_layer_id in self.layer_offsets.items():
                if self.is_local_recurrent_layer(local_layer_id):
                    continue
                # A layer group is a lifecycle, not a physical memory pool.
                # Differently sized attention buffers can share one
                # lifecycle, so scan every attention layer in this
                # diagnostic path.
                yield global_layer_id, KVCacheManagerV2.get_buffers(self, global_layer_id)

        for (layer_id, role), buffer in self._recurrent_buffers.items():
            if buffer is None:
                raise RuntimeError(
                    f"Recurrent buffer view was not bound: layer={layer_id}, role={role}"
                )
            # Recurrent roles have no attention guard page.
            yield -1, buffer

    @override
    def shutdown(self):
        if self._speculative_state is not None:
            self._speculative_state.shutdown()
        self._recurrent_buffers.clear()
        self.all_ssm_states = []
        self.all_conv_states = []
        self._steady_state_index_key = None
        self._last_dummy_flags = None
        self._dummy_request_mask_buffer = None
        self._dummy_request_mask_host = None
        self._generation_state_indices = None
        self._pp_commit_meta_buf = None
        self._branch_snapshot_points.clear()
        super().shutdown()


__all__ = [
    "MambaHybridCacheManagerV2",
]
