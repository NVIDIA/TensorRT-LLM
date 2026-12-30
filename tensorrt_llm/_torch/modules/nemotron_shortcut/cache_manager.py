# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Nemotron Shortcut GDP state and sparse-attention index pages for the hybrid executor.

Storage precision controls on Blackwell (SM100/SM103):
- Packed NVFP4 index keys: enabled by default (``TLLM_SHORTCUT_NVFP4_INDEX_KEY=1``) for
  aggregated serving when ``index_head_dim`` is in ``(64, 128, 256)`` and ``tokens_per_block``
  is in ``(32, 64, 128)``. Set ``TLLM_SHORTCUT_NVFP4_INDEX_KEY=0`` to store BF16 index keys.
  Disaggregated serving, unsupported layouts, and ``FORCE_DETERMINISTIC=1`` retain BF16.
- Automatic FP16 GDP state: enabled by default (``TLLM_SHORTCUT_GDP_STATE_FP16=1``) for
  aggregated replay-eligible serving when ``kv_cache_config.mamba_ssm_cache_dtype`` is ``auto``
  or ``None``. Set ``TLLM_SHORTCUT_GDP_STATE_FP16=0`` to retain FP32 native state. Explicit
  ``mamba_ssm_cache_dtype`` settings, disaggregated serving, and ``FORCE_DETERMINISTIC=1``
  disable automatic promotion.
"""

from __future__ import annotations

import math
import os
from dataclasses import replace
from typing import Any

import torch

from tensorrt_llm._torch.modules.mamba.cache_manager import Mamba2State
from tensorrt_llm._torch.pyexecutor.config_utils import (
    build_mamba_kv_cache_params,
    get_nemotron_shortcut_layer_masks,
    mamba_effective_tp_size,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role, _raise_on_every_rank
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
    _get_local_mamba_cache_layout,
    _is_disagg_context_server,
    _num_reserved_dummy_slots,
    resolve_mamba_base_geometry,
)
from tensorrt_llm._torch.recurrent_state_spec import RecurrentStateSpec
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor, get_size_in_bytes
from tensorrt_llm.bindings import DataType
from tensorrt_llm.runtime.kv_cache_manager_v2 import BufferConfig, DataRole, PageIndexMode

from .gdp_replay_region import GDP_REPLAY_REGION, GdpReplayRegion
from .gdp_replay_state import (
    TRACKER_BYTES,
    TRACKER_ROLE,
    GdpReplaySpec,
    GdpReplayState,
    announce_gdp_replay_spec,
    resolve_gdp_replay_spec,
)

NVFP4_INDEX_KEY_DIMS = (64, 128, 256)
NVFP4_INDEX_KEY_TOKENS_PER_BLOCK = (32, 64, 128)


def _is_sm100_or_sm103() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.get_device_capability() in ((10, 0), (10, 3))
    except (AttributeError, RuntimeError):
        return False


def nvfp4_index_key_enabled() -> bool:
    """Store sparse-attention index keys in packed NVFP4 (9/16 bytes/dim) when enabled.

    Exists because NVFP4 index keys reduce index-cache bandwidth and capacity by ~3.5x on
    SM100/SM103; default is on (``1``) on SM100/SM103; set ``TLLM_SHORTCUT_NVFP4_INDEX_KEY=0`` or
    ``FORCE_DETERMINISTIC=1`` to store BF16 index keys.
    """
    return (
        _is_sm100_or_sm103()
        and os.environ.get("TLLM_SHORTCUT_NVFP4_INDEX_KEY", "1") == "1"
        and os.environ.get("FORCE_DETERMINISTIC", "0") != "1"
    )


def auto_fp16_gdp_state_enabled() -> bool:
    """Promote automatic FP32 GDP state to FP16 when GDP replay decode is active.

    Exists to halve GDP recurrent-state memory and decode bandwidth under replay decode with
    shared-value stochastic rounding on SM100/SM103; default is on (``1``); set
    ``TLLM_SHORTCUT_GDP_STATE_FP16=0`` or ``FORCE_DETERMINISTIC=1`` to retain FP32 state.
    """
    return (
        _is_sm100_or_sm103()
        and os.environ.get("TLLM_SHORTCUT_GDP_STATE_FP16", "1") == "1"
        and os.environ.get("FORCE_DETERMINISTIC", "0") != "1"
    )


def nvfp4_index_key_supported(
    index_dim: int,
    tokens_per_block: int,
    *,
    is_disagg: bool = False,
) -> bool:
    """Return True when packed NVFP4 index keys are enabled and supported for this layout."""
    return (
        not is_disagg
        and nvfp4_index_key_enabled()
        and index_dim in NVFP4_INDEX_KEY_DIMS
        and tokens_per_block in NVFP4_INDEX_KEY_TOKENS_PER_BLOCK
    )


#: The FP32 words that follow the E4M3 index keys of a token in an FP8 cache: the scales of
#: the index key, the K row and the V row, and one pad word.
FP8_INDEX_SCALE_BYTES = 4 * torch.float32.itemsize


def index_key_bytes_per_token(
    index_dim: int,
    *,
    kv_dtype: DataType | None = None,
    nvfp4: bool | None = None,
    tokens_per_block: int = 32,
    is_disagg: bool = False,
) -> int:
    """Bytes of one token in an attention layer's INDEX_KEY page.

    An FP8 cache (`kv_dtype`) packs an E4M3 index key with the FP32 scales of the token
    (`FP8_INDEX_SCALE_BYTES`). Other caches keep a BF16 index key, or a packed NVFP4 index key
    where `nvfp4_index_key_supported` holds. A layer without index keys (`index_dim` 0) has no
    page.
    """
    if index_dim <= 0:
        return 0
    if kv_dtype == DataType.FP8:
        return index_dim + FP8_INDEX_SCALE_BYTES
    use_nvfp4 = (
        nvfp4_index_key_supported(index_dim, tokens_per_block, is_disagg=is_disagg)
        if nvfp4 is None
        else nvfp4
    )
    if use_nvfp4 and index_dim % 16 == 0:
        return index_dim // 2 + index_dim // 16
    return index_dim * torch.bfloat16.itemsize


def get_nemotron_shortcut_cache_params(
    config: Any, *, spec_config: Any = None, quant_config: Any = None
) -> Any:
    """Express the packed Householder histories and one [head, V, K] state per GDP block."""
    config = getattr(config, "text_config", None) or config
    attention, recurrent = get_nemotron_shortcut_layer_masks(config)
    value_width = config.gdp_num_heads * config.gdp_head_dim
    # The hybrid manager sizes its conv plane as value_width + 2 * n_groups * key_head_dim.
    groups, remainder = divmod(config.gdp_conv_dim - value_width, 2 * config.gdp_key_head_dim)
    if groups < 0 or remainder:
        raise ValueError("GDP convolution width cannot be represented by the hybrid cache manager")
    return build_mamba_kv_cache_params(
        config,
        state_size=config.gdp_key_head_dim,
        conv_kernel=config.gdp_conv_kernel,
        num_heads=config.gdp_num_heads,
        n_groups=groups,
        head_dim=config.gdp_head_dim,
        mamba_mask=recurrent,
        target_full_attn_mask=attention,
        spec_config=spec_config,
        quant_config=quant_config,
    )


def _extract_recurrent_geometry(
    *, state_layout: Any = None, mamba_params: Any = None
) -> tuple[torch.dtype, torch.dtype, int, int, int] | None:
    if state_layout is not None:
        if (
            not state_layout.conv_state_shape
            or len(state_layout.ssm_state_shape) < 3
            or state_layout.conv_state_dtype is None
        ):
            return None
        return (
            state_layout.conv_state_dtype,
            state_layout.ssm_state_dtype,
            int(state_layout.conv_state_shape[-1]) + 1,
            int(state_layout.ssm_state_shape[1]),
            int(state_layout.ssm_state_shape[2]),
        )
    if mamba_params is not None:
        return (
            mamba_params.dtype,
            mamba_params.mamba_ssm_cache_dtype or mamba_params.dtype,
            int(mamba_params.conv_kernel),
            int(mamba_params.head_dim),
            int(mamba_params.state_size),
        )
    raise ValueError(
        "NemotronShortcutCacheManager requires exactly one of 'state_layout' or 'mamba_params'"
    )


def _should_auto_promote_fp16_gdp_state(
    probe_spec: Any,
    ssm_dtype: torch.dtype,
    kv_cache_config: Any,
    *,
    is_disagg: bool,
) -> bool:
    """Promote default FP32 GDP state to FP16 only on non-disaggregated replay servers."""
    configured = getattr(kv_cache_config, "mamba_ssm_cache_dtype", "auto")
    return (
        not is_disagg
        and probe_spec is not None
        and ssm_dtype == torch.float32
        and configured in (None, "auto")
        and auto_fp16_gdp_state_enabled()
    )


def _resolve_replay_spec_with_fp16_promotion(
    text_cfg: Any,
    *,
    mapping: Any,
    spec_config: Any,
    kv_cache_config: Any,
    conv_dtype: torch.dtype,
    ssm_dtype: torch.dtype,
    conv_kernel: int,
    head_dim: int,
    state_size: int,
    is_draft: bool,
    is_disagg: bool,
) -> tuple[GdpReplaySpec | None, str | None, torch.dtype, bool]:
    """Resolve GDP replay spec and auto-promote eligible FP32 states to FP16."""
    spec, off_reason = resolve_gdp_replay_spec(
        text_cfg,
        mapping=mapping,
        spec_config=spec_config,
        kv_cache_config=kv_cache_config,
        conv_dtype=conv_dtype,
        ssm_dtype=ssm_dtype,
        conv_kernel=conv_kernel,
        head_dim=head_dim,
        state_size=state_size,
        is_draft=is_draft,
        is_disagg=is_disagg,
    )
    if not _should_auto_promote_fp16_gdp_state(
        spec, ssm_dtype, kv_cache_config, is_disagg=is_disagg
    ):
        return spec, off_reason, ssm_dtype, False
    promoted_dtype = torch.float16
    spec, off_reason = resolve_gdp_replay_spec(
        text_cfg,
        mapping=mapping,
        spec_config=spec_config,
        kv_cache_config=kv_cache_config,
        conv_dtype=conv_dtype,
        ssm_dtype=promoted_dtype,
        conv_kernel=conv_kernel,
        head_dim=head_dim,
        state_size=state_size,
        is_draft=is_draft,
        is_disagg=is_disagg,
    )
    return spec, off_reason, promoted_dtype, True


def _resolve_replay_state_for_estimate(
    model_config: Any,
    mapping: Any,
    *,
    kv_cache_config: Any,
    spec_config: Any,
    is_draft: bool,
    is_disagg: bool,
    use_separate_draft_kv_cache: bool,
) -> tuple[Any, int, torch.dtype | None, torch.dtype | None]:
    if spec_config is None or kv_cache_config is None:
        return None, 0, None, None
    source, layers, _ = _get_local_mamba_cache_layout(
        model_config,
        mapping,
        spec_config=spec_config,
        is_draft=is_draft,
        use_separate_draft_kv_cache=use_separate_draft_kv_cache,
    )
    if not layers:
        return None, 0, None, None
    if isinstance(source, RecurrentStateSpec):
        geom = resolve_mamba_base_geometry(source, mapping, is_disagg=is_disagg)
        extracted = _extract_recurrent_geometry(state_layout=geom)
    else:
        extracted = _extract_recurrent_geometry(mamba_params=source)
    if extracted is None:
        return None, 0, None, None
    conv_dtype, declared_ssm_dtype, conv_kernel, head_dim, state_size = extracted
    config = model_config.pretrained_config
    text_cfg = getattr(config, "text_config", None) or config
    spec, _, resolved_ssm_dtype, _ = _resolve_replay_spec_with_fp16_promotion(
        text_cfg,
        mapping=mapping,
        spec_config=spec_config,
        kv_cache_config=kv_cache_config,
        conv_dtype=conv_dtype,
        ssm_dtype=declared_ssm_dtype,
        conv_kernel=conv_kernel,
        head_dim=head_dim,
        state_size=state_size,
        is_draft=is_draft,
        is_disagg=is_disagg,
    )
    return spec, layers, declared_ssm_dtype, resolved_ssm_dtype


class NemotronShortcutCacheManager(MambaHybridCacheManagerV2):
    """Paged attention K/V, index-key pages, and independent GDP state slots.

    BF16 and NVFP4 caches keep BF16 index keys, or packed NVFP4 index keys where
    `nvfp4_index_key_supported` holds. An FP8 cache keeps E4M3 K/V pages and one packed
    INDEX_KEY page per block: E4M3 index keys with the FP32 index-key, K and V scales of each
    token.
    """

    _supports_mixed_precision_kv = False
    # Replay planes in slots of their own (with block reuse or FP32/FP16 mismatch); declared during
    # base construction.
    _gdp_replay_region: GdpReplayRegion | None = None

    def __init__(
        self,
        *,
        model_config: Any,
        dtype: DataType,
        model: torch.nn.Module | None = None,
        sparse_attention_config: Any = None,
        state_layout: Any = None,
        mamba_params: Any = None,
        **kwargs: Any,
    ) -> None:
        del model, sparse_attention_config
        config = model_config.pretrained_config
        config = getattr(config, "text_config", None) or config
        if dtype not in (DataType.BF16, DataType.NVFP4, DataType.FP8):
            raise ValueError("Nemotron Shortcut supports BF16, NVFP4 and FP8 attention KV caches")
        mapping = kwargs["mapping"]
        kv_cache_config = kwargs["kv_cache_config"]
        tokens_per_block = int(kwargs["tokens_per_block"])
        spec_config = kwargs.get("spec_config")
        is_draft = bool(kwargs.get("is_draft", False))
        is_disagg = bool(kwargs.get("is_disagg", False))
        self.index_key_dim = config.index_head_dim if config.index_topk is not None else 0
        # An FP8 cache keeps its index keys in the packed FP8 index page.
        self.nvfp4_index_key = dtype != DataType.FP8 and nvfp4_index_key_supported(
            self.index_key_dim, tokens_per_block, is_disagg=is_disagg
        )
        self._index_key_bpt = index_key_bytes_per_token(
            self.index_key_dim, kv_dtype=dtype, nvfp4=self.nvfp4_index_key
        )

        recurrent_geom = _extract_recurrent_geometry(
            state_layout=state_layout, mamba_params=mamba_params
        )

        if recurrent_geom is None:
            self._gdp_replay_spec = None
        else:
            conv_dtype, ssm_dtype, conv_kernel, head_dim, state_size = recurrent_geom
            # Only auto-promote FP32 -> FP16 when GDP replay is actually eligible; non-replay
            # deployments silently stay in FP32 without crashing.
            spec, off_reason, ssm_dtype, promoted = _resolve_replay_spec_with_fp16_promotion(
                config,
                mapping=mapping,
                spec_config=spec_config,
                kv_cache_config=kv_cache_config,
                conv_dtype=conv_dtype,
                ssm_dtype=ssm_dtype,
                conv_kernel=conv_kernel,
                head_dim=head_dim,
                state_size=state_size,
                is_draft=is_draft,
                is_disagg=is_disagg,
            )
            if promoted:
                if state_layout is not None:
                    state_layout = replace(state_layout, ssm_state_dtype=torch.float16)
                elif mamba_params is not None:
                    mamba_params = replace(mamba_params, mamba_ssm_cache_dtype=torch.float16)
            announce_gdp_replay_spec(spec, off_reason)
            self._gdp_replay_spec = spec
            if (
                ssm_dtype == torch.float16
                and self._gdp_replay_spec is None
                and not is_draft
                and not _is_disagg_context_server(is_disagg)
            ):
                raise ValueError(
                    "An FP16 GDP state (kv_cache_config.mamba_ssm_cache_dtype=float16) needs the "
                    "GDP replay decode, which is off here; the log gives the reason."
                )
        self._gdp_replay_sizing_only = bool(kwargs.get("is_estimating_kv_cache", False))
        # Requests whose replay planes this manager has set up (local prefill or hand-off).
        self._gdp_replay_ready: set[int] = set()
        super().__init__(
            pretrained_config=config,
            dtype=dtype,
            state_layout=state_layout,
            mamba_params=mamba_params,
            conv_section_widths=config.gdp_conv_section_widths,
            **kwargs,
        )

    @property
    def commits_every_generation_step(self) -> bool:
        """Commit GDP replay trackers on draft-free generation steps as well."""
        return self._gdp_replay_spec is not None and self.local_num_mamba_layers > 0

    def _initialize_spec_state(self) -> Mamba2State | GdpReplayState | None:
        if self._gdp_replay_spec is not None:
            return GdpReplayState(
                self._gdp_replay_spec, compile_rows=not self._gdp_replay_sizing_only
            )
        # GDP records a complete convolution window and recurrent state per
        # candidate. The executor promotes the accepted pair for each request.
        return Mamba2State() if self.spec_config is not None else None

    def _region_providers(self):
        providers = super()._region_providers()
        spec = self._gdp_replay_spec
        if spec is None or not spec.own_slots or not self.mamba_pp_layers:
            return providers
        self._gdp_replay_region = GdpReplayRegion(
            spec,
            [self.layer_offsets[layer] for layer in self.mamba_pp_layers],
            self._index_mapper_capacity,
            self.kv_cache_config.max_util_for_resume,
        )
        return (*providers, self._gdp_replay_region)

    def _get_recurrent_buffer_configs(self, global_layer_id: int) -> list[BufferConfig]:
        buffers = super()._get_recurrent_buffer_configs(global_layer_id)
        spec = self._gdp_replay_spec
        if spec is None or spec.own_slots:
            return buffers
        # Every replay plane shares the slot lifecycle, so it follows the request's state slot.
        buffers += [BufferConfig(role=role, size=size) for role, size in spec.plane_bytes().items()]
        if global_layer_id == self.mamba_pp_layers[0]:
            buffers.append(BufferConfig(role=TRACKER_ROLE, size=TRACKER_BYTES))
        return buffers

    def _setup_model_state(self) -> None:
        spec = self._gdp_replay_spec
        if spec is not None and self.local_num_mamba_layers:
            region = self._gdp_replay_region
            if region is not None:
                region.bind(
                    self.get_region_group_ids(GDP_REPLAY_REGION),
                    self._host_state_indices.shape[0],
                    self.cuda_state_indices.device,
                )
            planes = spec.planes()
            layers = [
                {
                    role: self._get_state_buffer(self.layer_offsets[layer], role, dtype, shape)
                    for role, (dtype, shape) in planes.items()
                }
                for layer in self.mamba_pp_layers
            ]
            trackers = self._get_state_buffer(
                self.layer_offsets[self.mamba_pp_layers[0]], TRACKER_ROLE, torch.int32, [4]
            )
            assert isinstance(self._speculative_state, GdpReplayState)
            self._speculative_state.bind_planes(layers, trackers)
        super()._setup_model_state()

    def _setup_state_indices(self, requests, num_contexts: int = 0) -> None:
        super()._setup_state_indices(requests, num_contexts)
        if self._gdp_replay_region is not None and self.local_num_mamba_layers:
            self._gdp_replay_region.prepare(requests, self.kv_cache_map)

    def prepare_resources(self, scheduled_batch) -> None:
        super().prepare_resources(scheduled_batch)
        if self._gdp_replay_spec is None or not self.local_num_mamba_layers:
            return
        region = self._gdp_replay_region
        ready = self._gdp_replay_ready
        if region is None:
            for request in scheduled_batch.context_requests:
                if not request.is_disagg_generation_init_state:
                    ready.add(request.py_request_id)
        generation = scheduled_batch.generation_requests
        if not generation:
            return
        arrived = [
            request.py_request_id
            for request in generation
            if not request.is_dummy and request.py_request_id not in ready
        ]
        assert isinstance(self._speculative_state, GdpReplayState)
        if arrived:
            state_slots = [self._request_id_to_state_index[request_id] for request_id in arrived]
            replay_slots = region.slots(arrived) if region is not None else state_slots
            self._speculative_state.hand_off(state_slots, replay_slots)
            ready.update(arrived)
        self._speculative_state.stage(
            region.cuda_indices if region is not None else self.cuda_state_indices,
            self._dummy_request_mask,
            len(scheduled_batch.context_requests),
            len(generation),
        )

    def free_resources(self, request, pin_on_release: bool = False) -> None:
        self._gdp_replay_ready.discard(request.py_request_id)
        if self._gdp_replay_region is not None:
            self._gdp_replay_region.release(request.py_request_id)
        super().free_resources(request, pin_on_release)

    def shutdown(self) -> None:
        if self._gdp_replay_region is not None:
            self._gdp_replay_region.shutdown()
        super().shutdown()

    def page_table_spec(self):
        spec = super().page_table_spec()
        if self._gdp_replay_spec is None:
            return spec
        return replace(
            spec, untransferred_roles=spec.untransferred_roles | self._gdp_replay_roles()
        )

    def get_disagg_ignored_roles(self):
        roles = super().get_disagg_ignored_roles()
        return roles | self._gdp_replay_roles() if self._gdp_replay_spec is not None else roles

    def _gdp_replay_roles(self) -> frozenset[DataRole]:
        assert self._gdp_replay_spec is not None
        return frozenset((*self._gdp_replay_spec.planes(), TRACKER_ROLE))

    @classmethod
    def get_cache_size_per_token(
        cls,
        model_config: Any,
        mapping: Any,
        *,
        max_batch_size: int,
        kv_cache_config: Any,
        **kwargs: Any,
    ) -> tuple[int, int]:
        return super().get_cache_size_per_token(
            model_config,
            mapping,
            max_batch_size=max_batch_size,
            kv_cache_config=kv_cache_config,
            _nemotron_kv_cache_config=kv_cache_config,
            **kwargs,
        )

    def _get_reserved_device_bytes(self) -> int:
        reserved = super()._get_reserved_device_bytes()
        spec = self._gdp_replay_spec
        if spec is not None and self.local_num_mamba_layers:
            reserved += GdpReplayState.metadata_bytes(
                spec, self.local_num_mamba_layers, self._state_layout.state_index_capacity
            )
        return reserved

    def _sync_gpu_quota_across_ranks(self, quota: int, max_util_for_resume: float) -> int:
        synced_quota = super()._sync_gpu_quota_across_ranks(quota, max_util_for_resume)
        if self.mapping.world_size > 1:
            floor_error: ValueError | None = None
            try:
                self._validate_minimum_live_gpu_quota(synced_quota)
            except ValueError as error:
                floor_error = error
            _raise_on_every_rank(
                floor_error,
                self.mapping,
                "Validating the minimum live GPU KV cache quota",
            )
        return synced_quota

    @classmethod
    def _extra_state_bytes_per_rank(cls, model_config: Any, mapping: Any, **kwargs: Any) -> int:
        kv_cache_config = kwargs.get("kv_cache_config") or kwargs.get("_nemotron_kv_cache_config")
        spec, layers, declared_ssm_dtype, resolved_ssm_dtype = _resolve_replay_state_for_estimate(
            model_config,
            mapping,
            kv_cache_config=kv_cache_config,
            spec_config=kwargs.get("spec_config"),
            is_draft=bool(kwargs.get("is_draft", False)),
            is_disagg=bool(kwargs.get("is_disagg", False)),
            use_separate_draft_kv_cache=bool(kwargs.get("use_separate_draft_kv_cache", False)),
        )
        if spec is None:
            return 0
        # Price native slots from the resolved dtype before branching on replay slot ownership.
        native_delta = 0
        if (
            declared_ssm_dtype is not None
            and resolved_ssm_dtype is not None
            and resolved_ssm_dtype != declared_ssm_dtype
        ):
            native_delta = (
                layers
                * spec.heads
                * spec.value_dim
                * spec.key_dim
                * (resolved_ssm_dtype.itemsize - declared_ssm_dtype.itemsize)
            )
        if spec.own_slots:
            return native_delta
        return native_delta + layers * sum(spec.plane_bytes().values()) + TRACKER_BYTES

    @classmethod
    def _estimate_fixed_region_bytes(
        cls,
        model_config: Any,
        mapping: Any,
        *,
        max_batch_size: int,
        kv_cache_config: Any,
        **kwargs: Any,
    ) -> int:
        spec, layers, _, _ = _resolve_replay_state_for_estimate(
            model_config,
            mapping,
            kv_cache_config=kv_cache_config,
            spec_config=kwargs.get("spec_config"),
            is_draft=bool(kwargs.get("is_draft", False)),
            is_disagg=bool(kwargs.get("is_disagg", False)),
            use_separate_draft_kv_cache=bool(kwargs.get("use_separate_draft_kv_cache", False)),
        )
        if spec is None or not spec.own_slots:
            return 0
        return GdpReplayRegion.estimate_fixed_bytes(
            spec, layers, mapping, max_batch_size, kv_cache_config.max_util_for_resume, **kwargs
        )

    @classmethod
    def _estimate_reserved_device_bytes(
        cls,
        model_config: Any,
        mapping: Any,
        *,
        max_batch_size: int,
        kv_cache_config: Any,
        **kwargs: Any,
    ) -> int:
        reserved = super()._estimate_reserved_device_bytes(
            model_config,
            mapping,
            max_batch_size=max_batch_size,
            kv_cache_config=kv_cache_config,
            **kwargs,
        )
        spec, layers, _, _ = _resolve_replay_state_for_estimate(
            model_config,
            mapping,
            kv_cache_config=kv_cache_config,
            spec_config=kwargs.get("spec_config"),
            is_draft=bool(kwargs.get("is_draft", False)),
            is_disagg=bool(kwargs.get("is_disagg", False)),
            use_separate_draft_kv_cache=bool(kwargs.get("use_separate_draft_kv_cache", False)),
        )
        if spec is None or not layers:
            return reserved
        state_index_capacity = max_batch_size + _num_reserved_dummy_slots(
            kwargs.get("spec_config"),
            max_batch_size,
            mapping,
            int(kwargs.get("num_reserved_index_slots") or 0),
        )
        return reserved + GdpReplayState.metadata_bytes(spec, layers, state_index_capacity)

    @classmethod
    def _estimate_attention_cache_cost(
        cls, model_config: Any, mapping: Any, *, tokens_per_block: int = 32, **kwargs: Any
    ) -> tuple[int, int, int]:
        config = model_config.pretrained_config
        config = getattr(config, "text_config", None) or config
        _, _, layer_count = _get_local_mamba_cache_layout(
            model_config,
            mapping,
            spec_config=kwargs.get("spec_config"),
            is_draft=kwargs.get("is_draft", False),
            use_separate_draft_kv_cache=kwargs.get("use_separate_draft_kv_cache", False),
        )
        # One complete KV head is replicated when TP exceeds the number of KV heads.
        tp = mamba_effective_tp_size(mapping)
        kv_heads = max(1, config.num_key_value_heads // tp)
        index_dim = config.index_head_dim if config.index_topk is not None else 0
        kv_elements = 2 * kv_heads * config.head_dim
        if model_config.quant_config and model_config.quant_config.quant_mode.has_fp4_kv_cache():
            kv_dtype = DataType.NVFP4
            kv_bytes = get_size_in_bytes(kv_elements, DataType.NVFP4)
            kv_bytes += cls.calculate_scaling_factor_size_bytes(kv_elements, 16, DataType.FP8)
        elif model_config.quant_config and model_config.quant_config.quant_mode.has_fp8_kv_cache():
            kv_dtype = DataType.FP8
            kv_bytes = get_size_in_bytes(kv_elements, DataType.FP8)
        else:
            kv_dtype = DataType.BF16
            kv_bytes = get_size_in_bytes(kv_elements, DataType.BF16)
        idx_bpt = index_key_bytes_per_token(
            index_dim,
            kv_dtype=kv_dtype,
            tokens_per_block=tokens_per_block,
            is_disagg=bool(kwargs.get("is_disagg", False)),
        )
        return layer_count * (kv_bytes + idx_bpt), 0, 0

    def get_index_k_buffer(
        self,
        layer_idx: int,
        *,
        num_heads: int = 1,
        head_dim: int,
        dtype: torch.dtype | DataType | str = torch.bfloat16,
        kv_layout: str = "NHD",
    ) -> torch.Tensor | None:
        if self.nvfp4_index_key and dtype == torch.bfloat16 and head_dim == self.index_key_dim:
            head_dim = self._index_key_bpt
            dtype = torch.uint8
        return super().get_index_k_buffer(
            layer_idx, num_heads=num_heads, head_dim=head_dim, dtype=dtype, kv_layout=kv_layout
        )

    def _get_view_by_role_and_layer(
        self,
        layer_idx: int,
        roles: tuple[DataRole, ...],
        *,
        dtype: torch.dtype,
        page_shape: list[int],
    ) -> torch.Tensor:
        """Return a zero-copy strided view of one layer's selected roles across the pool.

        The view has shape [slots, roles, *page_shape] and preserves the physical
        slot stride when layers or roles share a pool. Selected roles must be
        adjacent and equal-sized; expanded page mappings are unsupported.
        """
        if not roles:
            raise ValueError("A slot view requires at least one role")
        layer_offset = self.layer_offsets[layer_idx]
        first_role = roles[0]
        address = self.impl.get_mem_pool_base_address(
            layer_offset, first_role, PageIndexMode.SHARED
        )
        page_stride = self.impl.get_page_stride(layer_offset, first_role)
        expected_stride = math.prod(page_shape) * dtype.itemsize
        if page_stride != expected_stride:
            raise RuntimeError(
                f"Slot-view page stride mismatch: expected {expected_stride}, got {page_stride}"
            )
        for offset, role in enumerate(roles[1:], start=1):
            role_address = self.impl.get_mem_pool_base_address(
                layer_offset, role, PageIndexMode.SHARED
            )
            if (
                role_address != address + offset * page_stride
                or self.impl.get_page_stride(layer_offset, role) != page_stride
            ):
                raise RuntimeError(f"Slot-view roles are not adjacent equal-sized pages: {roles}")

        converter = self.impl.get_page_index_converter(layer_offset, first_role)
        scale = int(converter.scale)
        if scale < len(roles):
            raise RuntimeError(
                f"Invalid slot-view page-index scale: {scale} for {len(roles)} roles"
            )
        if int(converter.expansion) != 1:
            raise RuntimeError("Slot views do not support expanded page indices")
        page_upper = self.impl.get_page_index_upper_bound(layer_offset, first_role)
        num_pages_with_offset = page_upper + int(converter.layer_offset)
        if num_pages_with_offset % scale != 0:
            raise RuntimeError("Slot-view page mapping is inconsistent")
        view = convert_to_torch_tensor(
            TensorWrapper(address, dtype, [num_pages_with_offset // scale, scale, *page_shape])
        )
        return view[:, : len(roles)]

    def get_bf16_kv_buffers(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """BF16 K and V views in HND order, indexed by lifecycle slot."""
        if self.dtype != DataType.BF16:
            raise ValueError("BF16 K/V views require a BF16 KV cache")
        local = self.layer_offsets[layer_idx]
        heads = self.num_kv_heads_per_layer[local]
        dim = self.head_dim_per_layer[local]
        kv = self._get_view_by_role_and_layer(
            layer_idx,
            (Role.KEY, Role.VALUE),
            dtype=torch.bfloat16,
            page_shape=[heads, self.tokens_per_block, dim],
        )
        return kv[:, 0], kv[:, 1]

    def get_nvfp4_kv_buffers(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Packed K/V data and block scales in HND order, indexed by lifecycle slot."""
        if self.dtype != DataType.NVFP4:
            raise ValueError("NVFP4 data and scale views require an NVFP4 KV cache")
        local = self.layer_offsets[layer_idx]
        heads = self.num_kv_heads_per_layer[local]
        dim = self.head_dim_per_layer[local]
        data = self._get_view_by_role_and_layer(
            layer_idx,
            (Role.KEY, Role.VALUE),
            dtype=torch.uint8,
            page_shape=[heads, self.tokens_per_block, dim // 2],
        )
        scales = self._get_view_by_role_and_layer(
            layer_idx,
            (Role.KEY_BLOCK_SCALE, Role.VALUE_BLOCK_SCALE),
            dtype=torch.uint8,
            page_shape=[heads, self.tokens_per_block, dim // 16],
        )
        return data, scales

    def get_fp8_kv_buffers(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """E4M3 K and V views in HND order, indexed by lifecycle slot.

        The FP32 scales of each token live in its INDEX_KEY page (`get_fp8_index_page`).
        """
        if self.dtype != DataType.FP8:
            raise ValueError("FP8 K/V views require an FP8 KV cache")
        local = self.layer_offsets[layer_idx]
        heads = self.num_kv_heads_per_layer[local]
        dim = self.head_dim_per_layer[local]
        kv = self._get_view_by_role_and_layer(
            layer_idx,
            (Role.KEY, Role.VALUE),
            dtype=torch.float8_e4m3fn,
            page_shape=[heads, self.tokens_per_block, dim],
        )
        return kv[:, 0], kv[:, 1]

    def get_fp8_index_page(self, layer_idx: int) -> torch.Tensor | None:
        """The packed INDEX_KEY pages of an FP8 cache, indexed by lifecycle slot.

        The view is uint8 `[slots, tokens_per_block, 1, index_dim + FP8_INDEX_SCALE_BYTES]`,
        which counts the bytes of a page. The family kernels that write and read the pages
        define how the bytes inside a page are laid out. None when the layer has no index keys.
        """
        if self.dtype != DataType.FP8:
            raise ValueError("Packed FP8 index pages require an FP8 KV cache")
        return self.get_index_k_buffer(layer_idx, head_dim=self._index_key_bpt, dtype=torch.uint8)

    def _extra_buffers_per_layer(self, *, tokens_per_block: int) -> dict[int, list[BufferConfig]]:
        if not self.index_key_dim:
            return {}
        size = self._index_key_bpt * tokens_per_block
        return {
            local: [BufferConfig(role=Role.INDEX_KEY, size=size, coalescing_group=3)]
            for local in range(self.num_local_layers)
            if not self.is_local_recurrent_layer(local)
        }

    def get_layer_bytes_per_token(self, local_layer_idx: int, data_role: Role) -> int:
        index_bytes = 0 if self.is_local_recurrent_layer(local_layer_idx) else self._index_key_bpt
        if data_role == Role.INDEX_KEY:
            return index_bytes
        base = super().get_layer_bytes_per_token(local_layer_idx, data_role)
        return base + index_bytes if data_role == Role.ALL else base

    def _attention_cache_bytes_per_token(self) -> int:
        return sum(
            self.get_layer_bytes_per_token(i, Role.ALL) for i in range(self.num_local_layers)
        )
