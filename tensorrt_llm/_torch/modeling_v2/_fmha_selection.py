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

"""Modeling V2 helpers for FMHA library sets, offline perf-table selectors, and op dispatch."""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch

from tensorrt_llm._torch.attention.backends.fmha.global_selector import (
    FMHA_GLOBAL_CACHE_PATH_ENV,
    FMHA_GLOBAL_SELECTOR_ENV,
    FMHA_PERF_TABLE_PATH_ENV,
    GlobalFmhaSelector,
    default_perf_tables_dir,
)
from tensorrt_llm._torch.attention.backends.fmha.interface import Fmha, FmhaCompileCost
from tensorrt_llm._torch.attention.backends.fmha.manager import FmhaManager
from tensorrt_llm._torch.attention.backends.fmha.selection import FmhaSelectionPolicy, FmhaSelector
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    PredefinedAttentionMask,
    RopeParams,
)
from tensorrt_llm._torch.attention.backends.sparse.params import SparseRuntimeParams
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.functional import AttentionMaskType, PositionEmbeddingType
from tensorrt_llm.quantization.mode import QuantMode

DEFAULT_FMHA_RULES_FILENAME = "fmha_rules.json"
DEFAULT_FMHA_PERF_TABLES_DIRNAME = "fmha_perf_tables"
FMHA_MAX_COMPILE_COST_ENV = "TRTLLM_FMHA_MAX_COMPILE_COST"

_MAX_THOP_DISPATCHER_ENTRIES = 512
_THOP_DISPATCHER_LOCK = threading.Lock()
_THOP_DISPATCHER_CACHE: OrderedDict[tuple[Any, ...], tuple[_FlatLayerAdapter, FmhaManager]] = (
    OrderedDict()
)


def _env_flag_enabled(env_name: str) -> bool:
    return os.environ.get(env_name, "").strip().lower() in ("1", "true", "yes")


def _resolve_compile_cost(
    max_compile_cost: FmhaCompileCost | str | None,
) -> FmhaCompileCost:
    if isinstance(max_compile_cost, FmhaCompileCost):
        return max_compile_cost
    raw = (
        max_compile_cost
        if max_compile_cost is not None
        else os.environ.get(FMHA_MAX_COMPILE_COST_ENV, "").strip()
    )
    if not raw:
        return FmhaCompileCost.FAST_JIT
    normalized = raw.strip().lower()
    mapping = {
        "prebuilt": FmhaCompileCost.PREBUILT,
        "fast_jit": FmhaCompileCost.FAST_JIT,
        "slow_jit": FmhaCompileCost.SLOW_JIT,
    }
    if normalized not in mapping:
        raise ValueError(
            f"Unsupported FMHA max_compile_cost {raw!r}; expected one of {sorted(mapping)}."
        )
    return mapping[normalized]


@dataclass(frozen=True)
class ModelingV2FmhaConfig:
    """Resolved FMHA candidate library set and selection policy for a Modeling V2 target.

    Unpack :meth:`attention_kwargs` into ``create_attention(...)`` or
    ``TrtllmAttention(...)``, or unpack :meth:`thop_attention_kwargs` into
    ``thop_attention(...)`` alongside ``attn_metadata`` to configure both the
    candidate library set and the selector (``FmhaSelectionPolicy`` or
    ``GlobalFmhaSelector``) in one step.
    """

    fmha_libs: tuple[str | type[Fmha], ...] | None = None
    fmha_selector: FmhaSelector | None = None
    use_fmha_libs_env: bool = True

    @property
    def has_selector(self) -> bool:
        """Whether this configuration carries an active FMHA selector."""
        return self.fmha_selector is not None

    def attention_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments accepted by ``create_attention`` and ``TrtllmAttention``."""
        return {
            "fmha_libs": None if self.fmha_libs is None else list(self.fmha_libs),
            "use_fmha_libs_env": self.use_fmha_libs_env,
            "fmha_selector": self.fmha_selector,
        }

    def thop_attention_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments accepted by ``catalog.attention.thop_attention``."""
        return {"fmha_config": self}


def load_target_fmha_config(
    target_path: str | Path,
    *,
    fmha_libs: Sequence[str | type[Fmha]] | None = None,
    extra_libs: Sequence[str | type[Fmha]] = (),
    rules_filename: str = DEFAULT_FMHA_RULES_FILENAME,
    perf_tables_path: str | Path | None = None,
    perf_tables_dirname: str = DEFAULT_FMHA_PERF_TABLES_DIRNAME,
    use_global_selector: bool | None = None,
    max_compile_cost: FmhaCompileCost | str | None = None,
    compile_cost_tie_break_margin: float = 0.02,
    allow_extrapolation: bool = True,
    env_fingerprint: str | None = None,
    use_fmha_libs_env: bool = True,
    missing_ok: bool = False,
) -> ModelingV2FmhaConfig:
    """Load a Modeling V2 target's FMHA rules, offline perf tables, and candidate library set.

    Args:
        target_path: Either the target directory containing ``fmha_rules.json``
            and/or ``fmha_perf_tables/`` (for example ``Path(__file__).resolve().parent``)
            or a direct path to a JSON rule file.
        fmha_libs: Explicit base FMHA candidate list overriding ``policy.fmha_libs``.
            When omitted, ``policy.fmha_libs`` from the rule file is used.
        extra_libs: Target-owned unregistered ``Fmha`` subclasses or library names
            prepended ahead of the resolved base list (deduplicated).
        rules_filename: Rule filename looked up when ``target_path`` is a directory.
        perf_tables_path: Optional directory or JSON file of per-backend 2D offline
            perf tables. Overrides target-local ``fmha_perf_tables/`` and env vars.
        perf_tables_dirname: Subdirectory name looked up inside ``target_path``
            when ``target_path`` is a directory and ``perf_tables_path`` is None.
        use_global_selector: Controls wrapping into :class:`GlobalFmhaSelector`.
            ``None`` (default) enables it automatically when perf tables are found
            or ``TRTLLM_FMHA_GLOBAL_SELECTOR=1`` is set; ``True`` forces it;
            ``False`` disables it even when env flags are set.
        max_compile_cost: Maximum allowed JIT compile cost for ``GlobalFmhaSelector``
            (``FmhaCompileCost`` or ``"prebuilt"`` / ``"fast_jit"`` / ``"slow_jit"``).
            Defaults to ``TRTLLM_FMHA_MAX_COMPILE_COST`` or ``FmhaCompileCost.FAST_JIT``.
        compile_cost_tie_break_margin: Relative latency margin within which
            lower compile-cost backends win ties in ``GlobalFmhaSelector``.
        allow_extrapolation: Whether ``GlobalFmhaSelector`` may extrapolate beyond
            sampled ``(batch_size, kv_len)`` table bounds.
        env_fingerprint: Optional hardware/software fingerprint for perf-table
            validation.
        use_fmha_libs_env: Whether ``TLLM_FMHA_LIBS`` environment overrides apply.
        missing_ok: When True, missing target-local rule/table files return a
            config without raising ``FileNotFoundError``.
    """
    resolved = Path(target_path)
    is_dir = resolved.is_dir()
    rules_path = resolved / rules_filename if is_dir else resolved

    policy: FmhaSelectionPolicy | None = None
    if rules_path.is_file():
        policy = FmhaSelectionPolicy.from_file(rules_path)

    resolved_table_path: Path | None = None
    if perf_tables_path is not None:
        candidate = Path(perf_tables_path)
        if candidate.exists():
            resolved_table_path = candidate
        elif not missing_ok:
            raise FileNotFoundError(f"Modeling V2 FMHA perf tables path not found: {candidate}")
    elif is_dir:
        local_tables = resolved / perf_tables_dirname
        if local_tables.exists():
            resolved_table_path = local_tables

    env_global_enabled = _env_flag_enabled(FMHA_GLOBAL_SELECTOR_ENV)
    if use_global_selector is False:
        enable_global = False
    elif use_global_selector is True:
        enable_global = True
    else:
        enable_global = resolved_table_path is not None or env_global_enabled

    if enable_global and resolved_table_path is None:
        env_table_path = (
            os.environ.get(FMHA_PERF_TABLE_PATH_ENV, "").strip()
            or os.environ.get(FMHA_GLOBAL_CACHE_PATH_ENV, "").strip()
        )
        if env_table_path:
            resolved_table_path = Path(env_table_path)
        else:
            resolved_table_path = default_perf_tables_dir()

    if policy is None and resolved_table_path is None and not enable_global and not missing_ok:
        raise FileNotFoundError(f"Modeling V2 FMHA rules file not found: {rules_path}")

    base_libs: tuple[str | type[Fmha], ...] | None
    if fmha_libs is not None:
        base_libs = tuple(fmha_libs)
    elif policy is not None and policy.fmha_libs is not None:
        base_libs = tuple(policy.fmha_libs)
    else:
        base_libs = None

    if extra_libs:
        combined: list[str | type[Fmha]] = list(extra_libs)
        if base_libs is not None:
            combined.extend(base_libs)
        deduped: tuple[str | type[Fmha], ...] | None = tuple(dict.fromkeys(combined))
    else:
        deduped = base_libs

    selector: FmhaSelector | None
    if enable_global:
        selector_lib_names = (
            tuple(lib for lib in deduped if isinstance(lib, str))
            if deduped is not None and all(isinstance(lib, str) for lib in deduped)
            else None
        )
        selector = GlobalFmhaSelector(
            prior_policy=policy,
            perf_table_path=resolved_table_path,
            max_compile_cost=_resolve_compile_cost(max_compile_cost),
            compile_cost_tie_break_margin=compile_cost_tie_break_margin,
            allow_extrapolation=allow_extrapolation,
            fmha_libs=selector_lib_names,
            env_fingerprint=env_fingerprint,
        )
    else:
        selector = policy

    return ModelingV2FmhaConfig(
        fmha_libs=deduped,
        fmha_selector=selector,
        use_fmha_libs_env=use_fmha_libs_env,
    )


def should_dispatch_thop_fmha(
    attn_metadata: Any,
    fmha_config: ModelingV2FmhaConfig | None,
    fmha_selector: FmhaSelector | None,
    fmha_libs: Sequence[str | type[Fmha]] | None,
) -> bool:
    """Return True when ``thop_attention`` should dispatch through ``FmhaManager``."""
    if attn_metadata is None:
        return False
    if fmha_selector is not None or fmha_libs is not None:
        return True
    if fmha_config is not None and (
        fmha_config.fmha_selector is not None or fmha_config.fmha_libs is not None
    ):
        return True
    return _env_flag_enabled(FMHA_GLOBAL_SELECTOR_ENV)


def _resolve_model_layer_idx(local_layer_idx: int, attn_metadata: Any) -> int:
    """Map a KV-pool mapping row (``local_layer_idx``) back to the model layer index."""
    kv_cache_manager = getattr(attn_metadata, "kv_cache_manager", None)
    layer_offsets = getattr(kv_cache_manager, "layer_offsets", None)
    if isinstance(layer_offsets, Mapping):
        if layer_offsets.get(local_layer_idx) == local_layer_idx:
            return local_layer_idx
        for model_layer_idx, mapped_row in layer_offsets.items():
            if mapped_row == local_layer_idx:
                return int(model_layer_idx)
    return local_layer_idx


class _FlatLayerAdapter:
    """Lightweight ``TrtllmAttention``-compatible view for stateless ``thop_attention`` calls."""

    def __init__(
        self,
        *,
        layer_idx: int,
        local_layer_idx: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        v_head_dim: int,
        is_mla_enable: bool,
        q_lora_rank: Optional[int],
        kv_lora_rank: Optional[int],
        qk_nope_head_dim: Optional[int],
        qk_rope_head_dim: Optional[int],
        rope_append: Optional[bool],
        predicted_tokens_per_seq: int,
        quant_mode: int,
        q_scaling: float,
        attention_chunk_size: Optional[int],
        position_embedding_type: int,
        rope_params: RopeParams,
        skip_correction_threshold: float,
        device: torch.device,
    ) -> None:
        self.layer_idx = layer_idx
        self.local_layer_idx = local_layer_idx
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.v_head_dim = v_head_dim
        self.is_mla_enable = is_mla_enable
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.rope_append = rope_append
        self.predicted_tokens_per_seq = predicted_tokens_per_seq
        self.q_scaling = q_scaling
        self.attention_chunk_size = attention_chunk_size
        self.position_embedding_type = PositionEmbeddingType(position_embedding_type)
        self.rope_params = rope_params
        self.rope_dim = int(rope_params.dim)
        self.skip_correction_threshold = skip_correction_threshold

        qm = QuantMode(int(quant_mode))
        self.quant_mode = qm
        self.has_fp8_kv_cache = bool(qm.has_fp8_kv_cache())
        self.has_fp4_kv_cache = bool(qm.has_fp4_kv_cache())
        self.has_fp8_qdq = bool(qm.has_fp8_qdq())
        self.has_fp8_block_wise = bool(qm.has_fp8_block_scales())
        self.has_fp8_rowwise = bool(qm.has_fp8_rowwise())
        self.has_nvfp4 = bool(qm.has_nvfp4())
        self.has_w4a8_nvfp4_fp8 = bool(qm.has_w4a8_nvfp4_fp8())
        if self.has_fp4_kv_cache:
            self.kv_cache_dtype = "nvfp4"
        elif self.has_fp8_kv_cache:
            self.kv_cache_dtype = "fp8"
        else:
            self.kv_cache_dtype = "auto"

        self.sparse_params = None
        self.gqa_decode = None
        self.gqa_decode_fmha = None
        self.context_fmha_head_dim_per_stage_kv = 0
        self.context_last_rows_only = False
        self.use_fp8_ds_mla = False
        self.uses_spcompress = False
        self.prepended_fmha_lib_classes: tuple[type[Fmha], ...] = ()

        self.rotary_inv_freq: Optional[torch.Tensor] = None
        self.rotary_cos_sin: Optional[torch.Tensor] = None
        self.skip_softmax_stat: Optional[torch.Tensor] = None
        self.kv_scale_orig_quant: Optional[torch.Tensor] = None
        self.kv_scale_quant_orig: Optional[torch.Tensor] = None
        self._device = device
        self._default_kv_scale: Optional[torch.Tensor] = None

    @property
    def uses_dsa_sparse_mla(self) -> bool:
        return getattr(self.sparse_params, "algorithm", None) in ("deepseek_v4", "dsa")

    @property
    def uses_fp4_mla_attention(self) -> bool:
        return self.is_mla_enable and self.has_fp4_kv_cache and self.sparse_params is None

    @property
    def has_fp8_context_mla(self) -> bool:
        if not (self.is_mla_enable and self.has_fp8_kv_cache):
            return False
        try:
            return int(get_sm_version()) >= 100
        except Exception:
            return False

    def get_local_layer_idx(self, metadata: Any) -> int:
        del metadata
        return self.local_layer_idx

    def out_head_size(self, is_gen_only: bool) -> int:
        if not self.is_mla_enable:
            return self.head_dim
        if not is_gen_only:
            return self.v_head_dim
        assert self.kv_lora_rank is not None
        if self.rope_append:
            return self.kv_lora_rank
        assert self.qk_rope_head_dim is not None
        return self.kv_lora_rank + self.qk_rope_head_dim

    def default_kv_scale(self) -> torch.Tensor:
        if self._default_kv_scale is None:
            self._default_kv_scale = torch.ones(1, dtype=torch.float32, device=self._device)
        return self._default_kv_scale


def clear_thop_fmha_dispatcher_cache() -> None:
    """Clear cached ``FmhaManager`` instances created for ``thop_attention`` dispatch."""
    with _THOP_DISPATCHER_LOCK:
        _THOP_DISPATCHER_CACHE.clear()


def _get_or_create_thop_dispatcher(
    *,
    layer_idx: int,
    local_layer_idx: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    v_head_dim: int,
    is_mla_enable: bool,
    q_lora_rank: Optional[int],
    kv_lora_rank: Optional[int],
    qk_nope_head_dim: Optional[int],
    qk_rope_head_dim: Optional[int],
    rope_append: Optional[bool],
    predicted_tokens_per_seq: int,
    quant_mode: int,
    q_scaling: float,
    attention_chunk_size: Optional[int],
    position_embedding_type: int,
    rope_params: RopeParams,
    skip_correction_threshold: float,
    device: torch.device,
    fmha_libs: tuple[str | type[Fmha], ...] | None,
    fmha_selector: FmhaSelector | None,
    use_fmha_libs_env: bool,
) -> tuple[_FlatLayerAdapter, FmhaManager]:
    key = (
        layer_idx,
        local_layer_idx,
        num_heads,
        num_kv_heads,
        head_dim,
        v_head_dim,
        is_mla_enable,
        q_lora_rank,
        kv_lora_rank,
        qk_nope_head_dim,
        qk_rope_head_dim,
        rope_append,
        predicted_tokens_per_seq,
        int(quant_mode),
        float(q_scaling),
        attention_chunk_size,
        int(position_embedding_type),
        rope_params,
        float(skip_correction_threshold),
        str(device),
        fmha_libs,
        id(fmha_selector) if fmha_selector is not None else None,
        use_fmha_libs_env,
    )
    with _THOP_DISPATCHER_LOCK:
        cached = _THOP_DISPATCHER_CACHE.get(key)
        if cached is not None:
            _THOP_DISPATCHER_CACHE.move_to_end(key)
            return cached

        adapter = _FlatLayerAdapter(
            layer_idx=layer_idx,
            local_layer_idx=local_layer_idx,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            is_mla_enable=is_mla_enable,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            rope_append=rope_append,
            predicted_tokens_per_seq=predicted_tokens_per_seq,
            quant_mode=quant_mode,
            q_scaling=q_scaling,
            attention_chunk_size=attention_chunk_size,
            position_embedding_type=position_embedding_type,
            rope_params=rope_params,
            skip_correction_threshold=skip_correction_threshold,
            device=device,
        )
        manager = FmhaManager(
            adapter,  # type: ignore[arg-type]
            fmha_libs=fmha_libs,
            use_fmha_libs_env=use_fmha_libs_env,
            fmha_selector=fmha_selector,
        )
        _THOP_DISPATCHER_CACHE[key] = (adapter, manager)
        while len(_THOP_DISPATCHER_CACHE) > _MAX_THOP_DISPATCHER_ENTRIES:
            _THOP_DISPATCHER_CACHE.popitem(last=False)
        return adapter, manager


def dispatch_thop_attention(
    *,
    q: torch.Tensor,
    k: Optional[torch.Tensor],
    v: Optional[torch.Tensor],
    output: torch.Tensor,
    output_sf: Optional[torch.Tensor],
    attn_metadata: Any,
    fmha_config: ModelingV2FmhaConfig | None,
    fmha_selector: FmhaSelector | None,
    fmha_libs: Sequence[str | type[Fmha]] | None,
    local_layer_idx: int,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    v_head_dim: Optional[int],
    is_mla_enable: bool,
    q_lora_rank: Optional[int],
    kv_lora_rank: Optional[int],
    qk_nope_head_dim: Optional[int],
    qk_rope_head_dim: Optional[int],
    rope_append: Optional[bool],
    predicted_tokens_per_seq: int,
    quant_mode: int,
    q_scaling: float,
    attention_window_size: int,
    attention_chunk_size: Optional[int],
    mask_type: int,
    position_embedding_type: int,
    rope_dim: int,
    rope_base: float,
    rope_scale_type: int,
    rope_scale: float,
    rope_short_m_scale: float,
    rope_long_m_scale: float,
    rope_max_positions: int,
    rope_original_max_positions: int,
    rotary_inv_freq: Optional[torch.Tensor],
    rotary_cos_sin: Optional[torch.Tensor],
    use_paged_context_fmha: bool,
    attention_input_type: Optional[int],
    is_fused_qkv: bool,
    update_kv_cache: bool,
    is_cross: bool,
    kv_scale_orig_quant: Optional[torch.Tensor],
    kv_scale_quant_orig: Optional[torch.Tensor],
    out_scale: Optional[torch.Tensor],
    latent_cache: Optional[torch.Tensor],
    q_pe: Optional[torch.Tensor],
    attention_sinks: Optional[torch.Tensor],
    softmax_stats_tensor: Optional[torch.Tensor],
    chunked_prefill_buffer_batch_size: Optional[int],
    mrope_rotary_cos_sin: Optional[torch.Tensor],
    mrope_position_deltas: Optional[torch.Tensor],
    sparse_kv_indices: Optional[torch.Tensor],
    sparse_kv_offsets: Optional[torch.Tensor],
    sparse_attn_indices: Optional[torch.Tensor],
    sparse_attn_offsets: Optional[torch.Tensor],
    sparse_attn_indices_block_size: int,
    sparse_attn_kv_lens: Optional[torch.Tensor],
    skip_softmax_threshold_scale_factor_prefill: Optional[float],
    skip_softmax_threshold_scale_factor_decode: Optional[float],
    skip_softmax_stat: Optional[torch.Tensor],
    cu_q_seqlens: Optional[torch.Tensor],
    cu_kv_seqlens: Optional[torch.Tensor],
    fmha_scheduler_counter: Optional[torch.Tensor],
    mla_bmm1_scale: Optional[torch.Tensor],
    mla_bmm2_scale: Optional[torch.Tensor],
    quant_q_buffer: Optional[torch.Tensor],
    sage_attn_num_elts_per_blk_q: int,
    sage_attn_num_elts_per_blk_k: int,
    sage_attn_num_elts_per_blk_v: int,
    sage_attn_qk_int8: bool,
    cross_kv: Optional[torch.Tensor],
    relative_attention_bias: Optional[torch.Tensor],
    relative_attention_max_distance: int,
    quant_scale_qkv: Optional[torch.Tensor],
    dsv4_inv_rope_cos_sin_cache: Optional[torch.Tensor],
    enable_dsv4_epilogue_fusion: bool,
    kv_norm_weight: Optional[torch.Tensor],
    kv_norm_eps: float,
    skip_correction_threshold: float,
) -> bool:
    """Dispatch a ``thop_attention`` call through ``FmhaManager`` when compatible.

    Returns ``True`` if a library handled the call, or ``False`` when the caller
    should fall back directly to ``FallbackFmha.attention``.
    """
    # Avoid mutating engine metadata when a caller overrides metadata-level flags.
    if bool(use_paged_context_fmha) != bool(
        getattr(attn_metadata, "use_paged_context_fmha", False)
    ):
        return False
    if bool(is_cross) != bool(getattr(attn_metadata, "is_cross", False)):
        return False

    resolved_mask_type = AttentionMaskType(mask_type)
    if resolved_mask_type == AttentionMaskType.causal:
        predefined_mask = PredefinedAttentionMask.CAUSAL
    elif resolved_mask_type == AttentionMaskType.padding:
        predefined_mask = PredefinedAttentionMask.FULL
    else:
        return False

    resolved_input_type = (
        AttentionInputType.mixed
        if attention_input_type is None
        else AttentionInputType(attention_input_type)
    )

    resolved_selector = (
        fmha_selector
        if fmha_selector is not None
        else (fmha_config.fmha_selector if fmha_config is not None else None)
    )
    resolved_libs: tuple[str | type[Fmha], ...] | None
    if fmha_libs is not None:
        resolved_libs = tuple(fmha_libs)
    elif fmha_config is not None:
        resolved_libs = fmha_config.fmha_libs
    else:
        resolved_libs = None
    use_env = fmha_config.use_fmha_libs_env if fmha_config is not None else True

    rope_params = RopeParams(
        dim=rope_dim,
        theta=rope_base,
        scale_type=rope_scale_type,
        scale=rope_scale,
        short_m_scale=rope_short_m_scale,
        long_m_scale=rope_long_m_scale,
        max_positions=rope_max_positions,
        original_max_positions=rope_original_max_positions,
    )
    model_layer_idx = _resolve_model_layer_idx(local_layer_idx, attn_metadata)
    adapter, manager = _get_or_create_thop_dispatcher(
        layer_idx=model_layer_idx,
        local_layer_idx=local_layer_idx,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_size,
        v_head_dim=v_head_dim if v_head_dim is not None else head_size,
        is_mla_enable=is_mla_enable,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        rope_append=rope_append,
        predicted_tokens_per_seq=predicted_tokens_per_seq,
        quant_mode=quant_mode,
        q_scaling=q_scaling,
        attention_chunk_size=attention_chunk_size,
        position_embedding_type=position_embedding_type,
        rope_params=rope_params,
        skip_correction_threshold=skip_correction_threshold,
        device=q.device,
        fmha_libs=resolved_libs,
        fmha_selector=resolved_selector,
        use_fmha_libs_env=use_env,
    )

    # Refresh per-call tensor handles on the adapter before selection & launch.
    adapter.rotary_inv_freq = rotary_inv_freq
    adapter.rotary_cos_sin = rotary_cos_sin
    adapter.skip_softmax_stat = skip_softmax_stat
    if (
        kv_scale_orig_quant is None
        and not is_mla_enable
        and (adapter.has_fp8_kv_cache or adapter.has_fp4_kv_cache)
    ):
        kv_scale_orig_quant = adapter.default_kv_scale()
    if (
        kv_scale_quant_orig is None
        and not is_mla_enable
        and (adapter.has_fp8_kv_cache or adapter.has_fp4_kv_cache)
    ):
        kv_scale_quant_orig = adapter.default_kv_scale()
    adapter.kv_scale_orig_quant = kv_scale_orig_quant
    adapter.kv_scale_quant_orig = kv_scale_quant_orig

    # Mirror TrtllmAttention.forward: MLA always clears is_fused_qkv before selection.
    effective_fused_qkv = False if is_mla_enable else bool(is_fused_qkv)
    effective_update_kv = True if is_mla_enable else bool(update_kv_cache)

    sparse_runtime_params = SparseRuntimeParams(
        sparse_kv_indices=sparse_kv_indices,
        sparse_kv_offsets=sparse_kv_offsets,
        sparse_attn_indices=sparse_attn_indices,
        sparse_attn_offsets=sparse_attn_offsets,
        sparse_attn_indices_block_size=sparse_attn_indices_block_size,
        sparse_attn_kv_lens=sparse_attn_kv_lens,
        threshold_scale_factor_prefill=skip_softmax_threshold_scale_factor_prefill or 0.0,
        threshold_scale_factor_decode=skip_softmax_threshold_scale_factor_decode or 0.0,
    )
    forward_args = AttentionForwardArgs(
        output=output,
        output_sf=output_sf,
        attention_mask=predefined_mask,
        attention_input_type=resolved_input_type,
        attention_window_size=attention_window_size,
        attention_sinks=attention_sinks,
        is_fused_qkv=effective_fused_qkv,
        update_kv_cache=effective_update_kv,
        out_scale=out_scale,
        kv_scale_orig_quant=kv_scale_orig_quant,
        kv_scale_quant_orig=kv_scale_quant_orig,
        latent_cache=latent_cache,
        q_pe=q_pe,
        softmax_stats_tensor=softmax_stats_tensor,
        chunked_prefill_buffer_batch_size=chunked_prefill_buffer_batch_size or 1,
        mrope_rotary_cos_sin=mrope_rotary_cos_sin,
        mrope_position_deltas=mrope_position_deltas,
        sparse_runtime_params=sparse_runtime_params,
        cu_q_seqlens=cu_q_seqlens,
        cu_kv_seqlens=cu_kv_seqlens,
        fmha_scheduler_counter=fmha_scheduler_counter,
        bmm1_scale=mla_bmm1_scale,
        bmm2_scale=mla_bmm2_scale,
        quant_q_buffer=quant_q_buffer,
        sage_attn_num_elts_per_blk_q=sage_attn_num_elts_per_blk_q,
        sage_attn_num_elts_per_blk_k=sage_attn_num_elts_per_blk_k,
        sage_attn_num_elts_per_blk_v=sage_attn_num_elts_per_blk_v,
        sage_attn_qk_int8=sage_attn_qk_int8,
        cross_kv=cross_kv,
        relative_attention_bias=relative_attention_bias,
        relative_attention_max_distance=relative_attention_max_distance,
        quant_scale_qkv=quant_scale_qkv,
        dsv4_inv_rope_cos_sin_cache=dsv4_inv_rope_cos_sin_cache,
        enable_dsv4_epilogue_fusion=enable_dsv4_epilogue_fusion,
        kv_norm_weight=kv_norm_weight,
        kv_norm_eps=kv_norm_eps,
    )

    fmha = manager.select(adapter, q, k, v, attn_metadata, forward_args)  # type: ignore[arg-type]
    if fmha is None:
        return False
    if getattr(attn_metadata, "is_cuda_graph", False) or not getattr(
        fmha, "supports_workspace_reclamation", True
    ):
        attn_metadata.workspace_reclaimable = False
    fmha.forward(q, k, v, attn_metadata, forward_args)
    return True


__all__ = [
    "DEFAULT_FMHA_PERF_TABLES_DIRNAME",
    "DEFAULT_FMHA_RULES_FILENAME",
    "FMHA_MAX_COMPILE_COST_ENV",
    "ModelingV2FmhaConfig",
    "clear_thop_fmha_dispatcher_cache",
    "dispatch_thop_attention",
    "load_target_fmha_config",
    "should_dispatch_thop_fmha",
]
