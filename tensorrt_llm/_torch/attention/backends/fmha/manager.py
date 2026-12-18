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

"""FMHA library discovery, selection, and selection caching."""

from __future__ import annotations

import functools
import inspect
import os
from dataclasses import fields, is_dataclass
from enum import Enum
from typing import TYPE_CHECKING, Hashable, NamedTuple, Sequence

import torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    CustomAttentionMask,
)
from tensorrt_llm.functional import AttentionMaskType
from tensorrt_llm.logger import logger

from . import registry
from .cache_key import (
    _FMHA_CACHE_BATCH_SIZE_GRID,
    _FMHA_CACHE_SEQ_LEN_Q_GRID,
    KeyFn,
    _normalize_fmha_cache_grid_value,
    build_key_fn,
    generation_seq_len_q,
    has_both_phases,
)
from .combined import CombinedFmha
from .interface import Fmha, FmhaPhase, FmhaPrewarmConfig
from .phased import PhasedFmha
from .registry import get_enabled_fmha_lib_classes

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import (
        TrtllmAttention,
        TrtllmAttentionMetadata,
    )


_FMHA_CACHE_SANITY_CHECK_ENV = "TRTLLM_FMHA_CACHE_SANITY_CHECK"


class _ReadOnlyKVCacheInputs(NamedTuple):
    """Input layout and cache availability of a read-only attention request."""

    query_rank: int
    query_width: int
    query_dtype: torch.dtype
    has_key_input: bool
    has_value_input: bool
    use_paged_context_fmha: bool
    has_block_offsets: bool
    has_pool_pointers: bool
    has_pool_mapping: bool


class _FmhaCacheKey(NamedTuple):
    """Inputs that may vary between requests and change FMHA selection.

    Values invariant for a model or layer within one LLM instance must be excluded.
    """

    # Compacted MLA calls retain the source batch counts for both phases.
    attention_input_type: AttentionInputType
    has_context: bool
    has_generation: bool
    attention_mask_type: AttentionMaskType
    is_fused_qkv: bool
    update_kv_cache: bool
    read_only_kv_inputs: _ReadOnlyKVCacheInputs | None
    has_variable_window: bool
    use_spec_decoding: bool
    has_block_sparse_inputs: bool
    # Skip-softmax thresholds can turn on mid-run, and only some kernels support them.
    has_skip_softmax_prefill: bool
    has_skip_softmax_decode: bool
    # Only libraries that add the SageAttention V mean back serve smoothed-V calls.
    sage_attn_smooth_v: bool
    # LoRA can change the effective output from packed NVFP4 to unpacked BF16
    # without changing the request shape. Keep those selection regimes apart.
    output_dtype: torch.dtype | None
    output_sf_dtype: torch.dtype | None
    # The query is the raw projection of a deferred prologue (Fmha.supports_deferred_prologue).
    deferred_prologue: bool
    library_fields: tuple[Hashable, ...]


_FmhaCacheInputs = dict[str, str]
_FMHA_CACHE_INPUT_EXCLUDED_FIELDS = frozenset({"kv_cache_manager"})


def _should_snapshot_fmha_cache_field(value: object, name: str) -> bool:
    descriptor = inspect.getattr_static(type(value), name, None)
    return (
        not name.startswith("_")
        and name not in _FMHA_CACHE_INPUT_EXCLUDED_FIELDS
        and not isinstance(descriptor, (property, functools.cached_property))
    )


def _is_fmha_cache_enabled() -> bool:
    # Selection policy may differ while tuning (currently for CuTe DSL MLA).
    # Keep all temporary selections out of the serving cache so future FMHAs
    # inherit the same cache boundary.
    from tensorrt_llm._torch.autotuner import AutoTuner

    autotuner = AutoTuner._instance
    return autotuner is None or not autotuner.is_tuning_mode


def _is_fmha_cache_sanity_check_enabled() -> bool:
    return os.environ.get(_FMHA_CACHE_SANITY_CHECK_ENV, "0") == "1"


def _snapshot_fmha_cache_value(
    snapshot: _FmhaCacheInputs,
    path: str,
    value: object,
    seen: set[int],
) -> None:
    """Record tensor shapes and primitive values without retaining inputs."""
    if isinstance(value, torch.Tensor):
        snapshot[path] = f"shape={tuple(value.shape)}"
    elif isinstance(value, Enum):
        snapshot[path] = f"{type(value).__name__}.{value.name}"
    elif isinstance(value, (torch.dtype, torch.device)):
        snapshot[path] = str(value)
    elif value is None or isinstance(value, (bool, int, float, str)):
        snapshot[path] = repr(value)
    elif is_dataclass(value):
        if id(value) in seen:
            return
        seen.add(id(value))
        for value_field in fields(value):
            if _should_snapshot_fmha_cache_field(value, value_field.name):
                _snapshot_fmha_cache_value(
                    snapshot,
                    f"{path}.{value_field.name}",
                    getattr(value, value_field.name),
                    seen,
                )
    elif isinstance(value, (list, tuple)):
        if id(value) in seen:
            return
        seen.add(id(value))
        for index, item in enumerate(value):
            _snapshot_fmha_cache_value(snapshot, f"{path}[{index}]", item, seen)
    elif isinstance(value, dict):
        if id(value) in seen:
            return
        seen.add(id(value))
        for key in sorted(value, key=repr):
            _snapshot_fmha_cache_value(snapshot, f"{path}[{key!r}]", value[key], seen)


def _snapshot_fmha_cache_fields(
    snapshot: _FmhaCacheInputs,
    path: str,
    value: object,
    seen: set[int],
) -> None:
    seen.add(id(value))
    if is_dataclass(value):
        value_fields = (
            (value_field.name, getattr(value, value_field.name))
            for value_field in fields(value)
            if _should_snapshot_fmha_cache_field(value, value_field.name)
        )
    else:
        value_fields = (
            (name, field_value)
            for name, field_value in vars(value).items()
            if _should_snapshot_fmha_cache_field(value, name)
        )
    for name, field_value in value_fields:
        _snapshot_fmha_cache_value(snapshot, f"{path}.{name}", field_value, seen)


def _snapshot_fmha_cache_inputs(
    q: torch.Tensor,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    metadata: TrtllmAttentionMetadata,
    forward_args: AttentionForwardArgs,
) -> _FmhaCacheInputs:
    snapshot: _FmhaCacheInputs = {}
    seen: set[int] = set()
    _snapshot_fmha_cache_value(snapshot, "q", q, seen)
    _snapshot_fmha_cache_value(snapshot, "k", k, seen)
    _snapshot_fmha_cache_value(snapshot, "v", v, seen)
    _snapshot_fmha_cache_fields(snapshot, "metadata", metadata, seen)
    _snapshot_fmha_cache_fields(snapshot, "forward_args", forward_args, seen)
    return snapshot


def _format_fmha_cache_input_diff(
    cached: _FmhaCacheInputs | None,
    uncached: _FmhaCacheInputs,
) -> str:
    if cached is None:
        return (
            "  cached input snapshot unavailable; enable "
            f"{_FMHA_CACHE_SANITY_CHECK_ENV} before the cache entry is created"
        )

    missing = "<missing>"
    differences = []
    for path in sorted(cached.keys() | uncached.keys()):
        cached_value = cached.get(path, missing)
        uncached_value = uncached.get(path, missing)
        if cached_value != uncached_value:
            differences.append(f"  {path}: cached={cached_value}, uncached={uncached_value}")
    if not differences:
        return "  (no captured input differences)"
    return "\n".join(differences)


def _fmha_cache_values_match(cached: Fmha | None, uncached: Fmha | None) -> bool:
    if cached is uncached:
        return True
    if not (isinstance(cached, CombinedFmha) and isinstance(uncached, CombinedFmha)):
        return False
    return _fmha_cache_values_match(
        cached._get_context_impl(), uncached._get_context_impl()
    ) and _fmha_cache_values_match(cached._get_generation_impl(), uncached._get_generation_impl())


def _describe_fmha_cache_value(fmha: Fmha | None) -> str:
    if fmha is None:
        return "None"
    if isinstance(fmha, CombinedFmha):
        context = _describe_fmha_cache_value(fmha._get_context_impl())
        generation = _describe_fmha_cache_value(fmha._get_generation_impl())
        return f"CombinedFmha(context={context}, generation={generation})"
    return type(fmha).__name__


def generation_selection_cell(
    q: torch.Tensor,
    metadata: TrtllmAttentionMetadata,
    forward_args: AttentionForwardArgs,
) -> tuple[int, int]:
    """Evaluate GQA support at the upper bound of its own grid.

    Other libraries can subdivide these cells without changing GQA selection or KV append planning.
    """
    return generation_cell_bound(
        metadata.num_generations, generation_seq_len_q(q, metadata, forward_args)
    )


def generation_cell_bound(num_generations: int, q_len: int) -> tuple[int, int]:
    """Use the same bounds for GQA kernel selection and KV append planning."""
    return (
        max(
            num_generations,
            _normalize_fmha_cache_grid_value(num_generations, _FMHA_CACHE_BATCH_SIZE_GRID),
        ),
        max(q_len, _normalize_fmha_cache_grid_value(q_len, _FMHA_CACHE_SEQ_LEN_Q_GRID)),
    )


class FmhaManager:
    """Own the FMHA libraries, dispatch policy, and selection cache for one attention layer."""

    def __init__(
        self,
        attn: TrtllmAttention,
        fmha_libs: Sequence[str | type[Fmha]] | None = None,
        use_fmha_libs_env: bool = True,
    ) -> None:
        """Resolve and construct the available libraries for one layer.

        Args:
            attn: The owning attention layer.
            fmha_libs: Ordered base FMHA names or classes. None selects the
                defaults, and [] selects an empty base list. The layer's
                legacy prepends are tried first.
            use_fmha_libs_env: Apply TLLM_FMHA_LIBS to the base candidates.
                Initialized classes are also registered for shared metadata.
        """
        # Environment configuration is fixed for the manager lifetime so
        # normal forwarding never pays for an environment lookup.
        self._cache_sanity_check_enabled = _is_fmha_cache_sanity_check_enabled()
        candidates = get_enabled_fmha_lib_classes(
            fmha_libs,
            use_fmha_libs_env=use_fmha_libs_env,
            prepended_fmha_lib_classes=getattr(attn, "prepended_fmha_lib_classes", ()),
        )
        self.fmha_libs = [cls(attn) for cls in candidates if cls.is_available(attn)]
        self._layer_idx = getattr(attn, "layer_idx", None)
        registry.INITIALIZED_FMHA_LIBS.update(type(lib) for lib in self.fmha_libs)

    @property
    def fmha_libs(self) -> list[Fmha]:
        return self._fmha_libs

    @fmha_libs.setter
    def fmha_libs(self, libs: list[Fmha]) -> None:
        """Replace the list as a unit when a backend filters the available libraries."""
        self._library_key: KeyFn | None = None
        self._fmha_libs = libs
        self._cache: dict[_FmhaCacheKey, Fmha] = {}
        self._cache_inputs: dict[_FmhaCacheKey, _FmhaCacheInputs] = {}

    def prewarm(self, config: FmhaPrewarmConfig, attempted: set[type[Fmha]]) -> None:
        """Try each eligible library once across all local attention layers."""
        for fmha in self.fmha_libs:
            fmha_cls = type(fmha)
            if fmha_cls in attempted:
                continue
            try:
                if not fmha.can_prewarm(config):
                    continue
                attempted.add(fmha_cls)
                fmha.prewarm()
            except Exception as e:
                # Optional JIT initialization must not fail startup. An actual
                # forward retries the build if it selects this library.
                attempted.add(fmha_cls)
                logger.warning(
                    f"{fmha_cls.__name__} prewarm failed; retrying lazily on first use. "
                    f"{type(e).__name__}: {e}"
                )

    def _announce(
        self, fmha: Fmha, cache_key: _FmhaCacheKey, metadata: TrtllmAttentionMetadata, q_len: int
    ) -> None:
        # One line per library per layer is enough to tell which kernel
        # serves a model; the logger dedups on the key.
        logger.info_once(
            f"FMHA layer {self._layer_idx}: {type(fmha).__name__} serves "
            f"{cache_key.attention_mask_type.name} requests "
            f"(context_batch={metadata.num_contexts}, "
            f"generation_batch={metadata.num_generations}, generation_seq_len_q={q_len}, "
            f"output_dtype={cache_key.output_dtype}).",
            key=f"fmha_serves:{self._layer_idx}:{type(fmha).__name__}",
        )

    def _make_cache_key(
        self,
        q: torch.Tensor,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
        *,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
    ) -> _FmhaCacheKey:
        """Combine shared dispatch conditions with the fields of the available libraries."""
        if self._library_key is None:
            # Models can insert libraries during setup, before the first selection.
            self._library_key = build_key_fn(
                spec for lib in self.fmha_libs for spec in lib.cache_key_spec()
            )
        attention_input_type = forward_args.attention_input_type
        output_dtype = forward_args.output.dtype if forward_args.output is not None else None
        output_sf_dtype = (
            forward_args.output_sf.dtype if forward_args.output_sf is not None else None
        )
        # Explicit mask data has the same FMHA support constraints as a
        # custom mask enum, even when the accompanying enum remains causal.
        attention_mask_type = (
            AttentionMaskType.custom_mask
            if (
                forward_args.attention_mask == CustomAttentionMask.CUSTOM
                or forward_args.attention_mask_data is not None
            )
            else AttentionMaskType(forward_args.mask_type)
        )

        sparse_runtime_params = forward_args.sparse_runtime_params
        block_sparse_inputs = sparse_runtime_params.block_sparse_inputs
        read_only_kv_inputs: _ReadOnlyKVCacheInputs | None = None
        if not forward_args.update_kv_cache:
            read_only_kv_inputs = _ReadOnlyKVCacheInputs(
                query_rank=q.ndim,
                query_width=q.shape[-1] if q.ndim else 0,
                query_dtype=q.dtype,
                has_key_input=k is not None,
                has_value_input=v is not None,
                use_paged_context_fmha=metadata.use_paged_context_fmha,
                has_block_offsets=metadata.kv_cache_block_offsets is not None,
                has_pool_pointers=metadata.host_kv_cache_pool_pointers is not None,
                has_pool_mapping=metadata.host_kv_cache_pool_mapping is not None,
            )
        return _FmhaCacheKey(
            attention_input_type=attention_input_type,
            has_context=metadata.num_contexts > 0,
            has_generation=metadata.num_generations > 0,
            attention_mask_type=attention_mask_type,
            is_fused_qkv=forward_args.is_fused_qkv,
            update_kv_cache=forward_args.update_kv_cache,
            read_only_kv_inputs=read_only_kv_inputs,
            has_variable_window=(
                forward_args.variable_window_token_starts is not None
                or forward_args.variable_window_token_ends is not None
            ),
            use_spec_decoding=metadata.use_spec_decoding,
            has_block_sparse_inputs=block_sparse_inputs is not None,
            has_skip_softmax_prefill=bool(sparse_runtime_params.threshold_scale_factor_prefill),
            has_skip_softmax_decode=bool(sparse_runtime_params.threshold_scale_factor_decode),
            sage_attn_smooth_v=forward_args.sage_attn_smooth_v,
            output_dtype=output_dtype,
            output_sf_dtype=output_sf_dtype,
            deferred_prologue=(
                forward_args.kv_append is not None and forward_args.kv_append.fold is not None
            ),
            library_fields=self._library_key(q, metadata, forward_args),
        )

    def select(
        self,
        attn: TrtllmAttention,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> Fmha | None:
        """Select an FMHA library for one forward request."""
        if not _is_fmha_cache_enabled():
            return self._select_uncached(attn, q, k, v, metadata, forward_args)

        cache_key = self._make_cache_key(q, metadata, forward_args, k=k, v=v)
        fmha = self._cache.get(cache_key)
        if fmha is not None:
            if self._cache_sanity_check_enabled:
                uncached_fmha = self._select_uncached(attn, q, k, v, metadata, forward_args)
                if not _fmha_cache_values_match(fmha, uncached_fmha):
                    uncached_inputs = _snapshot_fmha_cache_inputs(q, k, v, metadata, forward_args)
                    input_diff = _format_fmha_cache_input_diff(
                        self._cache_inputs.get(cache_key), uncached_inputs
                    )
                    message = (
                        "FMHA cache sanity check failed for "
                        f"key={cache_key}: "
                        f"cached={_describe_fmha_cache_value(fmha)}, "
                        "uncached="
                        f"{_describe_fmha_cache_value(uncached_fmha)}.\n"
                        f"Forward input differences:\n{input_diff}"
                    )
                    logger.error(message)
                    raise RuntimeError(message)
                if cache_key not in self._cache_inputs:
                    self._cache_inputs[cache_key] = _snapshot_fmha_cache_inputs(
                        q, k, v, metadata, forward_args
                    )
            return fmha

        fmha = self._select_uncached(attn, q, k, v, metadata, forward_args)
        if fmha is None:
            return None
        self._cache[cache_key] = fmha
        self._announce(fmha, cache_key, metadata, generation_seq_len_q(q, metadata, forward_args))
        if self._cache_sanity_check_enabled:
            self._cache_inputs[cache_key] = _snapshot_fmha_cache_inputs(
                q, k, v, metadata, forward_args
            )
        return fmha

    def _select_uncached(
        self,
        attn: TrtllmAttention,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> Fmha | None:
        if attn.is_mla_enable:
            return self._select_mla(q, k, v, metadata, forward_args)
        return self._select_non_mla(attn, q, k, v, metadata, forward_args)

    def _select_non_mla(
        self,
        attn: TrtllmAttention,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> Fmha | None:
        has_context = metadata.num_contexts > 0
        has_generation = metadata.num_generations > 0
        if not has_context and not has_generation:
            return None

        context_fmha = None
        generation_fmha = None
        # A library declining this step's generation rows serves them only if no other one does.
        declined_fmha = None
        for fmha in self.fmha_libs:
            if fmha.is_supported(q, k, v, metadata, forward_args):
                # A higher-priority phased library that opted in already took the
                # generation rows of this mixed batch: let this library serve only the
                # context requests rather than the whole batch.
                if (
                    context_fmha is None
                    and generation_fmha is not None
                    and generation_fmha.pairs_with_whole_batch_context
                    and forward_args.attention_input_type == AttentionInputType.mixed
                    and generation_fmha is not fmha
                    and self._serves_context_phase(fmha, q, k, v, metadata, forward_args)
                ):
                    combined_fmha = CombinedFmha(attn)
                    combined_fmha.set_fmha_impls(fmha, generation_fmha)
                    return combined_fmha
                return fmha

            if not isinstance(fmha, PhasedFmha):
                continue

            if has_context and context_fmha is None:
                if fmha.is_supported(
                    q,
                    k,
                    v,
                    metadata,
                    forward_args,
                    phase=FmhaPhase.CONTEXT,
                ):
                    context_fmha = fmha
            if has_generation and generation_fmha is None:
                if fmha.is_supported(
                    q,
                    k,
                    v,
                    metadata,
                    forward_args,
                    phase=FmhaPhase.GENERATION,
                ):
                    if (
                        fmha.pairs_with_whole_batch_context
                        and has_both_phases(metadata, forward_args)
                        and not fmha.serves_mixed_generation_rows(metadata)
                    ):
                        if declined_fmha is None:
                            declined_fmha = fmha
                    else:
                        generation_fmha = fmha

            if has_context and context_fmha is None:
                continue
            if has_generation and generation_fmha is None:
                continue
            if context_fmha is None:
                return generation_fmha
            if generation_fmha is None:
                return context_fmha
            if context_fmha is generation_fmha:
                continue

            combined_fmha = CombinedFmha(attn)
            combined_fmha.set_fmha_impls(context_fmha, generation_fmha)
            return combined_fmha
        if context_fmha is not None and declined_fmha is not None:
            combined_fmha = CombinedFmha(attn)
            combined_fmha.set_fmha_impls(context_fmha, declined_fmha)
            return combined_fmha
        return None

    @staticmethod
    def _serves_context_phase(
        fmha: Fmha,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> bool:
        """Whether ``fmha``, which supports a whole mixed batch, can serve its context phase alone."""
        return isinstance(fmha, PhasedFmha) and fmha.is_supported(
            q, k, v, metadata, forward_args, phase=FmhaPhase.CONTEXT
        )

    def _select_mla(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> Fmha | None:
        if forward_args.attention_input_type == AttentionInputType.context_only:
            phase = FmhaPhase.CONTEXT
        elif forward_args.attention_input_type == AttentionInputType.generation_only:
            phase = FmhaPhase.GENERATION
        else:
            return None

        for fmha in self.fmha_libs:
            if isinstance(fmha, PhasedFmha):
                supported = fmha.is_supported(
                    q,
                    k,
                    v,
                    metadata,
                    forward_args,
                    phase=phase,
                )
            else:
                supported = fmha.is_supported(q, k, v, metadata, forward_args)
            if supported:
                return fmha
        return None


__all__ = ["FmhaManager", "generation_selection_cell"]
