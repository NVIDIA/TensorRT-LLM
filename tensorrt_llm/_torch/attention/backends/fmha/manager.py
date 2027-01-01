# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import bisect
import functools
import inspect
import os
from collections.abc import Iterator
from dataclasses import fields, is_dataclass
from enum import Enum
from typing import TYPE_CHECKING, NamedTuple, Sequence

import torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    CustomAttentionMask,
)
from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm.functional import AttentionMaskType
from tensorrt_llm.logger import logger

from . import registry
from .combined import CombinedFmha, generation_rows_uniform
from .interface import Fmha, FmhaPhase
from .phased import PhasedFmha, active_phases
from .registry import get_enabled_fmha_lib_classes

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import (
        TrtllmAttention,
        TrtllmAttentionMetadata,
    )


# Keep these general-purpose cache buckets aligned with the shape coverage used
# by TRTLLM-Gen JIT warmup in fmhaKernels.h. Adding the predecessor of every
# ceiling candidate prevents support changes at a candidate from aliasing with
# the interval immediately below it. Values above the largest grid point share
# the largest bucket.
_FMHA_CACHE_BATCH_SIZE_CANDIDATES: tuple[int, ...] = (
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    26,
    28,
    30,
    32,
    36,
    40,
    48,
    56,
    64,
    80,
    96,
    128,
    256,
    384,
    512,
    768,
    1024,
    1280,
    1536,
    2048,
)
_FMHA_CACHE_SEQ_LEN_Q_CANDIDATES: tuple[int, ...] = (1, 2, 4, 8, 32, 64, 128)


def _make_fmha_cache_grid(candidates: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(
        sorted(
            {
                boundary
                for candidate in candidates
                for boundary in (candidate - 1, candidate)
                if boundary > 0
            }
        )
    )


_FMHA_CACHE_BATCH_SIZE_GRID: tuple[int, ...] = _make_fmha_cache_grid(
    _FMHA_CACHE_BATCH_SIZE_CANDIDATES
)
_FMHA_CACHE_SEQ_LEN_Q_GRID: tuple[int, ...] = _make_fmha_cache_grid(
    _FMHA_CACHE_SEQ_LEN_Q_CANDIDATES
)
_FMHA_CACHE_SANITY_CHECK_ENV = "TRTLLM_FMHA_CACHE_SANITY_CHECK"


class _ReadOnlyKVCacheInputs(NamedTuple):
    """Input layout and cache availability of a read-only attention request."""

    query_rank: int
    query_width: int
    query_dtype: torch.dtype
    attention_input_type: AttentionInputType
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

    context_batch_size: int
    generation_batch_size: int
    generation_seq_len_q: int
    # Whether every generation row carries generation_seq_len_q tokens: a row without drafts can
    # sit next to 1 + K rows, and libraries that slice the tokens into equal rows decline that.
    generation_rows_uniform: bool
    attention_mask_type: AttentionMaskType
    is_fused_qkv: bool
    update_kv_cache: bool
    read_only_kv_inputs: _ReadOnlyKVCacheInputs | None
    has_variable_window: bool
    use_spec_decoding: bool
    # Only libraries that override Fmha.request_selection_key contribute.
    request_keys: tuple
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
    # Library-specific inputs to support and performance decisions.
    library_keys: tuple


_FmhaCacheInputs = dict[str, str]
_FMHA_CACHE_INPUT_EXCLUDED_FIELDS = frozenset({"kv_cache_manager"})


def _should_snapshot_fmha_cache_field(value: object, name: str) -> bool:
    descriptor = inspect.getattr_static(type(value), name, None)
    return (
        not name.startswith("_")
        and name not in _FMHA_CACHE_INPUT_EXCLUDED_FIELDS
        and not isinstance(descriptor, (property, functools.cached_property))
    )


def _normalize_fmha_cache_grid_value(value: int, grid: tuple[int, ...]) -> int:
    if value <= 0:
        return 0
    index = bisect.bisect_left(grid, value)
    return grid[min(index, len(grid) - 1)]


def _is_fmha_cache_enabled() -> bool:
    # Selection policy may differ while tuning (currently for CuTe DSL MLA).
    # Keep all temporary selections out of the serving cache so future FMHAs
    # inherit the same cache boundary.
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
    """(generation requests, generation q_len) of a request at the upper bound of its selection-cache cell.

    A library whose support is monotone in these sizes evaluates it here, so the result holds for every request
    sharing the cell (see ``Fmha.is_supported``).
    """
    num_generations = metadata.num_generations
    if num_generations <= 0:
        return 0, 0
    num_tokens = q.shape[0]
    if forward_args.attention_input_type == AttentionInputType.mixed:
        num_tokens -= metadata.num_ctx_tokens
    return generation_cell_bound(num_generations, num_tokens // num_generations)


def generation_cell_bound(num_generations: int, q_len: int) -> tuple[int, int]:
    """(generation requests, q_len) at the upper bound of their selection-cache cell (``generation_selection_cell``):
    a decision made for the call's own sizes must evaluate a library's support here to agree with its selection."""
    return (
        max(
            num_generations,
            _normalize_fmha_cache_grid_value(num_generations, _FMHA_CACHE_BATCH_SIZE_GRID),
        ),
        max(q_len, _normalize_fmha_cache_grid_value(q_len, _FMHA_CACHE_SEQ_LEN_Q_GRID)),
    )


class _MixedCandidate(NamedTuple):
    library: Fmha
    # True means preferred, False means backup, and None excludes this phase from pairs.
    context: bool | None
    generation: bool | None
    whole_score: int | None


def _mixed_backups(candidates: list[_MixedCandidate]) -> Iterator[tuple[int, Fmha, Fmha]]:
    """Yield valid selections in priority order, with the number of preferred phases."""
    for index, current in enumerate(candidates):
        # Earlier partners take priority over the current library serving the whole batch.
        for i in range(index):
            earlier = candidates[i]
            if earlier.library is current.library:
                continue
            if earlier.context is not None and current.generation is not None:
                yield earlier.context + current.generation, earlier.library, current.library
            if current.context is not None and earlier.generation is not None:
                yield current.context + earlier.generation, current.library, earlier.library
        if current.whole_score is not None:
            yield current.whole_score, current.library, current.library


def _combine(attn: TrtllmAttention, context: Fmha, generation: Fmha) -> CombinedFmha:
    assert isinstance(context, PhasedFmha) and isinstance(generation, PhasedFmha)
    combined = CombinedFmha(attn)
    combined.set_fmha_impls(context, generation)
    return combined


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
        self._cache: dict[_FmhaCacheKey, Fmha] = {}
        self._cache_inputs: dict[_FmhaCacheKey, _FmhaCacheInputs] = {}
        # Environment configuration is fixed for the manager lifetime so
        # normal forwarding never pays for an environment lookup.
        self._cache_sanity_check_enabled = _is_fmha_cache_sanity_check_enabled()
        self.fmha_libs: list[Fmha] = []
        candidates = get_enabled_fmha_lib_classes(
            fmha_libs,
            use_fmha_libs_env=use_fmha_libs_env,
            prepended_fmha_lib_classes=getattr(attn, "prepended_fmha_lib_classes", ()),
        )
        for fmha_cls in candidates:
            if fmha_cls.is_available(attn):
                self.fmha_libs.append(fmha_cls(attn))
        available = tuple(type(fmha) for fmha in self.fmha_libs)
        self._key_libs_src: list[Fmha] | None = None
        self._key_libs: tuple[type[Fmha], ...] = ()
        self._request_key_libs: tuple[Fmha, ...] = ()
        self._layer_idx = getattr(attn, "layer_idx", None)
        # Only a library that serves uniform generation rows alone makes the key check them.
        self._keys_rows_uniform = any(
            getattr(fmha, "requires_uniform_generation_rows", False) for fmha in self.fmha_libs
        )
        registry.INITIALIZED_FMHA_LIBS.update(available)

    def _announce(self, fmha: Fmha, cache_key: _FmhaCacheKey | None) -> None:
        message = f"FMHA layer {self._layer_idx}: {type(fmha).__name__} serves"
        # Autotuning can select this library before the first cached request.
        prefix = "fmha_serves_uncached" if cache_key is None else "fmha_serves"
        if cache_key is None:
            message += " uncached requests."
        else:
            message += (
                f" {cache_key.attention_mask_type.name} requests "
                f"(context_batch<={cache_key.context_batch_size}, "
                f"generation_batch<={cache_key.generation_batch_size}, "
                f"generation_seq_len_q<={cache_key.generation_seq_len_q}, "
                f"output_dtype={cache_key.output_dtype})."
            )
        logger.info_once(message, key=f"{prefix}:{self._layer_idx}:{type(fmha).__name__}")

    def _make_cache_key(
        self,
        q: torch.Tensor,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
        *,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
    ) -> _FmhaCacheKey:
        """Build the dynamic FMHA cache key for one attention instance.

        FMHA cache inputs not represented here must remain invariants for
        the manager lifetime. Constructing a new manager starts a new cache.

        Input form and cache-update flags are keyed independently. Read-only
        calls also key their query layout and cache metadata availability.

        Batch size and generation Q length use ceiling grid buckets based on
        TRTLLM-Gen JIT warmup candidates. Each candidate and its predecessor
        are separate grid points so a support boundary at the candidate cannot
        alias with the interval below it. The executor pads linear
        speculative-decoding rows to a uniform Q length, but a row without
        drafts keeps one token, so with a library that serves only uniform
        rows the key also records whether the generation rows are uniform.

        The batch fields describe the complete source scheduler batch, even
        when ``q`` contains only one compacted phase. Ordinary attention
        instances use mixed inputs, while MLA instances use those compacted
        phase calls, so the zero Q length still distinguishes a context-only
        subcall from a generation-active subcall.
        """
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

        context_batch_size = _normalize_fmha_cache_grid_value(
            metadata.num_contexts, _FMHA_CACHE_BATCH_SIZE_GRID
        )
        generation_batch_size = _normalize_fmha_cache_grid_value(
            metadata.num_generations, _FMHA_CACHE_BATCH_SIZE_GRID
        )
        generation_seq_len_q = 0
        rows_uniform = True
        if attention_input_type != AttentionInputType.context_only and metadata.num_generations > 0:
            generation_num_tokens = q.shape[0]
            if attention_input_type == AttentionInputType.mixed:
                generation_num_tokens -= metadata.num_ctx_tokens
            if self._keys_rows_uniform:
                rows_uniform = generation_rows_uniform(q, metadata, generation_num_tokens)
            generation_seq_len_q = generation_num_tokens // metadata.num_generations
            generation_seq_len_q = _normalize_fmha_cache_grid_value(
                generation_seq_len_q, _FMHA_CACHE_SEQ_LEN_Q_GRID
            )

        sparse_runtime_params = forward_args.sparse_runtime_params
        block_sparse_inputs = sparse_runtime_params.block_sparse_inputs
        read_only_kv_inputs: _ReadOnlyKVCacheInputs | None = None
        if not forward_args.update_kv_cache:
            read_only_kv_inputs = _ReadOnlyKVCacheInputs(
                query_rank=q.ndim,
                query_width=q.shape[-1] if q.ndim else 0,
                query_dtype=q.dtype,
                attention_input_type=attention_input_type,
                has_key_input=k is not None,
                has_value_input=v is not None,
                use_paged_context_fmha=metadata.use_paged_context_fmha,
                has_block_offsets=metadata.kv_cache_block_offsets is not None,
                has_pool_pointers=metadata.host_kv_cache_pool_pointers is not None,
                has_pool_mapping=metadata.host_kv_cache_pool_mapping is not None,
            )
        # Models can replace the library list during setup. Refresh both the classes
        # that supply step keys and the instances that supply request keys.
        if self._key_libs_src is not self.fmha_libs:
            self._key_libs_src = self.fmha_libs
            self._key_libs = tuple(
                type(fmha)
                for fmha in self.fmha_libs
                if type(fmha).selection_cache_key.__func__ is not Fmha.selection_cache_key.__func__
            )
            self._request_key_libs = tuple(
                lib
                for lib in self.fmha_libs
                if type(lib).request_selection_key is not Fmha.request_selection_key
            )
        request_keys: tuple = ()
        for lib in self._request_key_libs:
            request_keys += (lib.request_selection_key(q, k, v, metadata, forward_args),)
        return _FmhaCacheKey(
            context_batch_size=context_batch_size,
            generation_batch_size=generation_batch_size,
            generation_seq_len_q=generation_seq_len_q,
            generation_rows_uniform=rows_uniform,
            attention_mask_type=attention_mask_type,
            is_fused_qkv=forward_args.is_fused_qkv,
            update_kv_cache=forward_args.update_kv_cache,
            read_only_kv_inputs=read_only_kv_inputs,
            has_variable_window=forward_args.variable_window_token_starts is not None,
            use_spec_decoding=metadata.use_spec_decoding,
            request_keys=request_keys,
            has_block_sparse_inputs=block_sparse_inputs is not None,
            has_skip_softmax_prefill=bool(sparse_runtime_params.threshold_scale_factor_prefill),
            has_skip_softmax_decode=bool(sparse_runtime_params.threshold_scale_factor_decode),
            sage_attn_smooth_v=forward_args.sage_attn_smooth_v,
            output_dtype=output_dtype,
            output_sf_dtype=output_sf_dtype,
            deferred_prologue=(
                forward_args.kv_append is not None and forward_args.kv_append.fold is not None
            ),
            library_keys=(
                tuple(cls.selection_cache_key(metadata) for cls in self._key_libs)
                if self._key_libs
                else ()
            ),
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
            fmha = self._select_uncached(attn, q, k, v, metadata, forward_args)
            if fmha is not None:
                self._announce(fmha, None)
            return fmha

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
        self._announce(fmha, cache_key)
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
        input_type = forward_args.attention_input_type
        if attn.is_mla_enable and input_type == AttentionInputType.mixed:
            return None
        has_context, has_generation = active_phases(metadata, input_type)
        if has_context and has_generation:
            return self._select_mixed(attn, q, k, v, metadata, forward_args)
        if not has_context and not has_generation:
            return None

        phase = FmhaPhase.CONTEXT if has_context else FmhaPhase.GENERATION
        backup = None
        for fmha in self.fmha_libs:
            requested = phase if isinstance(fmha, PhasedFmha) else None
            # MLA supplies a compacted phase. Other calls can also use the whole-request interface.
            if attn.is_mla_enable:
                supported = fmha.is_supported(q, k, v, metadata, forward_args, phase=requested)
            else:
                supported = fmha.is_supported(q, k, v, metadata, forward_args)
                if not supported and requested is not None:
                    supported = fmha.is_supported(q, k, v, metadata, forward_args, phase=requested)
            if not supported:
                continue
            if fmha.is_perf_favorable(q, k, v, metadata, forward_args, phase=requested):
                return fmha
            if backup is None:
                backup = fmha
                logger.debug(f"Keeping {type(fmha).__name__} as the {phase.value} backup.")
        if backup is not None:
            logger.debug(f"Selected {type(backup).__name__} as the {phase.value} backup.")
        return backup

    def _select_mixed(
        self,
        attn: TrtllmAttention,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> Fmha | None:
        """Return the first fully preferred selection. Compare backups only if none exists."""
        preferred_context: _MixedCandidate | None = None
        preferred_generation: _MixedCandidate | None = None
        candidates: list[_MixedCandidate] = []

        # Score each phase once per library. Check standalone support separately.
        preferences: dict[FmhaPhase, bool] = {}

        def preference(lib: PhasedFmha, phase: FmhaPhase) -> bool:
            if phase not in preferences:
                preferences[phase] = lib.is_perf_favorable(
                    q, k, v, metadata, forward_args, phase=phase
                )
            return preferences[phase]

        def standalone_preference(lib: PhasedFmha, phase: FmhaPhase) -> bool | None:
            if not lib.is_supported(q, k, v, metadata, forward_args, phase=phase):
                return None
            preferred = preference(lib, phase)
            if not preferred:
                logger.debug(f"{type(lib).__name__} is a backup for mixed-batch {phase.value}.")
            return preferred

        for fmha in self.fmha_libs:
            preferences.clear()
            # Try to pair with an earlier preferred provider before checking the whole batch.
            context = generation = None
            if isinstance(fmha, PhasedFmha):
                if preferred_context is not None:
                    generation = standalone_preference(fmha, FmhaPhase.GENERATION)
                    if generation and preferred_context.library is not fmha:
                        return _combine(attn, preferred_context.library, fmha)
                if preferred_generation is not None:
                    context = standalone_preference(fmha, FmhaPhase.CONTEXT)
                    if context and preferred_generation.library is not fmha:
                        return _combine(attn, fmha, preferred_generation.library)

            whole_score = None
            if fmha.is_supported(q, k, v, metadata, forward_args):
                if isinstance(fmha, PhasedFmha):
                    whole_score = preference(fmha, FmhaPhase.CONTEXT) + preference(
                        fmha, FmhaPhase.GENERATION
                    )
                else:
                    whole_score = (
                        2 if fmha.is_perf_favorable(q, k, v, metadata, forward_args) else 0
                    )
                if whole_score == 2:
                    return fmha

            if isinstance(fmha, PhasedFmha):
                # We only need another provider for a preferred phase if the first
                # provider can also serve the opposite phase in a pair.
                if preferred_generation is None and (
                    preferred_context is None or preferred_context.generation is not None
                ):
                    context = standalone_preference(fmha, FmhaPhase.CONTEXT)
                if preferred_context is None and (
                    preferred_generation is None or preferred_generation.context is not None
                ):
                    generation = standalone_preference(fmha, FmhaPhase.GENERATION)

            if context is None and generation is None and whole_score is None:
                continue
            candidate = _MixedCandidate(fmha, context, generation, whole_score)
            candidates.append(candidate)
            if context and preferred_context is None:
                preferred_context = candidate
            if generation and preferred_generation is None:
                preferred_generation = candidate

        best = max(_mixed_backups(candidates), key=lambda choice: choice[0], default=None)
        if best is None:
            return None
        _, ctx, gen = best
        backup = ctx if ctx is gen else _combine(attn, ctx, gen)
        if logger.is_debug_enabled():
            logger.debug(f"Selected mixed-batch backup {_describe_fmha_cache_value(backup)}.")
        return backup


__all__ = ["FmhaManager", "generation_selection_cell"]
