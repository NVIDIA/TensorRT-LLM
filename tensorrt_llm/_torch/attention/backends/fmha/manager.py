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

import bisect
import functools
import inspect
import os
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

from . import flash_attn4_context, registry
from .combined import CombinedFmha, generation_rows_uniform
from .interface import Fmha, FmhaPhase
from .phased import PhasedFmha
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


def _has_both_phases(metadata: TrtllmAttentionMetadata, forward_args: AttentionForwardArgs) -> bool:
    return (
        forward_args.attention_input_type == AttentionInputType.mixed
        and metadata.num_contexts > 0
        and metadata.num_generations > 0
    )


_MixedGenerationChoices = tuple[tuple[PhasedFmha, bool], ...]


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


class _VisionContextInputs(NamedTuple):
    """Layout, window and optional operands for cache-free vision attention."""

    attention_input_type: AttentionInputType
    query_dtype: torch.dtype
    key_dtype: torch.dtype | None
    value_dtype: torch.dtype | None
    full_window: bool
    has_window_ends: bool
    extra_operands: tuple[bool, ...]
    is_cuda_graph: bool
    has_vision_layout: bool
    uses_kv_cache: bool
    enable_helix: bool
    qk_fp8_per_tensor: bool
    v_fp8_per_tensor: bool
    vc_attention: bool
    sage_qk_dtype: torch.dtype | None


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
    vision_context: _VisionContextInputs | None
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
    # Per-step plan state of the libraries that plan steps (Fmha.selection_cache_key):
    # such a library supports a batch only as its plan says.
    library_plans: tuple
    # Per-step choice of each generation library paired with a whole-batch context library
    # (PhasedFmha.serves_mixed_generation_rows) for a batch with both phases.
    mixed_generation_rows: tuple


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
        # Libraries of this layer that prepare() plans every step (Fmha.plan_step): their
        # support follows that plan.
        available = tuple(type(fmha) for fmha in self.fmha_libs)
        self._planning_libs = tuple(fmha_cls for fmha_cls in available if fmha_cls.plans_steps())
        # Only layers with a vision candidate need per-call alignment and stride checks.
        self._vision_width = (
            attn.num_heads * attn.head_dim
            if any(issubclass(cls, flash_attn4_context.FlashAttn4ContextFmha) for cls in available)
            else 0
        )
        self._paired_mixed_libs_src: list[Fmha] | None = None
        self._paired_mixed_libs: tuple[PhasedFmha, ...] = ()
        self._layer_idx = getattr(attn, "layer_idx", None)
        # Only a library that serves uniform generation rows alone makes the key check them.
        self._keys_rows_uniform = any(
            getattr(fmha, "requires_uniform_generation_rows", False) for fmha in self.fmha_libs
        )
        registry.INITIALIZED_FMHA_LIBS.update(available)

    def _announce(self, fmha: Fmha, cache_key: _FmhaCacheKey | None) -> None:
        message = f"FMHA layer {self._layer_idx}: {type(fmha).__name__} serves"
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
        logger.info_once(message, key=f"fmha_serves:{self._layer_idx}:{type(fmha).__name__}")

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
        vision_context = None
        if self._vision_width and context_batch_size and not generation_batch_size:
            window = forward_args.attention_window_size
            full_window = window is None or window >= metadata.max_seq_len
            extras = flash_attn4_context.extra_operands(forward_args)
            vision_context = _VisionContextInputs(
                attention_input_type=attention_input_type,
                query_dtype=q.dtype,
                key_dtype=k.dtype if k is not None else None,
                value_dtype=v.dtype if v is not None else None,
                full_window=full_window,
                has_window_ends=forward_args.variable_window_token_ends is not None,
                extra_operands=extras,
                is_cuda_graph=metadata.is_cuda_graph,
                # Only eager full-window requests without auxiliary operands
                # depend on the vision kernel's 16-byte row alignment.
                has_vision_layout=(
                    not metadata.is_cuda_graph
                    and full_window
                    and not any(extras)
                    and flash_attn4_context.has_vision_layout(
                        q, k, v, forward_args.output, metadata, self._vision_width
                    )
                ),
                uses_kv_cache=metadata.kv_cache_manager is not None
                or (metadata.kv_cache_params is not None and metadata.kv_cache_params.use_cache),
                enable_helix=getattr(metadata, "enable_helix", False),
                qk_fp8_per_tensor=forward_args.qk_fp8_per_tensor,
                v_fp8_per_tensor=forward_args.v_fp8_per_tensor,
                vc_attention=forward_args.vc_attention,
                sage_qk_dtype=forward_args.sage_attn_qk_dtype,
            )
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
            vision_context=vision_context,
            has_block_sparse_inputs=block_sparse_inputs is not None,
            has_skip_softmax_prefill=bool(sparse_runtime_params.threshold_scale_factor_prefill),
            has_skip_softmax_decode=bool(sparse_runtime_params.threshold_scale_factor_decode),
            sage_attn_smooth_v=forward_args.sage_attn_smooth_v,
            output_dtype=output_dtype,
            output_sf_dtype=output_sf_dtype,
            deferred_prologue=(
                forward_args.kv_append is not None and forward_args.kv_append.fold is not None
            ),
            library_plans=(
                tuple(fmha_cls.selection_cache_key(metadata) for fmha_cls in self._planning_libs)
                if self._planning_libs
                else ()
            ),
            mixed_generation_rows=(
                tuple(
                    serves for _, serves in self._mixed_generation_choices(metadata, forward_args)
                )
                if self._get_paired_mixed_libs()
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
        if attn.is_mla_enable:
            return self._select_mla(q, k, v, metadata, forward_args)
        declined = tuple(
            fmha
            for fmha, serves in self._mixed_generation_choices(metadata, forward_args)
            if not serves
        )
        return self._select_non_mla(attn, q, k, v, metadata, forward_args, declined)

    def _get_paired_mixed_libs(self) -> tuple[PhasedFmha, ...]:
        if self._paired_mixed_libs_src is not self.fmha_libs:
            self._paired_mixed_libs_src = self.fmha_libs
            self._paired_mixed_libs = tuple(
                fmha
                for fmha in self.fmha_libs
                if isinstance(fmha, PhasedFmha) and fmha.pairs_with_whole_batch_context
            )
        return self._paired_mixed_libs

    def _mixed_generation_choices(
        self, metadata: TrtllmAttentionMetadata, forward_args: AttentionForwardArgs
    ) -> _MixedGenerationChoices:
        """Each library paired with a whole-batch context library and whether it serves the
        generation rows of this batch with both phases (``serves_mixed_generation_rows``)."""
        paired = self._get_paired_mixed_libs()
        if not paired or not _has_both_phases(metadata, forward_args):
            return ()
        return tuple((fmha, fmha.serves_mixed_generation_rows(metadata)) for fmha in paired)

    def _select_non_mla(
        self,
        attn: TrtllmAttention,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
        declined_generation: tuple[PhasedFmha, ...] = (),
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
                    if fmha not in declined_generation:
                        generation_fmha = fmha
                    elif declined_fmha is None:
                        declined_fmha = fmha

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
