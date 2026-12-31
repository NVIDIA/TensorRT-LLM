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

from . import registry
from .combined import CombinedFmha, generation_rows_uniform
from .global_selector import GlobalFmhaSelector
from .interface import Fmha, FmhaPhase
from .perf_table import FMHA_GLOBAL_KV_LEN_BUCKETS
from .phased import PhasedFmha
from .registry import get_enabled_fmha_lib_classes
from .selection import (
    FmhaSelectionContext,
    FmhaSelectionTrace,
    FmhaSelector,
    _detect_chunked_prefill,
    _extract_max_kv_len,
    fmha_lib_name,
)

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
    # Quantized KV-length buckets (overall and per phase); 0 unless the selector uses KV bucketing.
    kv_len_bucket: int = 0
    context_kv_len_bucket: int = 0
    generation_kv_len_bucket: int = 0
    # Additional selector-visible request fields (populated only when a selector is active).
    selector_q_dtype: torch.dtype | None = None
    selector_attention_input_type: AttentionInputType | None = None
    selector_sliding_window: int = 0
    selector_has_sinks: bool = False
    selector_is_chunked_prefill: bool = False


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
    # Selection policy may differ while tuning (currently for CuTe DSL MLA) or
    # during benchmark perf-gate bypass sweeps. Keep all temporary selections
    # out of the serving cache so future FMHAs inherit the same cache boundary.
    from .selection import is_fmha_perf_gate_bypassed

    if is_fmha_perf_gate_bypassed():
        return False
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
        fmha_selector: FmhaSelector | None = None,
    ) -> None:
        """Resolve and construct the available libraries for one layer.

        Args:
            attn: The owning attention layer.
            fmha_libs: Ordered base FMHA names or classes. None selects the
                selector's ``fmha_libs`` when provided, or the defaults. ``[]``
                selects an empty base list. The layer's legacy prepends are
                tried first.
            use_fmha_libs_env: Apply TLLM_FMHA_LIBS to the base candidates.
                Initialized classes are also registered for shared metadata.
            fmha_selector: Optional kernel selector that reorders or selects
                resolved candidates per request context.
        """
        self._cache: dict[_FmhaCacheKey, Fmha] = {}
        self._cache_inputs: dict[_FmhaCacheKey, _FmhaCacheInputs] = {}
        # Environment configuration is fixed for the manager lifetime so
        # normal forwarding never pays for an environment lookup.
        self._cache_sanity_check_enabled = _is_fmha_cache_sanity_check_enabled()
        if fmha_selector is None:
            fmha_selector = GlobalFmhaSelector.from_env()
        self._selector: FmhaSelector | None = fmha_selector
        (
            self._batch_size_grid,
            self._seq_len_q_grid,
            self._kv_len_grid,
            self._keys_kv_len,
        ) = self._build_cache_grids(self._selector)
        base_fmha_libs = fmha_libs
        selector_fmha_libs = getattr(self._selector, "fmha_libs", None)
        if base_fmha_libs is None and selector_fmha_libs is not None:
            base_fmha_libs = selector_fmha_libs
        self.fmha_libs: list[Fmha] = []
        candidates = get_enabled_fmha_lib_classes(
            base_fmha_libs,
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
        self._paired_mixed_libs_src: list[Fmha] | None = None
        self._paired_mixed_libs: tuple[PhasedFmha, ...] = ()
        self._layer_idx = getattr(attn, "layer_idx", None)
        # Only a library that serves uniform generation rows alone, or an active selector
        # that reads `generation_rows_uniform`, makes the key check row uniformity.
        self._keys_rows_uniform = self._selector is not None or any(
            getattr(fmha, "requires_uniform_generation_rows", False) for fmha in self.fmha_libs
        )
        registry.INITIALIZED_FMHA_LIBS.update(available)

    @staticmethod
    def _build_cache_grids(
        selector: FmhaSelector | None,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], bool]:
        """Merge selector size boundaries into the selection-cache ceiling grids."""
        if selector is None:
            return _FMHA_CACHE_BATCH_SIZE_GRID, _FMHA_CACHE_SEQ_LEN_Q_GRID, (), False
        batch_fn = getattr(selector, "batch_size_boundaries", None)
        seq_fn = getattr(selector, "seq_len_q_boundaries", None)
        kv_fn = getattr(selector, "kv_len_boundaries", None)
        extra_batch = tuple(batch_fn()) if callable(batch_fn) else ()
        extra_seq = tuple(seq_fn()) if callable(seq_fn) else ()
        extra_kv = tuple(kv_fn()) if callable(kv_fn) else ()
        batch_grid = (
            tuple(sorted(set(_FMHA_CACHE_BATCH_SIZE_GRID) | set(extra_batch)))
            if extra_batch
            else _FMHA_CACHE_BATCH_SIZE_GRID
        )
        seq_grid = (
            tuple(sorted(set(_FMHA_CACHE_SEQ_LEN_Q_GRID) | set(extra_seq)))
            if extra_seq
            else _FMHA_CACHE_SEQ_LEN_Q_GRID
        )
        uses_kv = bool(getattr(selector, "uses_kv_len_bucketing", False)) or bool(extra_kv)
        kv_grid = tuple(sorted(set(FMHA_GLOBAL_KV_LEN_BUCKETS) | set(extra_kv))) if uses_kv else ()
        return batch_grid, seq_grid, kv_grid, uses_kv

    @property
    def selector(self) -> FmhaSelector | None:
        """Active FMHA kernel selector for this layer, or None for fixed order."""
        return self._selector

    def set_selector(self, selector: FmhaSelector | None) -> None:
        """Replace the active selector, refresh cache grids, and clear cached selections."""
        self._selector = selector
        (
            self._batch_size_grid,
            self._seq_len_q_grid,
            self._kv_len_grid,
            self._keys_kv_len,
        ) = self._build_cache_grids(selector)
        self._keys_rows_uniform = self._selector is not None or any(
            getattr(fmha, "requires_uniform_generation_rows", False) for fmha in self.fmha_libs
        )
        self._cache.clear()
        self._cache_inputs.clear()

    def _is_global_selector(self) -> bool:
        return callable(getattr(self._selector, "select_best", None))

    @staticmethod
    def _supports_candidate(
        fmha: Fmha,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
        *,
        phase: FmhaPhase | None = None,
    ) -> bool:
        check_phase = phase if isinstance(fmha, PhasedFmha) else None
        return fmha.is_supported(q, k, v, metadata, forward_args, phase=check_phase)

    def _announce(self, fmha: Fmha, cache_key: _FmhaCacheKey) -> None:
        # One line per library per layer is enough to tell which kernel
        # serves a model; the logger dedups on the key.
        logger.info_once(
            f"FMHA layer {self._layer_idx}: {type(fmha).__name__} serves "
            f"{cache_key.attention_mask_type.name} requests "
            f"(context_batch<={cache_key.context_batch_size}, "
            f"generation_batch<={cache_key.generation_batch_size}, "
            f"generation_seq_len_q<={cache_key.generation_seq_len_q}, "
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
            metadata.num_contexts, self._batch_size_grid
        )
        generation_batch_size = _normalize_fmha_cache_grid_value(
            metadata.num_generations, self._batch_size_grid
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
                generation_seq_len_q, self._seq_len_q_grid
            )

        sparse_runtime_params = forward_args.sparse_runtime_params
        block_sparse_inputs = sparse_runtime_params.block_sparse_inputs
        kv_len_bucket = 0
        context_kv_len_bucket = 0
        generation_kv_len_bucket = 0
        if self._keys_kv_len:
            raw_kv_len = _extract_max_kv_len(metadata)
            kv_len_bucket = _normalize_fmha_cache_grid_value(raw_kv_len, self._kv_len_grid)
            if metadata.num_contexts > 0:
                raw_ctx_kv = _extract_max_kv_len(metadata, phase=FmhaPhase.CONTEXT)
                context_kv_len_bucket = _normalize_fmha_cache_grid_value(
                    raw_ctx_kv, self._kv_len_grid
                )
            if metadata.num_generations > 0:
                raw_gen_kv = _extract_max_kv_len(metadata, phase=FmhaPhase.GENERATION)
                generation_kv_len_bucket = _normalize_fmha_cache_grid_value(
                    raw_gen_kv, self._kv_len_grid
                )
        selector_q_dtype: torch.dtype | None = None
        selector_attention_input_type: AttentionInputType | None = None
        selector_sliding_window = 0
        selector_has_sinks = False
        selector_is_chunked_prefill = False
        if self._selector is not None:
            selector_q_dtype = q.dtype
            selector_attention_input_type = attention_input_type
            raw_window = getattr(forward_args, "attention_window_size", None)
            max_seq_len = int(getattr(metadata, "max_seq_len", 0) or 0)
            if isinstance(raw_window, int) and not isinstance(raw_window, bool) and raw_window > 0:
                if (max_seq_len > 0 and raw_window < max_seq_len) or (
                    max_seq_len == 0 and kv_len_bucket > 0 and raw_window < kv_len_bucket
                ):
                    selector_sliding_window = raw_window
            selector_has_sinks = getattr(forward_args, "attention_sinks", None) is not None
            selector_is_chunked_prefill = _detect_chunked_prefill(
                metadata,
                metadata.num_contexts,
                FmhaPhase.CONTEXT if metadata.num_contexts > 0 else None,
            )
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
        return _FmhaCacheKey(
            context_batch_size=context_batch_size,
            generation_batch_size=generation_batch_size,
            generation_seq_len_q=generation_seq_len_q,
            generation_rows_uniform=rows_uniform,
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
            kv_len_bucket=kv_len_bucket,
            context_kv_len_bucket=context_kv_len_bucket,
            generation_kv_len_bucket=generation_kv_len_bucket,
            selector_q_dtype=selector_q_dtype,
            selector_attention_input_type=selector_attention_input_type,
            selector_sliding_window=selector_sliding_window,
            selector_has_sinks=selector_has_sinks,
            selector_is_chunked_prefill=selector_is_chunked_prefill,
        )

    def _build_selection_context(
        self,
        attn: TrtllmAttention,
        q: torch.Tensor,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
        *,
        phase: FmhaPhase | None = None,
        cache_key: _FmhaCacheKey | None = None,
    ) -> FmhaSelectionContext:
        key = (
            cache_key if cache_key is not None else self._make_cache_key(q, metadata, forward_args)
        )
        max_kv_len: int | None = None
        if self._keys_kv_len:
            if phase == FmhaPhase.CONTEXT and key.context_kv_len_bucket > 0:
                max_kv_len = key.context_kv_len_bucket
            elif phase == FmhaPhase.GENERATION and key.generation_kv_len_bucket > 0:
                max_kv_len = key.generation_kv_len_bucket
            else:
                max_kv_len = key.kv_len_bucket
        return FmhaSelectionContext.from_request(
            attn,
            q,
            metadata,
            forward_args,
            phase=phase,
            context_batch_size=key.context_batch_size,
            generation_batch_size=key.generation_batch_size,
            generation_seq_len_q=key.generation_seq_len_q,
            max_kv_len=max_kv_len,
            generation_rows_uniform=key.generation_rows_uniform,
            attention_mask_type=key.attention_mask_type.name,
        )

    def _rank_candidates(
        self,
        attn: TrtllmAttention,
        q: torch.Tensor,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
        *,
        phase: FmhaPhase | None = None,
        cache_key: _FmhaCacheKey | None = None,
    ) -> list[Fmha]:
        if self._selector is None:
            return self.fmha_libs
        context = self._build_selection_context(
            attn, q, metadata, forward_args, phase=phase, cache_key=cache_key
        )
        return list(self._selector.rank_candidates(context, self.fmha_libs))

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
                uncached_fmha = self._select_uncached(
                    attn, q, k, v, metadata, forward_args, cache_key=cache_key
                )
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

        fmha = self._select_uncached(attn, q, k, v, metadata, forward_args, cache_key=cache_key)
        if fmha is None:
            return None
        self._cache[cache_key] = fmha
        self._announce(fmha, cache_key)
        if self._cache_sanity_check_enabled:
            self._cache_inputs[cache_key] = _snapshot_fmha_cache_inputs(
                q, k, v, metadata, forward_args
            )
        return fmha

    def select_for_phase(
        self,
        attn: TrtllmAttention,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
        phase: FmhaPhase,
    ) -> Fmha | None:
        """Select the highest-priority supported FMHA library for a specific attention phase."""
        if self._is_global_selector():
            context = self._build_selection_context(attn, q, metadata, forward_args, phase=phase)
            return self._selector.select_best(  # type: ignore[union-attr]
                context, self.fmha_libs, q, k, v, metadata, forward_args, phase=phase
            ).selected
        context = self._build_selection_context(attn, q, metadata, forward_args, phase=phase)
        candidates = (
            list(self._selector.rank_candidates(context, self.fmha_libs))
            if self._selector is not None
            else self.fmha_libs
        )
        for fmha in candidates:
            if self._supports_candidate(fmha, q, k, v, metadata, forward_args, phase=phase):
                return fmha
        return None

    def explain_selection(
        self,
        attn: TrtllmAttention,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> FmhaSelectionTrace:
        """Run uncached selection and return a structured trace of candidate checks."""
        cache_key = self._make_cache_key(q, metadata, forward_args)

        def _trace_phase(
            phase: FmhaPhase | None,
            declined: tuple[PhasedFmha, ...] = (),
        ) -> tuple[Fmha | None, FmhaSelectionTrace]:
            ctx = self._build_selection_context(
                attn, q, metadata, forward_args, phase=phase, cache_key=cache_key
            )
            if self._is_global_selector():
                decision = self._selector.select_best(  # type: ignore[union-attr]
                    ctx,
                    self.fmha_libs,
                    q,
                    k,
                    v,
                    metadata,
                    forward_args,
                    phase=phase,
                    declined=declined,
                )
                feasible_set = set(decision.feasible_names)
                rejected = tuple(
                    (fmha_lib_name(lib), "unsupported")
                    for lib in self.fmha_libs
                    if fmha_lib_name(lib) not in feasible_set
                )
                trace = FmhaSelectionTrace(
                    context=ctx,
                    candidate_order=decision.feasible_names,
                    rejected=rejected,
                    selected=(
                        fmha_lib_name(decision.selected) if decision.selected is not None else None
                    ),
                    selection_tier=decision.tier,
                    scores_us=dict(decision.scores_us),
                )
                return decision.selected, trace
            candidates = (
                list(self._selector.rank_candidates(ctx, self.fmha_libs))
                if self._selector is not None
                else list(self.fmha_libs)
            )
            rejected: list[tuple[str, str]] = []
            selected_fmha: Fmha | None = None
            declined_fallback: Fmha | None = None
            for fmha in candidates:
                name = fmha_lib_name(fmha)
                if phase is not None and isinstance(fmha, PhasedFmha):
                    supported = self._supports_candidate(
                        fmha, q, k, v, metadata, forward_args, phase=phase
                    )
                else:
                    supported = self._supports_candidate(
                        fmha, q, k, v, metadata, forward_args, phase=None
                    )
                    if not supported and phase is not None and isinstance(fmha, PhasedFmha):
                        supported = self._supports_candidate(
                            fmha,
                            q,
                            k,
                            v,
                            metadata,
                            forward_args,
                            phase=phase,
                        )
                if not supported:
                    rejected.append((name, "unsupported"))
                    continue
                if fmha in declined:
                    rejected.append((name, "declined_mixed_generation_rows"))
                    if declined_fallback is None:
                        declined_fallback = fmha
                    continue
                selected_fmha = fmha
                break
            if selected_fmha is None and declined_fallback is not None:
                selected_fmha = declined_fallback
            trace = FmhaSelectionTrace(
                context=ctx,
                candidate_order=tuple(fmha_lib_name(lib) for lib in candidates),
                rejected=tuple(rejected),
                selected=fmha_lib_name(selected_fmha) if selected_fmha is not None else None,
            )
            return selected_fmha, trace

        if attn.is_mla_enable:
            if forward_args.attention_input_type == AttentionInputType.context_only:
                phase = FmhaPhase.CONTEXT
            elif forward_args.attention_input_type == AttentionInputType.generation_only:
                phase = FmhaPhase.GENERATION
            else:
                ctx = self._build_selection_context(
                    attn, q, metadata, forward_args, phase=None, cache_key=cache_key
                )
                return FmhaSelectionTrace(
                    context=ctx,
                    candidate_order=(),
                    rejected=(),
                    selected=None,
                )
            _, trace = _trace_phase(phase)
            return trace

        has_context = metadata.num_contexts > 0
        has_generation = metadata.num_generations > 0
        if has_context and not has_generation:
            _, trace = _trace_phase(FmhaPhase.CONTEXT)
            return trace
        if has_generation and not has_context:
            _, trace = _trace_phase(FmhaPhase.GENERATION)
            return trace

        declined = tuple(
            fmha
            for fmha, serves in self._mixed_generation_choices(metadata, forward_args)
            if not serves
        )
        whole_ctx = self._build_selection_context(
            attn, q, metadata, forward_args, phase=None, cache_key=cache_key
        )
        _, ctx_trace = _trace_phase(FmhaPhase.CONTEXT)
        _, gen_trace = _trace_phase(FmhaPhase.GENERATION, declined=declined)
        actual = self._select_non_mla(
            attn, q, k, v, metadata, forward_args, declined, cache_key=cache_key
        )
        selected_desc = (
            _describe_fmha_cache_value(actual)
            if isinstance(actual, CombinedFmha)
            else (fmha_lib_name(actual) if actual is not None else None)
        )
        whole_candidates = self._rank_candidates(
            attn, q, metadata, forward_args, phase=None, cache_key=cache_key
        )
        return FmhaSelectionTrace(
            context=whole_ctx,
            candidate_order=tuple(fmha_lib_name(lib) for lib in whole_candidates),
            rejected=(),
            selected=selected_desc,
            phase_traces={
                FmhaPhase.CONTEXT.value: ctx_trace,
                FmhaPhase.GENERATION.value: gen_trace,
            },
        )

    def _select_uncached(
        self,
        attn: TrtllmAttention,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
        *,
        cache_key: _FmhaCacheKey | None = None,
    ) -> Fmha | None:
        if attn.is_mla_enable:
            return self._select_mla(q, k, v, metadata, forward_args, attn=attn, cache_key=cache_key)
        declined = tuple(
            fmha
            for fmha, serves in self._mixed_generation_choices(metadata, forward_args)
            if not serves
        )
        return self._select_non_mla(
            attn, q, k, v, metadata, forward_args, declined, cache_key=cache_key
        )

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
        *,
        cache_key: _FmhaCacheKey | None = None,
    ) -> Fmha | None:
        has_context = metadata.num_contexts > 0
        has_generation = metadata.num_generations > 0
        if not has_context and not has_generation:
            return None

        if self._selector is None:
            return self._select_non_mla_ordered(
                attn,
                q,
                k,
                v,
                metadata,
                forward_args,
                self.fmha_libs,
                declined_generation,
            )

        if self._is_global_selector():
            return self._select_non_mla_global(
                attn,
                q,
                k,
                v,
                metadata,
                forward_args,
                declined_generation,
                cache_key=cache_key,
            )

        if has_context and not has_generation:
            ctx = self._build_selection_context(
                attn, q, metadata, forward_args, phase=FmhaPhase.CONTEXT, cache_key=cache_key
            )
            candidates = list(self._selector.rank_candidates(ctx, self.fmha_libs))
            return self._select_non_mla_ordered(
                attn,
                q,
                k,
                v,
                metadata,
                forward_args,
                candidates,
                declined_generation,
            )

        if has_generation and not has_context:
            ctx = self._build_selection_context(
                attn, q, metadata, forward_args, phase=FmhaPhase.GENERATION, cache_key=cache_key
            )
            candidates = list(self._selector.rank_candidates(ctx, self.fmha_libs))
            return self._select_non_mla_ordered(
                attn,
                q,
                k,
                v,
                metadata,
                forward_args,
                candidates,
                declined_generation,
            )

        whole_ctx = self._build_selection_context(
            attn, q, metadata, forward_args, phase=None, cache_key=cache_key
        )
        ctx_ctx = self._build_selection_context(
            attn, q, metadata, forward_args, phase=FmhaPhase.CONTEXT, cache_key=cache_key
        )
        gen_ctx = self._build_selection_context(
            attn, q, metadata, forward_args, phase=FmhaPhase.GENERATION, cache_key=cache_key
        )
        whole_candidates = list(self._selector.rank_candidates(whole_ctx, self.fmha_libs))
        ctx_candidates = list(self._selector.rank_candidates(ctx_ctx, self.fmha_libs))
        gen_candidates = list(self._selector.rank_candidates(gen_ctx, self.fmha_libs))
        if ctx_candidates == whole_candidates and gen_candidates == whole_candidates:
            return self._select_non_mla_ordered(
                attn,
                q,
                k,
                v,
                metadata,
                forward_args,
                whole_candidates,
                declined_generation,
            )

        supported_ctx = [
            fmha
            for fmha in ctx_candidates
            if isinstance(fmha, PhasedFmha)
            and self._supports_candidate(
                fmha,
                q,
                k,
                v,
                metadata,
                forward_args,
                phase=FmhaPhase.CONTEXT,
            )
        ]
        supported_gen_active: list[PhasedFmha] = []
        supported_gen_declined: list[PhasedFmha] = []
        for fmha in gen_candidates:
            if isinstance(fmha, PhasedFmha) and self._supports_candidate(
                fmha,
                q,
                k,
                v,
                metadata,
                forward_args,
                phase=FmhaPhase.GENERATION,
            ):
                if fmha not in declined_generation:
                    supported_gen_active.append(fmha)
                else:
                    supported_gen_declined.append(fmha)
        supported_gen = supported_gen_active + supported_gen_declined

        if supported_ctx and supported_gen:
            context_fmha = supported_ctx[0]
            generation_fmha = supported_gen[0]
            if context_fmha is generation_fmha:
                if self._supports_candidate(
                    context_fmha,
                    q,
                    k,
                    v,
                    metadata,
                    forward_args,
                    phase=None,
                ):
                    return context_fmha
                # First choice serves each phase separately but not whole-batch: try next ranked pair.
                for alt_gen in supported_gen[1:]:
                    if alt_gen is not context_fmha:
                        combined_fmha = CombinedFmha(attn)
                        combined_fmha.set_fmha_impls(context_fmha, alt_gen)
                        return combined_fmha
                for alt_ctx in supported_ctx[1:]:
                    if alt_ctx is not generation_fmha:
                        combined_fmha = CombinedFmha(attn)
                        combined_fmha.set_fmha_impls(alt_ctx, generation_fmha)
                        return combined_fmha
            else:
                combined_fmha = CombinedFmha(attn)
                combined_fmha.set_fmha_impls(context_fmha, generation_fmha)
                return combined_fmha

        # Preserve phase-level exclusions when falling back to whole-batch selection.
        admitted_both = set(ctx_candidates) & set(gen_candidates)
        eligible_whole = [fmha for fmha in whole_candidates if fmha in admitted_both]
        return self._select_non_mla_ordered(
            attn,
            q,
            k,
            v,
            metadata,
            forward_args,
            eligible_whole,
            declined_generation,
        )

    def _select_non_mla_global(
        self,
        attn: TrtllmAttention,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
        declined_generation: tuple[PhasedFmha, ...] = (),
        *,
        cache_key: _FmhaCacheKey | None = None,
    ) -> Fmha | None:
        """Select globally across all feasible candidates for non-MLA requests."""
        has_context = metadata.num_contexts > 0
        has_generation = metadata.num_generations > 0

        if has_context and not has_generation:
            ctx = self._build_selection_context(
                attn, q, metadata, forward_args, phase=FmhaPhase.CONTEXT, cache_key=cache_key
            )
            return self._selector.select_best(  # type: ignore[union-attr]
                ctx,
                self.fmha_libs,
                q,
                k,
                v,
                metadata,
                forward_args,
                phase=FmhaPhase.CONTEXT,
            ).selected

        if has_generation and not has_context:
            ctx = self._build_selection_context(
                attn, q, metadata, forward_args, phase=FmhaPhase.GENERATION, cache_key=cache_key
            )
            return self._selector.select_best(  # type: ignore[union-attr]
                ctx,
                self.fmha_libs,
                q,
                k,
                v,
                metadata,
                forward_args,
                phase=FmhaPhase.GENERATION,
                declined=declined_generation,
            ).selected

        phased_libs = [fmha for fmha in self.fmha_libs if isinstance(fmha, PhasedFmha)]
        ctx_context = self._build_selection_context(
            attn, q, metadata, forward_args, phase=FmhaPhase.CONTEXT, cache_key=cache_key
        )
        gen_context = self._build_selection_context(
            attn, q, metadata, forward_args, phase=FmhaPhase.GENERATION, cache_key=cache_key
        )
        ctx_decision = self._selector.select_best(  # type: ignore[union-attr]
            ctx_context,
            phased_libs,
            q,
            k,
            v,
            metadata,
            forward_args,
            phase=FmhaPhase.CONTEXT,
        )
        gen_decision = self._selector.select_best(  # type: ignore[union-attr]
            gen_context,
            phased_libs,
            q,
            k,
            v,
            metadata,
            forward_args,
            phase=FmhaPhase.GENERATION,
            declined=declined_generation,
        )
        ctx_fmha = ctx_decision.selected
        gen_fmha = gen_decision.selected
        if ctx_fmha is not None and gen_fmha is not None:
            if ctx_fmha is gen_fmha:
                if ctx_fmha.can_support(q, k, v, metadata, forward_args):
                    return ctx_fmha
                alt_gen = self._selector.select_best(  # type: ignore[union-attr]
                    gen_context,
                    [fmha for fmha in phased_libs if fmha is not ctx_fmha],
                    q,
                    k,
                    v,
                    metadata,
                    forward_args,
                    phase=FmhaPhase.GENERATION,
                    declined=declined_generation,
                ).selected
                if alt_gen is not None:
                    combined_fmha = CombinedFmha(attn)
                    combined_fmha.set_fmha_impls(ctx_fmha, alt_gen)
                    return combined_fmha
                alt_ctx = self._selector.select_best(  # type: ignore[union-attr]
                    ctx_context,
                    [fmha for fmha in phased_libs if fmha is not gen_fmha],
                    q,
                    k,
                    v,
                    metadata,
                    forward_args,
                    phase=FmhaPhase.CONTEXT,
                ).selected
                if alt_ctx is not None:
                    combined_fmha = CombinedFmha(attn)
                    combined_fmha.set_fmha_impls(alt_ctx, gen_fmha)
                    return combined_fmha
            else:
                combined_fmha = CombinedFmha(attn)
                combined_fmha.set_fmha_impls(ctx_fmha, gen_fmha)
                return combined_fmha

        whole_context = self._build_selection_context(
            attn, q, metadata, forward_args, phase=None, cache_key=cache_key
        )
        whole_fmha = self._selector.select_best(  # type: ignore[union-attr]
            whole_context,
            self.fmha_libs,
            q,
            k,
            v,
            metadata,
            forward_args,
            phase=None,
        ).selected
        if (
            whole_fmha is not None
            and gen_fmha is not None
            and isinstance(gen_fmha, PhasedFmha)
            and gen_fmha.pairs_with_whole_batch_context
            and forward_args.attention_input_type == AttentionInputType.mixed
            and gen_fmha is not whole_fmha
            and self._serves_context_phase(whole_fmha, q, k, v, metadata, forward_args)
        ):
            combined_fmha = CombinedFmha(attn)
            combined_fmha.set_fmha_impls(whole_fmha, gen_fmha)
            return combined_fmha
        return whole_fmha

    def _select_non_mla_ordered(
        self,
        attn: TrtllmAttention,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
        candidates: Sequence[Fmha],
        declined_generation: tuple[PhasedFmha, ...] = (),
    ) -> Fmha | None:
        has_context = metadata.num_contexts > 0
        has_generation = metadata.num_generations > 0

        context_fmha = None
        generation_fmha = None
        # A library declining this step's generation rows serves them only if no other one does.
        declined_fmha = None
        for fmha in candidates:
            if self._supports_candidate(fmha, q, k, v, metadata, forward_args, phase=None):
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
                if self._supports_candidate(
                    fmha,
                    q,
                    k,
                    v,
                    metadata,
                    forward_args,
                    phase=FmhaPhase.CONTEXT,
                ):
                    context_fmha = fmha
            if has_generation and generation_fmha is None:
                if self._supports_candidate(
                    fmha,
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
        *,
        attn: TrtllmAttention | None = None,
        cache_key: _FmhaCacheKey | None = None,
    ) -> Fmha | None:
        if forward_args.attention_input_type == AttentionInputType.context_only:
            phase = FmhaPhase.CONTEXT
        elif forward_args.attention_input_type == AttentionInputType.generation_only:
            phase = FmhaPhase.GENERATION
        else:
            return None

        if getattr(self, "_selector", None) is not None and attn is not None:
            ctx = self._build_selection_context(
                attn, q, metadata, forward_args, phase=phase, cache_key=cache_key
            )
            if self._is_global_selector():
                return self._selector.select_best(  # type: ignore[union-attr]
                    ctx,
                    self.fmha_libs,
                    q,
                    k,
                    v,
                    metadata,
                    forward_args,
                    phase=phase,
                ).selected
            candidates = list(self._selector.rank_candidates(ctx, self.fmha_libs))
        else:
            candidates = self.fmha_libs
        for fmha in candidates:
            if self._supports_candidate(fmha, q, k, v, metadata, forward_args, phase=phase):
                return fmha
        return None


__all__ = ["FmhaManager", "generation_selection_cell"]
