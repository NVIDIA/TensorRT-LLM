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
from collections.abc import Sequence
from dataclasses import fields, is_dataclass
from enum import Enum
from typing import TYPE_CHECKING, NamedTuple

import torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    CustomAttentionMask,
)
from tensorrt_llm.functional import AttentionMaskType
from tensorrt_llm.logger import logger

from .combined import CombinedFmha, generation_rows_uniform
from .interface import Fmha, FmhaPhase, FmhaPrewarmConfig
from .phased import PhasedFmha
<<<<<<< HEAD
from .registry import get_enabled_fmha_lib_classes, resolve_fmha_lib_classes
from .xqa import XqaFmha
=======
from .registry import get_enabled_fmha_lib_classes, step_planning_fmha_lib_classes
>>>>>>> origin/main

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


class _FmhaCacheKey(NamedTuple):
    """Inputs that may vary between requests and change FMHA selection.

    Values invariant for a model or layer within one LLM instance must be excluded.
    """

    context_batch_size: int
    generation_batch_size: int
    generation_seq_len_q: int
<<<<<<< HEAD
    # XqaFmha.kv_exceeds_beam_search_window and XqaFmha.has_perf_gain, keyed only when XQA is enabled.
    # has_perf_gain stays None until a selection for the key reaches XQA.
    xqa_kv_exceeds_beam_search_window: bool
    xqa_has_perf_gain: bool | None
=======
    # Whether every generation row carries generation_seq_len_q tokens: a row without drafts can
    # sit next to 1 + K rows, and libraries that slice the tokens into equal rows decline that.
    generation_rows_uniform: bool
>>>>>>> origin/main
    attention_mask_type: AttentionMaskType
    has_variable_window: bool
    use_spec_decoding: bool
    has_block_sparse_inputs: bool
    # Skip-softmax thresholds can turn on mid-run, and only some kernels support them.
    has_skip_softmax_prefill: bool
    has_skip_softmax_decode: bool
    # LoRA can change the effective output from packed NVFP4 to unpacked BF16
    # without changing the request shape. Keep those selection regimes apart.
    output_dtype: torch.dtype | None
    output_sf_dtype: torch.dtype | None
    # The query is the raw projection of a deferred prologue (Fmha.supports_deferred_prologue).
    deferred_prologue: bool
    # Per-step plan state of the libraries that plan steps (Fmha.selection_cache_key):
    # such a library supports a batch only as its plan says.
    library_plans: tuple


_FmhaCacheInputs = dict[str, str]
# Cached for a key whose selection reached XQA; the key with XQA's perf gain holds the library.
_XQA_PERF_GAIN_DEPENDENT = object()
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
        self, attn: TrtllmAttention, fmha_libs: Sequence[str | type[Fmha]] | None = None
    ) -> None:
        """``fmha_libs`` lists this layer's libraries by name or class instead of TLLM_FMHA_LIBS."""
        self._cache: dict[_FmhaCacheKey, Fmha | object] = {}
        self._cache_inputs: dict[_FmhaCacheKey, _FmhaCacheInputs] = {}
        # Environment configuration is fixed for the manager lifetime so
        # normal forwarding never pays for an environment lookup.
        self._cache_sanity_check_enabled = _is_fmha_cache_sanity_check_enabled()
        self.fmha_libs: list[Fmha] = []
        enabled_fmha_lib_classes = (
            get_enabled_fmha_lib_classes()
            if fmha_libs is None
            else resolve_fmha_lib_classes(fmha_libs)
        )
        for fmha_cls in (
            *getattr(attn, "prepended_fmha_lib_classes", ()),
            *enabled_fmha_lib_classes,
        ):
            if fmha_cls.is_available(attn):
                self.fmha_libs.append(fmha_cls(attn))
        # Libraries of this layer that prepare() plans every step (Fmha.plan_step): their
        # support follows that plan.
        available = {type(fmha) for fmha in self.fmha_libs}
        self._planning_libs = tuple(
            fmha_cls for fmha_cls in step_planning_fmha_lib_classes() if fmha_cls in available
        )
        self._layer_idx = getattr(attn, "layer_idx", None)
<<<<<<< HEAD
        self._xqa: XqaFmha | None = next(
            (fmha for fmha in self.fmha_libs if isinstance(fmha, XqaFmha)), None
=======
        # Only a library that serves uniform generation rows alone makes the key check them.
        self._keys_rows_uniform = any(
            getattr(fmha, "requires_uniform_generation_rows", False) for fmha in self.fmha_libs
>>>>>>> origin/main
        )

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
    ) -> _FmhaCacheKey:
        """Build the dynamic FMHA cache key for one attention instance.

        FMHA cache inputs not represented here must remain invariants for
        the manager lifetime. Constructing a new manager starts a new cache.

        Batch size and generation Q length use ceiling grid buckets based on
        TRTLLM-Gen JIT warmup candidates. Each candidate and its predecessor
        are separate grid points so a support boundary at the candidate cannot
<<<<<<< HEAD
        alias with the interval below it. Generation Q lengths are uniform in
        the executor, including padded speculative-decoding batches. XQA judges
        support at the longest KV history, except that beam search past the
        cyclic window declines it; that boundary, and whether XQA is expected to
        outrun MMHA for this call's batch and history, are keyed while XQA is
        enabled.
=======
        alias with the interval below it. The executor pads linear
        speculative-decoding rows to a uniform Q length, but a row without
        drafts keeps one token, so with a library that serves only uniform
        rows the key also records whether the generation rows are uniform.
>>>>>>> origin/main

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
<<<<<<< HEAD
        xqa_kv_exceeds_beam_search_window = False
=======
        rows_uniform = True
>>>>>>> origin/main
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
            if self._xqa is not None:
                xqa_kv_exceeds_beam_search_window = XqaFmha.kv_exceeds_beam_search_window(
                    metadata, forward_args
                )

        sparse_runtime_params = forward_args.sparse_runtime_params
        block_sparse_inputs = sparse_runtime_params.block_sparse_inputs
        return _FmhaCacheKey(
            context_batch_size=context_batch_size,
            generation_batch_size=generation_batch_size,
            generation_seq_len_q=generation_seq_len_q,
<<<<<<< HEAD
            xqa_kv_exceeds_beam_search_window=xqa_kv_exceeds_beam_search_window,
            xqa_has_perf_gain=None,
=======
            generation_rows_uniform=rows_uniform,
>>>>>>> origin/main
            attention_mask_type=attention_mask_type,
            has_variable_window=forward_args.variable_window_token_starts is not None,
            use_spec_decoding=metadata.use_spec_decoding,
            has_block_sparse_inputs=block_sparse_inputs is not None,
            has_skip_softmax_prefill=bool(sparse_runtime_params.threshold_scale_factor_prefill),
            has_skip_softmax_decode=bool(sparse_runtime_params.threshold_scale_factor_decode),
            output_dtype=output_dtype,
            output_sf_dtype=output_sf_dtype,
            deferred_prologue=(
                forward_args.kv_append is not None and forward_args.kv_append.fold is not None
            ),
            library_plans=tuple(
                fmha_cls.selection_cache_key(metadata) for fmha_cls in self._planning_libs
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
            return self._select_uncached(attn, q, k, v, metadata, forward_args)

        cache_key = self._make_cache_key(q, metadata, forward_args)
        fmha = self._cache.get(cache_key)
        if fmha is _XQA_PERF_GAIN_DEPENDENT:
            cache_key = self._with_xqa_perf_gain(cache_key, q, k, v, metadata, forward_args)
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

        consulted_xqa_gain = [False]
        fmha = self._select_uncached(
            attn, q, k, v, metadata, forward_args, consulted_xqa_gain=consulted_xqa_gain
        )
        if fmha is None:
            return None
        if cache_key.xqa_has_perf_gain is None and consulted_xqa_gain[0]:
            self._cache[cache_key] = _XQA_PERF_GAIN_DEPENDENT
            cache_key = self._with_xqa_perf_gain(cache_key, q, k, v, metadata, forward_args)
        self._cache[cache_key] = fmha
        self._announce(fmha, cache_key)
        if self._cache_sanity_check_enabled:
            self._cache_inputs[cache_key] = _snapshot_fmha_cache_inputs(
                q, k, v, metadata, forward_args
            )
        return fmha

    def _with_xqa_perf_gain(
        self,
        cache_key: _FmhaCacheKey,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> _FmhaCacheKey:
        assert self._xqa is not None
        return cache_key._replace(
            xqa_has_perf_gain=self._xqa.has_perf_gain(q, k, v, metadata, forward_args)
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
        consulted_xqa_gain: list[bool] | None = None,
    ) -> Fmha | None:
        memo: dict[tuple[int, FmhaPhase | None], bool] = {}
        if attn.is_mla_enable:
            return self._select_mla(q, k, v, metadata, forward_args, memo, consulted_xqa_gain)
        return self._select_non_mla(attn, q, k, v, metadata, forward_args, memo, consulted_xqa_gain)

    def _select_non_mla(
        self,
        attn: TrtllmAttention,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
        memo: dict[tuple[int, FmhaPhase | None], bool] | None = None,
        consulted_xqa_gain: list[bool] | None = None,
    ) -> Fmha | None:
        has_context = metadata.num_contexts > 0
        has_generation = metadata.num_generations > 0
        if not has_context and not has_generation:
            return None

        context_fmha = None
        generation_fmha = None
        for fmha in self.fmha_libs:
<<<<<<< HEAD
            if self._is_supported(
                fmha,
                q,
                k,
                v,
                metadata,
                forward_args,
                memo=memo,
                consulted_xqa_gain=consulted_xqa_gain,
            ):
=======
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
                    combined_fmha.set_fmha_impls(fmha, generation_fmha, whole_batch_context=True)
                    return combined_fmha
>>>>>>> origin/main
                return fmha

            if not isinstance(fmha, PhasedFmha):
                continue

            if has_context and context_fmha is None:
                if self._is_supported(
                    fmha,
                    q,
                    k,
                    v,
                    metadata,
                    forward_args,
                    FmhaPhase.CONTEXT,
                    memo=memo,
                    consulted_xqa_gain=consulted_xqa_gain,
                ):
                    context_fmha = fmha
            if has_generation and generation_fmha is None:
                if self._is_supported(
                    fmha,
                    q,
                    k,
                    v,
                    metadata,
                    forward_args,
                    FmhaPhase.GENERATION,
                    memo=memo,
                    consulted_xqa_gain=consulted_xqa_gain,
                ):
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
        memo: dict[tuple[int, FmhaPhase | None], bool] | None = None,
        consulted_xqa_gain: list[bool] | None = None,
    ) -> Fmha | None:
        if forward_args.attention_input_type == AttentionInputType.context_only:
            phase = FmhaPhase.CONTEXT
        elif forward_args.attention_input_type == AttentionInputType.generation_only:
            phase = FmhaPhase.GENERATION
        else:
            return None

        for fmha in self.fmha_libs:
            if self._is_supported(
                fmha,
                q,
                k,
                v,
                metadata,
                forward_args,
                phase,
                memo=memo,
                consulted_xqa_gain=consulted_xqa_gain,
            ):
                return fmha
        return None

    def _is_supported(
        self,
        fmha: Fmha,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
        phase: FmhaPhase | None = None,
        *,
        memo: dict[tuple[int, FmhaPhase | None], bool] | None = None,
        consulted_xqa_gain: list[bool] | None = None,
    ) -> bool:
        """Whether ``fmha`` serves the call, or its ``phase`` when it is phased.

        XQA without an expected perf gain yields to a later library that serves the same call,
        and keeps the call when none does.
        """
        memo_key = (id(fmha), phase)
        if memo is not None and memo_key in memo:
            return memo[memo_key]
        if phase is not None and isinstance(fmha, PhasedFmha):
            supported = fmha.is_supported(q, k, v, metadata, forward_args, phase=phase)
        else:
            supported = fmha.is_supported(q, k, v, metadata, forward_args)
        is_xqa = fmha is self._xqa or isinstance(fmha, XqaFmha)
        if supported and is_xqa:
            if (
                consulted_xqa_gain is not None
                and metadata.num_generations > 0
                and phase != FmhaPhase.CONTEXT
            ):
                consulted_xqa_gain[0] = True
            if not fmha.has_perf_gain(q, k, v, metadata, forward_args):
                later_fmha_libs = self.fmha_libs[self.fmha_libs.index(fmha) + 1 :]
                supported = not any(
                    self._is_supported(
                        later,
                        q,
                        k,
                        v,
                        metadata,
                        forward_args,
                        phase,
                        memo=memo,
                        consulted_xqa_gain=consulted_xqa_gain,
                    )
                    for later in later_fmha_libs
                )
        if memo is not None:
            memo[memo_key] = supported
        return supported


__all__ = ["FmhaManager", "generation_selection_cell"]
