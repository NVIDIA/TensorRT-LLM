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

"""Declarative and programmatic FMHA kernel selection API for ``FmhaManager``."""

from __future__ import annotations

import contextlib
import json
import os
import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from . import registry
from .interface import Fmha, FmhaPhase

if TYPE_CHECKING:
    import torch

    from tensorrt_llm._torch.attention.backends.interface import AttentionForwardArgs
    from tensorrt_llm._torch.attention.backends.trtllm import (
        TrtllmAttention,
        TrtllmAttentionMetadata,
    )

FMHA_SELECTION_SCHEMA_VERSION = 1
FMHA_BYPASS_PERF_GATE_ENV = "TRTLLM_FMHA_BYPASS_PERF_GATE"

_PERF_GATE_BYPASS_STATE = threading.local()


def is_fmha_perf_gate_bypassed() -> bool:
    """Return True when benchmark/tuning mode bypasses hardcoded FMHA perf gates.

    Correctness checks (such as ``_kernel_can_implement`` and metadata validation)
    always remain active; only heuristic ``_is_perf_favorable`` gates are bypassed.
    """
    depth = getattr(_PERF_GATE_BYPASS_STATE, "depth", 0)
    if depth > 0:
        return True
    return os.environ.get(FMHA_BYPASS_PERF_GATE_ENV, "").strip().lower() in ("1", "true", "yes")


@contextlib.contextmanager
def bypass_fmha_perf_gates(enabled: bool = True) -> Iterator[None]:
    """Temporarily bypass hardcoded FMHA performance gates on the current thread."""
    if not enabled:
        yield
        return
    prev = getattr(_PERF_GATE_BYPASS_STATE, "depth", 0)
    _PERF_GATE_BYPASS_STATE.depth = prev + 1
    try:
        yield
    finally:
        _PERF_GATE_BYPASS_STATE.depth = prev


def fmha_lib_name(fmha_or_cls: Fmha | type[Fmha]) -> str:
    """Return the registered FMHA library name, or the class name if unregistered."""
    cls = fmha_or_cls if isinstance(fmha_or_cls, type) else type(fmha_or_cls)
    for name, registered_cls in registry.FMHA_LIBS.items():
        if registered_cls is cls:
            return name
    return cls.__name__


def expand_fmha_lib_names(names: Sequence[str]) -> tuple[str, ...]:
    """Expand library group aliases (such as ``fallback``) while preserving order."""
    expanded: list[str] = []
    seen: set[str] = set()
    for name in names:
        for member in registry.FMHA_LIB_GROUPS.get(name, (name,)):
            if member not in seen:
                seen.add(member)
                expanded.append(member)
    return tuple(expanded)


def _normalize_phase(value: FmhaPhase | str | None) -> FmhaPhase | None:
    if value is None or isinstance(value, FmhaPhase):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if not lowered or lowered == "any":
            return None
        return FmhaPhase(lowered)
    raise ValueError(f"Invalid FMHA phase {value!r}.")


def _normalize_dtype_name(dtype: Any) -> str | None:
    if dtype is None:
        return None
    text = str(dtype)
    if text.startswith("torch."):
        return text[len("torch.") :]
    return text


def _as_int_tuple(value: Any, field_name: str) -> tuple[int, ...] | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"Condition field {field_name!r} expects int or list[int], got bool.")
    if isinstance(value, int):
        return (value,)
    if isinstance(value, (list, tuple)):
        result: list[int] = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError(f"Condition field {field_name!r} expects integers, got {item!r}.")
            result.append(item)
        return tuple(result)
    raise ValueError(f"Condition field {field_name!r} expects int or list[int], got {value!r}.")


def _as_str_tuple(
    value: Any,
    field_name: str,
    *,
    allow_none_items: bool = False,
    normalize_dtype: bool = False,
) -> tuple[str | None, ...] | None:
    if value is None:
        return None
    items = (
        [value]
        if isinstance(value, str)
        else list(value)
        if isinstance(value, (list, tuple))
        else None
    )
    if items is None:
        raise ValueError(f"Condition field {field_name!r} expects str or list[str], got {value!r}.")
    result: list[str | None] = []
    for item in items:
        if item is None and allow_none_items:
            result.append(None)
        elif isinstance(item, str):
            result.append(_normalize_dtype_name(item) if normalize_dtype else item)
        else:
            raise ValueError(f"Condition field {field_name!r} expects strings, got {item!r}.")
    return tuple(result)


def _as_optional_bool(value: Any, field_name: str) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    raise ValueError(f"Condition field {field_name!r} expects bool, got {value!r}.")


def _as_optional_int(value: Any, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Condition field {field_name!r} expects int, got {value!r}.")
    return value


def _extract_max_kv_len(
    metadata: TrtllmAttentionMetadata,
    phase: FmhaPhase | None = None,
) -> int:
    """Extract the active batch's max KV length on CPU without GPU synchronization."""
    num_ctx = int(getattr(metadata, "num_contexts", 0) or 0)
    num_gen = int(getattr(metadata, "num_generations", 0) or 0)
    total = num_ctx + num_gen
    if total <= 0:
        return 0
    for attr in ("kv_lens_runtime", "kv_lens", "host_past_key_value_lengths"):
        tensor = getattr(metadata, attr, None)
        if (
            tensor is None
            or not hasattr(tensor, "numel")
            or not hasattr(tensor, "max")
            or getattr(tensor, "is_cuda", False)
        ):
            continue
        if tensor.numel() == 0:
            continue
        if phase == FmhaPhase.CONTEXT and num_ctx > 0:
            view = tensor[: min(num_ctx, tensor.numel())]
        elif phase == FmhaPhase.GENERATION and num_gen > 0 and tensor.numel() >= total:
            view = tensor[num_ctx:total]
        else:
            view = tensor[: min(total, tensor.numel())]
        if view.numel() > 0:
            return max(0, int(view.max().item()))
    return 0


def _detect_chunked_prefill(
    metadata: TrtllmAttentionMetadata,
    context_batch_size: int,
    phase: FmhaPhase | None,
) -> bool:
    """Return True when active context requests read cached past KV tokens (CPU-only)."""
    if context_batch_size <= 0 or phase == FmhaPhase.GENERATION:
        return False
    cached = getattr(metadata, "num_cached_tokens_per_seq", None)
    if cached is not None:
        if hasattr(cached, "numel") and not getattr(cached, "is_cuda", False):
            view = cached[: min(context_batch_size, cached.numel())]
            if view.numel() > 0 and int(view.max().item()) > 0:
                return True
        elif isinstance(cached, (list, tuple)) and any(
            int(x) > 0 for x in cached[:context_batch_size]
        ):
            return True
    kv_lens = getattr(metadata, "kv_lens_runtime", None)
    prompt_lens = getattr(metadata, "prompt_lens_cpu_runtime", None)
    if (
        kv_lens is not None
        and prompt_lens is not None
        and hasattr(kv_lens, "numel")
        and hasattr(prompt_lens, "numel")
        and not getattr(kv_lens, "is_cuda", False)
        and not getattr(prompt_lens, "is_cuda", False)
    ):
        n = min(context_batch_size, kv_lens.numel(), prompt_lens.numel())
        if n > 0 and bool((kv_lens[:n] > prompt_lens[:n]).any().item()):
            return True
    return False


@dataclass(frozen=True)
class FmhaSelectionContext:
    """Layer and request features evaluated during FMHA kernel selection.

    Dynamic size fields are aligned with ``FmhaManager`` cache cells so cached
    and uncached selections agree on every request.
    """

    # Static layer / hardware features.
    sm_version: int = 0
    is_mla: bool = False
    num_heads: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0
    v_head_dim: int = 0
    kv_cache_dtype: str = "auto"
    has_fp8_kv_cache: bool = False
    has_fp4_kv_cache: bool = False
    sparse_algorithm: str | None = None
    tokens_per_block: int | None = None
    beam_width: int = 1

    # Dynamic request features (aligned with _FmhaCacheKey).
    phase: FmhaPhase | None = None
    attention_input_type: str = "mixed"
    context_batch_size: int = 0
    generation_batch_size: int = 0
    generation_seq_len_q: int = 0
    max_kv_len: int = 0
    generation_rows_uniform: bool = True
    attention_mask_type: str = "causal"
    q_dtype: str | None = None
    output_dtype: str | None = None
    output_sf_dtype: str | None = None
    use_spec_decoding: bool = False
    has_variable_window: bool = False
    has_block_sparse_inputs: bool = False
    has_skip_softmax_prefill: bool = False
    has_skip_softmax_decode: bool = False
    sage_attn_smooth_v: bool = False
    deferred_prologue: bool = False
    sliding_window: int = 0
    has_sinks: bool = False
    is_cross: bool = False
    is_chunked_prefill: bool = False
    kv_replicas: int = 1

    @classmethod
    def from_request(
        cls,
        attn: TrtllmAttention,
        q: torch.Tensor,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
        *,
        phase: FmhaPhase | None = None,
        context_batch_size: int | None = None,
        generation_batch_size: int | None = None,
        generation_seq_len_q: int | None = None,
        max_kv_len: int | None = None,
        generation_rows_uniform: bool = True,
        attention_mask_type: str | None = None,
        sm_version: int | None = None,
    ) -> FmhaSelectionContext:
        """Build a selection context from an attention layer and forward call."""
        if sm_version is None:
            try:
                from tensorrt_llm._utils import get_sm_version

                sm_version = int(get_sm_version())
            except Exception:
                sm_version = 0

        if context_batch_size is None:
            context_batch_size = int(getattr(metadata, "num_contexts", 0))
        if generation_batch_size is None:
            generation_batch_size = int(getattr(metadata, "num_generations", 0))
        if generation_seq_len_q is None:
            input_type_name = getattr(
                forward_args.attention_input_type, "name", str(forward_args.attention_input_type)
            )
            if input_type_name != "context_only" and generation_batch_size > 0:
                gen_tokens = int(q.shape[0])
                if input_type_name == "mixed":
                    gen_tokens -= int(getattr(metadata, "num_ctx_tokens", 0))
                generation_seq_len_q = max(0, gen_tokens // generation_batch_size)
            else:
                generation_seq_len_q = 0

        if attention_mask_type is None:
            attention_mask = getattr(forward_args, "attention_mask", None)
            mask_data = getattr(forward_args, "attention_mask_data", None)
            if getattr(attention_mask, "name", None) == "CUSTOM" or mask_data is not None:
                attention_mask_type = "custom_mask"
            else:
                mask_type = getattr(forward_args, "mask_type", None)
                attention_mask_type = (
                    mask_type.name if hasattr(mask_type, "name") else str(mask_type)
                )

        sparse_params = getattr(attn, "sparse_params", None)
        sparse_algorithm = getattr(sparse_params, "algorithm", None)
        sparse_runtime = getattr(forward_args, "sparse_runtime_params", None)
        input_type = getattr(forward_args, "attention_input_type", "mixed")
        input_type_str = input_type.name if hasattr(input_type, "name") else str(input_type)
        output = getattr(forward_args, "output", None)
        output_sf = getattr(forward_args, "output_sf", None)
        kv_append = getattr(forward_args, "kv_append", None)
        beam_width = int(
            getattr(metadata, "effective_beam_width", getattr(metadata, "beam_width", 1))
        )
        tokens_per_block = getattr(metadata, "tokens_per_block", None)
        if tokens_per_block is not None:
            tokens_per_block = int(tokens_per_block)

        if max_kv_len is None:
            max_kv_len = _extract_max_kv_len(metadata, phase=phase)

        head_dim = int(getattr(attn, "head_dim", 0) or 0)
        v_head_dim = int(getattr(attn, "v_head_dim", None) or head_dim)
        num_heads = int(getattr(attn, "num_heads", 0) or 0)
        num_kv_heads = int(getattr(attn, "num_kv_heads", None) or num_heads)

        raw_window = getattr(forward_args, "attention_window_size", None)
        max_seq_len = int(getattr(metadata, "max_seq_len", 0) or 0)
        sliding_window = 0
        if isinstance(raw_window, int) and not isinstance(raw_window, bool) and raw_window > 0:
            if (max_seq_len > 0 and raw_window < max_seq_len) or (
                max_seq_len == 0 and max_kv_len > 0 and raw_window < max_kv_len
            ):
                sliding_window = raw_window

        return cls(
            sm_version=sm_version,
            is_mla=bool(getattr(attn, "is_mla_enable", False)),
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            kv_cache_dtype=str(getattr(attn, "kv_cache_dtype", "auto")),
            has_fp8_kv_cache=bool(getattr(attn, "has_fp8_kv_cache", False)),
            has_fp4_kv_cache=bool(getattr(attn, "has_fp4_kv_cache", False)),
            sparse_algorithm=sparse_algorithm,
            tokens_per_block=tokens_per_block,
            beam_width=beam_width,
            phase=phase,
            attention_input_type=input_type_str,
            context_batch_size=context_batch_size,
            generation_batch_size=generation_batch_size,
            generation_seq_len_q=generation_seq_len_q,
            max_kv_len=max_kv_len,
            generation_rows_uniform=bool(generation_rows_uniform),
            attention_mask_type=attention_mask_type,
            q_dtype=_normalize_dtype_name(getattr(q, "dtype", None)),
            output_dtype=_normalize_dtype_name(getattr(output, "dtype", None)),
            output_sf_dtype=_normalize_dtype_name(getattr(output_sf, "dtype", None)),
            use_spec_decoding=bool(getattr(metadata, "use_spec_decoding", False)),
            has_variable_window=getattr(forward_args, "variable_window_token_starts", None)
            is not None,
            has_block_sparse_inputs=(
                getattr(sparse_runtime, "block_sparse_inputs", None) is not None
            ),
            has_skip_softmax_prefill=bool(
                getattr(sparse_runtime, "threshold_scale_factor_prefill", 0)
            ),
            has_skip_softmax_decode=bool(
                getattr(sparse_runtime, "threshold_scale_factor_decode", 0)
            ),
            sage_attn_smooth_v=bool(getattr(forward_args, "sage_attn_smooth_v", False)),
            deferred_prologue=(
                kv_append is not None and getattr(kv_append, "fold", None) is not None
            ),
            sliding_window=sliding_window,
            has_sinks=getattr(forward_args, "attention_sinks", None) is not None,
            is_cross=bool(getattr(metadata, "is_cross", False)),
            is_chunked_prefill=_detect_chunked_prefill(metadata, context_batch_size, phase),
            kv_replicas=max(
                1, int(getattr(getattr(attn, "gqa_decode", None), "kv_replicas", 1) or 1)
            ),
        )


@dataclass(frozen=True)
class FmhaRuleCondition:
    """Declarative predicate over ``FmhaSelectionContext`` fields.

    Every unset (``None``) field acts as a wildcard. All set fields are combined
    with logical AND.
    """

    sm_versions: tuple[int, ...] | None = None
    is_mla: bool | None = None
    num_heads: tuple[int, ...] | None = None
    min_num_heads: int | None = None
    max_num_heads: int | None = None
    num_kv_heads: tuple[int, ...] | None = None
    head_dims: tuple[int, ...] | None = None
    v_head_dims: tuple[int, ...] | None = None
    kv_cache_dtypes: tuple[str, ...] | None = None
    has_fp8_kv_cache: bool | None = None
    has_fp4_kv_cache: bool | None = None
    sparse_algorithms: tuple[str | None, ...] | None = None
    tokens_per_block: tuple[int, ...] | None = None
    min_beam_width: int | None = None
    max_beam_width: int | None = None

    attention_input_types: tuple[str, ...] | None = None
    min_context_batch_size: int | None = None
    max_context_batch_size: int | None = None
    min_generation_batch_size: int | None = None
    max_generation_batch_size: int | None = None
    min_generation_seq_len_q: int | None = None
    max_generation_seq_len_q: int | None = None
    min_kv_len: int | None = None
    max_kv_len: int | None = None
    generation_rows_uniform: bool | None = None
    attention_mask_types: tuple[str, ...] | None = None
    q_dtypes: tuple[str, ...] | None = None
    output_dtypes: tuple[str, ...] | None = None
    use_spec_decoding: bool | None = None
    has_variable_window: bool | None = None
    has_block_sparse_inputs: bool | None = None
    has_skip_softmax_prefill: bool | None = None
    has_skip_softmax_decode: bool | None = None
    sage_attn_smooth_v: bool | None = None
    deferred_prologue: bool | None = None

    def matches(self, ctx: FmhaSelectionContext) -> bool:
        """Return whether ``ctx`` satisfies every predicate in this condition."""
        if self.sm_versions is not None and ctx.sm_version not in self.sm_versions:
            return False
        if self.is_mla is not None and ctx.is_mla != self.is_mla:
            return False
        if self.num_heads is not None and ctx.num_heads not in self.num_heads:
            return False
        if self.min_num_heads is not None and ctx.num_heads < self.min_num_heads:
            return False
        if self.max_num_heads is not None and ctx.num_heads > self.max_num_heads:
            return False
        if self.num_kv_heads is not None and ctx.num_kv_heads not in self.num_kv_heads:
            return False
        if self.head_dims is not None and ctx.head_dim not in self.head_dims:
            return False
        if self.v_head_dims is not None and ctx.v_head_dim not in self.v_head_dims:
            return False
        if self.kv_cache_dtypes is not None and ctx.kv_cache_dtype not in self.kv_cache_dtypes:
            return False
        if self.has_fp8_kv_cache is not None and ctx.has_fp8_kv_cache != self.has_fp8_kv_cache:
            return False
        if self.has_fp4_kv_cache is not None and ctx.has_fp4_kv_cache != self.has_fp4_kv_cache:
            return False
        if (
            self.sparse_algorithms is not None
            and ctx.sparse_algorithm not in self.sparse_algorithms
        ):
            return False
        if self.tokens_per_block is not None and ctx.tokens_per_block not in self.tokens_per_block:
            return False
        if self.min_beam_width is not None and ctx.beam_width < self.min_beam_width:
            return False
        if self.max_beam_width is not None and ctx.beam_width > self.max_beam_width:
            return False
        if (
            self.attention_input_types is not None
            and ctx.attention_input_type not in self.attention_input_types
        ):
            return False
        if (
            self.min_context_batch_size is not None
            and ctx.context_batch_size < self.min_context_batch_size
        ):
            return False
        if (
            self.max_context_batch_size is not None
            and ctx.context_batch_size > self.max_context_batch_size
        ):
            return False
        if (
            self.min_generation_batch_size is not None
            and ctx.generation_batch_size < self.min_generation_batch_size
        ):
            return False
        if (
            self.max_generation_batch_size is not None
            and ctx.generation_batch_size > self.max_generation_batch_size
        ):
            return False
        if (
            self.min_generation_seq_len_q is not None
            and ctx.generation_seq_len_q < self.min_generation_seq_len_q
        ):
            return False
        if (
            self.max_generation_seq_len_q is not None
            and ctx.generation_seq_len_q > self.max_generation_seq_len_q
        ):
            return False
        if self.min_kv_len is not None and ctx.max_kv_len < self.min_kv_len:
            return False
        if self.max_kv_len is not None and ctx.max_kv_len > self.max_kv_len:
            return False
        if (
            self.generation_rows_uniform is not None
            and ctx.generation_rows_uniform != self.generation_rows_uniform
        ):
            return False
        if (
            self.attention_mask_types is not None
            and ctx.attention_mask_type not in self.attention_mask_types
        ):
            return False
        if self.q_dtypes is not None and _normalize_dtype_name(ctx.q_dtype) not in self.q_dtypes:
            return False
        if (
            self.output_dtypes is not None
            and _normalize_dtype_name(ctx.output_dtype) not in self.output_dtypes
        ):
            return False
        if self.use_spec_decoding is not None and ctx.use_spec_decoding != self.use_spec_decoding:
            return False
        if (
            self.has_variable_window is not None
            and ctx.has_variable_window != self.has_variable_window
        ):
            return False
        if (
            self.has_block_sparse_inputs is not None
            and ctx.has_block_sparse_inputs != self.has_block_sparse_inputs
        ):
            return False
        if (
            self.has_skip_softmax_prefill is not None
            and ctx.has_skip_softmax_prefill != self.has_skip_softmax_prefill
        ):
            return False
        if (
            self.has_skip_softmax_decode is not None
            and ctx.has_skip_softmax_decode != self.has_skip_softmax_decode
        ):
            return False
        if (
            self.sage_attn_smooth_v is not None
            and ctx.sage_attn_smooth_v != self.sage_attn_smooth_v
        ):
            return False
        if self.deferred_prologue is not None and ctx.deferred_prologue != self.deferred_prologue:
            return False
        return True

    def batch_size_boundaries(self) -> tuple[int, ...]:
        """Batch-size thresholds that must stay distinct in the selection cache grid."""
        raw = (
            self.min_context_batch_size,
            self.max_context_batch_size,
            self.min_generation_batch_size,
            self.max_generation_batch_size,
        )
        boundaries: set[int] = set()
        for value in raw:
            if value is not None and value > 0:
                boundaries.add(value)
                if value > 1:
                    boundaries.add(value - 1)
                boundaries.add(value + 1)
        return tuple(sorted(boundaries))

    def seq_len_q_boundaries(self) -> tuple[int, ...]:
        """Generation Q-length thresholds that must stay distinct in the cache grid."""
        raw = (self.min_generation_seq_len_q, self.max_generation_seq_len_q)
        boundaries: set[int] = set()
        for value in raw:
            if value is not None and value > 0:
                boundaries.add(value)
                if value > 1:
                    boundaries.add(value - 1)
                boundaries.add(value + 1)
        return tuple(sorted(boundaries))

    def kv_len_boundaries(self) -> tuple[int, ...]:
        """KV-length thresholds that must stay distinct in the cache grid."""
        raw = (self.min_kv_len, self.max_kv_len)
        boundaries: set[int] = set()
        for value in raw:
            if value is not None and value > 0:
                boundaries.add(value)
                if value > 1:
                    boundaries.add(value - 1)
                boundaries.add(value + 1)
        return tuple(sorted(boundaries))

    def validate(self) -> list[str]:
        """Check internal consistency of numeric bounds."""
        errors: list[str] = []
        pairs = (
            ("min_num_heads", "max_num_heads"),
            ("min_beam_width", "max_beam_width"),
            ("min_context_batch_size", "max_context_batch_size"),
            ("min_generation_batch_size", "max_generation_batch_size"),
            ("min_generation_seq_len_q", "max_generation_seq_len_q"),
            ("min_kv_len", "max_kv_len"),
        )
        for lo_name, hi_name in pairs:
            lo = getattr(self, lo_name)
            hi = getattr(self, hi_name)
            if lo is not None and lo < 0:
                errors.append(f"{lo_name} must be >= 0, got {lo}.")
            if hi is not None and hi < 0:
                errors.append(f"{hi_name} must be >= 0, got {hi}.")
            if lo is not None and hi is not None and lo > hi:
                errors.append(f"{lo_name} ({lo}) > {hi_name} ({hi}).")
        return errors

    def to_dict(self) -> dict[str, Any]:
        """Serialize only non-None fields to a JSON-compatible dictionary."""
        out: dict[str, Any] = {}
        for f in fields(self):
            val = getattr(self, f.name)
            if val is None:
                continue
            out[f.name] = list(val) if isinstance(val, tuple) else val
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> FmhaRuleCondition:
        """Deserialize a condition mapping, rejecting unknown keys."""
        if not data:
            return cls()
        valid_keys = {f.name for f in fields(cls)}
        unknown = sorted(set(data.keys()) - valid_keys)
        if unknown:
            raise ValueError(f"Unknown FmhaRuleCondition field(s): {unknown}.")

        int_tuple_fields = {
            "sm_versions",
            "num_heads",
            "num_kv_heads",
            "head_dims",
            "v_head_dims",
            "tokens_per_block",
        }
        str_tuple_fields = {"kv_cache_dtypes", "attention_input_types", "attention_mask_types"}
        dtype_tuple_fields = {"q_dtypes", "output_dtypes"}
        bool_fields = {
            "is_mla",
            "has_fp8_kv_cache",
            "has_fp4_kv_cache",
            "generation_rows_uniform",
            "use_spec_decoding",
            "has_variable_window",
            "has_block_sparse_inputs",
            "has_skip_softmax_prefill",
            "has_skip_softmax_decode",
            "sage_attn_smooth_v",
            "deferred_prologue",
        }
        int_fields = {
            "min_num_heads",
            "max_num_heads",
            "min_beam_width",
            "max_beam_width",
            "min_context_batch_size",
            "max_context_batch_size",
            "min_generation_batch_size",
            "max_generation_batch_size",
            "min_generation_seq_len_q",
            "max_generation_seq_len_q",
            "min_kv_len",
            "max_kv_len",
        }

        kwargs: dict[str, Any] = {}
        for key, value in data.items():
            if key in int_tuple_fields:
                kwargs[key] = _as_int_tuple(value, key)
            elif key in str_tuple_fields:
                kwargs[key] = _as_str_tuple(value, key)
            elif key in dtype_tuple_fields:
                kwargs[key] = _as_str_tuple(value, key, normalize_dtype=True)
            elif key == "sparse_algorithms":
                kwargs[key] = _as_str_tuple(value, key, allow_none_items=True)
            elif key in bool_fields:
                kwargs[key] = _as_optional_bool(value, key)
            elif key in int_fields:
                kwargs[key] = _as_optional_int(value, key)
        return cls(**kwargs)


@dataclass(frozen=True)
class FmhaSelectionRule:
    """One declarative FMHA kernel selection rule."""

    id: str
    phase: FmhaPhase | None = None
    priority: int = 100
    when: FmhaRuleCondition = field(default_factory=FmhaRuleCondition)
    prefer: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    rationale: str = ""
    derived_from: tuple[str, ...] = ()
    evidence: str = ""
    enabled: bool = True
    bypass_perf_gate: bool = False

    def __post_init__(self) -> None:
        if not self.id or not isinstance(self.id, str):
            raise ValueError(f"Rule id must be a non-empty string, got {self.id!r}.")
        object.__setattr__(self, "phase", _normalize_phase(self.phase))
        if isinstance(self.prefer, str):
            object.__setattr__(self, "prefer", (self.prefer,))
        else:
            object.__setattr__(self, "prefer", tuple(self.prefer))
        if isinstance(self.exclude, str):
            object.__setattr__(self, "exclude", (self.exclude,))
        else:
            object.__setattr__(self, "exclude", tuple(self.exclude))
        if isinstance(self.derived_from, str):
            object.__setattr__(self, "derived_from", (self.derived_from,))
        else:
            object.__setattr__(self, "derived_from", tuple(self.derived_from))

    def matches(self, ctx: FmhaSelectionContext) -> bool:
        """Return whether this rule is enabled and matches ``ctx``."""
        if not self.enabled:
            return False
        if self.phase is not None and ctx.phase is not None and self.phase != ctx.phase:
            return False
        if self.phase is not None and ctx.phase is None:
            return False
        return self.when.matches(ctx)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        out: dict[str, Any] = {
            "id": self.id,
            "priority": self.priority,
        }
        if self.phase is not None:
            out["phase"] = self.phase.value
        when_dict = self.when.to_dict()
        if when_dict:
            out["when"] = when_dict
        if self.prefer:
            out["prefer"] = list(self.prefer)
        if self.exclude:
            out["exclude"] = list(self.exclude)
        if self.rationale:
            out["rationale"] = self.rationale
        if self.derived_from:
            out["derived_from"] = list(self.derived_from)
        if self.evidence:
            out["evidence"] = self.evidence
        if not self.enabled:
            out["enabled"] = False
        if self.bypass_perf_gate:
            out["bypass_perf_gate"] = True
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FmhaSelectionRule:
        """Deserialize a rule mapping, rejecting unknown keys."""
        allowed = {
            "id",
            "phase",
            "priority",
            "when",
            "prefer",
            "exclude",
            "rationale",
            "derived_from",
            "evidence",
            "enabled",
            "bypass_perf_gate",
        }
        unknown = sorted(set(data.keys()) - allowed)
        if unknown:
            raise ValueError(f"Unknown FmhaSelectionRule field(s): {unknown}.")
        if "id" not in data:
            raise ValueError("FmhaSelectionRule requires an 'id' field.")
        priority = data.get("priority", 100)
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise ValueError(f"Rule {data['id']!r} priority must be int, got {priority!r}.")
        return cls(
            id=str(data["id"]),
            phase=_normalize_phase(data.get("phase")),
            priority=priority,
            when=FmhaRuleCondition.from_dict(data.get("when")),
            prefer=tuple(data.get("prefer", ())),
            exclude=tuple(data.get("exclude", ())),
            rationale=str(data.get("rationale", "")),
            derived_from=tuple(data.get("derived_from", ())),
            evidence=str(data.get("evidence", "")),
            enabled=bool(data.get("enabled", True)),
            bypass_perf_gate=bool(data.get("bypass_perf_gate", False)),
        )


@runtime_checkable
class FmhaSelector(Protocol):
    """Protocol for custom or policy-driven candidate ordering inside ``FmhaManager``."""

    def rank_candidates(
        self,
        context: FmhaSelectionContext,
        candidates: Sequence[Fmha],
    ) -> Sequence[Fmha]:
        """Return an ordered subset of ``candidates`` to try for ``context``."""
        ...


@dataclass(frozen=True)
class FmhaSelectionTrace:
    """Structured explanation of one ``FmhaManager.select`` decision."""

    context: FmhaSelectionContext
    matched_rule_ids: tuple[str, ...]
    candidate_order: tuple[str, ...]
    rejected: tuple[tuple[str, str], ...]
    selected: str | None
    phase_traces: dict[str, FmhaSelectionTrace] = field(default_factory=dict)
    selection_tier: str = ""
    scores_us: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class FmhaSelectionPolicy:
    """Versioned, JSON-serializable FMHA kernel selection policy.

    Implements :class:`FmhaSelector` so it can be passed directly to
    ``FmhaManager``, ``TrtllmAttention``, or ``create_attention``.
    """

    rules: tuple[FmhaSelectionRule, ...] = ()
    fmha_libs: tuple[str, ...] | None = None
    name: str = ""
    model_target: str | None = None
    schema_version: int = FMHA_SELECTION_SCHEMA_VERSION
    tracked_sources: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schema_version != FMHA_SELECTION_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported FMHA selection schema_version {self.schema_version}; "
                f"expected {FMHA_SELECTION_SCHEMA_VERSION}."
            )
        object.__setattr__(self, "rules", tuple(self.rules))
        if self.fmha_libs is not None:
            object.__setattr__(self, "fmha_libs", tuple(self.fmha_libs))

    def match_rules(self, context: FmhaSelectionContext) -> tuple[FmhaSelectionRule, ...]:
        """Return matching enabled rules ordered by descending priority, then declaration order."""
        indexed = [(idx, rule) for idx, rule in enumerate(self.rules) if rule.matches(context)]
        indexed.sort(key=lambda pair: (-pair[1].priority, pair[0]))
        return tuple(rule for _, rule in indexed)

    def rank_library_names(
        self,
        context: FmhaSelectionContext,
        library_names: Sequence[str],
    ) -> tuple[list[str], tuple[str, ...]]:
        """Rank candidate library names for ``context`` without requiring ``Fmha`` instances."""
        matched = self.match_rules(context)
        if not matched:
            return list(library_names), ()

        excluded: set[str] = set()
        preferred: list[str] = []
        seen_pref: set[str] = set()
        for rule in matched:
            excluded.update(expand_fmha_lib_names(rule.exclude))
            for name in expand_fmha_lib_names(rule.prefer):
                if name not in seen_pref:
                    seen_pref.add(name)
                    preferred.append(name)

        available_set = set(library_names)
        ordered: list[str] = []
        seen: set[str] = set()
        for name in preferred:
            if name in available_set and name not in excluded and name not in seen:
                seen.add(name)
                ordered.append(name)
        for name in library_names:
            if name not in excluded and name not in seen:
                seen.add(name)
                ordered.append(name)
        return ordered, tuple(rule.id for rule in matched)

    def rank_candidates(
        self,
        context: FmhaSelectionContext,
        candidates: Sequence[Fmha],
    ) -> list[Fmha]:
        """Return ``candidates`` ordered by matching rules, preserving safe fallback order."""
        matched = self.match_rules(context)
        if not matched:
            return list(candidates)

        name_to_candidates: dict[str, list[Fmha]] = {}
        candidate_names: list[tuple[str, str, Fmha]] = []
        for fmha in candidates:
            reg_name = fmha_lib_name(fmha)
            cls_name = type(fmha).__name__
            candidate_names.append((reg_name, cls_name, fmha))
            name_to_candidates.setdefault(reg_name, []).append(fmha)
            if cls_name != reg_name:
                name_to_candidates.setdefault(cls_name, []).append(fmha)

        excluded: set[str] = set()
        preferred: list[str] = []
        seen_pref: set[str] = set()
        for rule in matched:
            excluded.update(expand_fmha_lib_names(rule.exclude))
            for name in expand_fmha_lib_names(rule.prefer):
                if name not in seen_pref:
                    seen_pref.add(name)
                    preferred.append(name)

        ordered: list[Fmha] = []
        seen_ids: set[int] = set()

        def _is_excluded(reg_name: str, cls_name: str) -> bool:
            return reg_name in excluded or cls_name in excluded

        for pref_name in preferred:
            for fmha in name_to_candidates.get(pref_name, ()):
                reg_name = fmha_lib_name(fmha)
                cls_name = type(fmha).__name__
                if not _is_excluded(reg_name, cls_name) and id(fmha) not in seen_ids:
                    seen_ids.add(id(fmha))
                    ordered.append(fmha)

        for reg_name, cls_name, fmha in candidate_names:
            if not _is_excluded(reg_name, cls_name) and id(fmha) not in seen_ids:
                seen_ids.add(id(fmha))
                ordered.append(fmha)

        return ordered

    def batch_size_boundaries(self) -> tuple[int, ...]:
        """Collect all batch-size thresholds referenced by enabled rules."""
        boundaries: set[int] = set()
        for rule in self.rules:
            if rule.enabled:
                boundaries.update(rule.when.batch_size_boundaries())
        return tuple(sorted(boundaries))

    def seq_len_q_boundaries(self) -> tuple[int, ...]:
        """Collect all generation Q-length thresholds referenced by enabled rules."""
        boundaries: set[int] = set()
        for rule in self.rules:
            if rule.enabled:
                boundaries.update(rule.when.seq_len_q_boundaries())
        return tuple(sorted(boundaries))

    def kv_len_boundaries(self) -> tuple[int, ...]:
        """Collect all KV-length thresholds referenced by enabled rules."""
        boundaries: set[int] = set()
        for rule in self.rules:
            if rule.enabled:
                boundaries.update(rule.when.kv_len_boundaries())
        return tuple(sorted(boundaries))

    def bypass_perf_gate_libs(self, context: FmhaSelectionContext) -> frozenset[str]:
        """Return library names whose hardcoded perf gates are bypassed for ``context``."""
        libs: set[str] = set()
        for rule in self.match_rules(context):
            if rule.bypass_perf_gate:
                libs.update(expand_fmha_lib_names(rule.prefer))
        return frozenset(libs)

    def validate(
        self,
        known_libs: Mapping[str, Any] | Sequence[str] | None = None,
    ) -> list[str]:
        """Validate policy consistency and return a list of error strings (empty if valid)."""
        errors: list[str] = []
        known_set: set[str] | None = None
        if known_libs is not None:
            known_set = (
                set(known_libs.keys()) if isinstance(known_libs, Mapping) else set(known_libs)
            )
            known_set.update(registry.FMHA_LIB_GROUPS.keys())

        declared_libs: set[str] | None = None
        if self.fmha_libs is not None:
            declared_libs = set(expand_fmha_lib_names(self.fmha_libs))
            if known_set is not None:
                for lib in self.fmha_libs:
                    if lib not in known_set:
                        errors.append(f"fmha_libs contains unknown library {lib!r}.")

        seen_ids: set[str] = set()
        seen_signatures: dict[tuple[FmhaPhase | None, str], tuple[str, int]] = {}
        for rule in self.rules:
            if rule.id in seen_ids:
                errors.append(f"Duplicate rule id {rule.id!r}.")
            seen_ids.add(rule.id)

            if not rule.prefer and not rule.exclude:
                errors.append(
                    f"Rule {rule.id!r} must specify at least one of 'prefer' or 'exclude'."
                )

            overlap = set(expand_fmha_lib_names(rule.prefer)) & set(
                expand_fmha_lib_names(rule.exclude)
            )
            if overlap:
                errors.append(f"Rule {rule.id!r} both prefers and excludes {sorted(overlap)}.")

            for cond_err in rule.when.validate():
                errors.append(f"Rule {rule.id!r}: {cond_err}")

            for field_label, names in (("prefer", rule.prefer), ("exclude", rule.exclude)):
                expanded = expand_fmha_lib_names(names)
                for lib in names:
                    if known_set is not None and lib not in known_set:
                        errors.append(
                            f"Rule {rule.id!r} {field_label} references unknown library {lib!r}."
                        )
                if declared_libs is not None:
                    for member in expanded:
                        if member not in declared_libs:
                            errors.append(
                                f"Rule {rule.id!r} {field_label} references {member!r}, "
                                "which is not in policy.fmha_libs."
                            )

            if rule.enabled:
                sig = (rule.phase, json.dumps(rule.when.to_dict(), sort_keys=True))
                if sig in seen_signatures:
                    prev_id, prev_prio = seen_signatures[sig]
                    if prev_prio == rule.priority:
                        errors.append(
                            f"Rule {rule.id!r} has identical phase/when/priority as {prev_id!r}."
                        )
                else:
                    seen_signatures[sig] = (rule.id, rule.priority)

        return errors

    def with_updated_rules(
        self,
        updated_rules: Sequence[FmhaSelectionRule],
        *,
        remove_ids: Sequence[str] = (),
        tracked_sources: dict[str, dict[str, Any]] | None = None,
    ) -> FmhaSelectionPolicy:
        """Return a new policy with only the specified rule IDs replaced/appended/removed.

        Untouched rules preserve their exact content and relative order.
        """
        remove_set = set(remove_ids)
        updates_by_id = {rule.id: rule for rule in updated_rules}
        merged: list[FmhaSelectionRule] = []
        applied_ids: set[str] = set()
        for existing in self.rules:
            if existing.id in remove_set:
                continue
            if existing.id in updates_by_id:
                merged.append(updates_by_id[existing.id])
                applied_ids.add(existing.id)
            else:
                merged.append(existing)
        for rule in updated_rules:
            if rule.id not in applied_ids and rule.id not in remove_set:
                merged.append(rule)
        new_tracked = (
            dict(self.tracked_sources) if tracked_sources is None else dict(tracked_sources)
        )
        return FmhaSelectionPolicy(
            rules=tuple(merged),
            fmha_libs=self.fmha_libs,
            name=self.name,
            model_target=self.model_target,
            schema_version=self.schema_version,
            tracked_sources=new_tracked,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize policy to a JSON-compatible dictionary."""
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
        }
        if self.name:
            out["name"] = self.name
        if self.model_target is not None:
            out["model_target"] = self.model_target
        if self.fmha_libs is not None:
            out["fmha_libs"] = list(self.fmha_libs)
        out["rules"] = [rule.to_dict() for rule in self.rules]
        if self.tracked_sources:
            out["tracked_sources"] = self.tracked_sources
        return out

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize policy to formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False) + "\n"

    def to_file(self, path: str | Path) -> None:
        """Write policy JSON to ``path``."""
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FmhaSelectionPolicy:
        """Deserialize a policy mapping, rejecting unknown top-level keys."""
        allowed = {
            "schema_version",
            "name",
            "model_target",
            "fmha_libs",
            "rules",
            "tracked_sources",
        }
        unknown = sorted(set(data.keys()) - allowed)
        if unknown:
            raise ValueError(f"Unknown FmhaSelectionPolicy field(s): {unknown}.")
        raw_libs = data.get("fmha_libs")
        fmha_libs = None if raw_libs is None else tuple(str(item) for item in raw_libs)
        raw_rules = data.get("rules", ())
        rules = tuple(FmhaSelectionRule.from_dict(item) for item in raw_rules)
        tracked = data.get("tracked_sources", {})
        if not isinstance(tracked, Mapping):
            raise ValueError("tracked_sources must be a mapping.")
        return cls(
            rules=rules,
            fmha_libs=fmha_libs,
            name=str(data.get("name", "")),
            model_target=data.get("model_target"),
            schema_version=int(data.get("schema_version", FMHA_SELECTION_SCHEMA_VERSION)),
            tracked_sources=dict(tracked),
        )

    @classmethod
    def from_json(cls, text: str) -> FmhaSelectionPolicy:
        """Parse a policy from a JSON string."""
        data = json.loads(text)
        if not isinstance(data, Mapping):
            raise ValueError("FMHA selection policy JSON root must be an object.")
        return cls.from_dict(data)

    @classmethod
    def from_file(cls, path: str | Path) -> FmhaSelectionPolicy:
        """Load a policy from a JSON file."""
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "FMHA_BYPASS_PERF_GATE_ENV",
    "FMHA_SELECTION_SCHEMA_VERSION",
    "FmhaRuleCondition",
    "FmhaSelectionContext",
    "FmhaSelectionPolicy",
    "FmhaSelectionRule",
    "FmhaSelectionTrace",
    "FmhaSelector",
    "bypass_fmha_perf_gates",
    "expand_fmha_lib_names",
    "fmha_lib_name",
    "is_fmha_perf_gate_bypassed",
]
