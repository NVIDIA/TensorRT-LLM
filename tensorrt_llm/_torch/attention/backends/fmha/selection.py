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

"""FMHA kernel selection context, selector protocol, and perf-gate bypass helpers."""

from __future__ import annotations

import contextlib
import os
import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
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

FMHA_BYPASS_PERF_GATE_ENV = "TRTLLM_FMHA_BYPASS_PERF_GATE"

_PERF_GATE_BYPASS_STATE = threading.local()


def _read_perf_gate_bypass_env() -> bool:
    return os.environ.get(FMHA_BYPASS_PERF_GATE_ENV, "").strip().lower() in ("1", "true", "yes")


# Read once at import time so per-step FMHA selection/cache checks never touch os.environ.
_FMHA_BYPASS_PERF_GATE_FROM_ENV = _read_perf_gate_bypass_env()


def refresh_fmha_perf_gate_bypass_env() -> bool:
    """Re-read ``TRTLLM_FMHA_BYPASS_PERF_GATE`` from the environment (intended for tests)."""
    global _FMHA_BYPASS_PERF_GATE_FROM_ENV
    _FMHA_BYPASS_PERF_GATE_FROM_ENV = _read_perf_gate_bypass_env()
    return _FMHA_BYPASS_PERF_GATE_FROM_ENV


def is_fmha_perf_gate_bypassed() -> bool:
    """Return True when benchmark/tuning mode bypasses hardcoded FMHA perf gates.

    Correctness checks (such as ``_kernel_can_implement`` and metadata validation)
    always remain active; only heuristic ``_is_perf_favorable`` gates are bypassed.
    """
    if getattr(_PERF_GATE_BYPASS_STATE, "depth", 0) > 0:
        return True
    return _FMHA_BYPASS_PERF_GATE_FROM_ENV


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


def _normalize_dtype_name(dtype: Any) -> str | None:
    if dtype is None:
        return None
    text = str(dtype)
    if text.startswith("torch."):
        return text[len("torch.") :]
    return text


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
                if isinstance(mask_type, int) and not isinstance(mask_type, bool):
                    from tensorrt_llm.functional import AttentionMaskType

                    try:
                        mask_type = AttentionMaskType(mask_type)
                    except ValueError:
                        pass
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
            has_variable_window=(
                getattr(forward_args, "variable_window_token_starts", None) is not None
                or getattr(forward_args, "variable_window_token_ends", None) is not None
            ),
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


@runtime_checkable
class FmhaSelector(Protocol):
    """Protocol for custom or perf-table-driven candidate ordering inside ``FmhaManager``."""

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
    candidate_order: tuple[str, ...]
    rejected: tuple[tuple[str, str], ...]
    selected: str | None
    phase_traces: dict[str, FmhaSelectionTrace] = field(default_factory=dict)
    selection_tier: str = ""
    scores_us: dict[str, float] = field(default_factory=dict)


__all__ = [
    "FMHA_BYPASS_PERF_GATE_ENV",
    "FmhaSelectionContext",
    "FmhaSelectionTrace",
    "FmhaSelector",
    "bypass_fmha_perf_gates",
    "fmha_lib_name",
    "is_fmha_perf_gate_bypassed",
]
