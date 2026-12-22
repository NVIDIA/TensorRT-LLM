# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Target KV storage for workers exchanging unit-scale E4M3 global pages."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch

from tensorrt_llm._torch.model_config import KVCacheLayerSpec


class GlobalAttentionMetadata(Protocol):
    """Per-step request count and device lengths; no pool pointers are retained here."""

    @property
    def num_contexts(self) -> int: ...

    @property
    def num_seqs(self) -> int: ...

    @property
    def kv_lens_cuda_runtime(self) -> torch.Tensor: ...

    @property
    def is_spec_dec_tree(self) -> bool: ...

    @property
    def effective_beam_width(self) -> int: ...


class MixedAttentionMetadata(GlobalAttentionMetadata, Protocol):
    @property
    def kv_cache_manager(self) -> object: ...

    @property
    def num_tokens(self) -> int: ...

    @property
    def num_ctx_tokens(self) -> int: ...

    @property
    def prompt_lens_cpu_runtime(self) -> torch.Tensor: ...

    @property
    def kv_lens_runtime(self) -> torch.Tensor: ...

    @property
    def request_ids(self) -> Sequence[int] | None: ...


class GlobalAttention(Protocol):
    def __call__(
        self,
        qkv: torch.Tensor,
        out: torch.Tensor,
        pages: torch.Tensor,
        table: torch.Tensor,
        metadata: GlobalAttentionMetadata,
        rows_per_generation: int,
    ) -> torch.Tensor:
        """Attend with BF16 Q over the layer's E4M3 pages; write BF16 output."""
        ...


@dataclass(frozen=True)
class GlobalAttentionPaths:
    """Load-fixed implementations for mixed/context steps and for generation-only steps."""

    bind_prefill: Callable[[MixedAttentionMetadata, tuple[int, ...]], GlobalAttention]
    bind_generation: Callable[[MixedAttentionMetadata, tuple[int, ...]], GlobalAttention]


def global_e4m3_layer_specs(
    *, layers: int, global_every: int, window: int, kv_heads: int, q_heads: int, head_dim: int
) -> tuple[KVCacheLayerSpec, ...]:
    """Describe unsharded target layers; the drafter declares its storage separately."""
    if min(layers, global_every, window, kv_heads, q_heads, head_dim) <= 0 or global_every > layers:
        raise ValueError("Invalid attention geometry for a global KV cache")
    global_kv = KVCacheLayerSpec(head_dim, kv_heads, q_heads, storage_dtype=torch.float8_e4m3fn)
    sliding_kv = KVCacheLayerSpec(head_dim, kv_heads, q_heads, attention_window=window)
    return tuple(global_kv if (i + 1) % global_every == 0 else sliding_kv for i in range(layers))
