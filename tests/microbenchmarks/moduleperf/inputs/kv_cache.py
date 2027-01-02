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

"""Reusable deterministic paged-KV and latent-cache fixture builders.

These helpers intentionally describe generic fixture structure only.  Adapter
recipes own the exact layout required by their attention backend or catalog op.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

from .synthetic import randn_tensor, stable_seed


@dataclass(frozen=True)
class PagedKvCacheSpec:
    """Geometry of one generic paged KV pool fixture."""

    num_blocks: int
    tokens_per_block: int
    num_requests: int
    max_blocks_per_request: int

    def __post_init__(self) -> None:
        if self.num_blocks <= 0:
            raise ValueError("num_blocks must be > 0")
        if self.tokens_per_block <= 0:
            raise ValueError("tokens_per_block must be > 0")
        if self.num_requests <= 0:
            raise ValueError("num_requests must be > 0")
        if self.max_blocks_per_request <= 0:
            raise ValueError("max_blocks_per_request must be > 0")
        if self.num_blocks < self.num_requests:
            raise ValueError("num_blocks must be at least num_requests")


def required_blocks(num_tokens: int, tokens_per_block: int) -> int:
    """Return the number of pages needed for ``num_tokens``."""
    if tokens_per_block <= 0:
        raise ValueError("tokens_per_block must be > 0")
    if num_tokens < 0:
        raise ValueError("num_tokens must be >= 0")
    return (int(num_tokens) + int(tokens_per_block) - 1) // int(tokens_per_block)


def validate_cached_and_new_lengths(
    cached_tokens: Sequence[int], new_tokens: Sequence[int]
) -> tuple[list[int], list[int]]:
    """Validate per-request cached/new lengths and return them as lists."""
    cached = [int(v) for v in cached_tokens]
    new = [int(v) for v in new_tokens]
    if len(cached) != len(new):
        raise ValueError("cached_tokens and new_tokens must have the same length")
    if not cached:
        raise ValueError("at least one request is required")
    if any(v < 0 for v in cached):
        raise ValueError("cached token counts must be >= 0")
    if any(v <= 0 for v in new):
        raise ValueError("each request must contribute at least one new token")
    return cached, new


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("KV cache fixture construction requires torch") from exc
    return torch


def build_paged_kv_pool(
    spec: PagedKvCacheSpec,
    *,
    num_kv_heads: int,
    head_dim: int,
    dtype: str | Any,
    device: str | Any,
    seed: int,
    fill_random: bool = True,
) -> Any:
    """Build a generic ``[2, blocks, tokens, kv_heads, head_dim]`` KV pool."""
    torch = _require_torch()
    if num_kv_heads <= 0 or head_dim <= 0:
        raise ValueError("num_kv_heads and head_dim must be > 0")
    shape = (
        2,
        spec.num_blocks,
        spec.tokens_per_block,
        num_kv_heads,
        head_dim,
    )
    if fill_random:
        return randn_tensor(shape, dtype=dtype, device=device, seed=seed)
    resolved_dtype = dtype
    if isinstance(dtype, str):
        resolved_dtype = getattr(torch, dtype)
    return torch.zeros(shape, dtype=resolved_dtype, device=device)


def build_block_offsets(
    spec: PagedKvCacheSpec,
    *,
    device: str | Any,
    deterministic_contiguous: bool = True,
    seed: int = 0,
) -> Any:
    """Build a ``[num_requests, max_blocks_per_request]`` int32 block table.

    The default is the compact identity-like layout ``0,1,2,...`` split across
    requests.  Passing ``deterministic_contiguous=False`` uses a seeded shuffle,
    which is useful when a recipe must not depend on physically contiguous pages.
    """
    torch = _require_torch()
    needed = spec.num_requests * spec.max_blocks_per_request
    if needed > spec.num_blocks:
        raise ValueError("num_blocks is too small for num_requests * max_blocks_per_request")
    blocks = list(range(spec.num_blocks))
    if not deterministic_contiguous:
        import random

        random.Random(stable_seed("kv-blocks", seed, spec)).shuffle(blocks)
    rows = []
    for request in range(spec.num_requests):
        start = request * spec.max_blocks_per_request
        rows.append(blocks[start : start + spec.max_blocks_per_request])
    return torch.tensor(rows, dtype=torch.int32, device=device)


def build_sequence_lengths(
    cached_tokens: Sequence[int],
    new_tokens: Sequence[int],
    *,
    device: str | Any,
) -> dict[str, Any]:
    """Build int32 cached/new/total sequence-length tensors."""
    torch = _require_torch()
    cached, new = validate_cached_and_new_lengths(cached_tokens, new_tokens)
    total = [c + n for c, n in zip(cached, new)]
    return {
        "cached_tokens": torch.tensor(cached, dtype=torch.int32, device=device),
        "new_tokens": torch.tensor(new, dtype=torch.int32, device=device),
        "total_tokens": torch.tensor(total, dtype=torch.int32, device=device),
    }


def build_latent_cache(
    *,
    num_tokens: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    dtype: str | Any,
    device: str | Any,
    seed: int,
) -> Any:
    """Build deterministic concatenated latent ``[tokens, kv_lora+rope]`` state."""
    if num_tokens < 0:
        raise ValueError("num_tokens must be >= 0")
    if kv_lora_rank <= 0 or qk_rope_head_dim <= 0:
        raise ValueError("latent cache ranks must be > 0")
    torch = _require_torch()
    compressed = randn_tensor(
        (num_tokens, kv_lora_rank),
        dtype=dtype,
        device=device,
        seed=stable_seed("latent-compressed", seed),
    )
    rope = randn_tensor(
        (num_tokens, qk_rope_head_dim),
        dtype=dtype,
        device=device,
        seed=stable_seed("latent-rope", seed),
    )
    return torch.cat([compressed, rope], dim=-1)


def build_kv_fixture(
    spec: PagedKvCacheSpec,
    *,
    cached_tokens: Sequence[int],
    new_tokens: Sequence[int],
    num_kv_heads: int,
    head_dim: int,
    dtype: str | Any,
    device: str | Any,
    seed: int,
    latent: Optional[tuple[int, int]] = None,
) -> dict[str, Any]:
    """Build a small generic fixture bundle for adapter recipes to consume."""
    cached, new = validate_cached_and_new_lengths(cached_tokens, new_tokens)
    fixture = {
        "kv_pool": build_paged_kv_pool(
            spec,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            seed=stable_seed("kv-pool", seed),
        ),
        "block_offsets": build_block_offsets(spec, device=device, seed=seed),
        "sequence_lengths": build_sequence_lengths(cached, new, device=device),
        "metadata": {
            "num_blocks": spec.num_blocks,
            "tokens_per_block": spec.tokens_per_block,
            "layout": "generic_2_blocks_tokens_kvheads_headdim/v1",
        },
    }
    if latent is not None:
        kv_lora_rank, qk_rope_head_dim = latent
        fixture["latent_cache"] = build_latent_cache(
            num_tokens=sum(cached) + sum(new),
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            dtype=dtype,
            device=device,
            seed=seed,
        )
    return fixture


__all__ = [
    "PagedKvCacheSpec",
    "build_block_offsets",
    "build_kv_fixture",
    "build_latent_cache",
    "build_paged_kv_pool",
    "build_sequence_lengths",
    "required_blocks",
    "validate_cached_and_new_lengths",
]
