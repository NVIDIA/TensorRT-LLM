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

"""Library requirements for the FMHA selection cache."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from tensorrt_llm._torch.attention.backends.interface import AttentionInputType

if TYPE_CHECKING:
    import torch

    from tensorrt_llm._torch.attention.backends.interface import AttentionForwardArgs
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata

_Field = Callable[["torch.Tensor", "TrtllmAttentionMetadata", "AttentionForwardArgs"], Hashable]
KeyFn = Callable[
    ["torch.Tensor", "TrtllmAttentionMetadata", "AttentionForwardArgs"], tuple[Hashable, ...]
]
_Grid = tuple[int, ...]


@dataclass(frozen=True)
class FmhaCacheKeySpec:
    """Declare one request value that affects library selection.

    Libraries share a field by using the same function. The function must return
    a host value without a device synchronization. Each integer in the grid
    starts a new bucket. Omit the grid to keep the exact value.
    """

    field: _Field
    grid: _Grid | None = None


def has_both_phases(metadata: TrtllmAttentionMetadata, forward_args: AttentionForwardArgs) -> bool:
    return (
        forward_args.attention_input_type == AttentionInputType.mixed
        and metadata.num_contexts > 0
        and metadata.num_generations > 0
    )


def context_batch_size(
    q: torch.Tensor, metadata: TrtllmAttentionMetadata, args: AttentionForwardArgs
) -> int:
    return metadata.num_contexts


def generation_batch_size(
    q: torch.Tensor, metadata: TrtllmAttentionMetadata, args: AttentionForwardArgs
) -> int:
    return metadata.num_generations


def generation_num_tokens(
    q: torch.Tensor, metadata: TrtllmAttentionMetadata, args: AttentionForwardArgs
) -> int:
    """Count only the generation tokens in this call, including compacted MLA calls."""
    if args.attention_input_type == AttentionInputType.context_only or not metadata.num_generations:
        return 0
    if args.attention_input_type == AttentionInputType.mixed:
        return q.shape[0] - metadata.num_ctx_tokens
    return q.shape[0]


def generation_seq_len_q(
    q: torch.Tensor, metadata: TrtllmAttentionMetadata, args: AttentionForwardArgs
) -> int:
    tokens = generation_num_tokens(q, metadata, args)
    return tokens // metadata.num_generations if tokens else 0


def singleton_grid(*values: int) -> _Grid:
    """Separate each integer from both of its neighbors."""
    return tuple(sorted({edge for value in values for edge in (value, value + 1)}))


# Keep the default grid aligned with TRTLLM-Gen JIT warmup in fmhaKernels.h.
# Isolate each candidate except the last, which shares its bucket with larger values.
_FMHA_CACHE_BATCH_SIZE_GRID = singleton_grid(
    *range(1, 25),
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
)[:-1]
_FMHA_CACHE_SEQ_LEN_Q_GRID = singleton_grid(1, 2, 4, 8, 32, 64, 128)[:-1]

DEFAULT_SHAPE_SPEC = (
    FmhaCacheKeySpec(context_batch_size, _FMHA_CACHE_BATCH_SIZE_GRID),
    FmhaCacheKeySpec(generation_batch_size, _FMHA_CACHE_BATCH_SIZE_GRID),
    FmhaCacheKeySpec(generation_seq_len_q, _FMHA_CACHE_SEQ_LEN_Q_GRID),
)


def _normalize_fmha_cache_grid_value(value: int, grid: _Grid) -> int:
    """Return the ceiling of the default bucket, capped at the largest warmup size."""
    index = bisect_right(grid, value)
    return grid[index] - 1 if index < len(grid) else grid[-1]


def build_key_fn(specs: Iterable[FmhaCacheKeySpec]) -> KeyFn:
    """Merge each field once. An exact requirement takes precedence over all grids."""
    merged: dict[_Field, set[int] | None] = {}
    for spec in specs:
        if spec.grid is None:
            merged[spec.field] = None
        else:
            boundaries = merged.setdefault(spec.field, set())
            if boundaries is not None:
                boundaries.update(spec.grid)

    fields = tuple(
        (field, tuple(sorted(grid)) if grid is not None else None) for field, grid in merged.items()
    )

    def make_key(
        q: torch.Tensor, metadata: TrtllmAttentionMetadata, args: AttentionForwardArgs
    ) -> tuple[Hashable, ...]:
        return tuple(
            field(q, metadata, args)
            if grid is None
            else bisect_right(grid, cast(int, field(q, metadata, args)))
            for field, grid in fields
        )

    return make_key
