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
"""Pure head-group planning for Ulysses attention."""

from functools import lru_cache

from tensorrt_llm.math_utils import ceil_div
from tensorrt_llm.visual_gen.args import ParallelConfig


def resolve_ulysses_head_plan(
    spec: str, local_heads: int, *, min_group_heads: int = 1
) -> tuple[int, ...]:
    """Resolve an expert plan once the model's head count per Ulysses rank is known."""
    h = local_heads
    if h < 1:
        raise ValueError(f"Local head count must be positive, got {h}")
    if min_group_heads < 1:
        raise ValueError(f"Minimum head group width must be positive, got {min_group_heads}")
    spec = ParallelConfig._normalize_ulysses_head_plan(spec)
    if spec == "whole":
        return (h,)
    if spec == "per_head":
        groups = (1,) * h
    else:
        parts = spec.split(",")
        rest = h - sum(int(part) for part in parts if part != "rest")
        groups = tuple(rest if part == "rest" else int(part) for part in parts)
        if sum(groups) != h or any(width < 1 for width in groups):
            raise ValueError(f"Head group widths must be positive and sum to {h}, got {groups}")
    if len(groups) > 1 and any(width < min_group_heads for width in groups):
        raise ValueError(
            f"Head group widths must be at least {min_group_heads} for a split plan, got {groups}"
        )
    return groups


@lru_cache(maxsize=256)
def plan_head_groups(
    local_heads: int,
    sequence: int,
    batch: int,
    sm_count: int,
    spec: str = "auto",
    *,
    query_tile_rows: int,
    min_group_heads: int = 1,
) -> tuple[int, ...]:
    """Choose ordered widths by estimated attention waves and boundary transfers."""
    if min(local_heads, sequence, batch, sm_count, query_tile_rows) < 1:
        raise ValueError(
            "Head count, global sequence length, batch size, SM count and query tile rows "
            "must be positive"
        )
    if min_group_heads < 1:
        raise ValueError(f"Minimum head group width must be positive, got {min_group_heads}")
    h = local_heads
    spec = spec.strip()
    if spec != "auto":
        return resolve_ulysses_head_plan(spec, h, min_group_heads=min_group_heads)

    candidates = [(h,), (1,) * h]
    candidates.extend((w,) * (h // w) for w in range(2, h) if h % w == 0)
    candidates.extend((w, h - w) for w in range(1, h // 2 + 1))
    candidates.extend((w, h - 2 * w, w) for w in range(1, (h - 1) // 2 + 1))
    if min_group_heads > 1:
        candidates = [
            groups
            for groups in candidates
            if len(groups) == 1 or all(width >= min_group_heads for width in groups)
        ]
    tiles_per_head = batch * ceil_div(sequence, query_tile_rows)

    def cost(groups: tuple[int, ...]) -> tuple[int, int, int, int]:
        waves = sum(ceil_div(width * tiles_per_head, sm_count) for width in groups)
        return waves, groups[0], groups[-1], len(groups)

    return min(candidates, key=cost)
