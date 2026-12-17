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
"""Transfer page-split target KV from each owner to the ranks serving a request.

Global page g lives on DKV rank g % N in its local slot for block g // N.
An attention-DP receiver needs every page. Helix CP rank h of M keeps
pages g % M == h at local index g // M, including the partial final page.
Standalone draft layers use their own head mapping and window.
"""

import math
from numbers import Integral
from typing import Protocol


class _DkvLayout(Protocol):
    """Page placement supplied by the cache manager after layer grouping."""

    size: int
    rank: int
    tokens_per_block: int
    life_cycles: tuple[int, ...]


def get_dkv_layout(manager: object) -> _DkvLayout | None:
    """Return the manager's live layout when it advertises a DKV group."""
    dkv = getattr(manager, "dkv", None)
    if dkv is None:
        return None
    if (
        not isinstance(getattr(dkv, "size", None), Integral)
        or not isinstance(getattr(dkv, "rank", None), Integral)
        or not isinstance(getattr(dkv, "tokens_per_block", None), Integral)
        or getattr(dkv, "life_cycles", None) is None
        or dkv.size < 2
        or not 0 <= dkv.rank < dkv.size
        or dkv.tokens_per_block <= 0
    ):
        raise ValueError("Invalid DKV group size, rank, page width or life cycles")
    return dkv


def dkv_helix_shares_pages(size: int, rank: int, helix_size: int, helix_rank: int) -> bool:
    """The two ranks share a page if their indices agree modulo the greatest common divisor."""
    common = math.gcd(size, helix_size)
    return rank % common == helix_rank % common
