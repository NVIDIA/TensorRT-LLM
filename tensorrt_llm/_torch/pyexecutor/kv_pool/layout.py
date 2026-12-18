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
"""The pool's view of a rank's KV layout: which layer group is full attention and which are windows,
recognised by the layout itself -- never by group number (here group 0 is a window group; other adapters may
hard-code 0 as full attention) -- and a fingerprint every rank reports at `hello`. The pool
refuses a rank whose fingerprint differs from the first one.

Per region the element width comes from the region's own dtype (FP8 target layers, BF16 drafter layers in the same
group): the non-finite scan must never assume one width (I10).
"""

import dataclasses
import hashlib
import json
from typing import Dict, List, Optional, Tuple

from .protocol import GRAIN_BYTES, grains_for

#: Muse Spark's layout: what `PoolLayout.check_muse_spark` asserts.
MUSE_FA_PAGE_BYTES = 1 << 20
MUSE_WINDOW_PAGE_BYTES = 3670016  # 2.875 MiB e4m3 + 0.625 MiB BF16
MUSE_WINDOW_REGIONS = ((3014656, "e4m3"), (655360, "bf16"))


@dataclasses.dataclass(frozen=True)
class RegionSpec:
    size: int
    stride: int
    element: str  # e4m3 | bf16 | fp16 | fp32 | u8 (bytes only)

    @property
    def element_bytes(self) -> int:
        return {"e4m3": 1, "u8": 1, "bf16": 2, "fp16": 2, "fp32": 4}[self.element]


@dataclasses.dataclass(frozen=True)
class GroupSpec:
    group_id: int
    window: Optional[int]  # None: full attention
    regions: Tuple[RegionSpec, ...]

    @property
    def page_bytes(self) -> int:
        return sum(r.size for r in self.regions)

    @property
    def grains(self) -> int:
        return grains_for(self.page_bytes)


@dataclasses.dataclass(frozen=True)
class PoolLayout:
    tokens_per_block: int
    groups: Tuple[GroupSpec, ...]

    @property
    def fa_groups(self) -> Tuple[int, ...]:
        return tuple(g.group_id for g in self.groups if g.window is None)

    @property
    def window_groups(self) -> Tuple[int, ...]:
        return tuple(g.group_id for g in self.groups if g.window is not None)

    def group(self, group_id: int) -> GroupSpec:
        for g in self.groups:
            if g.group_id == group_id:
                return g
        raise KeyError(f"no layer group {group_id}")

    def fingerprint(self) -> str:
        """Stable over processes and restarts: what `hello` reports."""
        doc = {
            "tpb": self.tokens_per_block,
            "groups": [
                [g.group_id, g.window, [[r.size, r.stride, r.element] for r in g.regions]]
                for g in sorted(self.groups, key=lambda g: g.group_id)
            ],
        }
        return hashlib.blake2b(json.dumps(doc, sort_keys=True).encode(), digest_size=16).hexdigest()

    def check(self, grain_bytes: int = GRAIN_BYTES) -> "PoolLayout":
        if len(self.fa_groups) != 1:
            raise ValueError(
                f"the pool needs exactly one full-attention layer group, not {self.fa_groups}"
            )
        for g in self.groups:
            if not g.regions:
                raise ValueError(f"layer group {g.group_id} has no regions")
            for r in g.regions:
                if r.size % r.element_bytes:
                    raise ValueError(
                        f"group {g.group_id}: a {r.size} B region is not whole {r.element} elements"
                    )
        return self

    def check_muse_spark(self) -> "PoolLayout":
        """Muse Spark's layout: FA pages 1 MiB; window pages 3,670,016 B in 2 regions (e4m3 + BF16)."""
        self.check()
        fa = self.group(self.fa_groups[0])
        if fa.page_bytes != MUSE_FA_PAGE_BYTES:
            raise ValueError(
                f"full-attention page {fa.page_bytes} B, expected {MUSE_FA_PAGE_BYTES}"
            )
        for gid in self.window_groups:
            g = self.group(gid)
            got = tuple((r.size, r.element) for r in g.regions)
            if g.page_bytes != MUSE_WINDOW_PAGE_BYTES or got != MUSE_WINDOW_REGIONS:
                raise ValueError(
                    f"window group {gid}: regions {got}, expected {MUSE_WINDOW_REGIONS}"
                )
        return self


def _element_of(dtype) -> str:
    name = str(dtype).replace("torch.", "") if dtype is not None else "uint8"
    if "float8" in name:
        return "e4m3"
    return {
        "bfloat16": "bf16",
        "float16": "fp16",
        "half": "fp16",
        "float32": "fp32",
        "float": "fp32",
    }.get(name, "u8")


def from_kv_layout(kv_layout) -> PoolLayout:
    """From `connectors.kv_cache_layout.KvCacheLayout` (what `build_kv_cache_layout_v2` returns on a rank)."""
    groups: List[GroupSpec] = []
    for g in kv_layout.groups:
        regions = tuple(
            RegionSpec(
                int(r.size),
                int(r.stride),
                _element_of(r.dtype if r.dtype is not None else kv_layout.dtype),
            )
            for r in g.regions
        )
        groups.append(
            GroupSpec(
                int(g.layer_group_id),
                None if g.window_size is None else int(g.window_size),
                regions,
            )
        )
    return PoolLayout(int(kv_layout.tokens_per_block), tuple(groups)).check()


def grain_plan(layout: PoolLayout) -> Dict[int, int]:
    """Grains per page of every layer group (FA 2, window 7 on Muse Spark)."""
    return {g.group_id: g.grains for g in layout.groups}
