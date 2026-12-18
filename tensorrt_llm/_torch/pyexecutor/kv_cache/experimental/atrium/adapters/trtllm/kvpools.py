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
"""Where a rank's KV blocks are: layer groups, GPU pools, slot ids, and byte extents for a copy.

KVCM v2 stores the pages of one layer group (one lifecycle: full attention, or a sliding window) in the pools of one
pool group. A pool is one virtual-address reservation; slot ``s`` of a pool is the ``slot_bytes`` bytes at
``base + s * slot_bytes``. A block of a layer group occupies the same slot id in every pool of its pool group, and that
slot id is the block's base page index (``KvCache.get_base_page_indices``). So a block is (layer group, slot id), and
moving it means moving one range per pool.

A ``SlotStore`` (``atrium.mover.slots``) describes any memory laid out like that: this rank's GPU pools, a peer's GPU
pools mapped into this process, or a host segment carved into slots of the same sizes. Its ``extents`` turns two slot
lists into (destination address, source address, bytes) triples, merging runs of slots that are consecutive on both
sides into one range.
"""

import dataclasses
import hashlib
import json
from typing import Dict, List, Optional, Tuple

from ...mover.slots import SlotStore

__all__ = ["GroupLayout", "KvLayout", "PoolSpan"]

#: KVCM v2 ``GPU_LEVEL``: the cache level of the GPU tier.
GPU_LEVEL = 0


@dataclasses.dataclass(frozen=True)
class PoolSpan:
    """One KVCM v2 GPU pool: slot ``s`` is ``[base + s * slot_bytes, base + (s + 1) * slot_bytes)``."""

    pool_group: int
    pool: int
    base: int
    slot_bytes: int
    num_slots: int


@dataclasses.dataclass(frozen=True)
class GroupLayout:
    """One layer group (lifecycle) of the manager."""

    layer_group_id: int
    #: Sliding-window size in tokens; None for full attention.
    window: Optional[int]
    pool_group: int
    pools: Tuple[PoolSpan, ...]
    layer_ids: Tuple[int, ...]

    @property
    def page_bytes(self) -> int:
        """Bytes of one block of this layer group, over all its pools."""
        return sum(p.slot_bytes for p in self.pools)

    @property
    def num_slots(self) -> int:
        return min(p.num_slots for p in self.pools)

    def window_blocks(self, tokens_per_block: int, rewind_tokens: int = 0) -> int:
        """Blocks a resume point needs of this group, for a window group: the live window of KVCM v2
        (``AttnLifeCycle.getStaleRange``: tokens ``[P + 1 - window, P]`` at history P), plus a rewind tail that makes
        every point in ``[P - rewind_tokens, P]`` resumable. Assumes P is a multiple of ``tokens_per_block``."""
        if self.window is None:
            raise ValueError(f"layer group {self.layer_group_id} is full attention")
        reach = self.window - 1 + int(rewind_tokens)
        return -(-reach // tokens_per_block)


@dataclasses.dataclass(frozen=True)
class KvLayout:
    """The layer groups of one KVCM v2 manager, as a mover and the atrium core need them."""

    tokens_per_block: int
    device: int
    groups: Tuple[GroupLayout, ...]

    @classmethod
    def from_manager(cls, mgr, device: int) -> "KvLayout":
        """Read the layout of a live ``KVCacheManager`` (constant for its life unless the GPU quota is resized)."""
        cfg = mgr.init_config
        windows: Dict[int, Optional[int]] = {}
        layers: Dict[int, List[int]] = {}
        for layer in cfg.layers:
            lg = int(mgr.get_layer_group_id(layer.layer_id))
            window = getattr(layer, "sliding_window_size", None)
            window = None if window is None else int(window)
            if lg in windows and windows[lg] != window:
                raise ValueError(f"layer group {lg} mixes windows {windows[lg]} and {window}")
            windows[lg] = window
            layers.setdefault(lg, []).append(int(layer.layer_id))
        pool_group_of = [int(x) for x in mgr.get_life_cycle_pool_group_indices(GPU_LEVEL)]
        descs = {int(d.pool_group_index): d for d in mgr.pool_group_descs}
        groups = []
        for lg in sorted(windows):
            pg = pool_group_of[lg]
            desc = descs[pg]
            pools = tuple(
                PoolSpan(
                    pg,
                    int(p.pool_index),
                    int(p.base_address),
                    int(p.slot_bytes),
                    int(desc.num_slots),
                )
                for p in desc.pools
            )
            groups.append(GroupLayout(lg, windows[lg], pg, pools, tuple(layers[lg])))
        return cls(int(mgr.tokens_per_block), int(device), tuple(groups))

    @property
    def fa_groups(self) -> Tuple[int, ...]:
        return tuple(g.layer_group_id for g in self.groups if g.window is None)

    @property
    def window_groups(self) -> Tuple[int, ...]:
        return tuple(g.layer_group_id for g in self.groups if g.window is not None)

    def group(self, layer_group_id: int) -> GroupLayout:
        for g in self.groups:
            if g.layer_group_id == layer_group_id:
                return g
        raise KeyError(f"no layer group {layer_group_id}")

    def fingerprint(self) -> str:
        """Equal on two ranks exactly when their blocks can be copied slot to slot (pool bases and slot counts may
        differ)."""
        doc = {
            "tpb": self.tokens_per_block,
            "groups": [
                [g.layer_group_id, g.window, [p.slot_bytes for p in g.pools]] for g in self.groups
            ],
        }
        return hashlib.blake2b(json.dumps(doc, sort_keys=True).encode(), digest_size=16).hexdigest()

    def describe(self) -> dict:
        """Plain data for a mover or the core: per group window, page bytes and the pools."""
        return {
            "tokens_per_block": self.tokens_per_block,
            "device": self.device,
            "fingerprint": self.fingerprint(),
            "groups": [
                {
                    "layer_group_id": g.layer_group_id,
                    "window": g.window,
                    "page_bytes": g.page_bytes,
                    "num_slots": g.num_slots,
                    "num_layers": len(g.layer_ids),
                    "pools": [dataclasses.asdict(p) for p in g.pools],
                }
                for g in self.groups
            ],
        }

    def gpu_store(self) -> "SlotStore":
        """This manager's GPU pools as a ``SlotStore``."""
        return SlotStore(
            kind="gpu",
            device=self.device,
            groups={
                g.layer_group_id: tuple((p.base, p.slot_bytes) for p in g.pools)
                for g in self.groups
            },
            num_slots={g.layer_group_id: g.num_slots for g in self.groups},
        )
