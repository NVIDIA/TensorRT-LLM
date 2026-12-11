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
"""The KV round trip return copy from the forward hand-off's mapper, and the check that a return covers a slot.

The forward hand-off maps each block's context slot to fragments in the generation slot (the mapper of the
pool pair). A return copies the same fragments the other way (``collect_pairs``). ``return_coverage`` checks
that those fragments write every byte the full-attention layer group holds in a context slot.
"""

import dataclasses
from typing import List, Sequence, Tuple

import numpy as np


def collect_pairs(region_pair, ctx_parts: list, gen_parts: list, size_specs: list) -> None:
    """Append one mapper result (forward direction: src = context, dst = generation) to the lists."""
    for rp in region_pair if isinstance(region_pair, list) else [region_pair]:
        ctx_parts.append(rp.src.memory.ptrs)
        gen_parts.append(rp.dst.memory.ptrs)
        size_specs.append((rp.src.memory.ptrs.size, rp.src.memory.bytes_per_region))


@dataclasses.dataclass(frozen=True)
class PoolCoverage:
    """Bytes of one pool's slot: written by the return (``covered``), held by the full-attention layer group
    (``need``), the slot size, and the needed bytes no return fragment writes (``missing``)."""

    covered: int
    need: int
    slot: int
    missing: int


def _merge(ranges: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for lo, hi in sorted((int(a), int(b)) for a, b in ranges if b > a):
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def _measure(merged: Sequence[Tuple[int, int]]) -> int:
    return sum(hi - lo for lo, hi in merged)


def _overlap(a: Sequence[Tuple[int, int]], b: Sequence[Tuple[int, int]]) -> int:
    i = j = total = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            total += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def return_coverage(
    layout: Sequence[Tuple[int, int, int, Sequence[Tuple[int, int]]]],
    dst_ptrs: np.ndarray,
    sizes: np.ndarray,
) -> Tuple[bool, List[PoolCoverage], int]:
    """Whether a one-block return writes every byte the full-attention layer group holds in its slot.

    ``layout`` lists the pools of the layer group's pool group as ``(base address of slot 0, slot stride,
    slot bytes, byte ranges of the slot the layer group's views hold)``; ``dst_ptrs`` / ``sizes`` are the
    return fragments of one block whose context page is slot 0, over every generation rank. Returns
    ``(ok, per-pool coverage, stray bytes)``: stray bytes are fragment bytes outside every pool's slot 0.
    ``ok`` needs no stray byte, no missing byte and at least one needed byte.
    """
    dst_ptrs = np.asarray(dst_ptrs, dtype=np.int64)
    sizes = np.asarray(sizes, dtype=np.int64)
    written: List[List[Tuple[int, int]]] = [[] for _ in layout]
    stray = 0
    for ptr, size in zip(dst_ptrs.tolist(), sizes.tolist()):
        for i, (base, _stride, slot, _need) in enumerate(layout):
            if base <= ptr < base + slot:
                off = ptr - base
                written[i].append((off, min(off + size, slot)))
                stray += max(0, off + size - slot)
                break
        else:
            stray += size
    pools = []
    for (_base, _stride, slot, need_ranges), got in zip(layout, written):
        need = _merge([(max(0, lo), min(hi, slot)) for lo, hi in need_ranges])
        covered = _merge(got)
        need_bytes = _measure(need)
        pools.append(
            PoolCoverage(
                covered=_measure(covered),
                need=need_bytes,
                slot=int(slot),
                missing=need_bytes - _overlap(need, covered),
            )
        )
    ok = stray == 0 and all(p.missing == 0 for p in pools) and any(p.need > 0 for p in pools)
    return ok, pools, stray
