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
"""Host slots: the service's allocators of host-arena slots.

Host arenas are passive memory: the directory service hands out their slots when it orders a move to a host and takes
them back when the core drops a host copy. One ``ExtentAllocator`` per arena and lifecycle (a split arena), or one
``ChunkAllocator`` whose chunks the lifecycles share (a unified arena); ``Arena`` holds either.
"""

from typing import Dict, List, Optional

import numpy as np

__all__ = ["Arena", "ChunkAllocator", "ExtentAllocator"]


class ExtentAllocator:
    """Free slots of one arena's lifecycle space as sorted, disjoint [start, end) extents. Hands out slots in
    descending order inside each extent (KVCM v2 hands out GPU slots descending, so runs merge on both sides)."""

    def __init__(self, num_slots: int):
        self.num_slots = int(num_slots)
        self.starts: List[int] = [0] if num_slots else []
        self.ends: List[int] = [int(num_slots)] if num_slots else []
        self.free = int(num_slots)

    def alloc(self, n: int) -> Optional[np.ndarray]:
        n = int(n)
        if n <= 0:
            return np.empty(0, np.int64)
        if n > self.free:
            return None
        out = []
        # best fit first: the smallest extent that holds n, else take from the largest ones
        best = -1
        for i in range(len(self.starts)):
            size = self.ends[i] - self.starts[i]
            if size >= n and (best < 0 or size < self.ends[best] - self.starts[best]):
                best = i
        order = [best] if best >= 0 else sorted(range(len(self.starts)),
                                                 key=lambda i: self.ends[i] - self.starts[i], reverse=True)
        need = n
        taken = []
        for i in order:
            s, e = self.starts[i], self.ends[i]
            k = min(need, e - s)
            out.append(np.arange(e - 1, e - 1 - k, -1, dtype=np.int64))
            taken.append((i, k))
            need -= k
            if need == 0:
                break
        for i, k in sorted(taken, reverse=True):
            self.ends[i] -= k
            if self.ends[i] == self.starts[i]:
                del self.starts[i], self.ends[i]
        self.free -= n
        return np.concatenate(out)

    def release(self, slots) -> None:
        s = np.unique(np.asarray(slots, np.int64))
        if not s.size:
            return
        if s[0] < 0 or s[-1] >= self.num_slots:
            raise ValueError(f"slot out of range: {s[0]}..{s[-1]} of {self.num_slots}")
        # runs of consecutive slots
        brk = np.flatnonzero(np.diff(s) != 1) + 1
        for run in np.split(s, brk):
            self._insert(int(run[0]), int(run[-1]) + 1)
        self.free += int(s.size)

    def _insert(self, a: int, b: int) -> None:
        import bisect

        i = bisect.bisect_left(self.starts, a)
        if i > 0 and self.ends[i - 1] > a:
            raise ValueError(f"double free of slots [{a}, {b})")
        if i < len(self.starts) and self.starts[i] < b:
            raise ValueError(f"double free of slots [{a}, {b})")
        if i > 0 and self.ends[i - 1] == a:
            if i < len(self.starts) and self.starts[i] == b:
                self.ends[i - 1] = self.ends[i]
                del self.starts[i], self.ends[i]
            else:
                self.ends[i - 1] = b
        elif i < len(self.starts) and self.starts[i] == b:
            self.starts[i] = a
        else:
            self.starts.insert(i, a)
            self.ends.insert(i, b)


class ChunkAllocator:
    """The slots of a unified host arena: ``n_chunks`` chunks; a chunk holds ``per_chunk[lg]`` blocks of one layer
    group at a time (group lg's slot s is in chunk s // per_chunk[lg]) and goes back to the free chunks, which every
    group shares, when its last block is released.

    Placement: whole chunks for the whole-chunk part of a request (free chunks as extents, descending, so a long run's
    slots stay consecutive and its copies merge), the rest from the group's partly used chunks (fullest first), then a
    new chunk. Free slots in partly used chunks serve only their group: ``partial_free`` (fragmentation)."""

    def __init__(self, n_chunks: int, per_chunk: Dict[int, int]):
        self.n_chunks = int(n_chunks)
        self.per = {int(lg): int(k) for lg, k in per_chunk.items()}
        self.chunks = ExtentAllocator(self.n_chunks)  # free chunks
        self.owner = np.full(self.n_chunks, -1, np.int64)
        self.used = np.zeros(self.n_chunks, np.int64)  # live blocks per chunk
        #: per group: partly used chunk -> its free slots (descending), and chunks by their number of free slots
        self.part: Dict[int, Dict[int, list]] = {lg: {} for lg in self.per}
        self.by_free: Dict[int, List[set]] = {lg: [set() for _ in range(k + 1)] for lg, k in self.per.items()}
        self.partial_free = {lg: 0 for lg in self.per}
        self.views = {lg: _GroupSlots(self, lg) for lg in self.per}

    def free(self, lg: int) -> int:
        return self.chunks.free * self.per[lg] + self.partial_free[lg]

    def _set_part(self, lg, c, free_slots):
        old = self.part[lg].get(c)
        if old is not None:
            self.by_free[lg][len(old)].discard(c)
            self.partial_free[lg] -= len(old)
        if free_slots:
            self.part[lg][c] = free_slots
            self.by_free[lg][len(free_slots)].add(c)
            self.partial_free[lg] += len(free_slots)
        else:
            self.part[lg].pop(c, None)

    def alloc(self, lg: int, n: int) -> Optional[np.ndarray]:
        n, per = int(n), self.per[lg]
        if n <= 0:
            return np.empty(0, np.int64)
        if n > self.free(lg):
            return None
        out = []
        whole = min(n // per, self.chunks.free)
        if whole:
            for c in self.chunks.alloc(whole).tolist():
                self.owner[c], self.used[c] = lg, per
                out.append(np.arange(c * per + per - 1, c * per - 1, -1, dtype=np.int64))
        left = n - whole * per
        while left:
            k = next((k for k in range(1, per) if self.by_free[lg][k]), 0)
            if k:
                c = min(self.by_free[lg][k])  # (the lowest of the fullest: deterministic)
                fs = self.part[lg][c]
                take, rest = fs[:left], fs[left:]
            else:
                (c,) = self.chunks.alloc(1).tolist()
                self.owner[c], self.used[c] = lg, 0
                fs = list(range(c * per + per - 1, c * per - 1, -1))
                take, rest = fs[:left], fs[left:]
            self._set_part(lg, c, rest)
            self.used[c] += len(take)
            out.append(np.asarray(take, np.int64))
            left -= len(take)
        return np.concatenate(out)

    def release(self, lg: int, slots) -> None:
        """Vectorized over chunks (a long run releases whole chunks: one array pass, no per-chunk Python; a
        per-chunk loop cost 2.5 ms per claim in the service); only partly used chunks go one by one."""
        per = self.per[lg]
        s = np.sort(np.asarray(slots, np.int64))
        if not s.size:
            return
        if s[0] < 0 or s[-1] >= self.n_chunks * per:
            raise ValueError(f"slot out of range: {s[0]}..{s[-1]} of {self.n_chunks * per}")
        ch = s // per
        cs, first, cnt = np.unique(ch, return_index=True, return_counts=True)
        bad = (self.owner[cs] != lg) | (cnt > self.used[cs])
        if (np.diff(s) == 0).any() or bad.any():
            c = int(cs[np.argmax(bad)]) if bad.any() else int(ch[np.flatnonzero(np.diff(s) == 0)[0]])
            raise ValueError(f"double free of chunk {c} slots {s[ch == c][:4].tolist()} "
                             f"(owner {self.owner[c]}, group {lg})")
        whole = (cnt == per) & (self.used[cs] == per)  # every block of a full chunk: no partial state to update
        rest = []
        for i in np.flatnonzero(~whole).tolist():  # checked before anything changes
            c = int(cs[i])
            mine = s[first[i]: first[i] + cnt[i]][::-1].tolist()
            fs = self.part[lg].get(c, [])
            if set(mine) & set(fs):
                raise ValueError(f"double free of chunk {c} slots {mine[:4]} (owner {self.owner[c]}, group {lg})")
            rest.append((c, mine, fs))
        if whole.any():
            w = cs[whole]
            self.used[w] = 0
            self.owner[w] = -1
            self.chunks.release(w)
        for c, mine, fs in rest:
            self.used[c] -= len(mine)
            if self.used[c] == 0:
                self._set_part(lg, c, [])
                self.owner[c] = -1
                self.chunks.release([c])
            else:
                self._set_part(lg, c, sorted(fs + mine, reverse=True))

    def stats(self, page_bytes: Dict[int, int]) -> dict:
        """Fragmentation: per group, the free bytes in its partly used chunks and how many such chunks there are."""
        return {lg: (self.partial_free[lg] * int(page_bytes[lg]), len(self.part[lg])) for lg in self.per}


class _GroupSlots:
    """One group's view of a ChunkAllocator, shaped like an ExtentAllocator (alloc / release / free / num_slots)."""

    def __init__(self, ca: ChunkAllocator, lg: int):
        self.ca, self.lg = ca, lg
        self.num_slots = ca.n_chunks * ca.per[lg]

    @property
    def free(self) -> int:
        return self.ca.free(self.lg)

    def alloc(self, n: int) -> Optional[np.ndarray]:
        return self.ca.alloc(self.lg, n)

    def release(self, slots) -> None:
        self.ca.release(self.lg, slots)


class Arena:
    __slots__ = ("idx", "owner", "node", "size", "blob", "num_slots", "alloc", "base", "chunks", "unified", "regions", "mirror")

    def __init__(self, idx, owner, node, size, blob, num_slots, base=0, unified=None, page_bytes=None):
        self.idx, self.owner, self.node, self.size, self.blob = idx, owner, node, int(size), blob
        self.base = int(base or 0)
        self.mirror = False
        self.regions = None  # an arena addressed by KV buffer: {key: [address, bytes per page, slots]} (else None)
        self.reset(num_slots, unified, page_bytes)

    def reset(self, num_slots, unified=None, page_bytes=None):
        """Slots all free: per group (a split arena), or one ChunkAllocator (``unified``: {"chunk": bytes})."""
        self.num_slots = {int(k): int(v) for k, v in num_slots.items()}
        self.chunks = None
        self.unified = dict(unified) if unified else None
        if unified:
            c = int(unified["chunk"])
            per = {lg: c // int(page_bytes[lg]) for lg in self.num_slots}
            n = min(self.num_slots[lg] // per[lg] for lg in per)
            self.chunks = ChunkAllocator(n, per)
            self.alloc = self.chunks.views
        else:
            self.alloc = {lg: ExtentAllocator(n) for lg, n in self.num_slots.items()}

    def cap_bytes(self, page_bytes) -> int:
        """Bytes of a unified arena's chunks."""
        lg = next(iter(self.chunks.per))
        return self.chunks.n_chunks * self.chunks.per[lg] * int(page_bytes[lg])
