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
"""A fake attention-TP instance (TEP / TP gen): N member ranks that each hold a head slice of every KV block.

What it models, on top of ``fake_kvcm.FakeKvcm`` (one per member):
- **Head slices.** A block's logical page (``TOTAL_WORDS`` words per pool slot) is split evenly: member m holds words
  ``[m * w, (m + 1) * w)``, ``w = TOTAL_WORDS / members``, and its page bytes are ``PAGE_BYTES / members``. Gathering
  the members' pages in member order gives the logical page back. A whole-head rank of the same deployment (a DEP ctx)
  is a ``FakeKvcm`` with ``words=TOTAL_WORDS``.
- **KVCM v2's slot choice.** ``SlotAllocator::takeFreeSlot`` (storage/core.cpp) hands out a recycled slot whose
  previous user's work is done first, else a never-used id, else the oldest recycled slot. Whether a slot is done
  depends on the member GPU's timing, modelled as a per-member random lag in ticks. The members run the same sequence
  of allocations and releases (the engine schedules on every rank from the same inputs), so their free counts agree;
  with the default rule their slot ids drift apart and never come back. ``deterministic=True`` is the rule behind
  ``TLLM_KV_CACHE_MANAGER_V2_DETERMINISTIC_SLOTS=1``: never-used ids first, then the recycled queue in order; the ids
  then stay equal on every member.
- **The lockstep invariant.** A member's free counts and operation log may change only at a lockstep point (the
  engine's own per-iteration calls, the lockstep channel): ``Instance.step()`` marks one. Every allocation or release
  is logged by its kind and layer group (never by slot id) with the step it happened in; one outside a step is a
  violation (``Instance.violations``). Equal logs = the members ran the same sequence at the same points.

``Instance`` drives the members together: each logical cache has one ``Cache`` per member (their slot lists may
differ), every engine call is applied to every member in member order inside a step, ``tick`` moves the GPUs on.
"""

import collections
import contextlib
import hashlib
import itertools
from typing import Dict, List, Optional

import numpy as np

from fake_kvcm import FA, PAGE_BYTES, POOLS, WIN, FakeKvcm, Page, World, pattern

TOTAL_WORDS = 8  # words per pool slot of a whole block (up to 8 members: one word each)


def logical_pattern(tokens, block: int, lg: int, pool: int, members: int = 1) -> np.ndarray:
    """The whole block's page (every head) of layer group lg, pool `pool` (``members`` kept for the call sites:
    the logical page does not depend on how it is split)."""
    return pattern(tokens, block, lg, pool, TOTAL_WORDS)


def fragment(tokens, block: int, lg: int, pool: int, member: int, members: int) -> np.ndarray:
    """Member `member`'s slice of the logical page (its heads)."""
    w = TOTAL_WORDS // members
    return logical_pattern(tokens, block, lg, pool)[member * w:(member + 1) * w]


class ReadinessSlots:
    """One layer group's free slots under KVCM v2's choice rule (see the module doc)."""

    def __init__(self, n: int, deterministic: bool, lag):
        self.n = int(n)
        self.active = 0  # never-used ids handed out so far
        self.recycled = collections.deque()  # [slot, ready_at]
        self.det = bool(deterministic)
        self.lag = lag  # () -> ticks until a released slot is ready on this member

    def __len__(self) -> int:
        return len(self.recycled) + self.n - self.active

    def take(self, now: int) -> int:
        if not self.det and self.recycled and self.recycled[0][1] <= now:
            return self.recycled.popleft()[0]
        if self.active < self.n:
            self.active += 1
            return self.active - 1
        if not self.recycled:
            raise MemoryError("no free slot")
        return self.recycled.popleft()[0]

    def give(self, slot: int, now: int) -> None:
        self.recycled.append([int(slot), now + self.lag()])


class _FreeView:
    """``FakeKvcm.free[lg]`` as the base class reads it (its length)."""

    def __init__(self, slots: ReadinessSlots):
        self.slots = slots

    def __len__(self):
        return len(self.slots)


class MemberKvcm(FakeKvcm):
    """One member rank's manager: head-slice pages, KVCM v2's slot choice, a step-tagged operation log."""

    def __init__(self, world: World, name: str, num_slots: Dict[int, int], member: int, members: int,
                 deterministic: bool, rng: np.random.Generator, max_lag: int, instance=None):
        if TOTAL_WORDS % members:
            raise ValueError(f"{members} members do not split {TOTAL_WORDS} words")
        super().__init__(world, name, num_slots, words=TOTAL_WORDS // members)
        self.member, self.members = int(member), int(members)
        self.page_bytes = {lg: b // members for lg, b in PAGE_BYTES.items()}
        self.now = 0
        self.instance = instance

        def lag():
            return int(rng.integers(0, max_lag + 1)) if max_lag else 0

        self.slots = {lg: ReadinessSlots(n, deterministic, lag) for lg, n in num_slots.items()}
        self.free = {lg: _FreeView(s) for lg, s in self.slots.items()}
        self._log = hashlib.blake2b(digest_size=16)
        self.ops = 0

    # -------------------------------------------------------------------- slots
    def _alloc(self, lg) -> int:
        if not len(self.slots[lg]):
            victims = [p for (g, s), p in self.pages.items() if g == lg and p.holders == 0 and p.key is not None]
            if not victims:
                raise MemoryError(f"{self.name}: no page in group {lg}")
            v = min(victims, key=lambda p: p.tick)
            del self.tree[(lg, v.key)]
            del self.pages[(lg, v.slot)]
            self.slots[lg].give(v.slot, self.now)
            self.log("evict", lg)
        s = self.slots[lg].take(self.now)
        self.pages[(lg, s)] = Page(lg, s, holders=1, tick=next(self.clock))
        self.log("alloc", lg)
        return s

    def _unhold(self, lg, s):
        p = self.pages[(lg, s)]
        p.holders -= 1
        assert p.holders >= 0
        if p.holders == 0 and p.key is None:
            del self.pages[(lg, s)]
            self.slots[lg].give(s, self.now)
            self.log("free", lg)

    # -------------------------------------------------------------------- the operation log
    def log(self, *what) -> None:
        step = self.instance.step_no if self.instance is not None else 0
        if self.instance is not None and not self.instance.in_step:
            self.instance.violations.append((self.member, what))
        self._log.update(repr((step,) + what).encode())
        self.ops += 1

    @property
    def op_digest(self) -> str:
        return self._log.hexdigest()

    def free_counts(self) -> Dict[int, int]:
        return {lg: len(s) for lg, s in self.slots.items()}

    # -------------------------------------------------------------------- the member's share of the bytes
    def write_pattern(self, c, b0: int, b1: int):
        mem = self.world.mem[("gpu", self.name)]
        for j in range(b0, b1):
            for lg, lst in ((FA, c.fa), (WIN, c.win)):
                s = lst[j]
                if s < 0:
                    continue
                for p in range(POOLS[lg]):
                    mem[lg][p][s] = fragment(c.tokens, j, lg, p, self.member, self.members)


class Instance:
    """N members driven together, as the ranks of one TP instance run the same schedule."""

    def __init__(self, world: World, name: str, num_slots: Dict[int, int], members: int = 8,
                 deterministic: bool = True, seed: int = 0, max_lag: int = 2):
        self.world = world
        self.name = name
        self.step_no = 0
        self.in_step = False
        self.violations: List[tuple] = []
        self.members = [
            MemberKvcm(world, f"{name}-m{m}", num_slots, m, members, deterministic,
                       np.random.default_rng([seed, m]), max_lag, instance=self)
            for m in range(members)]
        self.caches: Dict[int, List] = {}
        self._ids = itertools.count(1)

    # -------------------------------------------------------------------- lockstep points
    @contextlib.contextmanager
    def step(self):
        """One lockstep point: what happens inside is what every member does at the same point of its iteration."""
        outer = self.in_step
        self.in_step = True
        try:
            yield
        finally:
            self.in_step = outer
            if not outer:
                self.step_no += 1

    def tick(self, n: int = 1) -> None:
        """The members' GPUs move on by n ticks."""
        for k in self.members:
            k.now += n

    # -------------------------------------------------------------------- engine calls (each one a lockstep point)
    def new_cache(self, tokens, match_tokens: Optional[int] = None) -> int:
        cid = next(self._ids)
        with self.step():
            self.caches[cid] = [k.new_cache(tokens, match_tokens) for k in self.members]
            for k in self.members:
                k.log("new", cid, len(tokens), match_tokens)
        return cid

    def grow(self, cid: int, n_blocks: int, history: Optional[int] = None) -> None:
        with self.step():
            for k, c in zip(self.members, self.caches[cid]):
                k.grow(c, n_blocks, history)
                k.log("grow", cid, n_blocks, history)

    def commit(self, cid: int, upto_tokens: int, history_to: Optional[int] = None) -> None:
        with self.step():
            for k, c in zip(self.members, self.caches[cid]):
                k.commit(c, upto_tokens, history_to)
                k.log("commit", cid, upto_tokens, history_to)

    def write(self, cid: int, b0: int, b1: int) -> None:
        for k, c in zip(self.members, self.caches[cid]):
            k.write_pattern(c, b0, b1)

    def close(self, cid: int) -> None:
        with self.step():
            for k, c in zip(self.members, self.caches.pop(cid)):
                k.close(c)
                k.log("close", cid)

    # -------------------------------------------------------------------- invariants
    def slot_tables(self, cid: int) -> List[tuple]:
        return [(tuple(c.fa), tuple(c.win)) for c in self.caches[cid]]

    def slots_equal(self) -> bool:
        return all(len(set(self.slot_tables(cid))) == 1 for cid in self.caches)

    def counts_equal(self) -> bool:
        return len({tuple(sorted(k.free_counts().items())) for k in self.members}) == 1

    def ops_equal(self) -> bool:
        return len({k.op_digest for k in self.members}) == 1

    def gathered(self, cid: int, block: int, lg: int, pool: int) -> np.ndarray:
        """The block's logical page put back together from the members' pages (member order)."""
        parts = []
        for k, c in zip(self.members, self.caches[cid]):
            s = (c.fa if lg == FA else c.win)[block]
            parts.append(self.world.mem[("gpu", k.name)][lg][pool][s])
        return np.concatenate(parts)
