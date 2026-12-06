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
"""Which committed blocks a rank keeps, and when it lets them go. No engine import: the engine passes callbacks.

- A block is **kept** by a keeper: a request cache created over the block's tokens and never used for a forward
  pass. The page manager cannot drop a page that a cache holds.
- A block is **let go** by closing the keeper. Only then can the page manager reuse its slot.

Every request leaves a keeper behind when it ends. A keeper has to go when the free share of the GPU falls below a
low mark (the oldest first, until a high mark is reached), or when the master says its chain lives on another rank.
The low mark is not a constant: the engine reports how many free slots an admission needed and did not find
(`need`), and for a while the rank keeps at least that much free. The engine admits a request only if the whole
completion of every admitted request fits in free slots, which can be far more than a fixed mark.

- On its own (`managed` false) the rank closes such a keeper at once.
- With a master (`managed` true) the rank never closes a keeper by itself. It **asks** (`request_leave`), naming the
  blocks that closing would free: the ones only this keeper holds. The master moves to host memory what has its
  home on this GPU, forgets what it cannot place, and answers with a let-go for exactly that ask. The rank closes
  the keeper only if closing still frees no block outside the ones it named; if a keeper that shared blocks with it
  has closed in between, it asks again. So a block whose home is this GPU is never freed.

The rank remembers the GPU slot of every block it holds, from the moment the block was committed: a keeper's own
slot table is empty, because a keeper is never resumed.

A generation rank works without the tree (`on_received`, `adopt`). It commits nothing and matches nothing: a request
receives its prompt blocks into slots of its own, the rank is told their keys, and when the request ends its own
cache, closed to new work, is the keeper. Such a keeper shares no slot with any other cache, so two chains of one
conversation on the same GPU are two copies; the older one is asked to leave as soon as the newer one is there.

**Parked keepers.** A rank with spare room lends it to the pool: the master sends a park order with blocks that are
at rest in host memory, the rank allocates a keeper with fresh slots of its own (`park`), copies the blocks into
them on its load thread, reports, and tells this class when the copy has ended (`park_done`).

- A parked keeper owns its slots, like a generation rank's keeper. Its keys are not this rank's keys: they are not
  counted in `mirror`, so the rank's tree never claims them, and closing the keeper reports nothing as gone. A
  request of this rank that wants such a block takes it through the master like a block on another GPU.
- From `park` until `park_done` the keeper is busy: bytes are being written into its slots, so it is neither asked
  to leave nor closed.
- Below the low mark parked keepers are asked to leave first, all that are needed, then the rank's own kept chains.
  The master answers such an ask with a let-go and no push.
- The master can tell the rank to drop a keeper (`apply_drop`): the rank then asks to let it go.

**Room.** `room` says how many slots the GPU has, how many are free, and how many of the free ones the rank lends
("spare"): what has stayed free of the rank's own use for the whole spare window, minus what the high mark and
admissions need free, minus what parked keepers hold already. A rank whose role does not lend reports no spare.
Slots that admitted requests have reserved and not allocated yet (`reserved`) are the rank's own use, although they
still read as free: the engine admits a request against the free slots and allocates its pages later, and a park
order takes slots at once.

Everything here runs on the executor thread.
"""

import math
import time
from collections import OrderedDict, deque

from kv_pool import keys as pool_keys

# For how long a reported need keeps the low mark up: it halves every this many seconds.
NEED_HALF_LIFE_S = 10.0

# Keeper ids live far above request ids.
KEEPER_ID_BASE = 1 << 62

# The room report goes to the master when the spare room changed by this share of the GPU or the lent room changed
# at all, and at the latest after ROOM_EVERY_S; two reports are at least ROOM_GAP_S apart.
ROOM_STEP = 0.01
ROOM_EVERY_S = 1.0
ROOM_GAP_S = 0.1


def lends(gpu_room: str, role) -> bool:
    """Whether a rank of this role lends spare room under the setting `TRTLLM_KV_POOL_GPU_ROOM`.

    `role` is 'context' or 'generation'; the setting is 'ctx', 'all' or 'none'.
    """
    gpu_room = (gpu_room or "ctx").strip().lower()
    if gpu_room not in ("ctx", "all", "none"):
        raise ValueError(f"TRTLLM_KV_POOL_GPU_ROOM is '{gpu_room}'; it has to be ctx, all or none")
    return gpu_room == "all" or (gpu_room == "ctx" and role == "context")


class _Keeper:
    __slots__ = ("kid", "cache", "keys", "born", "ask", "asked", "slots", "park", "busy", "drop")

    def __init__(self, kid, cache, keys, born, slots=None):
        self.kid, self.cache, self.keys, self.born = kid, cache, keys, born
        self.ask = 0  # number of the rank's last ask for this keeper; 0: not asked
        self.asked = frozenset()  # the blocks named in that ask
        # Slot per key when the keeper holds slots of its own (a generation rank's keeper); None when it holds
        # pages of the rank's tree, whose slots are in the rank's table.
        self.slots = slots
        self.park = 0  # the park order that made this keeper; 0: not a parked keeper
        self.busy = False  # parked keeper: the copy into its slots has not ended
        self.drop = False  # parked keeper: told to drop while busy


class KeptBlocks:
    def __init__(
        self,
        tokens_per_block,
        lookahead,
        free_share,
        destroy,
        low=0.10,
        high=0.20,
        total_slots=None,
        request_leave=None,
        lend=False,
        spare_window=30.0,
        reserved=None,
    ):
        """`free_share()` is the share of the GPU's slots a new allocation can take.

        `destroy(kid, cache)` closes a keeper's cache. With a master: `total_slots()` is the number of slots of the GPU,
        and `request_leave(end_key, kid, ask, keys, slots)` asks the master to let a keeper go. `lend`: this rank lends
        room that stayed free for `spare_window` seconds to the pool. `reserved()`: free slots that admitted requests
        will still allocate; they are not lent.
        """
        self.tokens_per_block = int(tokens_per_block)
        self.lookahead = int(lookahead)
        self._free_share = free_share
        self._destroy = destroy
        self._total_slots = total_slots
        self._request_leave = request_leave
        self._reserved = reserved
        self.managed = False
        self.low, self.high = float(low), float(high)
        self._need_share = 0.0  # share of the GPU an admission needed free, as last reported
        self._need_at = 0.0
        self._need_live = (
            0.0  # largest need reported since the last poll: that poll takes it in full
        )
        self.need_max = 0.0  # largest need reported since the statistics were last read
        self.keepers = OrderedDict()  # keeper id -> _Keeper, oldest first
        self.by_last_key = {}  # last key of a kept chain -> keeper id
        self.mirror = {}  # key -> how many holders (keepers, and requests that committed it) this rank has
        self.slots = {}  # key -> GPU slot, for every key in `mirror` whose slot was reported at commit
        self.leaving = {}  # keeper id the rank asked to close -> (keys named, their slots)
        self.leaving_blocks = 0
        self.next_id = KEEPER_ID_BASE
        self.next_ask = 1
        self.iteration = 0
        self.counts = dict(
            kept=0,
            let_go=0,
            superseded=0,
            short=0,
            low_mark_hits=0,
            ordered=0,
            asked=0,
            asked_again=0,
            hinted=0,
            needs=0,
            parked=0,
            park_refused=0,
            park_failed=0,
            park_closed=0,
            drops=0,
        )
        self._gone = []  # keys this rank stopped holding, not yet reported
        self.lend = bool(lend) and total_slots is not None
        self.spare_window = float(spare_window)
        self.parked = {}  # keeper id -> _Keeper: the parked keepers, oldest first
        self.lent = 0  # slots that parked keepers hold
        self.spare = 0  # as last computed by `room`
        # Free slots plus lent slots, sampled once per poll: (time, slots), time and slots rising. The first entry
        # is the lowest sample of the last `spare_window` seconds.
        self._room = deque()
        self._room_since = None  # time of the first sample
        self._room_iter = -1  # the poll in which the last sample was taken
        self._room_free = 0
        self._room_sent = None  # (time, spare, lent) of the last report

    # ------------------------------------------------------------------ keys
    def _seed(self, request):
        return pool_keys.seed(request.cache_salt, self.lookahead)

    def chain(self, request, tokens):
        """Keys of the full blocks of the request's prompt. Cached on the request."""
        got = getattr(request, "py_kv_pool_keys", None)
        if got is None:
            got = pool_keys.chain(
                tokens, self.tokens_per_block, self.lookahead, self._seed(request)
            )
            request.py_kv_pool_keys = got
        return got

    def num_keyed_tokens(self, prompt_len: int) -> int:
        """Tokens of a prompt that are in blocks with a key. Nothing after them is ever committed."""
        return (
            max(0, prompt_len - self.lookahead) // self.tokens_per_block
        ) * self.tokens_per_block

    def reuse_limit(self, request, tokens) -> int:
        """Tokens of the prompt that this rank may claim from its tree: the leading blocks whose keys it holds.

        The key covers the look-ahead token, which the tree does not check.
        """
        n = 0
        mirror = self.mirror
        for k in self.chain(request, tokens):
            if k not in mirror:
                break
            n += 1
        return n * self.tokens_per_block

    def _hold(self, ks):
        m = self.mirror
        for k in ks:
            m[k] = m.get(k, 0) + 1

    def _unhold(self, ks):
        m = self.mirror
        for k in ks:
            c = m.get(k, 0) - 1
            if c > 0:
                m[k] = c
            else:
                m.pop(k, None)
                self.slots.pop(k, None)
                self._gone.append(k)

    # --------------------------------------------------------- request events
    def on_commit(self, request, tokens, num_committed_tokens: int, slots=None):
        """The request committed blocks up to here: they are in this rank's tree and other requests may match them.

        `slots` is the request's slot per block, read while the request is active. Returns (done, upto): the blocks
        [done, upto) are new to this request.
        """
        ks = self.chain(request, tokens)
        upto = min(num_committed_tokens // self.tokens_per_block, len(ks))
        done = getattr(request, "py_kv_pool_committed", 0)
        if upto > done:
            self._hold(ks[done:upto])
            if slots is not None:
                table = self.slots
                for j in range(done, upto):
                    slot = int(slots[j])
                    if slot >= 0:
                        table[ks[j]] = slot
            request.py_kv_pool_committed = upto
        return done, upto

    def on_release(self, request, num_committed_tokens, tokens, create_keeper):
        """Before the request's cache is closed: leave a keeper over what it committed.

        `create_keeper(keeper_id, tokens)` returns a request cache over these tokens, or None. Returns the keys the
        new keeper holds; its id is `by_last_key[keys[-1]]`.
        """
        ks = self.chain(request, tokens)
        n = min(int(num_committed_tokens) // self.tokens_per_block, len(ks))
        mine = getattr(request, "py_kv_pool_committed", 0)
        kept = []
        # A request that committed nothing itself only matched blocks that were already on this GPU: a kept chain,
        # which its own keeper keeps, or blocks nobody keeps any more. It leaves no keeper, so a request that
        # gives up before it ran (not admitted, not resumed) holds nothing afterwards.
        if n > 0 and mine > 0:
            kid = self.next_id
            self.next_id += 1
            cache = create_keeper(kid, tokens[: n * self.tokens_per_block])
            if cache is not None:
                held = int(cache.num_committed_tokens) // self.tokens_per_block
                if held < n:
                    self.counts["short"] += 1
                kept = ks[:held]
                if held > 0:
                    self._hold(kept)
                    # an older keeper of the same conversation is covered by this one
                    for k in kept:
                        old = self.by_last_key.pop(k, None)
                        if old is not None and old in self.keepers:
                            self._close(old)
                            self.counts["superseded"] += 1
                    self.keepers[kid] = _Keeper(kid, cache, kept, self.iteration)
                    self.by_last_key[kept[-1]] = kid
                    self.counts["kept"] += 1
                else:
                    self._destroy(kid, cache)
        if mine:
            self._unhold(ks[:mine])
            request.py_kv_pool_committed = 0
        return kept

    def on_received(self, request, ks, slots) -> None:
        """Generation rank: the request received these blocks, in chain order, into slots of its own."""
        self._hold(ks)
        request.py_kv_pool_keys = ks
        request.py_kv_pool_committed = len(ks)
        request.py_kv_pool_slots = slots
        request.py_kv_pool_keyset = keyset = frozenset(ks)
        # A chain of this conversation that is kept here is a second copy now: it leaves. A rank keeps a few dozen
        # chains, so their last keys are looked up in the new chain, not the other way round.
        for end, old in list(self.by_last_key.items()):
            if end not in keyset:
                continue
            keeper = self.keepers.get(old)
            if keeper is None:
                continue
            if not self.managed:
                self._close(old)
                self.counts["superseded"] += 1
            elif not keeper.ask:
                self._ask(keeper)

    def adopt(self, request, cache):
        """Generation rank, before the request's cache would be closed.

        That cache becomes the keeper of the blocks the request received. Returns the kept keys and the keeper id, or
        ([], None) if the request has none.
        """
        ks = getattr(request, "py_kv_pool_keys", None)
        mine = getattr(request, "py_kv_pool_committed", 0)
        slots = getattr(request, "py_kv_pool_slots", None)
        if not ks or not mine or slots is None:
            return [], None
        kept = ks if mine == len(ks) else ks[:mine]
        kid = self.next_id
        self.next_id += 1
        keyset = getattr(request, "py_kv_pool_keyset", None) or frozenset(kept)
        for end, old in list(self.by_last_key.items()):
            if end not in keyset:
                continue
            del self.by_last_key[end]
            keeper = self.keepers.get(old)
            if keeper is None:
                continue
            if not self.managed:
                self._close(old)
                self.counts["superseded"] += 1
            elif not keeper.ask:
                self._ask(keeper)
        self.keepers[kid] = _Keeper(kid, cache, kept, self.iteration, slots=slots)
        self.by_last_key[kept[-1]] = kid
        self.counts["kept"] += 1
        # The request's hold on these keys passes to the keeper: the count of holders does not change.
        request.py_kv_pool_committed = 0
        return kept, kid

    def slots_of(self, ks):
        """GPU slot of each of these blocks, -1 where it is not known."""
        table = self.slots
        return [table.get(k, -1) for k in ks]

    # ------------------------------------------------------------- let go
    def _close(self, kid):
        k = self.keepers.pop(kid)
        if self.by_last_key.get(k.keys[-1]) == kid:
            del self.by_last_key[k.keys[-1]]
        if k.ask:
            self.leaving_blocks -= len(k.asked)
            self.leaving.pop(kid, None)
        if k.park:
            # its keys were never this rank's keys: nothing to report as gone
            del self.parked[kid]
            self.lent -= len(k.slots)
            self.counts["park_closed"] += 1
        else:
            self._unhold(k.keys)
        self._destroy(kid, k.cache)
        self.counts["let_go"] += 1

    def _tail(self, k):
        """The blocks that closing this keeper would free.

        The end of its chain that nobody else here holds, or the whole chain if the keeper holds slots of its own.
        """
        if k.slots is not None:
            return k.keys
        n = 0
        mirror = self.mirror
        for key in reversed(k.keys):
            if mirror.get(key, 0) != 1:
                break
            n += 1
        return k.keys[len(k.keys) - n :]

    def _ask(self, k) -> None:
        """Ask the master to let this keeper go, naming the blocks that closing it would free."""
        keys = self._tail(k)
        slots = self.slots_of(keys) if k.slots is None else [int(s) for s in k.slots]
        if k.ask:
            self.leaving_blocks -= len(k.asked)
            self.counts["asked_again"] += 1
        k.ask = self.next_ask
        self.next_ask += 1
        k.asked = frozenset(keys)
        self.leaving_blocks += len(keys)
        self.leaving[k.kid] = (keys, slots)
        self.counts["asked"] += 1
        self._request_leave(k.keys[-1], k.kid, k.ask, keys, slots)

    def need(self, slots, total=None, now=None) -> None:
        """The engine needed this many free slots for an admission and did not find them."""
        total = max(1, int(total if total is not None else self._total_slots()))
        share = min(1.0, float(slots) / total)
        now = time.monotonic() if now is None else now
        if share >= self._need_share_now(now):
            self._need_share, self._need_at = share, now
        self._need_live = max(self._need_live, share)
        self.need_max = max(self.need_max, share)
        self.counts["needs"] += 1

    def _need_share_now(self, now):
        return (
            self._need_share * 0.5 ** ((now - self._need_at) / NEED_HALF_LIFE_S)
            if self._need_share
            else 0.0
        )

    def _marks(self, now=None, live=0.0):
        """(low, high) as shares of the GPU, raised by what admissions needed lately.

        `live` is a need reported since the last poll. It counts in full: a faded need can fall below the free slots
        when the admission is only a few slots short, and then nothing would be let go for a request that still waits.
        """
        need = max(live, self._need_share_now(time.monotonic() if now is None else now))
        if need <= self.low:
            return self.low, self.high
        return need, min(1.0, need + (self.high - self.low))

    def poll(self, now=None) -> None:
        """Once per executor iteration.

        Keep free slots above the low mark by letting keepers go, parked ones first, then the oldest.
        """
        self.iteration += 1
        live, self._need_live = self._need_live, 0.0
        if not self.keepers and not self.lend:
            return
        free = self._free_share()
        if self.lend:
            self._sample(free, time.monotonic() if now is None else now)
        if not self.keepers:
            return
        low, high = self._marks(now, live)
        if not self.managed:
            if free >= low:
                return
            self.counts["low_mark_hits"] += 1
            # without a master nobody can read a parked block: all of them go, then the oldest chains
            for kid in list(self.parked) + list(self.keepers):
                k = self.keepers.get(kid)
                if k is None or k.busy:
                    continue
                if not k.park and self._free_share() >= high:
                    break
                self._close(kid)
            return
        total = max(1, int(self._total_slots()))
        if free + self.leaving_blocks / total >= low:
            return
        self.counts["low_mark_hits"] += 1
        for k in list(self.parked.values()) + list(self.keepers.values()):
            if free + self.leaving_blocks / total >= high:
                break
            if not k.ask and not k.busy:
                self._ask(k)

    def apply_hint(self, end_key, kid=None) -> None:
        """The master says this chain lives on another rank.

        On its own the rank closes the keeper; with a master that moves blocks it asks, because some of the keeper's
        blocks may still have their home here.
        """
        cur = self.by_last_key.get(end_key) if kid is None else kid
        if cur is None or cur not in self.keepers:
            return
        self.counts["hinted"] += 1
        if not self.managed:
            self._close(cur)
            self.counts["ordered"] += 1
        elif not self.keepers[cur].ask:
            self._ask(self.keepers[cur])

    def apply_let_go(self, end_key, kid, ask) -> bool:
        """The master's answer to ask number `ask` for keeper `kid`: what was named has been dealt with.

        Closes the keeper if closing frees only named blocks; asks again if it would free more. True if the keeper was
        closed.
        """
        cur = kid
        if cur not in self.keepers:
            return False
        k = self.keepers[cur]
        if k.ask != ask:
            return False  # an answer to an older ask; the answer to the last one is still to come
        if not set(self._tail(k)) <= k.asked:
            self._ask(k)
            return False
        self._close(cur)
        self.counts["ordered"] += 1
        return True

    # ------------------------------------------------------------ parked keepers
    def park(self, pid, keys, alloc, now=None):
        """A park order of the master: make a keeper with one fresh slot per key.

        `alloc(keeper_id, n)` returns (cache, slots) for a cache that holds n new slots of this GPU, or None. Returns
        the keeper id, or None if the rank refuses: it does not lend, the slots would take the GPU below its high mark,
        or `alloc` failed.

        The keeper is busy until `park_done`: the caller copies the blocks into `slots` on its load thread.
        """
        n = len(keys)
        total = max(1, int(self._total_slots())) if self._total_slots is not None else 0
        if (
            not self.lend
            or not n
            or (self._free_share() - self._marks(now)[1]) * total - self._reserved_slots() < n
        ):
            self.counts["park_refused"] += 1
            return None
        kid = self.next_id
        self.next_id += 1
        got = alloc(kid, n)
        if got is None:
            self.counts["park_refused"] += 1
            return None
        cache, slots = got
        # Any of the keeper's slots can take any of the blocks. The master names the host slots of a source going
        # up, so the keeper's slots go up as well: blocks that are neighbours on both sides move as one range.
        k = _Keeper(kid, cache, list(keys), self.iteration, slots=sorted(int(x) for x in slots))
        k.park, k.busy = pid, True
        self.keepers[kid] = k
        self.parked[kid] = k
        self.lent += n
        self.counts["parked"] += 1
        return kid

    def park_done(self, kid, ok) -> bool:
        """The copy into parked keeper `kid` has ended, and the master was told.

        A keeper whose copy failed is closed here: the master holds nothing in it. True if the keeper stays.
        """
        k = self.keepers.get(kid)
        if k is None or not k.park:
            return False
        k.busy = False
        if not ok:
            self.counts["park_failed"] += 1
            self._close(kid)
            return False
        if k.drop and not k.ask:
            if self.managed:
                self._ask(k)
            else:
                self._close(kid)
                return False
        return True

    def apply_drop(self, kid) -> None:
        """The master says keeper `kid` holds nothing the pool wants any more: ask to let it go."""
        k = self.keepers.get(kid)
        if k is None:
            return
        self.counts["drops"] += 1
        if k.busy:
            k.drop = True
        elif not self.managed:
            self._close(kid)
        elif not k.ask:
            self._ask(k)

    def parked_slots(self, kid):
        """GPU slots of parked keeper `kid`, one per key of its park order; None if there is no such keeper."""
        k = self.parked.get(kid)
        return None if k is None else k.slots

    # ------------------------------------------------------------------ room
    def _reserved_slots(self) -> int:
        return max(0, int(self._reserved())) if self._reserved is not None else 0

    def _sample(self, free_share, now) -> None:
        """Note how many slots are free of this rank's own use right now.

        The free ones that no admitted request has reserved, and the lent ones.
        """
        total = max(1, int(self._total_slots()))
        free = int(free_share * total)
        self._room_free, self._room_iter = free, self.iteration
        own = max(0, free - self._reserved_slots()) + self.lent
        q = self._room
        if self._room_since is None:
            self._room_since = now
        # An older sample that is not lower than this one can never be the lowest of a window again.
        while q and q[-1][1] >= own:
            q.pop()
        q.append((now, own))
        start = now - self.spare_window
        while q[0][0] < start:
            q.popleft()

    def room(self, now=None):
        """(slots of the GPU, free slots now, spare slots this rank lends to the pool).

        Spare is what stayed free of the rank's own use (and of the reservations of admitted requests) for the
        whole spare window, minus the slots the high mark and the admissions' need keep free, minus the slots
        parked keepers hold; 0 if this rank does not lend.
        """
        now = time.monotonic() if now is None else now
        total = max(1, int(self._total_slots()))
        if self._room_iter != self.iteration:
            if self.lend:
                self._sample(self._free_share(), now)
            else:
                self._room_free = int(self._free_share() * total)
        spare = 0
        if self.lend and self._room and now - self._room_since >= self.spare_window:
            keep_free = math.ceil(self._marks(now)[1] * total)
            spare = max(0, self._room[0][1] - keep_free - self.lent)
        self.spare = spare
        return total, self._room_free, spare

    def room_report(self, now=None):
        """(total, free, spare, lent) when the master should hear of this rank's room, else None.

        At the latest every ROOM_EVERY_S, and sooner when the spare or lent room changed noticeably.
        """
        now = time.monotonic() if now is None else now
        total, free, spare = self.room(now)
        sent = self._room_sent
        if sent is not None:
            age = now - sent[0]
            step = max(1.0, ROOM_STEP * total)
            changed = (
                abs(spare - sent[1]) >= step
                or self.lent != sent[2]
                or (spare == 0) != (sent[1] == 0)
            )
            if age < ROOM_GAP_S or (age < ROOM_EVERY_S and not changed):
                return None
        self._room_sent = (now, spare, self.lent)
        return total, free, spare, self.lent

    def push_slots(self, end_key, kid, ask):
        """GPU slots of the blocks named in ask number `ask` of keeper `kid`, for a push order.

        None if that ask is no longer the keeper's last one, or the keeper is gone: then the order is void.
        """
        got = self.leaving.get(kid)
        k = self.keepers.get(kid)
        if got is None or k is None or k.ask != ask:
            return None
        return got[1]

    def take_gone(self):
        """Keys this rank stopped holding since the last call."""
        out, self._gone = self._gone, []
        return out

    def close_all(self) -> None:
        while self.keepers:
            self._close(next(iter(self.keepers)))

    def summary(self) -> dict:
        need_max, self.need_max = self.need_max, 0.0
        return dict(
            self.counts,
            keepers=len(self.keepers),
            keys=len(self.mirror),
            leaving=len(self.leaving),
            free_share=round(self._free_share(), 4),
            low_now=round(self._marks()[0], 4),
            need_max=round(need_max, 4),
            parked_keepers=len(self.parked),
            lent=self.lent,
            spare=self.spare,
        )
