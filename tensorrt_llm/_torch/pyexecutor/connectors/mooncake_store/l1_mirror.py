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
"""The rank's full-attention KV cache LRU as Python can see it (L1/L2 exclusivity, l1_exclusive.py).

KVCacheManagerV2 (KVCM) keeps its eviction order private (evictionController.h): per pool group, priority-sorted LRU
lists of committed pages that nobody holds. This module rebuilds the part the pre-saver needs from three signals:

* KVCM's native streaming event sink on one full-attention life cycle (`StreamingEventSink`): a block is *stored* when
  its page is committed to the radix tree, *removed* when the block leaves the tree (`NodeBase::detachNext`). Dropping a
  full-attention page removes its block and every descendant (`Block::clearStaleBlocksAfterPageUnlink` ->
  `removeSubtree`), and the sink reports each of them, leaves first.
* Holds, from the connector's scheduler: a running request holds blocks [0, n) of its prompt; KVCM holds or locks
  those pages, which takes them out of the eviction queue.
* Releases, from the scheduler when a request ends: KVCM drops a request's last block first
  (`KvCache::_clearBlocks`), and a page whose last holder goes is pushed at the most-recent end
  (`PageHolder::~PageHolder` -> `LRUEvictionPolicy::push`), so a released chain lands with block 0 most recent and its
  deepest block least recent.

Priorities: every full-attention page has the same priority, 35 (`kPriorityDefault`, common.h; and 35 for every
full-attention page under the sliding-window endpoint callback, kv_cache_manager_v2.py `_swa_endpoint_priority`), so
full-attention pages leave in plain LRU order among themselves and one recency order is the whole mirror.

A block's identity is the event's 64-bit wire hash (the first 8 bytes of KVCM's block key, `StreamingEventSink::
wireHash`); its store key is the connector's own chain hash (`keys.BlockHashChain`), recomputed from the event's tokens
and the parent's chain hash. Only chains rooted in the default reuse scope are tracked (no cache salt, no LoRA, no
multimodal digests): a root-level block is accepted only if KVCM's key for its tokens under the default scope is the
wire hash the event carries. Anything else is *untracked*: never pre-saved, counted when it leaves.

Resolution: a tracked block is pre-savable only once *resolved*: its page per full-attention group, and a byte
*reference* of that page taken then. The page comes from the scheduler's page table of the request that holds the block
(`hold(..., pages=)`: a request's pages are the tree's),
noted before the block's stored event and taken by it, or, for a block no hold gave a page, from a radix match while
its committer holds it (l1_exclusive.py). A committed full page never changes and never moves while its block stays in
the tree, so the slot stays right until the block's removal event; a block removed and stored again (even within one
drain) is resolved afresh.

Store copies: a hold also says which of its blocks the store held when the request looked them up (`stored=`, the
lookup's full-attention hit) and which of those an asynchronous load promoted (`promoted=`, whose store copy the
evictor removes first). The first count as in the store (trusted like a pre-saved copy, never pre-saved); the second
are not pre-saved either and are rescued last: their store copy most likely still exists,
but it may not.

Rescue: when blocks leave, `rescue` (the pre-saver's) is offered the resolved ones the store does not hold, before
their removal is counted: it copies what it can before anything reuses their pages (l1_exclusive.py), so a block
leaves without a copy only if the copy did not fit.

Bounded: a block is a node only while the tree holds its full-attention page, so nodes <= the full-attention pool's
slots; a cap (twice that by default) guards against a lost removal event.
"""

import struct
import time
from collections import OrderedDict, deque
from typing import Callable, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

from .keys import ReuseScope, _digest

__all__ = ["L1Mirror", "MirrorNode", "DEFAULT_SEED", "wire_hash"]

#: The chain seed of a request in the default reuse scope: the only chains the mirror tracks.
DEFAULT_SEED = ReuseScope().seed()

#: Why a block left the cache without a copy in the store: its page was never resolved (or its resolution was undone),
#: the byte guard refused its copy, the pre-save never reached it and no rescue was attempted, or the rescue at its
#: eviction did not fit (ring or time).
LOSS_REASONS = ("unresolved", "guard", "never_tried", "rescue_short")

#: What a block's store copy is known to be (`MirrorNode.store_copy`): none known; held by the store (its lookup found
#: it there, trusted like a pre-saved copy); or promoted by an asynchronous load (the evictor removes it first).
NO_COPY, IN_STORE, PROMOTED = 0, 1, 2

#: Pages and store copies noted for blocks not stored yet (a hold comes before the stored event of the blocks its pass
#: computes or its load fills), oldest first.
EXPECTED_CAP = 1 << 18

#: Released blocks not stored yet (a request's last chunk is often committed, and the request finished, before the
#: next drain shows the chunk): how many are remembered, and for how long, so the block knows when it was released.
RELEASED_EARLY_CAP = 1 << 16
RELEASED_EARLY_S = 30.0

#: Nodes of blocks that left are reused for blocks stored later (no new object per block: a per-block object that
#: outlives two young collections counts towards the next full collection of the whole process, whose pause grows with
#: everything the process holds), once this many iterations went by: the pre-saver's references to a node (references
#: being captured, matched paths) carry its `epoch`, which a reuse bumps.
RECYCLE_AFTER_ITERS = 8


def wire_hash(block_key: bytes) -> int:
    """The streaming event sink's 64-bit block hash: the key's first 8 bytes, big endian, two's complement."""
    return int.from_bytes(bytes(block_key[:8]), "big", signed=True)


class MirrorNode:
    """One block whose full-attention page is in the rank's KV cache."""

    __slots__ = (
        "wire",
        "parent",
        "depth",
        "tokens",
        "conn",
        "saved_at",
        "slots",
        "ref",
        "ready_iter",
        "resolve_tries",
        "last_skip",
        "released_at",
        "epoch",
        "child_count",
        "store_copy",
    )

    def __init__(self, wire: int):
        self.wire = wire
        self.parent: Optional["MirrorNode"] = None
        #: Block ordinal (0 = first block of the prompt); -1 when the chain above is unknown.
        self.depth = -1
        #: The block's token ids, int32 little endian (concatenated along a path for the slot lookup).
        self.tokens = b""
        #: Connector chain hash (the store key's block hash); None for an untracked block.
        self.conn: Optional[bytes] = None
        #: Monotonic time the block's bytes were handed to the store (None: never).
        self.saved_at: Optional[float] = None
        #: The block's page per full-attention group, resolved while its committer held it (None: not resolved).
        self.slots: Optional[Tuple[int, ...]] = None
        #: Sample bytes of those pages taken then (None: not yet captured); a pre-saved copy must carry the same bytes.
        self.ref: Optional[bytes] = None
        #: The pre-saver iteration whose start saw the block stored: its producing writes were queued before then.
        self.ready_iter = 0
        self.resolve_tries = 0
        #: Why it would be lost now (a LOSS_REASONS entry), None while nothing failed.
        self.last_skip: Optional[str] = None
        #: Monotonic time a request last released it (None: never released in this stay in the tree).
        self.released_at: Optional[float] = None
        #: Bumped each time the node object is reused for another block (RECYCLE_AFTER_ITERS).
        self.epoch = 0
        #: Tracked blocks whose `parent` this node is (a node some block still points at is never reused).
        self.child_count = 0
        #: NO_COPY, IN_STORE or PROMOTED: what the scheduler said about the store's copy of this block.
        self.store_copy = NO_COPY

    @property
    def resolved(self) -> bool:
        return self.slots is not None and self.ref is not None

    def __repr__(self) -> str:
        return (
            f"MirrorNode(wire={self.wire:#x}, depth={self.depth}, tracked={self.conn is not None}, "
            f"resolved={self.resolved})"
        )


class _Hold:
    __slots__ = ("hashes", "upto", "since")

    def __init__(self, hashes: Sequence[bytes], since: float):
        self.hashes = hashes
        self.upto = 0
        self.since = since


class L1Mirror:
    """Full-attention blocks in the rank's KV cache, in the order KVCM would evict them.

    Two recency-ordered dicts, oldest first: `cold_saved`, blocks the pre-saver handed to the store while they sat at
    the cold end and nobody touched since; `lru`, every other unheld tracked block. `cold_saved` is entirely older
    than `lru`, so KVCM's next victim is the first of `cold_saved`, or of `lru` when that is empty -- a block lost
    without a copy in the store. `pending` lists the tracked blocks still to resolve, oldest stored first.

    Not thread-safe: every call is made on the executor thread.
    """

    def __init__(
        self,
        tokens_per_block: int,
        block_bytes: int,
        *,
        root_wire: Optional[Callable[[Sequence[int]], Optional[int]]],
        cap: int,
        trust_s: float,
        clock: Callable[[], float] = time.monotonic,
    ):
        if tokens_per_block <= 0 or block_bytes <= 0 or cap <= 0:
            raise ValueError(
                f"need positive tokens_per_block, block_bytes and cap, got {tokens_per_block}, {block_bytes}, {cap}"
            )
        self.tokens_per_block = int(tokens_per_block)
        self.block_bytes = int(block_bytes)
        self.cap = int(cap)
        self.trust_s = float(trust_s)
        self._root_wire = root_wire
        self._clock = clock
        self.nodes: Dict[int, MirrorNode] = {}
        self.by_conn: Dict[bytes, MirrorNode] = {}
        self.cold_saved: "OrderedDict[int, MirrorNode]" = OrderedDict()
        self.lru: "OrderedDict[int, MirrorNode]" = OrderedDict()
        self.pending: "OrderedDict[int, MirrorNode]" = OrderedDict()
        #: Pending blocks that end a stored run (a prefill chunk), oldest stored first: one match on the path to a tip
        #: resolves every pending block above it, so resolution works tip by tip. A run hanging off a tip takes its
        #: place (the new tip's path covers the old one's).
        self.tips: "OrderedDict[int, MirrorNode]" = OrderedDict()
        #: Chain hash -> release time of blocks a request released before they were stored, oldest first.
        self.released_early: "OrderedDict[bytes, float]" = OrderedDict()
        #: Chain hash -> (pages or None, store copy) a hold noted before the block was stored, oldest first.
        self.expected: "OrderedDict[bytes, Tuple[Optional[Tuple[int, ...]], int]]" = OrderedDict()
        #: Blocks given their pages since the pre-saver last took them (it captures their references), with the epoch
        #: they had then.
        self.resolved_now: List[Tuple[MirrorNode, int]] = []
        #: The pre-saver's rescue: called with the leaving blocks it could still copy (resolved, not in the store,
        #: blocks promoted from it last) before their removal is counted; returns the wires it copied.
        self.rescue: Optional[Callable[[List[MirrorNode]], Iterable[int]]] = None
        #: Running requests' holds: chain hash -> holders, and per request the chain and how far it holds.
        self.holds: Dict[bytes, int] = {}
        self.requests: Dict[int, _Hold] = {}
        #: Blocks (tracked or not, known or not) seen leaving, net of re-stores within a drain: the eviction rate's
        #: input (cumulative).
        self.removed_total = 0
        #: Removed blocks of a drain applied in parts, until its last part (a re-store in a later part keeps them).
        self._carry: Dict[int, MirrorNode] = {}
        #: Removed blocks offered to the rescue, until they are counted: wire -> whether it copied them.
        self._offered: Dict[int, bool] = {}
        #: Nodes of blocks that left, to reuse, oldest first, and the iteration each left in (two queues: no tuple per
        #: block for the garbage collector to track).
        self._spare: Deque[MirrorNode] = deque()
        self._spare_since: Deque[int] = deque()
        self._iteration = 0
        self.counts: Dict[str, int] = dict.fromkeys(
            (
                "stored",
                "stored_untracked",
                "removed",
                "removed_presaved",
                "removed_rescued",
                "removed_in_store",
                "removed_promoted",
                "removed_untracked",
                "removed_unknown",
                "removed_held",
                "lost",
                *(f"lost_{reason}" for reason in LOSS_REASONS),
                "presaved",
                "restored",
                "overflow",
                "holds_expired",
                "trust_expired",
                "resolved",
                "resolved_from_pages",
                "page_mismatch",
                "marked_in_store",
                "marked_promoted",
                "resolve_unreachable",
                "resolve_partial",
                "resolve_unheld",
                "resolve_conflict",
                "release_mismatch",
                "guard_dropped",
                "put_failed",
            ),
            0,
        )

    # ---- sizes ----

    @property
    def tracked(self) -> int:
        """Tracked blocks: unheld (`lru` + `cold_saved`) and held."""
        return len(self.by_conn)

    @property
    def held(self) -> int:
        return len(self.by_conn) - len(self.lru) - len(self.cold_saved)

    @property
    def untracked(self) -> int:
        return len(self.nodes) - len(self.by_conn)

    @property
    def cold_saved_bytes(self) -> int:
        return len(self.cold_saved) * self.block_bytes

    # ---- KV events ----

    def apply(self, events: Iterable, iteration: int, final: bool = True) -> None:
        """Apply one drain of the event sink, in order (stored data carries `token_ids`; removed data does not).

        A block removed and stored again in the same drain (KVCM detaches and re-attaches a chain when it rebases a
        sequence, kvCache.cpp; or evicts and recommits it within one iteration) keeps its node and its history, is not
        counted as having left, and is resolved again: its page may be another one now. A drain may be applied in
        consecutive parts: every part but its last passes `final=False`, and the blocks removed so far wait for the
        last part to be counted, exactly as within one call. They are offered to the rescue in the part that removes
        them, though: their pages may be reused right after this drain point, long before the drain's last part.
        """
        removed = self._carry
        self._iteration = iteration
        fresh: List[MirrorNode] = []
        for event in events:
            token_ids = getattr(event, "token_ids", None)
            if token_ids is None:
                for wire in event.block_hashes:
                    self.removed_total += 1
                    node = self.nodes.pop(int(wire), None)
                    if node is None:
                        self.counts["removed_unknown"] += 1
                        continue
                    self._unlink(node)
                    removed[node.wire] = node
                    fresh.append(node)
            else:
                self._store_run(event, token_ids, iteration, removed)
        if fresh:
            self._offer(fresh)
        if not final:
            return
        self._carry = {}
        self._leave(list(removed.values()), iteration)
        while len(self.nodes) > self.cap:
            victim = next(iter(self.cold_saved.values()), None) or next(
                iter(self.lru.values()), None
            )
            if victim is None:
                victim = next(iter(self.nodes.values()))
            del self.nodes[victim.wire]
            self._unlink(victim)
            self._retire(victim, iteration)
            self.counts["overflow"] += 1

    def remove_now(self, wires: Iterable[int], iteration: int) -> None:
        """Apply removals of known blocks ahead of stored events that wait (the pre-saver's bounded apply): a removal
        is cheap and says which pages are about to be reused, a stored run is what costs. The caller keeps back a
        removal whose block a waiting stored event names (a re-attach must stay in order)."""
        self._iteration = iteration
        leaving = []
        for wire in wires:
            node = self.nodes.pop(int(wire), None)
            if node is None:
                continue
            self.removed_total += 1
            self._unlink(node)
            leaving.append(node)
        if leaving:
            self._leave(leaving, iteration)

    def rescuable(self, node: MirrorNode, now: Optional[float] = None) -> bool:
        """Whether a leaving block could still be copied: resolved, trusted, and not in the store."""
        return (
            node.conn is not None
            and node.slots is not None
            and node.ref is not None
            and node.last_skip != "guard"
            and not self.in_store(node, now)
        )

    def _offer(self, nodes: List[MirrorNode]) -> None:
        """Offer blocks that just left the tree to the rescue (blocks promoted from the store last). A rescued block
        counts as saved from then on (it may come back in the same drain: a re-attach)."""
        if self.rescue is None:
            return
        now = self._clock()
        offered = [n for n in nodes if self.rescuable(n, now) and n.wire not in self._offered]
        if not offered:
            return
        offered.sort(key=lambda n: n.store_copy == PROMOTED)
        rescued = set(self.rescue(offered))
        for node in offered:
            self._offered[node.wire] = node.wire in rescued
            if node.wire in rescued:
                node.saved_at = now
                node.store_copy = NO_COPY

    def _leave(self, nodes: List[MirrorNode], iteration: int) -> None:
        """Blocks that left the tree: offered to the rescue unless they were when removed, then counted."""
        self._offer(nodes)
        offered = self._offered
        for node in nodes:
            outcome = offered.pop(node.wire, None)
            self._account_removal(node, outcome is True, outcome is not None)
            self._retire(node, iteration)

    def _retire(self, node: MirrorNode, iteration: int) -> None:
        """A node whose block left: kept for reuse unless a block still names it as its parent."""
        if node.child_count == 0 and len(self._spare) < self.cap:
            self._spare.append(node)
            self._spare_since.append(iteration)

    def _new_node(self, wire: int) -> MirrorNode:
        spare = self._spare
        if spare and self._iteration - self._spare_since[0] >= RECYCLE_AFTER_ITERS:
            self._spare_since.popleft()
            node = spare.popleft()
            if node.child_count == 0:
                node.wire = wire
                node.epoch += 1
                node.saved_at = None
                node.parent = None
                node.store_copy = NO_COPY
                return node
        return MirrorNode(wire)

    def _store_run(self, event, token_ids, iteration: int, removed: Dict[int, MirrorNode]) -> None:
        tpb = self.tokens_per_block
        hashes = [int(h) for h in event.block_hashes]
        tokens = list(token_ids)
        whole = len(tokens) == len(hashes) * tpb
        parent_wire = getattr(event, "parent_block_hash", None)
        parent = self.nodes.get(int(parent_wire)) if parent_wire is not None else None
        packed_q = packed_i = None
        if getattr(event, "lora_id", None) is None and whole and hashes:
            try:
                packed_q = struct.pack(f"<{len(tokens)}q", *tokens)
                packed_i = struct.pack(f"<{len(tokens)}i", *tokens)
            except (struct.error, TypeError):
                packed_q = packed_i = (
                    None  # a multimodal digest token, or an id past int32: not the default scope
                )
        step_q, step_i = 8 * tpb, 4 * tpb
        for index, wire in enumerate(hashes):
            if wire in self.nodes:
                # Published once per stay in the tree; a repeat names the same block.
                parent = self.nodes[wire]
                continue
            node = removed.pop(wire, None)
            if node is not None:
                self.counts["restored"] += 1
                self.removed_total -= 1
                self._offered.pop(wire, None)
            else:
                node = self._new_node(wire)
            conn = None
            if packed_q is not None:
                block_q = packed_q[index * step_q : (index + 1) * step_q]
                if parent_wire is None and index == 0:
                    block = tokens[:tpb]
                    if self._root_wire is not None and self._root_wire(block) == wire:
                        conn = _digest(DEFAULT_SEED, block_q)
                elif parent is not None and parent.conn is not None:
                    conn = _digest(parent.conn, block_q)
            node.parent = parent
            if parent is not None:
                parent.child_count += 1
            node.depth = (
                0
                if parent_wire is None and index == 0
                else (parent.depth + 1 if parent is not None and parent.depth >= 0 else -1)
            )
            if node.depth < 0:
                conn = None
            node.conn = conn
            node.tokens = (
                packed_i[index * step_i : (index + 1) * step_i] if conn is not None else b""
            )
            node.ready_iter = iteration
            # A new stay in the tree: whatever page it had before is not known to be its page now.
            node.slots = None
            node.ref = None
            node.resolve_tries = 0
            node.last_skip = None
            node.released_at = None if conn is None else self.released_early.pop(conn, None)
            self.nodes[wire] = node
            self.counts["stored"] += 1
            if conn is None:
                self.counts["stored_untracked"] += 1
            else:
                self.by_conn[conn] = node
                self.pending[wire] = node
                if self.holds.get(conn, 0) == 0:
                    self.lru[wire] = node
                if parent is not None:
                    self.tips.pop(parent.wire, None)
                expected = self.expected.pop(conn, None) if self.expected else None
                if expected is not None:
                    self._take_expected(node, expected[0], expected[1])
            parent = node
        if parent is not None and self.pending.get(parent.wire) is parent:
            self.tips[parent.wire] = parent
            self.tips.move_to_end(parent.wire)

    def _unlink(self, node: MirrorNode) -> None:
        """Take `node` out of every index (its children keep their parent link, for their paths). A tip that leaves
        hands the role to its parent while that is still pending (oldest first: resolved after the fresh tips)."""
        self.lru.pop(node.wire, None)
        self.cold_saved.pop(node.wire, None)
        self._drop_pending(node)
        if node.parent is not None:
            node.parent.child_count -= 1
        if node.conn is not None and self.by_conn.get(node.conn) is node:
            del self.by_conn[node.conn]

    def _drop_pending(self, node: MirrorNode) -> None:
        """`node` is resolved no more: out of `pending`; a tip hands its role to its parent while that is pending."""
        self.pending.pop(node.wire, None)
        if self.tips.pop(node.wire, None) is not None:
            above = node.parent
            if (
                above is not None
                and self.pending.get(above.wire) is above
                and above.slots is None
                and above.wire not in self.tips
            ):
                self.tips[above.wire] = above
                self.tips.move_to_end(above.wire, last=False)

    def _account_removal(
        self, node: MirrorNode, rescued: bool = False, offered: bool = False
    ) -> None:
        self.counts["removed"] += 1
        if node.conn is None:
            self.counts["removed_untracked"] += 1
            return
        if self.holds.get(node.conn, 0) > 0:
            self.counts["removed_held"] += 1
        if rescued:
            self.counts["removed_rescued"] += 1
            return
        if node.saved_at is not None:
            self.counts[
                "removed_in_store" if node.store_copy == IN_STORE else "removed_presaved"
            ] += 1
            return
        if node.store_copy == PROMOTED:
            # Its store copy most likely still exists (it was loaded from it): not counted as lost.
            self.counts["removed_promoted"] += 1
            return
        self.counts["lost"] += 1
        if node.last_skip == "guard":
            reason = "guard"
        elif not node.resolved:
            reason = "unresolved"
        elif offered:
            reason = "rescue_short"
        else:
            reason = "never_tried"
        self.counts[f"lost_{reason}"] += 1

    # ---- resolution (pre-saver, executor thread) ----

    def is_held(self, node: MirrorNode) -> bool:
        """Whether a running request holds the block (as the scheduler reported it)."""
        return node.conn is not None and self.holds.get(node.conn, 0) > 0

    def released_within(
        self, node: MirrorNode, seconds: float, now: Optional[float] = None
    ) -> bool:
        """Whether a request released the block at most `seconds` ago (its KV cache most likely still open)."""
        if node.released_at is None:
            return False
        return (self._clock() if now is None else now) - node.released_at <= seconds

    def next_pending(self) -> Optional[MirrorNode]:
        """The most recently stored block still to resolve (its committer most likely still holds it)."""
        return next(reversed(self.pending.values()), None)

    def path(self, node: MirrorNode) -> List[MirrorNode]:
        """Root to `node`; empty when the chain above it is not whole."""
        up: List[MirrorNode] = []
        cursor: Optional[MirrorNode] = node
        while cursor is not None:
            up.append(cursor)
            cursor = cursor.parent
        up.reverse()
        if any(n.depth != i or n.conn is None for i, n in enumerate(up)):
            return []
        return up

    def set_slots(self, node: MirrorNode, slots: Tuple[int, ...]) -> bool:
        """Record the block's pages. A resolved block whose pages differ is a contradiction: undone, False."""
        if node.slots is not None and node.slots != tuple(slots):
            self.counts["resolve_conflict"] += 1
            self.unresolve(node, "unresolved")
            self._drop_pending(node)
            return False
        if node.slots is None:
            node.slots = tuple(slots)
            self.counts["resolved"] += 1
        return True

    def set_ref(self, node: MirrorNode, ref: bytes) -> None:
        if self.nodes.get(node.wire) is node and node.slots is not None:
            node.ref = ref
            self.pending.pop(node.wire, None)

    def resolve_failed(self, node: MirrorNode, reason: str, give_up_after: int = 2) -> None:
        """The match could not vouch for `node` (`reason` is "unreachable" or "partial"); give up after a few tries."""
        self.counts[f"resolve_{reason}"] += 1
        node.resolve_tries += 1
        if node.resolve_tries >= give_up_after:
            self._drop_pending(node)

    def unresolve(self, node: MirrorNode, reason: str) -> None:
        """Forget the block's pages and reference (never pre-saved again in this stay in the tree)."""
        node.slots = None
        node.ref = None
        node.last_skip = reason

    # ---- holds (scheduler) ----

    def hold(
        self,
        request_id: int,
        hashes: Sequence[bytes],
        upto: int,
        pages: Optional[Sequence[Optional[Sequence[int]]]] = None,
        stored: Optional[Tuple[int, int]] = None,
        promoted: Optional[Tuple[int, int]] = None,
        bad: int = -1,
    ) -> None:
        """Request `request_id` holds blocks [0, upto) of its chain `hashes` (a growing list, kept by reference).

        Args:
            pages: Per full-attention group (in the pre-saver's group order), the request's page index by block
                ordinal (the scheduler's page table): the newly held blocks are resolved with it.
            stored: Blocks [from, end) the request's lookup found in the store.
            promoted: Blocks [from, end) an asynchronous load brought from the store and promoted (their store copy is
                the evictor's first choice).
            bad: The page index that means "no page".
        """
        entry = self.requests.get(request_id)
        if entry is None:
            entry = self.requests[request_id] = _Hold(hashes, self._clock())
        entry.hashes = hashes
        upto = min(int(upto), len(hashes))
        first = entry.upto
        for block in range(first, upto):
            conn = hashes[block]
            count = self.holds.get(conn, 0)
            self.holds[conn] = count + 1
            if count == 0:
                node = self.by_conn.get(conn)
                if node is not None:
                    self.lru.pop(node.wire, None)
                    self.cold_saved.pop(node.wire, None)
        entry.upto = max(entry.upto, upto)
        if upto > first and (pages is not None or stored or promoted):
            self._note(hashes, first, upto, pages, stored, promoted, bad)

    def _note(self, hashes, first, upto, pages, stored, promoted, bad) -> None:
        """Pages and store copies of blocks [first, upto) of a hold: on their nodes, or kept until they are stored."""
        rows = None if pages is None else list(pages)
        expected = self.expected
        for block in range(first, upto):
            slots = None
            if rows is not None:
                found = []
                for row in rows:
                    page = row[block] if row is not None and block < len(row) else bad
                    if page == bad or page < 0:
                        found = None
                        break
                    found.append(int(page))
                slots = None if found is None else tuple(found)
            if promoted is not None and promoted[0] <= block < promoted[1]:
                copy = PROMOTED
            elif stored is not None and stored[0] <= block < stored[1]:
                copy = IN_STORE
            else:
                copy = NO_COPY
            if slots is None and copy == NO_COPY:
                continue
            conn = hashes[block]
            node = self.by_conn.get(conn)
            if node is not None:
                self._take_expected(node, slots, copy)
                continue
            prior = expected.get(conn)
            if prior is not None:
                if prior[0] is not None and slots is not None and prior[0] != slots:
                    # Two requests, two pages for one block (one of them private): the radix match decides.
                    self.counts["page_mismatch"] += 1
                    slots = None
                elif slots is None:
                    slots = prior[0]
                copy = max(copy, prior[1])
                expected.move_to_end(conn)
            expected[conn] = (slots, copy)
        while len(expected) > EXPECTED_CAP:
            expected.popitem(last=False)

    def _take_expected(self, node: MirrorNode, slots: Optional[Tuple[int, ...]], copy: int) -> None:
        """A block's page from a request's page table, and what the store holds of it."""
        if slots is not None:
            if node.slots is None:
                if node.last_skip != "guard":
                    node.slots = slots
                    node.ref = None
                    self.counts["resolved"] += 1
                    self.counts["resolved_from_pages"] += 1
                    self.pending[node.wire] = node
                    self.resolved_now.append((node, node.epoch))
            elif node.slots != slots:
                # The tree's page stays (resolved first); the request's is most likely a private copy.
                self.counts["page_mismatch"] += 1
        if copy != NO_COPY and node.store_copy == NO_COPY and node.saved_at is None:
            node.store_copy = copy
            if copy == IN_STORE:
                node.saved_at = self._clock()
                self.counts["marked_in_store"] += 1
            else:
                self.counts["marked_promoted"] += 1

    def release(
        self,
        request_id: int,
        slots: Optional[Sequence[Optional[Sequence[int]]]] = None,
        bad: int = -1,
    ) -> None:
        """Request `request_id` ended: its blocks go back to the cold order, deepest first, block 0 most recent.

        Args:
            slots: Per full-attention group (in the pre-saver's group order), the request's page index by block
                ordinal, as KVCM reported it at the end; None when unknown. Only compared with the resolved pages
                (a request's page that is not the tree's is a private, uncommitted one: counted, nothing more).
            bad: The page index that means "no page".
        """
        entry = self.requests.pop(request_id, None)
        if entry is None:
            return
        now = self._clock()
        for block in range(entry.upto - 1, -1, -1):
            conn = entry.hashes[block]
            count = self.holds.get(conn, 0) - 1
            if count > 0:
                self.holds[conn] = count
                continue
            self.holds.pop(conn, None)
            node = self.by_conn.get(conn)
            if node is None:
                # Not stored yet as far as the mirror knows (its commit waits in the next drain).
                self.released_early[conn] = now
                self.released_early.move_to_end(conn)
                continue
            if slots is not None and node.slots is not None:
                reported = [
                    indices[block] if indices is not None and block < len(indices) else bad
                    for indices in slots
                ]
                if bad not in reported and tuple(int(p) for p in reported) != node.slots:
                    self.counts["release_mismatch"] += 1
            self._touch(node, now)
        early = self.released_early
        while early and (
            len(early) > RELEASED_EARLY_CAP or now - next(iter(early.values())) > RELEASED_EARLY_S
        ):
            early.popitem(last=False)

    def _touch(self, node: MirrorNode, now: float) -> None:
        node.released_at = now
        self.cold_saved.pop(node.wire, None)
        self.lru.pop(node.wire, None)
        if node.saved_at is not None and now - node.saved_at > self.trust_s:
            # The store may have aged its copy out by the time this one is cold again: save it again then.
            node.saved_at = None
            self.counts["trust_expired"] += 1
        self.lru[node.wire] = node

    def expire_holds(self, ttl_s: float) -> None:
        """Release holds of requests the scheduler never reported ended within `ttl_s` (a leak guard)."""
        now = self._clock()
        for request_id in [
            rid for rid, entry in self.requests.items() if now - entry.since > ttl_s
        ]:
            self.release(request_id)
            self.counts["holds_expired"] += 1

    # ---- pre-save ----

    def in_store(self, node: MirrorNode, now: Optional[float] = None) -> bool:
        """Whether the block's bytes went to the store recently enough to count on them."""
        if node.saved_at is None:
            return False
        return (self._clock() if now is None else now) - node.saved_at <= self.trust_s

    def select(self, window_bytes: int, budget_bytes: int) -> List[MirrorNode]:
        """The coldest resolved blocks within the cold `window_bytes` the store does not hold, oldest first, at most
        `budget_bytes` of them.

        The window counts `cold_saved` first (all of it is colder than `lru`), then `lru` from its cold end; a block
        not resolved, whose copy the store already holds, or (with a rescue) promoted by a load, takes its place in
        the window but is not picked.
        """
        window = int(window_bytes) // self.block_bytes
        budget = int(budget_bytes) // self.block_bytes
        rank = len(self.cold_saved)
        picked: List[MirrorNode] = []
        if rank >= window or budget <= 0:
            return picked
        now = self._clock()
        # A promoted block is rescued when it leaves (its store copy most likely survives until then).
        skip_promoted = self.rescue is not None
        for node in self.lru.values():
            if rank >= window or len(picked) >= budget:
                break
            rank += 1
            if (
                node.slots is None
                or node.ref is None
                or (skip_promoted and node.store_copy == PROMOTED)
                or self.in_store(node, now)
            ):
                continue
            picked.append(node)
        return picked

    def mark_saved(self, nodes: Sequence[MirrorNode]) -> None:
        """`nodes` (oldest first) were handed to the store: they become the newest part of the saved cold end."""
        now = self._clock()
        for node in nodes:
            node.saved_at = now
            node.last_skip = None
            node.store_copy = NO_COPY  # the store's copy is the one just made
            if self.lru.pop(node.wire, None) is not None:
                self.cold_saved[node.wire] = node
            self.counts["presaved"] += 1

    def put_failed(self, wire: int) -> None:
        """A put of block `wire` came back short (which of its batch's pages failed is not known): the store may
        not hold it, so it goes back to the cold end unsaved and is pre-saved again (a held copy is "present")."""
        self.counts["put_failed"] += 1
        node = self.nodes.get(wire)
        if node is None or node.saved_at is None:
            return
        node.saved_at = None
        if self.cold_saved.pop(wire, None) is not None:
            self.lru[wire] = node
            self.lru.move_to_end(wire, last=False)

    def guard_dropped(self, wire: int) -> None:
        """The byte guard refused the copy of block `wire`: not in the store, and its pages are no longer trusted."""
        self.counts["guard_dropped"] += 1
        node = self.nodes.get(wire)
        if node is None:
            return
        node.saved_at = None
        self.unresolve(node, "guard")
        if self.cold_saved.pop(wire, None) is not None:
            self.lru[wire] = node
            self.lru.move_to_end(wire, last=False)
