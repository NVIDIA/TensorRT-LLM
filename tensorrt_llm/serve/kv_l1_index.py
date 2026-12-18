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
"""Donor hints for the cross-worker shared L1 (TRTLLM_KV_L1_GLOBAL on the context workers).

The context router keeps placing by load (`router.KvL1HintLoadBalancingRouter` = `LoadBalancingRouter` placement);
for each context request it also names the rank of ANOTHER context worker that holds the longest cached prefix, so
the rank the request lands on can load it over NVLink instead of recomputing it (the worker side is
`_torch/pyexecutor/connectors/l1_peer/global_service.py`). Pure Python; the router glue lives in `router.py`.

The index is rank-tagged (worker, attention-DP rank) -> prefix blocks, and it is fed by the frontend's own traffic, not
by KV cache events: when a context response comes back, the blocks of the prompt the router hashed are recorded as
held by the worker it went to and the rank it reports (`ctx_dp_rank`). Why not KV events:

* cost on the context ranks: the streaming events carry every committed block's token ids (~32 x 4-5 B per block)
  and are drained and converted on the executor thread; at ~0.5-3k committed blocks/s per rank that is 0.1-0.5 MB/s
  per rank, 3-15 MB/s for 32 ranks for the frontend to decode, ~100k block inserts/s into the index -- and the
  buffered events of attention-DP ranks are gathered with a collective in the executor loop;
* no coupling to the KV cache manager's block-key hashing: the frontend compares its own hashes with its own hashes
  (token ids when the request carries them, else the rendered text in 128-byte blocks), and the donor re-matches the
  real tokens anyway;
* eviction is approximated by a per-rank LRU of capacity `kv_l1_capacity_tokens`; a stale hint costs the target one
  side-channel round trip and a decline (it falls back to the Mooncake store), never correctness.

Lookups walk the request's block chain once against a hash -> holders bitmask table (O(blocks)); records touch an LRU
per rank. Everything runs on the router's event loop except the hashing (a thread).
"""

import hashlib
import json
import time
from array import array
from collections import OrderedDict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from tensorrt_llm.logger import logger

__all__ = ["GlobalL1Index", "KvL1Hinter", "PromptBlocks", "prompt_blocks"]

_MASK63 = (1 << 63) - 1


class PromptBlocks:
    """A prompt's chained block hashes and how many tokens one block stands for."""

    __slots__ = ("hashes", "tokens_per_block")

    def __init__(self, hashes: List[int], tokens_per_block: float):
        self.hashes = hashes
        self.tokens_per_block = float(tokens_per_block)

    def tokens(self, blocks: int) -> int:
        return int(blocks * self.tokens_per_block)


def _chain(data: bytes, block_bytes: int, seed: bytes) -> List[int]:
    """Hashes of the full `block_bytes` blocks of `data`, each chained on the previous one."""
    out = []
    prev = hashlib.blake2b(seed, digest_size=8).digest()
    for start in range(0, len(data) - block_bytes + 1, block_bytes):
        prev = hashlib.blake2b(prev + data[start : start + block_bytes], digest_size=8).digest()
        out.append(int.from_bytes(prev, "little") & _MASK63)
    return out


def _token_ids(request) -> Optional[Sequence[int]]:
    ids = getattr(request, "prompt_token_ids", None)
    if ids:
        return ids
    prompt = getattr(request, "prompt", None)
    if isinstance(prompt, list) and prompt and isinstance(prompt[0], int):
        return prompt
    return None


def _text(request) -> str:
    """The prompt as text, in an order that keeps a conversation's earlier turns a prefix of its later ones."""
    messages = getattr(request, "messages", None)
    if messages:
        parts = []
        for message in messages:
            m = message if isinstance(message, dict) else dict(message)
            content = m.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, sort_keys=True, default=str)
            parts.append(f"\x1e{m.get('role', '')}\x1f{content}")
        return "".join(parts)
    prompt = getattr(request, "prompt", None)
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list) and prompt and isinstance(prompt[0], str):
        return "\x1e".join(prompt)
    return ""


def prompt_blocks(
    request, tokens_per_block: int = 32, block_bytes: int = 128, bytes_per_token: float = 4.0
) -> PromptBlocks:
    """Chained block hashes of a request's prompt, for this index only.

    Token ids when the request carries them (the last one excluded, as the KV cache manager does), else the rendered
    text in `block_bytes`-byte blocks (`bytes_per_token` converts blocks to estimated tokens). The model, the cache
    salt and (for text) the tools seed the chain, so prompts that share a prefix of tokens share a prefix of hashes.
    """
    seed = json.dumps(
        [getattr(request, "model", None), getattr(request, "cache_salt", None)], default=str
    ).encode()
    ids = _token_ids(request)
    if ids is not None:
        data = array("q", [int(t) for t in ids[:-1]]).tobytes()
        return PromptBlocks(_chain(data, 8 * int(tokens_per_block), seed), tokens_per_block)
    tools = getattr(request, "tools", None)
    if tools:
        seed += json.dumps(tools, sort_keys=True, default=str).encode()
    data = _text(request).encode("utf-8", errors="surrogatepass")
    return PromptBlocks(_chain(data, int(block_bytes), seed), block_bytes / bytes_per_token)


class GlobalL1Index:
    """Rank-tagged prefix blocks of every context worker's GPU cache, as the frontend saw them placed.

    A holder is (worker, attention-DP rank); each has a bit in the hash -> holders table and an LRU of the blocks it
    holds, `capacity_blocks` at most (older blocks are taken as evicted).
    """

    def __init__(self, capacity_blocks: int):
        self.capacity_blocks = max(1, int(capacity_blocks))
        self._holders_of: Dict[int, int] = {}
        self._lru: Dict[int, OrderedDict] = {}
        self._ids: Dict[Tuple[str, int], int] = {}
        self._keys: Dict[int, Tuple[str, int]] = {}
        self._free: List[int] = []
        self._endpoints: Dict[str, List[str]] = {}
        self._worker_mask: Dict[str, int] = {}
        self.evicted = 0
        #: Rotates the pick among equally deep holders, so one copy of a hot prefix is not every target's donor.
        self._turn = 0

    # ---- workers ----

    def set_endpoints(self, worker: str, endpoints: Optional[Sequence[str]]) -> None:
        """A worker's side-channel endpoint per attention-DP rank (its /server_info); none: never a donor."""
        if endpoints:
            self._endpoints[worker] = [str(e) for e in endpoints]
        else:
            self._endpoints.pop(worker, None)

    def drop_worker(self, worker: str) -> None:
        """Forget a worker that left (or restarted): its blocks, its endpoints."""
        self._endpoints.pop(worker, None)
        for key in [k for k in self._ids if k[0] == worker]:
            hid = self._ids.pop(key)
            del self._keys[hid]
            bit = ~(1 << hid)
            for block in self._lru.pop(hid, ()):
                mask = self._holders_of.get(block, 0) & bit
                if mask:
                    self._holders_of[block] = mask
                else:
                    self._holders_of.pop(block, None)
            self._free.append(hid)
        self._worker_mask.pop(worker, None)

    def _holder(self, worker: str, rank: int) -> int:
        key = (worker, int(rank))
        hid = self._ids.get(key)
        if hid is None:
            hid = self._free.pop() if self._free else len(self._ids)
            self._ids[key] = hid
            self._keys[hid] = key
            self._lru[hid] = OrderedDict()
            self._worker_mask[worker] = self._worker_mask.get(worker, 0) | (1 << hid)
        return hid

    # ---- updates and lookups ----

    def record(self, worker: str, rank: int, hashes: Iterable[int]) -> int:
        """Blocks `hashes` are now cached on (worker, rank); returns how many."""
        hid = self._holder(worker, rank)
        bit = 1 << hid
        lru = self._lru[hid]
        holders_of = self._holders_of
        n = 0
        for block in hashes:
            if block in lru:
                lru.move_to_end(block)
            else:
                lru[block] = None
                holders_of[block] = holders_of.get(block, 0) | bit
            n += 1
        while len(lru) > self.capacity_blocks:
            block, _ = lru.popitem(last=False)
            mask = holders_of.get(block, 0) & ~bit
            if mask:
                holders_of[block] = mask
            else:
                holders_of.pop(block, None)
            self.evicted += 1
        return n

    def match(
        self, hashes: Sequence[int], target_worker: str
    ) -> Tuple[Optional[Tuple[str, int]], int, int]:
        """(best holder of another worker that can donate, its prefix in blocks, the target worker's own prefix)."""
        own = self._worker_mask.get(target_worker, 0)
        others = 0
        for worker, mask in self._worker_mask.items():
            if worker != target_worker and worker in self._endpoints:
                others |= mask
        own_depth = other_depth = 0
        best = 0
        holders_of = self._holders_of
        for depth, block in enumerate(hashes, start=1):
            if not own and not others:
                break
            mask = holders_of.get(block, 0)
            if own:
                own &= mask
                if own:
                    own_depth = depth
            if others:
                others &= mask
                if others:
                    other_depth, best = depth, others
        if not best:
            return None, 0, own_depth
        holders = [hid for hid in range(best.bit_length()) if best >> hid & 1]
        self._turn += 1
        return self._keys[holders[self._turn % len(holders)]], other_depth, own_depth

    def has_endpoints(self, worker: str) -> bool:
        return worker in self._endpoints

    def endpoint(self, worker: str, rank: int) -> Optional[str]:
        endpoints = self._endpoints.get(worker)
        if endpoints is None or not 0 <= rank < len(endpoints):
            return None
        return endpoints[rank]

    def describe(self) -> str:
        return (
            f"{len(self._ids)} ranks of {len(self._worker_mask)} workers ({len(self._endpoints)} with endpoints), "
            f"{len(self._holders_of)} distinct blocks, {sum(len(v) for v in self._lru.values())} held, "
            f"{self.evicted} aged out"
        )


class _HintStats:
    """Counters for the frontend's periodic INFO line."""

    def __init__(self):
        self.counts: Dict[str, int] = {}
        self.since = time.monotonic()

    def add(self, key: str, n: int = 1) -> None:
        self.counts[key] = self.counts.get(key, 0) + n

    def line(self, index: GlobalL1Index) -> str:
        c, self.counts = self.counts, {}
        now = time.monotonic()
        elapsed, self.since = now - self.since, now
        skipped = (
            ", ".join(f"{k[5:]} {v}" for k, v in sorted(c.items()) if k.startswith("skip_"))
            or "none"
        )
        return (
            f"kv-l1-global frontend over {elapsed:.0f}s: context requests {c.get('requests', 0)}, hinted "
            f"{c.get('hinted', 0)} ({c.get('hint_tokens', 0)} est. tokens), skipped [{skipped}], placements "
            f"recorded {c.get('recorded', 0)} (no blocks known {c.get('unknown', 0)}, no rank {c.get('no_rank', 0)}); "
            f"index: {index.describe()}"
        )


class KvL1Hinter:
    """The context router's side of the cross-worker shared L1.

    The index, the placements waiting for their rank, and the hint for each new placement. Event-loop only
    (hashing excepted, see `blocks`).
    """

    def __init__(
        self,
        *,
        capacity_tokens: int = 1_500_000,
        min_tokens: int = 2048,
        tokens_per_block: int = 32,
        block_bytes: int = 128,
        bytes_per_token: float = 4.0,
        pending: int = 65536,
        report_s: float = 30.0,
    ):
        self.tokens_per_block = int(tokens_per_block)
        self.block_bytes = int(block_bytes)
        self.bytes_per_token = float(bytes_per_token)
        # Capacity in blocks of the coarser of the two block kinds: an estimate either way.
        per_block = max(self.tokens_per_block, self.block_bytes / self.bytes_per_token)
        self.index = GlobalL1Index(int(capacity_tokens / per_block))
        self.min_tokens = int(min_tokens)
        self._pending: "OrderedDict[int, Tuple[str, List[int]]]" = OrderedDict()
        self._pending_max = max(1, int(pending))
        self._report_s = float(report_s)
        self.stats = _HintStats()

    def describe(self) -> str:
        return (
            f"index capacity {self.index.capacity_blocks} blocks per rank, hints for >= {self.min_tokens} tokens "
            f"over the chosen worker's own prefix"
        )

    def blocks(self, request) -> PromptBlocks:
        """The request's block hashes (CPU work: call it off the event loop)."""
        return prompt_blocks(request, self.tokens_per_block, self.block_bytes, self.bytes_per_token)

    @staticmethod
    def to_key(blocks: PromptBlocks) -> list:
        """The blocks as they travel in a coordinator routing key (msgpack)."""
        return [blocks.hashes, blocks.tokens_per_block]

    @staticmethod
    def from_key(raw) -> Optional[PromptBlocks]:
        if not isinstance(raw, (list, tuple)) or len(raw) != 2 or not isinstance(raw[0], list):
            return None
        return PromptBlocks([int(h) for h in raw[0]], float(raw[1]))

    def set_endpoints(self, worker: str, endpoints) -> None:
        self.index.set_endpoints(worker, endpoints if isinstance(endpoints, list) else None)

    def drop_worker(self, worker: str) -> None:
        self.index.drop_worker(worker)

    def hint(self, key: int, server: str, blocks: Optional[PromptBlocks]) -> Optional[dict]:
        """The hint for a request just placed on `server` ({"ep", "t", "w", "r"}), or None.

        Remembers the placement under `key` until `note` names its rank.
        """
        stats = self.stats
        stats.add("requests")
        if self._report_s > 0 and time.monotonic() - stats.since >= self._report_s:
            logger.info(stats.line(self.index))
        if blocks is None or not blocks.hashes:
            stats.add("skip_no_blocks")
            return None
        self._pending[key] = (server, blocks.hashes)
        self._pending.move_to_end(key)
        while len(self._pending) > self._pending_max:
            self._pending.popitem(last=False)
        if not self.index.has_endpoints(server):
            # It never asked for hints (feature off, or a version without the field): it would reject one.
            stats.add("skip_target_off")
            return None
        holder, depth, own = self.index.match(blocks.hashes, server)
        if holder is None:
            stats.add("skip_no_donor")
            return None
        if blocks.tokens(depth) - blocks.tokens(own) < self.min_tokens:
            stats.add("skip_below_own")
            return None
        endpoint = self.index.endpoint(*holder)
        if endpoint is None:
            stats.add("skip_no_endpoint")
            return None
        stats.add("hinted")
        stats.add("hint_tokens", blocks.tokens(depth))
        return {"ep": endpoint, "t": blocks.tokens(depth), "w": holder[0], "r": holder[1]}

    def note(self, key: int, server: Optional[str], rank) -> bool:
        """A context response came back and names its attention-DP rank: the prompt is cached there now."""
        pending = self._pending.pop(key, None)
        if pending is None:
            self.stats.add("unknown")
            return False
        if not isinstance(rank, int) or isinstance(rank, bool) or rank < 0:
            self.stats.add("no_rank")
            return False
        placed_on, hashes = pending
        self.index.record(server or placed_on, rank, hashes)
        self.stats.add("recorded")
        return True
