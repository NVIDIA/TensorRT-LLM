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
"""Duplicate-aware keep at the release (``dup_keep``, on by default).

When several requests with the same prompt are in flight at one context server, the first one released would
move the prompt's private suffix to the generation server for its whole decode, and a copy still waiting here
would find it away and prefill it again. With ``dup_keep`` (a constant), a release keeps its whole copy when a
request that is waiting at this context server (queued, or active with its first chunk not yet run) shares at
least all but one of the chain's full prompt blocks.

Matching uses a prefix key per request at two depths: its full prompt block count ``F`` and ``F - 1``. A key is
the position-weighted sum of the per-block digests (``family.block_digests``) plus a tag of the request's LoRA
task and cache salt, which also split cache reuse. Equal keys at equal depths mean equal prefixes up to a 64-bit
collision, and a collision can only make a release keep its copy. A releasing chain of ``F`` full blocks matches
a waiting request with the same prompt, one full block shorter, or one full block longer. The waiting index maps
``(depth, key)`` to a count and is rebuilt at most once per executor iteration, and only in an iteration whose
release asks for it.

A request's prompt is read once while it stays waiting: its keys (or its ineligibility) are cached by request
id. An active ``LlmRequest`` gives a zero-copy view of its tokens; a queued executor request copies its whole
prompt into a Python list on each read, so the two are keyed against separate per-build token budgets, and the
count a budget check needs comes from the request's token count, never from its tokens. The budgets count
tokens, not time, so that every rank that decides sees the same keys.

Everything here runs on the executor thread of the rank that decides releases (the first pipeline rank, or each
rank of a tensor-parallel context server, which all see the same waiting requests in the same order).
"""

import hashlib
import time
from typing import Any, Callable, Dict, Iterable, Optional, Tuple

import numpy as np

from .family import block_digests, prompt_tokens

# Waiting requests indexed per build: the rest of a longer queue is not looked at in that iteration.
DUP_SCAN_MAX = 512
# Prompt tokens whose keys one build computes for requests not seen before, read through a zero-copy view and
# copied from a queued executor request (at least one request per build); a request left over is keyed in a
# later build.
DUP_DIGEST_TOKENS = 1 << 20
DUP_COPY_TOKENS = 1 << 16

# (full prompt blocks F, key at depth F, key at depth F - 1); keys at depth 0 are 0.
DupKeys = Tuple[int, int, int]

_MASK = (1 << 64) - 1
_POS_WEIGHTS = np.zeros(0, dtype=np.uint64)


def _pos_weights(n: int) -> np.ndarray:
    """Odd 64-bit weights of block positions ``0 .. n - 1`` (splitmix64 of the position)."""
    global _POS_WEIGHTS
    if _POS_WEIGHTS.size < n:
        size = max(n, 2 * int(_POS_WEIGHTS.size), 1024)
        z = np.arange(size, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        _POS_WEIGHTS = (z ^ (z >> np.uint64(31))) | np.uint64(1)
    return _POS_WEIGHTS[:n]


def prefix_keys(digests: np.ndarray, tag: int = 0) -> DupKeys:
    """The prefix keys of a prompt at its full block count and one block less, from its block digests and its
    reuse tag (``reuse_tag``)."""
    n = int(digests.size)
    if n == 0:
        return 0, 0, 0
    terms = digests.astype(np.uint64, copy=False) * _pos_weights(n)
    key = int(terms.sum(dtype=np.uint64))
    return n, (key + tag) & _MASK, (key - int(terms[-1]) + tag) & _MASK


def reuse_tag(req: Any) -> int:
    """A 64-bit tag of the request's LoRA task and cache salt (0 with neither).

    Accepts an ``LlmRequest`` (``lora_task_id``) or a queued executor request (``lora_config.task_id``); both
    carry the cache salt as given by the client.
    """
    lora = getattr(req, "lora_task_id", None)
    if lora is None:
        lora = getattr(getattr(req, "lora_config", None), "task_id", None)
    salt = getattr(req, "cache_salt", None)
    if lora is None and salt is None:
        return 0
    digest = hashlib.blake2b(f"{lora}\x00{salt}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") | 1


def keys_of(req: Any, tokens_per_block: int) -> DupKeys:
    """The prefix keys of a request's prompt (``(0, 0, 0)`` when its tokens cannot be read)."""
    tokens, n = prompt_tokens(req)
    return prefix_keys(block_digests(tokens, n, tokens_per_block), reuse_tag(req))


def copies_tokens(req: Any) -> bool:
    """Whether reading the request's prompt copies it (anything but an ``LlmRequest`` with a zero-copy view)."""
    return getattr(req, "prompt_len", None) is None or not callable(
        getattr(req, "get_tokens_view", None)
    )


def token_count(req: Any) -> Optional[int]:
    """The request's prompt length without reading its tokens, or None when it does not say."""
    n = getattr(req, "prompt_len", None)
    if n is None:
        n = getattr(req, "num_input_tokens", None)
    return None if n is None else int(n)


def eligible(req: Any) -> bool:
    """Whether a request's prompt tokens are the tokens its cache reuse matches: not a dummy, no multimodal
    input, no prompt tuning (``LlmRequest`` or queued executor request)."""
    if getattr(req, "is_dummy_request", False) or getattr(req, "is_dummy", False):
        return False
    if getattr(req, "is_attention_dp_dummy", False):
        return False
    for name in (
        "multimodal_hashes",
        "multimodal_input",
        "prompt_tuning_config",
        "prompt_embedding_table",
    ):
        if getattr(req, name, None) is not None:
            return False
    return True


def waiting_first_chunk(req: Any) -> bool:
    """An active context-init request other than a dummy whose first chunk has not run (the test of
    ``pp_stage_agree.is_waiting_first_chunk``, kept here so that this package imports without the executor)."""
    return (
        bool(getattr(req, "is_context_init_state", False))
        and not getattr(req, "is_dummy_request", False)
        and not getattr(req, "is_attention_dp_dummy", False)
        and bool(getattr(req, "is_first_context_chunk", False))
    )


class DupKeep:
    """Index of the waiting requests' prefix keys and the release-time match against it.

    ``waiting()`` yields ``(request id, request)`` for every request waiting at this context server and not yet
    admitted (``LlmRequest`` or queued executor request).
    """

    def __init__(
        self,
        tokens_per_block: int,
        waiting: Optional[Callable[[], Iterable[Tuple[int, Any]]]] = None,
        clock: Callable[[], float] = time.perf_counter,
        scan_max: int = DUP_SCAN_MAX,
        digest_tokens: int = DUP_DIGEST_TOKENS,
        copy_tokens: int = DUP_COPY_TOKENS,
    ):
        self.tokens_per_block = int(tokens_per_block)
        self._waiting = waiting
        self._clock = clock
        self.scan_max = int(scan_max)
        self.digest_tokens = int(digest_tokens)
        self.copy_tokens = int(copy_tokens)
        self._index_iter: Optional[int] = None
        self._index: Dict[Tuple[int, int], int] = {}
        # Request id -> keys (None: not eligible), while the request stays waiting.
        self._keys: Dict[int, Optional[DupKeys]] = {}
        self.stats: Dict[str, int] = {
            "builds": 0,
            "indexed": 0,
            "scan_capped": 0,
            "digest_deferred": 0,
            "keyed": 0,
            "keyed_tokens": 0,
            "copied": 0,
            "copied_tokens": 0,
        }
        self.key_ms = 0.0
        self.build_ms = 0.0

    def bind(self, waiting: Callable[[], Iterable[Tuple[int, Any]]]) -> None:
        self._waiting = waiting
        self._index_iter = None

    def keys_of(self, req: Any) -> Optional[DupKeys]:
        """The prefix keys of a request, or None for a request whose prompt is not what reuse matches."""
        if not eligible(req):
            return None
        t0 = self._clock()
        out = keys_of(req, self.tokens_per_block)
        self.key_ms += (self._clock() - t0) * 1e3
        self.stats["keyed"] += 1
        self.stats["keyed_tokens"] += out[0] * self.tokens_per_block
        return out

    def keys_for(self, req_id: Optional[int], req: Any) -> Optional[DupKeys]:
        """``keys_of``, taken from the waiting index's cache when the request was keyed while it waited."""
        if req_id is not None and int(req_id) in self._keys:
            return self._keys[int(req_id)]
        return self.keys_of(req)

    def _build_index(self, iteration: int) -> None:
        if self._index_iter == iteration:
            return
        t0 = self._clock()
        self._index_iter = iteration
        self.stats["builds"] += 1
        index: Dict[Tuple[int, int], int] = {}
        seen = set()
        view_left = self.digest_tokens
        copy_left = self.copy_tokens
        keyed_new = 0
        for req_id, req in self._waiting() if self._waiting is not None else ():
            req_id = int(req_id)
            if req_id in seen:
                continue
            if len(seen) >= self.scan_max:
                self.stats["scan_capped"] += 1
                break
            seen.add(req_id)
            if req_id in self._keys:
                keys = self._keys[req_id]
                if keys is None:
                    continue
            else:
                if not eligible(req):
                    self._keys[req_id] = None
                    continue
                copied = copies_tokens(req)
                left = copy_left if copied else view_left
                n_tokens = token_count(req)
                if keyed_new and (left <= 0 or (n_tokens is not None and n_tokens > left)):
                    self.stats["digest_deferred"] += 1
                    continue
                keys = self.keys_of(req)
                self._keys[req_id] = keys
                if n_tokens is None:
                    n_tokens = keys[0] * self.tokens_per_block
                if copied:
                    copy_left -= n_tokens
                    self.stats["copied"] += 1
                    self.stats["copied_tokens"] += n_tokens
                else:
                    view_left -= n_tokens
                keyed_new += 1
            n, key, key_less = keys
            if n >= 1:
                index[(n, key)] = index.get((n, key), 0) + 1
            if n >= 2:
                index[(n - 1, key_less)] = index.get((n - 1, key_less), 0) + 1
        self._index = index
        self.stats["indexed"] += len(seen)
        for req_id in [k for k in self._keys if k not in seen]:
            del self._keys[req_id]
        self.build_ms += (self._clock() - t0) * 1e3

    def match_depth(self, keys: Optional[DupKeys], iteration: int) -> int:
        """The deepest of ``F`` and ``F - 1`` full blocks at which a waiting request shares the chain's prefix
        (0: none does). ``keys`` are the releasing chain's ``prefix_keys``."""
        if keys is None or keys[0] == 0:
            return 0
        self._build_index(iteration)
        n, key, key_less = keys
        if self._index.get((n, key)):
            return n
        if n >= 2 and self._index.get((n - 1, key_less)):
            return n - 1
        return 0
