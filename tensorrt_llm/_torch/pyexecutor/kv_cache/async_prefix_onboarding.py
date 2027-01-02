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
"""Onboard the lower-tier KV prefixes of waiting context requests on a side stream.

Enabled by ``KvCacheConfig.enable_async_prefix_onboarding`` (PyTorch backend, KV cache
manager v2, block reuse on, a host or disk tier below the GPU).

When the scheduler admits a context request whose reusable prefix is below the GPU tier,
``prepare_context`` resumes its cache on the execution stream. The KV cache manager evicts
least-recently-used GPU pages and copies the prefix pages up to the GPU. The execution
stream waits for these copies, so every generation request in that step waits too.

This module moves those copies off the execution stream. It changes no kernel, no value
and no page content:

* Before a scheduling pass, it probes up to ``MAX_PROBES_PER_PASS`` new first-chunk context
  requests. A probe is a cache that matches the radix-tree blocks the admission would
  claim. It reports where they are and is closed without a resume. While generation runs,
  a request with at least ``MIN_HOLD_BYTES`` of its prefix below the GPU tier is held out
  of scheduling.
* After the sampling of a step is enqueued, it stages one chunk of a held prefix. It
  resumes a cache over a longer part of the prefix on a private stream, so the manager
  issues the copies of that chunk there. The first chunk holds ``FIRST_CHUNK_BYTES``. The
  measured copy time of each chunk sizes the next one to take about ``CHUNK_TARGET_MS``,
  which keeps the copy engines free for the input copies of the next step.
* The next chunk starts only after the copies of the previous chunk are done on every
  rank. The end event is queried, never synchronized. The hold ends after the last chunk,
  after ``MAX_HOLD_PASSES`` passes, or when no generation runs. The staging cache is then
  closed, and the normal admission matches the same blocks, now on the GPU.

The manager keeps the order of the copies: a stream that reads a page waits for the copy
that writes it, and a GPU page is reused only after the copy that reads it is done. The
ranks of a tensor-parallel group agree on every hold, chunk and release, so they schedule
the same requests.
"""

import time
from collections import Counter
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch

from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier

#: Smallest prefix below the GPU tier, in bytes, that a request is held for.
MIN_HOLD_BYTES = 256 << 20
#: Longest hold in scheduling passes. The normal admission then takes the request.
MAX_HOLD_PASSES = 400
#: Most new requests probed in one scheduling pass.
MAX_PROBES_PER_PASS = 4
#: Size of the first chunk of a held prefix, in bytes.
FIRST_CHUNK_BYTES = 256 << 20
#: Copy time, in milliseconds, that each later chunk is sized for.
CHUNK_TARGET_MS = 8.0
#: One measurement changes the next chunk size by at most this factor, up or down.
MAX_CHUNK_RESCALE = 4.0
#: Request attribute that tells the scheduler to leave a request out of a pass.
HOLD_ATTRIBUTE = "py_async_prefix_onboarding_hold"


def _close(cache) -> None:
    """Close a cache that serves no request; its match and copies are not request stats."""
    cache.discard_pending_stats()
    cache.close()


class _Staging:
    """Staging state of one held request."""

    __slots__ = (
        "request",
        "scope",
        "tokens",
        "num_bytes",
        "chunk_tokens",
        "staged",
        "cache",
        "start",
        "end",
        "chunks",
        "passes",
        "ready",
        "failed_here",
        "failed",
        "complete",
        "last_copy_ms",
        "first_issue",
    )

    def __init__(self, request, scope, tokens: Sequence, num_bytes: int, chunk_tokens: int):
        self.request = request
        self.scope = scope
        # Lookup tokens. Empty when only another rank has a prefix to stage.
        self.tokens = tokens
        self.num_bytes = num_bytes
        self.chunk_tokens = chunk_tokens
        # Length of the prefix staged so far.
        self.staged = 0
        # Resumed cache over tokens[:staged]; it keeps the staged pages on the GPU.
        self.cache = None
        # Timing events around the copies of the last chunk.
        self.start = None
        self.end = None
        self.chunks = 0
        self.passes = 0
        # Agreed by all ranks: the next chunk may start, a chunk failed, all is staged.
        self.ready = True
        self.failed = False
        self.complete = False
        # This rank only: a resume was refused.
        self.failed_here = False
        self.last_copy_ms = 0.0
        self.first_issue = 0.0

    @property
    def staged_here(self) -> bool:
        """Whether this rank has nothing left to stage."""
        return self.failed_here or self.staged >= len(self.tokens)

    def close(self) -> None:
        cache, self.cache = self.cache, None
        if cache is not None:
            _close(cache)


class AsyncPrefixOnboarder:
    """Holds and stages waiting context requests whose reusable prefix is below the GPU tier.

    ``PyExecutor`` calls :meth:`before_schedule` before each scheduling pass,
    :meth:`after_sample` after the sampling of a step is enqueued, and :meth:`close` before
    the KV cache manager shuts down or releases its memory.
    """

    def __init__(self, kv_cache_manager, dist):
        self._manager = kv_cache_manager
        self._dist = dist
        self._tokens_per_block = int(kv_cache_manager.tokens_per_block)
        self._bytes_per_token = max(1, int(kv_cache_manager.get_cache_bytes_per_token()))
        # Cache levels outside GPU memory, where a matched block needs a copy to the GPU.
        self._lower_levels = [
            level
            for level, tier in enumerate(kv_cache_manager.impl.cache_tier_list)
            if tier != CacheTier.GPU_MEM
        ]
        self._stream = torch.cuda.Stream()
        self._held: Dict[int, _Staging] = {}
        self._probed: Set[int] = set()
        self._issued_since_pass = True
        self.stats: Counter = Counter()

    @property
    def held_request_ids(self) -> List[int]:
        return sorted(self._held)

    def before_schedule(self, active_requests: Sequence) -> None:
        """Update holds and chunk progress, then probe new context requests."""
        if not self._issued_since_pass:
            # No sampling hook ran since the last pass, for example without the overlap loop.
            self._issue_next()
        self._issued_since_pass = False
        active = {}
        generating = False
        for request in active_requests:
            active[request.py_request_id] = request
            if (
                request.is_generation_in_progress_state
                and not request.is_generation_to_complete_state
            ):
                generating = True
        for request_id in [rid for rid in self._held if rid not in active]:
            self._held.pop(request_id).close()
            self.stats["released_left"] += 1
        self._probed.intersection_update(active)
        candidates = self._candidates(active)
        if not candidates and not self._held:
            return
        probes = []
        for request in candidates:
            self._probed.add(request.py_request_id)
            probes.append(self._probe(request) if generating else None)
        want = [int(probe is not None and probe[0] >= MIN_HOLD_BYTES) for probe in probes]
        held_ids = sorted(self._held)
        progress = [self._progress(self._held[request_id]) for request_id in held_ids]
        want, progress = self._agree(want, progress)
        for request_id, (done, failed, complete, copy_ms) in zip(held_ids, progress):
            self._advance(request_id, generating, done, failed, complete, copy_ms)
        for request, probe, wanted in zip(candidates, probes, want):
            if not (wanted and generating):
                self.stats["probed_no_hold"] += 1
                continue
            # Another rank may want the hold while this rank has nothing to stage.
            num_bytes, scope, tokens = probe if probe is not None else (0, None, ())
            chunk_tokens = self._align(FIRST_CHUNK_BYTES / self._bytes_per_token)
            setattr(request, HOLD_ATTRIBUTE, True)
            self._held[request.py_request_id] = _Staging(
                request, scope, tokens, num_bytes, chunk_tokens
            )
            self.stats["holds"] += 1

    def after_sample(self) -> None:
        """Start the next chunk once the sampling of the step is enqueued."""
        self._issue_next()
        self._issued_since_pass = True

    def close(self) -> None:
        """Release every hold and close every staging cache."""
        for request_id in list(self._held):
            self._release(request_id, "closed")

    def _candidates(self, active: Dict[int, object]) -> list:
        kv_cache_map = self._manager.kv_cache_map
        candidates = []
        for request_id, request in active.items():
            if len(candidates) >= MAX_PROBES_PER_PASS:
                break
            if (
                request_id in self._probed
                or request_id in self._held
                or request_id in kv_cache_map
                or request.is_dummy
            ):
                continue
            if request.is_context_init_state and request.is_first_context_chunk:
                candidates.append(request)
        return candidates

    def _open(self, scope, tokens: Sequence):
        return self._manager.impl.create_kv_cache(scope, tokens)

    def _tokens_below_gpu(self, cache) -> int:
        """Tokens of the matched prefix of ``cache`` that are outside GPU memory."""
        levels = cache.cached_tokens_by_level
        return int(sum(levels[level] for level in self._lower_levels if level < len(levels)))

    def _probe(self, request) -> Optional[Tuple[int, object, Sequence]]:
        """(bytes of the reusable prefix below the GPU tier, reuse scope, lookup tokens)."""
        lookup = self._manager.context_reuse_lookup(request)
        if lookup is None:
            return None
        scope, tokens = lookup
        cache = self._open(scope, tokens)
        try:
            below = self._tokens_below_gpu(cache)
        finally:
            _close(cache)
        return below * self._bytes_per_token, scope, tokens

    def _align(self, tokens: float) -> int:
        """Round a chunk length down to whole blocks, at least one block."""
        blocks = int(tokens) // self._tokens_per_block
        return max(1, blocks) * self._tokens_per_block

    @staticmethod
    def _progress(staging: _Staging) -> List:
        """This rank's [copies done, failed, nothing left to stage, copy time in ms]."""
        done = staging.end is None or bool(staging.end.query())
        copy_ms = 0.0
        if done and staging.start is not None:
            copy_ms = float(staging.start.elapsed_time(staging.end))
        return [int(done), int(staging.failed_here), int(staging.staged_here), copy_ms]

    def _agree(self, want: List[int], progress: List[List]) -> Tuple[List[int], List[List]]:
        """Combine the ranks' views: hold if any rank wants it, done only when all are."""
        if self._dist.tp_size <= 1:
            return want, progress
        gathered = self._dist.tp_allgather([want, progress], small_payload=True)
        want = [max(rank[0][i] for rank in gathered) for i in range(len(want))]
        agreed = []
        for i in range(len(progress)):
            views = [rank[1][i] for rank in gathered]
            agreed.append(
                [
                    min(view[0] for view in views),
                    max(view[1] for view in views),
                    min(view[2] for view in views),
                    max(view[3] for view in views),
                ]
            )
        return want, agreed

    def _advance(
        self,
        request_id: int,
        generating: bool,
        done: int,
        failed: int,
        complete: int,
        copy_ms: float,
    ) -> None:
        staging = self._held[request_id]
        staging.passes += 1
        if done:
            staging.failed = bool(failed)
            staging.complete = bool(complete)
        if not generating:
            self._release(request_id, "no_generation")
        elif staging.passes >= MAX_HOLD_PASSES:
            self._release(request_id, "max_hold")
        elif done and staging.failed:
            self._release(request_id, "not_staged")
        elif done and staging.complete:
            self._release(request_id, "copied")
        elif done and not staging.ready:
            if copy_ms > 0.0:
                staging.last_copy_ms = copy_ms
                scale = CHUNK_TARGET_MS / copy_ms
                scale = min(MAX_CHUNK_RESCALE, max(1.0 / MAX_CHUNK_RESCALE, scale))
                staging.chunk_tokens = self._align(staging.chunk_tokens * scale)
            staging.ready = True

    def _issue_next(self) -> None:
        """Start one chunk per step, for the oldest held request that may take one."""
        for request_id in sorted(self._held):
            staging = self._held[request_id]
            if staging.ready and not staging.complete and not staging.failed:
                self._issue_chunk(staging)
                return

    def _issue_chunk(self, staging: _Staging) -> None:
        staging.ready = False
        staging.start = staging.end = None
        staging.chunks += 1
        if staging.chunks == 1:
            staging.first_issue = time.perf_counter()
        if staging.staged_here:
            # Other ranks are still copying; this rank waits with them.
            return
        num_tokens = len(staging.tokens)
        end = min(num_tokens, staging.staged + staging.chunk_tokens)
        if end < num_tokens:
            end = self._align(end)
        tokens = staging.tokens if end == num_tokens else staging.tokens[:end]
        cache = self._open(staging.scope, tokens)
        try:
            if self._tokens_below_gpu(cache) == 0:
                # This part is on the GPU already, brought up by an earlier chunk or request.
                staging.staged = end
                self.stats["chunks_on_gpu"] += 1
                return
            cache.cuda_stream = self._stream.cuda_stream
            start = torch.cuda.Event(enable_timing=True)
            start.record(self._stream)
            if not cache.resume(self._stream.cuda_stream):
                staging.failed_here = True
                self.stats["resume_refused"] += 1
                return
            end_event = torch.cuda.Event(enable_timing=True)
            end_event.record(self._stream)
            staging.start, staging.end = start, end_event
            # The new cache also claims the blocks of the previous one, which can now close.
            staging.close()
            staging.cache, cache = cache, None
            staging.staged = end
            self.stats["chunks_issued"] += 1
        finally:
            if cache is not None:
                _close(cache)

    def _release(self, request_id: int, reason: str) -> None:
        # Closed before scheduling, so the admission claims the same blocks, now on the GPU.
        staging = self._held.pop(request_id)
        staging.close()
        setattr(staging.request, HOLD_ATTRIBUTE, False)
        self.stats["released_" + reason] += 1
        if self._dist.rank == 0:
            held_ms = (time.perf_counter() - staging.first_issue) * 1e3 if staging.chunks else 0.0
            logger.debug(
                f"Async prefix onboarding: request {request_id} "
                f"({staging.num_bytes / 1e9:.2f} GB below the GPU tier) released ({reason}) "
                f"after {staging.passes} passes, {held_ms:.0f} ms and {staging.chunks} chunks; "
                f"last chunk {staging.chunk_tokens} tokens, {staging.last_copy_ms:.1f} ms"
            )


def create_async_prefix_onboarder(
    kv_cache_manager, dist, *, enable_attention_dp: bool
) -> Optional[AsyncPrefixOnboarder]:
    """Return the onboarder, or None with a warning when this setup does not support it."""
    if kv_cache_manager.is_estimating_kv_cache:
        # The executor of the KV cache size estimation run serves no real requests.
        return None
    reason = None
    if not kv_cache_manager.enable_block_reuse:
        reason = "block reuse is off"
    elif not kv_cache_manager.has_cache_tier_below_gpu:
        reason = "there is no host or disk tier below the GPU"
    elif kv_cache_manager.has_remote_cache_level:
        reason = "a remote cache level is configured"
    elif kv_cache_manager.num_locality_domains > 1:
        reason = "locality domains are on"
    elif kv_cache_manager.enable_kv_pool_rebalance:
        reason = "KV pool rebalance is on"
    elif enable_attention_dp:
        reason = "attention data parallelism is on"
    elif dist.pp_size > 1 or dist.cp_size > 1:
        reason = "pipeline or context parallelism is on"
    if reason is not None:
        logger.warning(f"kv_cache_config.enable_async_prefix_onboarding has no effect: {reason}.")
        return None
    logger.info(
        "Async prefix onboarding is on: waiting context requests with at least "
        f"{MIN_HOLD_BYTES >> 20} MiB of prefix below the GPU tier are staged on a side stream."
    )
    return AsyncPrefixOnboarder(kv_cache_manager, dist)
