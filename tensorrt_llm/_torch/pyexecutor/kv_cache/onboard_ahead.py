# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Onboard-ahead: move the held prefix of waiting first chunks onto the GPU before their admission (opt-in).

``TLLM_KV_ONBOARD_AHEAD=K`` (default 0 = off).

A first context chunk that waits while holding a *suspended* KV cache -- a PP
stage-agreement reservation (``pp_stage_agree.py``: every stage claims the
agreed prefix as a held, not resumed, cache), or any other claim made ahead of
the admitting pass -- keeps its matched pages where the eviction controller put
them: a held page is never dropped, but it can move down to the host or the
remote host tier while it waits. Admitting the chunk resumes the cache, and the
resume onboards every page below the GPU onto the cache's stream: the admitting
micro-batch's forward waits for those copies. On a PP4 context server
that costs several ms per micro-batch that admits a >= 256k-token prefix.

With ``K > 0`` this runs once per executor iteration, after the iteration's
forward is queued. It walks the waiting first chunks that hold a suspended
cache, oldest reservation first (the order in which this rank first saw them
held, so each rank decides from its own state and no message is needed), and
for the first ``K`` of them within ``DEFAULT_MAX_TOKENS`` claimed
tokens (2,097,152; the first candidate always fits) calls
``KvCache.prefetch(GPU_LEVEL)`` when any of the cache's pages sits below the
GPU. The KV core migrates those pages to GPU slots through its copy engine and
leaves the cache suspended. The pages stay held: with a tier below the GPU they
remain evictable (so the resume gate and the room checks see them as available,
as before), and a page pushed down again is brought back on a later check
(every ``DEFAULT_REFRESH_ITERS`` iterations, 4). At
admission ``resume()`` finds the pages on the GPU and only locks them.

It changes where and when the same pages are copied, never their bytes, and no
scheduling decision reads it (bitwise by construction). It is independent of the PP
stage agreement's own timing (``TLLM_PP_STAGE_AGREE*``): it only reads which
caches are held. A summary line ``[kv-onboard-ahead]`` is logged every
``DEFAULT_LOG_S`` seconds (60).
"""

import os
import time
from collections import Counter
from typing import Callable, Dict, Iterable, List, Optional

from tensorrt_llm.logger import logger

ONBOARD_AHEAD_ENV = "TLLM_KV_ONBOARD_AHEAD"
DEFAULT_MAX_TOKENS = 2 * 1024 * 1024
DEFAULT_REFRESH_ITERS = 4
DEFAULT_LOG_S = 60.0


def _int_env(environ, name, default, lo):
    raw = environ.get(name, "").strip()
    if not raw:
        return default
    value = int(raw)
    if value < lo:
        raise ValueError(f"{name} must be >= {lo}, got {value}")
    return value


class OnboardAhead:
    """Per-rank state of the onboard-ahead step; see the module docstring."""

    def __init__(
        self,
        max_requests: int,
        max_tokens: int,
        refresh_iters: int,
        log_s: float,
        tag: str,
        gpu_level,
        pages_by_level: Callable,
    ):
        if max_requests <= 0:
            raise ValueError(f"max_requests must be positive, got {max_requests}")
        self.max_requests = max_requests
        self.max_tokens = max_tokens
        self.refresh_iters = refresh_iters
        self.log_s = log_s
        self.tag = tag
        self._gpu_level = gpu_level
        self._pages_by_level = pages_by_level
        self._iter = 0
        self._order = 0
        # (manager id, request id) -> [first-seen order, cache object id, iteration of the last check]
        self._seen: Dict[tuple, List[int]] = {}
        self.stats: Counter = Counter()
        self._levels: Counter = Counter()
        self._last_log = time.monotonic()

    @classmethod
    def from_env(cls, tag: str, environ=None) -> Optional["OnboardAhead"]:
        environ = os.environ if environ is None else environ
        k = _int_env(environ, ONBOARD_AHEAD_ENV, 0, 0)
        if k <= 0:
            return None
        from tensorrt_llm.runtime.kv_cache_manager_v2 import GPU_LEVEL, CacheLevel

        from .kv_cache_manager_v2 import _active_pages_by_cache_level

        obj = cls(
            k,
            DEFAULT_MAX_TOKENS,
            DEFAULT_REFRESH_ITERS,
            DEFAULT_LOG_S,
            tag,
            CacheLevel(GPU_LEVEL),
            _active_pages_by_cache_level,
        )
        logger.info(
            f"[kv-onboard-ahead] {tag}: on, {k} request(s), {obj.max_tokens} tokens, "
            f"refresh every {obj.refresh_iters} iteration(s)"
        )
        return obj

    def step(self, managers: Iterable, waiting_first_chunks: Iterable) -> None:
        """One iteration: onboard the held prefixes of the oldest waiting first chunks.

        ``managers``: the KV cache managers V2 to act on (target, and a separate
        draft pool if any); ``waiting_first_chunks``: the requests waiting for
        their first context chunk, in any order.
        """
        self._iter += 1
        start = time.perf_counter()
        managers = [
            m for m in managers if m is not None and getattr(m, "has_cache_tier_below_gpu", False)
        ]
        waiting = list(waiting_first_chunks)
        live = set()
        for mgr in managers:
            kv_map = mgr.kv_cache_map
            held = []
            for req in waiting:
                rid = req.py_request_id
                kv_cache = kv_map.get(rid)
                if kv_cache is None or kv_cache.status.name != "SUSPENDED":
                    continue
                key = (id(mgr), rid)
                live.add(key)
                entry = self._seen.get(key)
                if entry is None or entry[1] != id(kv_cache):
                    # New reservation, or a re-made one (lowered / re-claimed): check it now.
                    self._order += 1
                    entry = self._seen[key] = [
                        self._order if entry is None else entry[0],
                        id(kv_cache),
                        -1,
                    ]
                held.append((entry, kv_cache, rid))
            held.sort(key=lambda e: e[0][0])
            budget = self.max_tokens
            for n, (entry, kv_cache, rid) in enumerate(held):
                if n >= self.max_requests:
                    break
                depth = int(kv_cache.num_committed_tokens)
                if n and depth > budget:
                    self.stats["budget_stop"] += 1
                    break
                budget -= depth
                if entry[2] >= 0 and self._iter - entry[2] < self.refresh_iters:
                    continue
                entry[2] = self._iter
                counts = self._pages_by_level(kv_cache)
                self.stats["checks"] += 1
                if counts is not None and sum(counts[1:]) == 0:
                    self.stats["resident"] += 1
                    continue
                if kv_cache.prefetch(self._gpu_level):
                    self.stats["prefetched"] += 1
                    self.stats["prefetched_tokens"] += depth
                    if counts is not None:
                        for level, c in enumerate(counts[1:], start=1):
                            self._levels[level] += int(c)
                else:
                    self.stats["refused"] += 1
        for key in [k for k in self._seen if k not in live]:
            del self._seen[key]
        self.stats["host_us"] += int((time.perf_counter() - start) * 1e6)
        self.stats["iters"] += 1
        now = time.monotonic()
        if now - self._last_log >= self.log_s:
            self._last_log = now
            s = self.stats
            logger.info(
                f"[kv-onboard-ahead] {self.tag}: iters {s['iters']} checks {s['checks']} resident {s['resident']} "
                f"prefetched {s['prefetched']} ({s['prefetched_tokens']} tok; pages below GPU "
                + ",".join(f"L{lv}:{c}" for lv, c in sorted(self._levels.items()))
                + f") refused {s['refused']} budget_stop {s['budget_stop']} tracked {len(self._seen)} "
                f"host_ms {s['host_us'] / 1e3:.1f} ({s['host_us'] / 1e3 / max(s['iters'], 1):.3f}/iter)"
            )
