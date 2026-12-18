# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``refusal_backoff``: an opt-in mixin that stops re-claiming a page-refused first context chunk every pass.

Why. A context request's first chunk claims its whole reused prefix in ``prepare_context_cache``: the cache is created
or resumed, which locks every matched page, and ``resize_context`` then allocates the chunk's new pages. When that
allocation fails, the scheduler skips the request and the cache is suspended, which unlocks every page again. The next
pass repeats both. A lock/unlock cycle costs ~13.7 us of CUDA event calls per matched block on the owning rank's
host thread, and under attention DP the other ranks wait for it in the context-admission allgather. One refused
655k-token prefix (20,477 blocks) cost ~280 ms per pass in one capture. On served ctx logs, repeated
attempts are 24-25 % of first-chunk claims but 50-51 % of the claimed blocks (deep prefixes retried ~12 times each),
and the claimed blocks per step explain 81-85 % of the step-time residual.

What it does. On (``MUSESPARK_OPEN_DEP8_CTX_REFUSAL_BACKOFF=1``), a first chunk whose claim or allocation was refused
is not claimed again until pages could have been released on this manager. That is: another request's cache was freed
(``free_resources``) or suspended (``suspend_request``) since the refusal, or ``MAX_SKIPS`` passes went by (a safety
valve). Until then ``prepare_context_cache`` returns None without calling the image. The scheduler handles that like
the image's own refused claim (``_try_schedule_context_chunked``: page refusal, SKIP), and the request's suspended
cache is left as it is.

Scope and assumptions.
  * Only the first context chunk of a non-dummy request on a target manager; never a draft or estimation manager.
  * Preemption for pages must be off (``enable_recompute_pause`` False, or a cache tier below GPU), as on every DEP8
    ctx role. Otherwise a skipped pass could also skip a preemption the image would have attempted.
  * A refused request's own suspension does not count as a release.

Lossless. Admission TIMING may differ from the image's: a skipped pass is one where the image would have re-claimed,
been refused and released the same pages. When a request is admitted, the KV it gets and every output are the image's.
Off, every call forwards to the image's method (one attribute check).
"""

from __future__ import annotations

import os
from typing import Dict

from tensorrt_llm.logger import logger

from ...dispatch import TAG

ENV = "MUSESPARK_OPEN_DEP8_CTX_REFUSAL_BACKOFF"
#: Safety valve: a refused request is re-claimed after at most this many skipped passes even without a release.
MAX_SKIPS_ENV = "MUSESPARK_OPEN_DEP8_CTX_REFUSAL_BACKOFF_MAX_SKIPS"
MAX_SKIPS_DEFAULT = 8
#: One summary line at the first skipped claim and per this many after it, per manager (engagement evidence for the
#: role).
LOG_EVERY = 128


def refusal_backoff_enabled() -> bool:
    """Whether the environment asks for the refusal backoff."""
    return os.environ.get(ENV, "") == "1"


def _max_skips() -> int:
    raw = os.environ.get(MAX_SKIPS_ENV, "")
    value = int(raw) if raw else MAX_SKIPS_DEFAULT
    if value < 1:
        raise ValueError(f"{MAX_SKIPS_ENV} must be >= 1, got {raw!r}")
    return value


def _first_chunk(req) -> bool:
    return bool(getattr(req, "is_first_context_chunk", False)) and not (
        getattr(req, "is_dummy_request", False) or getattr(req, "is_dummy", False)
    )


class RefusalBackoffMixin:
    """Skips re-claiming a page-refused first chunk until a release (see the module docstring); passthrough when off."""

    def __init__(self, *args, **kwargs):
        self._rb_on = refusal_backoff_enabled()
        self._rb_max_skips = _max_skips() if self._rb_on else MAX_SKIPS_DEFAULT
        #: request id -> [release count at the refusal, consecutive skipped passes]
        self._rb_refused: Dict[int, list] = {}
        self._rb_releases = 0
        self._rb_refusals = 0
        self._rb_skips = 0
        self._rb_valve = 0
        self._rb_rank = -1
        super().__init__(*args, **kwargs)
        if self._rb_on and (
            getattr(self, "is_draft", False) or getattr(self, "is_estimating_kv_cache", False)
        ):
            self._rb_on = False
        if self._rb_on:
            mapping = getattr(self, "mapping", None)
            self._rb_rank = getattr(mapping, "tp_rank", -1) if mapping is not None else -1
            logger.info(
                f"{TAG} dep8 refusal_backoff on: {type(self).__name__} rank={self._rb_rank} "
                f"max_skips={self._rb_max_skips}"
            )

    def _rb_record(self, rid: int) -> None:
        self._rb_refused[rid] = [self._rb_releases, 0]
        self._rb_refusals += 1

    def prepare_context_cache(self, req, reuse_limit=None):
        if not self._rb_on or not _first_chunk(req):
            return super().prepare_context_cache(req, reuse_limit)
        rid = req.py_request_id
        state = self._rb_refused.get(rid)
        if state is not None:
            if self._rb_releases == state[0] and state[1] < self._rb_max_skips:
                state[1] += 1
                self._rb_skips += 1
                if self._rb_skips == 1 or self._rb_skips % LOG_EVERY == 0:
                    logger.info(
                        f"{TAG} dep8 refusal_backoff rank={self._rb_rank}: {self._rb_skips} claims skipped, "
                        f"{self._rb_refusals} refusals, {self._rb_valve} valve retries, {len(self._rb_refused)} waiting"
                    )
                return None
            if self._rb_releases == state[0]:
                self._rb_valve += 1
            del self._rb_refused[rid]
        reused = super().prepare_context_cache(req, reuse_limit)
        if reused is None:
            self._rb_record(rid)
        return reused

    def resize_context(self, req, num_tokens: int) -> bool:
        ok = super().resize_context(req, num_tokens)
        if self._rb_on and _first_chunk(req):
            if ok:
                self._rb_refused.pop(req.py_request_id, None)
            else:
                self._rb_record(req.py_request_id)
        return ok

    def suspend_request(self, req) -> None:
        if self._rb_on and req.py_request_id not in self._rb_refused:
            self._rb_releases += 1
        return super().suspend_request(req)

    def free_resources(self, request, *args, **kwargs):
        if self._rb_on:
            self._rb_refused.pop(request.py_request_id, None)
            self._rb_releases += 1
        return super().free_resources(request, *args, **kwargs)
