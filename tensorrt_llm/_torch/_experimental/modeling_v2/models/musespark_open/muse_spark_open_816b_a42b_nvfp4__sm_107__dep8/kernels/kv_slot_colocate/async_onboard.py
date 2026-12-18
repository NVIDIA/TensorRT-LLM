# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``async_onboard``: an opt-in mixin that runs the KV cache resume of context admission on a side stream.

Why. ``KVCacheManagerV2._resume_and_restore`` activates a request's cache with ``kv_cache.resume(<execution stream>)``.
For a first context chunk whose reused prefix sits in the host tier, that call enqueues the host -> GPU page copies (and
the GPU -> host offloads that free room for them) on the execution stream, at admission time. Under the overlap
scheduler admission runs while the previous forward is still on the GPU, so the copies land between that forward and the
next one and delay the next forward on this rank; under attention DP the other ranks then wait for it at the first
all-to-all. A request onboards its whole reused prefix on one rank (~4 GiB of FP8 global KV at ~120k tokens).

What it does. On (``MUSESPARK_OPEN_DEP8_CTX_ASYNC_ONBOARD=1``), the resume of a suspended cache is issued on a
per-manager side stream instead, so the copies start at once and overlap the forward in flight. The cache is then set
back to the execution stream. For an ACTIVE cache the setter (``KvCache::setCudaStream``) records an event on the side
stream and makes the execution stream wait for it, so every later forward that reads these pages runs after the copies.
Slot hazards with other caches (pages freed or evicted by them on the execution stream) are ordered by the manager's
per-slot ready events, which it applies whichever stream a resume runs on. A refused or failed resume leaves the cache
SUSPENDED; the setter then only records the stream. Already-active caches are untouched.

Lossless. The pages, the bytes copied and the copy kernels are the image's; only the stream the copies run on changes,
so the KV and every output are bitwise those of the image.

Scope. The target and draft managers of the role whose environment sets the variable (the ctx role). Not the
KV-budget estimation manager. Off, every call forwards to the image's method (one attribute check).
"""

from __future__ import annotations

import os
from typing import Any

from tensorrt_llm.logger import logger

from ...dispatch import TAG

ENV = "MUSESPARK_OPEN_DEP8_CTX_ASYNC_ONBOARD"
#: One summary line per this many side-stream resumes per manager (engagement evidence).
LOG_EVERY = 4096


def async_onboard_enabled() -> bool:
    """Whether the environment asks for side-stream resumes."""
    return os.environ.get(ENV, "") == "1"


class AsyncOnboardMixin:
    """``_resume_and_restore`` on a side stream when enabled (see the module docstring); a passthrough otherwise."""

    def __init__(self, *args, **kwargs):
        self._ao_on = async_onboard_enabled()
        self._ao_stream = None
        self._ao_resumes = 0
        self._ao_refused = 0
        super().__init__(*args, **kwargs)
        if self._ao_on and getattr(self, "is_estimating_kv_cache", False):
            self._ao_on = False
        if self._ao_on:
            mapping = getattr(self, "mapping", None)
            rank = getattr(mapping, "tp_rank", -1) if mapping is not None else -1
            logger.info(
                f"{TAG} dep8 async_onboard on: {type(self).__name__} rank={rank} "
                f"draft={bool(getattr(self, 'is_draft', False))}"
            )

    def _ao_side_stream(self) -> Any:
        """The manager's side stream, created on the execution stream's device at first use."""
        if self._ao_stream is None:
            import torch

            self._ao_stream = torch.cuda.Stream(device=self._stream.device)
        return self._ao_stream

    def _resume_and_restore(self, req_id: int, kv_cache) -> bool:
        if not self._ao_on or kv_cache.is_active:
            return super()._resume_and_restore(req_id, kv_cache)
        side = self._ao_side_stream()
        resumed = False
        try:
            resumed = kv_cache.resume(side.cuda_stream)
        finally:
            # Back on the execution stream. ACTIVE (resumed): the execution stream waits for the side stream's
            # copies. SUSPENDED (refused, or the resume raised and rolled back): the stream is only recorded.
            kv_cache.cuda_stream = self._stream.cuda_stream
        if not resumed:
            self._ao_refused += 1
            return False
        self._restore_page_index_bufs(req_id, kv_cache)
        self._ao_resumes += 1
        if self._ao_resumes % LOG_EVERY == 0:
            logger.info(
                f"{TAG} dep8 async_onboard: {self._ao_resumes} resumes on the side stream, "
                f"{self._ao_refused} refused ({type(self).__name__})"
            )
        return True
