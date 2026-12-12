# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded background disposal of retired multimodal payload references."""

from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore


class MultimodalDataReleaser:
    """Move payload destruction off the executor while bounding retained batches.

    The caller detaches references after completing normal request/cache cleanup.
    No tensor contents are modified and no device work is submitted here. Tensor
    users retain responsibility for stream ordering and ``record_stream``.
    """

    def __init__(self, max_pending: int = 8) -> None:
        if max_pending <= 0:
            raise ValueError("max_pending must be positive")
        self._slots = BoundedSemaphore(max_pending)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="multimodal-release")

    def release(self, values: list[object]) -> None:
        """Consume detached references, synchronously when full or closed."""
        if not self._slots.acquire(blocking=False):
            values.clear()
            return
        try:
            self._pool.submit(self._release, values)
        except RuntimeError:
            # A closed pool cannot accept more references.
            self._slots.release()
            values.clear()

    def _release(self, values: list[object]) -> None:
        try:
            values.clear()
        finally:
            self._slots.release()

    def close(self) -> None:
        """Wait for all retired references before model/allocator teardown."""
        self._pool.shutdown(wait=True)
