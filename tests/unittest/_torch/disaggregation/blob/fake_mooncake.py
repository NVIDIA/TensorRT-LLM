# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A fake ``mooncake.store.MooncakeDistributedStore`` for the code that opens the SDK.

It implements only ``setup``, ``close`` and the two calls that mount and unmount a segment, and
records every call, so a call to any other SDK method fails with ``AttributeError``. Each answer is
an attribute a test may set (``setup_answer``, ``mount_answer``, ``unmount_answer``); 0 succeeds.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass


@dataclass(frozen=True)
class SdkCall:
    method: str
    args: tuple
    kwargs: dict


class FakeMooncakeStore:
    """See the module docstring."""

    def __init__(self) -> None:
        self.calls: list[SdkCall] = []
        self.setup_answer = 0
        self.mount_answer = 0  # allocate_and_mount_segment's "ret"
        self.unmount_answer = 0  # unmount_and_free_segment's
        self._lock = threading.Lock()

    def calls_to(self, method: str) -> list[SdkCall]:
        with self._lock:
            return [call for call in self.calls if call.method == method]

    # The SDK surface.

    def setup(self, *args, **kwargs) -> int:
        self._record("setup", args, kwargs)
        return self.setup_answer

    def close(self) -> int:
        self._record("close", (), {})
        return 0

    def allocate_and_mount_segment(self, size: int, protocol: str, location: str) -> dict:
        self._record("allocate_and_mount_segment", (size, protocol, location), {})
        mounted = self.mount_answer == 0
        return {
            "ret": self.mount_answer,
            "segment_ids": ["00000000-0000-0000-0000-000000000001"] if mounted else [],
            "allocated_size": size if mounted else 0,
        }

    def unmount_and_free_segment(self, segment_ids: list[str], grace_period_seconds: int) -> int:
        self._record("unmount_and_free_segment", (segment_ids, grace_period_seconds), {})
        return self.unmount_answer

    def _record(self, method: str, args: tuple, kwargs: dict) -> None:
        with self._lock:
            self.calls.append(SdkCall(method, args, kwargs))
