# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``BlobConfig``: the ``blob`` section of a store config (``mooncake_setup.load_store_config``)."""

from __future__ import annotations

from dataclasses import dataclass

from .keys import key_stem

__all__ = ["BlobConfig"]


@dataclass(frozen=True)
class BlobConfig:
    """How the backend cuts submissions into driver calls; the ``blob`` section of a store config.

    Attributes:
        key_prefix: The deployment's key namespace; matches ``[A-Za-z0-9_-]{1,64}``.
        workers: Store calls at once: the backend's threads, or a queued driver's own. Publishes
            take at most ``publish_workers`` of them. One Mooncake put does not fill the links,
            and each running get busy-polls a core.
        rows_per_batch: Most rows in one driver call; a queued driver cuts its calls by the same
            limits. A call prepares and maps its rows in Python for a few microseconds each,
            holding the GIL, so this bounds that stretch too.
        bytes_per_batch: Most payload bytes in one driver call. Larger calls return into Python
            fewer times per byte, and a busy executor thread makes each return wait for the GIL;
            but one call must end well inside the store's read lease (Mooncake: 10 s), and its
            submission holds every slot until the call returns, or for good when a get gives up
            on a transfer (TRANSFER_FAIL).
    """

    key_prefix: str = "trtllm-kv"
    workers: int = 4
    rows_per_batch: int = 256
    bytes_per_batch: int = 128 << 20

    def __post_init__(self) -> None:
        if not isinstance(self.key_prefix, str):
            raise ValueError(f"key_prefix must be a str, got {self.key_prefix!r}")
        key_stem(self.key_prefix)
        for name in ("workers", "rows_per_batch", "bytes_per_batch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an int of at least 1, got {value!r}")

    @property
    def publish_workers(self) -> int:
        """Store calls publishes may take at once: all but one when there are two or more, so a
        fetch then always finds one."""
        return max(1, self.workers - 1)
