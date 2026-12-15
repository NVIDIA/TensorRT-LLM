# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packed KDA prefill schedule shared by the engine and Modeling V2 targets."""

from collections.abc import Sequence
from itertools import accumulate

import torch

from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.device_copy import CopySite, snapshot_host


class KdaPrefillSchedule:
    """Keep both int32 rows 16-byte aligned at stable addresses across graph replays."""

    def __init__(self, max_batch_size: int) -> None:
        self._max_batch_size = max_batch_size
        width = (max_batch_size + 4) // 4 * 4
        self._table = torch.zeros((2, width), dtype=torch.int32, device="cuda")
        self._host = torch.zeros((2, width), dtype=torch.int32, device="cpu")

    @property
    def device(self) -> torch.device:
        return self._table.device

    def prepare(self, lengths: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return longest-first sequence order and cumulative chunk counts in batch order."""
        n = len(lengths)
        if n > self._max_batch_size:
            raise ValueError(
                f"KDA prefill batch size {n} exceeds max_batch_size={self._max_batch_size}"
            )
        if n:
            rows = self._host.numpy()
            rows[0, :n] = sorted(range(n), key=lambda i: (-lengths[i], i))
            rows[0, n:] = 0
            rows[1, : n + 1] = list(
                accumulate(((length + 15) // 16 for length in lengths), initial=0)
            )
            rows[1, n + 1 :] = 0
            device_copy.copy(CopySite.KDA_SCHEDULE, self._table, self._host, snapshot=snapshot_host)
        return self._table[0, :n], self._table[1, : n + 1]
