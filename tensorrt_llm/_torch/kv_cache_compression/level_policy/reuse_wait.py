# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An opt-in admission rule as a level policy: wait for room in the low-precision GPU level.

A new request whose reused history sits in low-precision levels below the GPU has those pages copied up
into gpu.lo and read there. When gpu.lo cannot take them because other running requests read their own
pages there, the engine decodes the rest into gpu.hi (today's behaviour, and the default). A user who
prefers the request to wait names this policy: ``on_admission`` answers False until gpu.lo has the room,
nothing is locked there any more, or the manager stops asking. It is the only place a request waits for a
precision reason, and only because the user chose it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict

from .base import AdmissionInfo, KvLevelPolicy
from .level_api import GPU_LO

if TYPE_CHECKING:
    from ...pyexecutor.llm_request import LlmRequest


class WaitForLowGpuRoomPolicy(KvLevelPolicy):
    """Hold a new request back while gpu.lo has no room for the low-precision history it reuses."""

    requires_levels = (GPU_LO,)

    def __init__(self, config, *, pretrained_config=None, model_engine=None) -> None:
        super().__init__(config, pretrained_config=pretrained_config, model_engine=model_engine)
        self.waited_requests = 0
        self.wait_passes = 0

    def on_admission(self, request: "LlmRequest", info: AdmissionInfo, **kwargs) -> bool:
        levels = {level.name: level for level in self.kv.levels()}
        low = levels[GPU_LO]
        # Only low-precision pages below the GPU come up into gpu.lo; a high-precision page returns to gpu.hi.
        tokens = sum(
            int(count)
            for name, count in info.reused_tokens_by_level.items()
            if name in levels and levels[name].precision == "lo" and levels[name].index > low.index
        )
        need = -(-tokens // self.kv.tokens_per_block)
        if need == 0 or not low.pool_groups:
            return True
        page_bytes = max(1, low.quota_bytes // max(1, self._slots(low)))
        available = (low.free_bytes + low.evictable_bytes) // page_bytes
        locked = self._slots(low) - available
        if need <= available or locked == 0:
            return True
        if info.vetoes_so_far == 0:
            self.waited_requests += 1
        self.wait_passes += 1
        return False

    @staticmethod
    def _slots(level) -> int:
        """Slots of the pool group the level's byte counts are for."""
        for pool_group in level.pool_groups:
            if pool_group.page_bytes and pool_group.slots * pool_group.page_bytes == level.quota_bytes:
                return int(pool_group.slots)
        return 0

    def stats(self) -> Dict[str, object]:
        return {"admission_waited_requests": self.waited_requests, "admission_wait_passes": self.wait_passes}
