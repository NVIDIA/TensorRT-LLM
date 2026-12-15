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
"""Layer-wise host-KV onboarding for one KVCacheManagerV2.

A context resume of an armed manager defers its host->GPU copies. ``flush`` issues them in
layer order on the core's dedicated high-priority stream and records one event per layer, so
the execution stream no longer waits for the whole migration (nor for the offloads that freed
its GPU slots): attention for layer ``i`` waits only for layer ``i``'s copies
(``wait_layer``), and the forward overlaps the transfer. The last target layer's wait retires
every event, so whatever runs after the target forward (a drafter on draft layers of the same
manager, the sampler, a KV transfer) sees complete pages.

The manager is armed only for a model whose attention calls
``KVCacheManagerV2.wait_layer_onboarded`` before it reads each layer's cache
(``RuntimeHooks.kv_layerwise_onboard``). The C++ core keeps every other reader correct by
issuing pending copies before it reads, moves or drops a pending page.
"""

from __future__ import annotations

from typing import Mapping, Optional

import torch

# One event per layer: the first layer's readers wait for the least data.
LAYERWISE_ONBOARD_GROUPS = 1 << 20


class LayerwiseOnboard:
    """Per-manager driver of the core's deferred, layer-ordered onboarding."""

    def __init__(
        self,
        impl,
        layer_offsets: Mapping[int, int],
        last_target_layer: Optional[int],
        layer_groups: int = LAYERWISE_ONBOARD_GROUPS,
    ):
        self._impl = impl
        self._layer_offsets = layer_offsets
        self._last_target_layer = last_target_layer
        # A deferred resume happened since the last flush: its copies are not issued yet.
        self.deferred = False
        # Issued copies have per-layer events no wait_all has retired.
        self.pending = False
        impl.set_layerwise_onboard(True, layer_groups)

    def note_deferred(self) -> None:
        """Record a deferred resume (successful or not); its copies wait for the next flush."""
        self.deferred = True

    def flush(self, stream: int) -> None:
        """Issue the deferred copies; ``stream`` waits only for whole-page copies into private slots.

        Events left by a step whose forward did not reach the last target layer are retired on
        ``stream`` first, so they cannot pile up; that step's copies are then waited for whole.
        """
        if not (self.deferred or self.pending):
            return
        if self.pending:
            self.wait_all(stream)
        issued = self._impl.flush_onboard(stream)
        self.deferred = False
        if issued or self._impl.has_onboard_events:
            self.pending = True

    def wait_layer(self, layer_idx: int, stream: Optional[int] = None) -> None:
        """Order ``stream`` (a CUDA stream handle; None: the current stream) after ``layer_idx``'s copies."""
        if not (self.pending or self.deferred):
            return
        if torch.cuda.is_current_stream_capturing():
            # A stream under capture cannot wait for an event recorded outside it. Captured
            # readers run on decode steps, which never defer.
            return
        if stream is None:
            stream = torch.cuda.current_stream().cuda_stream
        if self.deferred:
            # A deferred resume after the step's flush: issue it before anything reads.
            self.flush(stream)
        if not self.pending:
            return
        offset = self._layer_offsets.get(layer_idx)
        if offset is not None:
            self._impl.wait_layer_onboard(offset, stream)
        if self._last_target_layer is not None and layer_idx == self._last_target_layer:
            self.wait_all(stream)

    def wait_all(self, stream: int) -> None:
        """Flush, make ``stream`` wait for every copy, and retire the per-layer events."""
        self._impl.wait_all_onboard(stream)
        self.pending = False
        self.deferred = False
