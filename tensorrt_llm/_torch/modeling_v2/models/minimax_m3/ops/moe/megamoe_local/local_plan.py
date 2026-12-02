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
"""Host planning of the MiniMax-M3.1 MegaMoE local backend (``TrtllmCutedslMegaMoeLocalNvfp4Impl``).

The shared-expert placement around its launches (serial after the launch, or beside it on the aux stream with the pinned
CuTe DSL GEMM), and the deployments the backend cannot serve.

Pure Python with no torch dependency: everything here is integer bookkeeping that has to be identical on every rank.
"""

from __future__ import annotations

from typing import Optional, Tuple

#: Largest token bucket (rows per rank) whose MegaMoE launches run the shared expert after the routed launch instead of
#: beside it on the aux stream: every generation-phase bucket.
SHARED_SERIAL_MAX_ROWS = 1024
#: Token bucket (rows per rank) above which a shared expert beside the MegaMoE launch on the aux stream runs its MXFP8
#: linears on FlashInfer's CuTe DSL GEMM: every bucket that runs beside the launch.
SHARED_CORUN_PIN_ABOVE_ROWS = 32

NUM_DOMAINS = 2


def validate_corun_band(band: Tuple[int, int]) -> Tuple[int, int]:
    """``band`` as ``(LO, HI)`` rows per rank; raises unless ``0 <= LO < HI``."""
    low, high = int(band[0]), int(band[1])
    if not 0 <= low < high:
        raise ValueError(
            f"a co-run band must be LO:HI rows per rank with 0 <= LO < HI, got {band!r}"
        )
    return low, high


def shared_expert_serial(launch_bucket: Optional[int], band: Optional[Tuple[int, int]]) -> bool:
    """Whether a MegaMoE launch of token bucket ``launch_bucket`` (rows per rank) runs the shared expert serially.

    The test is on the launch's bucket, not its row count, so every batch that a captured bucket serves gets the
    same answer. A shared expert on the aux stream beside the persistent MegaMoE kernel can stall it, so every
    generation-phase bucket (up to ``SHARED_SERIAL_MAX_ROWS``) runs it serially; the co-run ``band`` ``(LO, HI)``
    keeps the aux stream for the buckets above LO up to HI. An unknown bucket runs serially.
    """
    if band is not None and launch_bucket is not None and band[0] < launch_bucket <= band[1]:
        return False
    return launch_bucket is None or launch_bucket <= SHARED_SERIAL_MAX_ROWS


def shared_corun_pin(launch_bucket: Optional[int]) -> bool:
    """Whether a shared expert beside a MegaMoE launch of token bucket ``launch_bucket`` (rows per rank) on the aux
    stream runs its MXFP8 linears on the pinned CuTe DSL GEMM.

    Only above ``SHARED_CORUN_PIN_ABOVE_ROWS`` rows per rank; smaller buckets keep the automatic backend choice. An
    unknown bucket (one launch at the full bucket) is pinned.
    """
    return launch_bucket is None or launch_bucket > SHARED_CORUN_PIN_ABOVE_ROWS


def vd_static_rejection(
    *,
    ep_size: int,
    num_experts: int,
    num_slots: int,
    moe_tp_size: int,
    eplb_enabled: bool,
    world_size: Optional[int] = None,
) -> Optional[str]:
    """Why the MegaMoE local backend cannot serve this deployment, or None if it can.

    A load balancer (static or dynamic) migrates the stock expert tensors, whose halves the backend keeps per
    locality domain, so any EPLB declines it.
    """
    if eplb_enabled:
        return "an expert load balancer is registered (static or dynamic EPLB)"
    if num_slots != num_experts:
        return f"num_slots={num_slots} differs from num_experts={num_experts} (redundant experts)"
    if moe_tp_size != 1:
        return f"moe_tp_size={moe_tp_size}; the split needs moe_tp_size == 1"
    if ep_size < 2:
        return f"ep_size={ep_size}; the split needs a multi-rank EP group"
    if num_experts % (NUM_DOMAINS * ep_size) != 0:
        return f"num_experts={num_experts} is not divisible by {NUM_DOMAINS} * ep_size={ep_size}"
    if world_size is not None and world_size != ep_size:
        return f"torch.distributed WORLD={world_size} differs from EP={ep_size}"
    return None
