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
"""GPU architectures and memory floors for Mistral 5 Flash Modeling V2."""

from __future__ import annotations

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch

SM_100 = (10, 0)
SM_103 = (10, 3)
SM_107 = (10, 7)

SERVED = frozenset({SM_100, SM_103, SM_107})
SERVED_ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

# Full MXFP4-expert checkpoint occupies 240.52 GiB on disk across 77,432 tensors.
CHECKPOINT_WEIGHT_GIB = 240.52
# Minimum world size on 280 GiB-class GPUs (SM103 and >=240 GiB SM107).
MIN_WORLD_SIZE = 2
# Minimum world size on SM100 (~180-192 GiB B200/GB200) and <240 GiB SM107 GPUs.
MIN_WORLD_SIZE_SM100 = 4
# Per-GPU memory floor (GiB) required to admit 2-rank layouts on SM107.
MIN_FULL_LAYOUT_GIB = 240.0
# Minimum aggregate device memory (GiB) across ranks for weights plus runtime caches.
MIN_TOTAL_MEMORY_GIB = 280.0


def served(capability: tuple[int, int]) -> bool:
    """Return whether the compute capability is served by Phase-1 targets."""
    return capability in SERVED


def served_names() -> str:
    """Format served compute capabilities for diagnostics."""
    return ", ".join(f"SM{major}{minor}" for major, minor in sorted(SERVED))
