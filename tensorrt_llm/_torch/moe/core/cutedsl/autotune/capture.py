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
"""Match captured kernel tactics to the routing tile of each expert invocation."""

from abc import abstractmethod
from typing import Any

import torch

from tensorrt_llm._torch.autotuner import OptimizationProfile, TunableRunner
from tensorrt_llm._torch.locality_domain.autotune import LocalityDomainConcurrentTunableRunner


class RoutingTileRunner(TunableRunner):
    """An outer tactic selects the routing tile for the kernels that follow it."""

    # A per-call runner can fix its own replay tile without constraining later kernels.
    executed_tile: int | None = None

    @staticmethod
    @abstractmethod
    def _tile_sizes() -> list[int]:
        """Return the routing tiles that the expert kernels support."""

    def get_valid_tactics(
        self,
        inputs: list[torch.Tensor],
        profile: OptimizationProfile,
        **kwargs: object,
    ) -> list[int]:
        return self._tile_sizes()

    @staticmethod
    def tile_size_of(tactic: int | None) -> int:
        """Routing tile of ``tactic``; the fallback tactic runs 128-row tiles."""
        if isinstance(tactic, int) and tactic > 0:
            return tactic
        return 128


def _runner_tactics_match_tile_size(
    comb: list[tuple[TunableRunner, Any]],
    outer_runner_type: type,
    checked_runner_types: tuple[type, ...],
) -> bool:
    """Match each inner MMA tile to the routing tile of its own invocation.

    Capture lists each outer routing runner before its inner GEMMs, in launch order.
    A new outer runner ends the previous invocation, even across formats or chunks.
    """
    tile_size = None
    for runner, tactic in comb:
        if isinstance(runner, LocalityDomainConcurrentTunableRunner):
            runner = runner.op_runner
        if isinstance(runner, RoutingTileRunner) and runner.executed_tile is not None:
            # The fixed tile constrains this replay but not a later standalone kernel.
            if tactic != runner.executed_tile:
                return False
            tile_size = None
        elif isinstance(runner, outer_runner_type):
            tile_size = tactic
        elif isinstance(runner, RoutingTileRunner):
            # Another format starts a new layer or chunk in the same capture.
            tile_size = None
        elif tile_size is not None and isinstance(runner, checked_runner_types):
            mma_tiler_mn, *_ = tactic
            if mma_tiler_mn[0] != tile_size:
                return False
    return True
