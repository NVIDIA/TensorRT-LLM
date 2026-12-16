# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Tile scheduler of the PLPA attention kernels: the static FMHA scheduler, whose work items
also say which part of a split last wave of work tiles (`tail_plan`) and which packed query
tile a CTA takes."""

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, new_from_mlir_values

from ....helpers import fmha_helpers
from ....helpers.fmha_helpers import FmhaStaticTileScheduler, FmhaStaticTileSchedulerParams
from ....helpers.static_persistent_tile_scheduler import WorkTileInfo
from .tail_plan import TailPlan, check_cluster_ctas, tail_work


class PlpaTileSchedulerParams(FmhaStaticTileSchedulerParams):
    """Parameters of `PlpaTileScheduler`: those of the static FMHA scheduler, plus the
    compile-time description of the work items behind the full waves.

    :ivar tail_plan: The split of the last wave of work tiles, or None.
    :ivar cluster_ctas: CTAs per cluster of the launch. Read only with a `tail_plan`.
    :ivar packed_tail: (KV heads, query heads per KV head) when one packed query tile per KV
        head follows the work tiles of `problem_shape_mhb`, or None.
    """

    def __init__(
        self,
        is_persistent: bool,
        problem_shape_mhb: cute.Shape,
        *,
        tail_plan: TailPlan | None = None,
        cluster_ctas: int | None = None,
        packed_tail: tuple[int, int] | None = None,
        loc=None,
        ip=None,
    ):
        """
        :param is_persistent: Whether to use persistent kernel mode.
        :param problem_shape_mhb: Problem shape in (M, H, B) format.
        :param tail_plan: A `TailPlan`, or its nine values in order; None for no split.
        :param cluster_ctas: CTAs per cluster of the launch, a power of two. Required with a
            `tail_plan`.
        :param packed_tail: (KV heads, query heads per KV head), or None.
        :raises ValueError: `tail_plan` is of a mode that does not hold for `cluster_ctas`.
        """
        super().__init__(is_persistent, problem_shape_mhb, loc=loc, ip=ip)
        if tail_plan is not None:
            if not isinstance(tail_plan, TailPlan):
                tail_plan = TailPlan(*tail_plan)
            check_cluster_ctas(tail_plan, cluster_ctas)
        self.tail_plan = tail_plan
        self.cluster_ctas = cluster_ctas
        self.packed_tail = packed_tail

    def __new_from_mlir_values__(self, values):
        base = super().__new_from_mlir_values__(values)
        return PlpaTileSchedulerParams(
            base.is_persistent,
            base.problem_shape_mhb,
            tail_plan=self.tail_plan,
            cluster_ctas=self.cluster_ctas,
            packed_tail=self.packed_tail,
            loc=self._loc,
        )


class PlpaTileScheduler(FmhaStaticTileScheduler):
    """The static FMHA scheduler with work items for a split last wave of work tiles and for
    packed query tiles.

    A work item is `(query tile, (partial_slot, tail_head), (batch, head))`:

    - `partial_slot`: 0 for a whole work tile. Positive (an Int32) for a work tile of a split
      last wave: see `tail_plan.tail_work`. Always 0 without a `tail_plan`.
    - `tail_head`: 0 for a query tile of `problem_shape_mhb`. 1 + the KV head (an Int32) for
      the packed query tile of that KV head, whose query tile is 0, batch 0 and head the first
      query head of the KV head. Always 0 without `packed_tail`.
    """

    def get_current_work(self, *, loc=None, ip=None) -> WorkTileInfo:
        """
        Get information about the current work item.

        :return: WorkTileInfo containing the work item and its validity flag.
        :rtype: WorkTileInfo
        """
        is_valid = (
            self._current_work_linear_idx < self._num_blocks
            if self._is_persistent
            else self._is_first_block
        )

        blk_coord = (0, 0, 0)
        partial_slot = 0
        tail_head = 0
        if self._is_persistent:
            linear_idx = self._current_work_linear_idx
            if self._params.tail_plan is not None:
                linear_idx, partial_slot, is_valid = tail_work(
                    self._params.tail_plan,
                    self._params.cluster_ctas,
                    linear_idx,
                    self._blk_coord[0],
                    select=cutlass.select_,
                    int32=Int32,
                )
            blk_coord = self._problem_shape_mhb.get_hier_coord(linear_idx, loc=loc, ip=ip)
            if self._params.packed_tail is not None:
                kv_heads, group = self._params.packed_tail
                tail = linear_idx >= self._num_blocks
                kv_head = linear_idx - self._num_blocks
                tail_head = Int32(cutlass.select_(tail, kv_head + 1, Int32(0)))
                blk_coord = (
                    Int32(cutlass.select_(tail, Int32(0), blk_coord[0])),
                    Int32(cutlass.select_(tail, kv_head * group, blk_coord[1])),
                    Int32(cutlass.select_(tail, Int32(0), Int32(blk_coord[2]))),
                )
                if self._params.tail_plan is None:
                    is_valid = linear_idx < self._num_blocks + kv_heads
        else:
            blk_coord = self._blk_coord

        cur_tile_coord = (
            blk_coord[0],
            (partial_slot, tail_head),
            (blk_coord[1], blk_coord[2]),
        )

        return WorkTileInfo(cur_tile_coord, is_valid)

    def __new_from_mlir_values__(self, values):
        assert len(values) == 4
        new_current_work_linear_idx = new_from_mlir_values(
            self._current_work_linear_idx, [values[0]]
        )
        new_blk_coord = new_from_mlir_values(self._blk_coord, values[1:4])
        return PlpaTileScheduler(
            self._params, new_current_work_linear_idx, new_blk_coord, self._grid_shape
        )


@cute.jit
def stream_fragment_index(first_key, key_tiles, span, period):
    """The number of the fragment that begins at key tile `first_key` of the stream of a
    STREAM tail plan. Fragments are the pieces between successive boundaries of the stream,
    numbered from 0."""
    # The unique boundaries are the union of output and cluster boundaries.
    return first_key // key_tiles + first_key // span - first_key // period


def create_plpa_tile_scheduler(
    params: PlpaTileSchedulerParams,
    blk_coord: cute.Coord,
    grid_shape: cute.Shape,
) -> PlpaTileScheduler:
    """
    Create the scheduler of the CTA at `blk_coord` in a grid of `grid_shape`.
    """
    return PlpaTileScheduler(params, blk_coord[0], blk_coord, grid_shape)


def compute_grid(
    o_shape: cute.Shape,
    cta_tiler: tuple[int, int, int],
    is_persistent: bool,
    *,
    tail_plan: TailPlan | None = None,
    cluster_ctas: int | None = None,
    packed_tail: tuple[int, int] | None = None,
) -> tuple[PlpaTileSchedulerParams, tuple[int, int, int]]:
    """
    The scheduler parameters and the grid shape `fmha_helpers.compute_grid` gives for
    `o_shape`, `cta_tiler` and `is_persistent`, the parameters carrying `tail_plan`,
    `cluster_ctas` and `packed_tail` (see `PlpaTileSchedulerParams`). The grid shape does not
    depend on those three.
    """
    base, grid = fmha_helpers.compute_grid(o_shape, cta_tiler, is_persistent)
    params = PlpaTileSchedulerParams(
        base.is_persistent,
        base.problem_shape_mhb,
        tail_plan=tail_plan,
        cluster_ctas=cluster_ctas,
        packed_tail=packed_tail,
    )
    return params, grid
