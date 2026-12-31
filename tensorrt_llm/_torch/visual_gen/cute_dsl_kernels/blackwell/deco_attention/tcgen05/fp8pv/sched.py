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
"""Work distribution of the attention kernel inside a launch (launch.py plans the two launches).

TileScheduler       the static tile scheduler over (Q tile pair, head, batch)
SplitTileScheduler  the split-KV scheduler: walks the KV pieces of the units of the last partial wave
LiveTileScheduler   the live units of a main launch with valid prefix lengths, in the order of the static scheduler
"""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.cute.typing import Int32
from cutlass.cutlass_dsl import extract_mlir_values, new_from_mlir_values
from cutlass.utils.static_persistent_tile_scheduler import WorkTileInfo

from ...constants import key_tiles
from ..valid_len import live_rows, query_len, valid_len

# Work tile positions after (m_block, 0, (h, b)): of a split launch, and of the valid length in a main launch
KV_BEGIN, KV_TILES, PART, NPARTS, SLOT_BASE, SPLIT_VALID_LEN = range(3, 9)
VALID_LEN = 3


def thread_group(size: int):
    return pipeline.CooperativeGroup(pipeline.Agent.Thread, size)


class TileSchedParams:
    def __init__(self, problem_shape_mhb, n_full):
        self.problem_shape_mhb = problem_shape_mhb
        self.n_full = n_full

    def _objs(self):
        """The fields in the order the constructor takes them."""
        return [self.problem_shape_mhb, self.n_full]

    def __extract_mlir_values__(self):
        values, self._values_pos = [], []
        for obj in self._objs():
            obj_values = extract_mlir_values(obj)
            values += obj_values
            self._values_pos.append(len(obj_values))
        return values

    def __new_from_mlir_values__(self, values):
        obj_list = []
        for obj, n_items in zip(self._objs(), self._values_pos):
            obj_list.append(new_from_mlir_values(obj, values[:n_items]))
            values = values[n_items:]
        return type(self)(*obj_list)


class TileScheduler:
    def __init__(self, params, current_work_linear_idx, grid_shape):
        self._params = params
        self._grid_shape = grid_shape
        self._current_work_linear_idx = current_work_linear_idx
        self._problem_shape_mhb = cute.make_layout(params.problem_shape_mhb)
        self._num_blocks = self._block_count(params)
        self.num_persistent_sm = cute.size(grid_shape)

    def _block_count(self, params):
        """The work items of the launch."""
        return params.n_full

    def get_current_work(self):
        is_valid = self._current_work_linear_idx < self._num_blocks
        blk_coord = self._problem_shape_mhb.get_hier_coord(self._current_work_linear_idx)
        # (m_block, 0, ((h_r=0, h), b))
        cur_tile_coord = (blk_coord[0], 0, (blk_coord[1], blk_coord[2]))
        return WorkTileInfo(cur_tile_coord, is_valid)

    def advance_to_next_work(self):
        self._current_work_linear_idx += self.num_persistent_sm

    def __extract_mlir_values__(self):
        return extract_mlir_values(self._current_work_linear_idx)

    def __new_from_mlir_values__(self, values):
        """This scheduler at another work position."""
        assert len(values) == 1
        idx = new_from_mlir_values(self._current_work_linear_idx, values)
        return type(self)(self._params, idx, self._grid_shape)


class LiveTileScheduler(TileScheduler):
    """The scheduler of a main launch with valid prefix lengths: the CTAs share the live units of the launch.

    * The CTA at position c of the grid takes the live units c, c + grid, ... in the order (batch, head, Q block pair).
    * Batch element b of n valid tokens has the live Q block pairs m < ceil(n / 256), rounded up to a multiple of
      `group` (2 where CTA pairs share K/V: both units of a pair are then live together), in every head; the launch
      holds the first n_full units of the static order, so the last head it reaches may hold fewer.
    * lens: (the addresses of the lengths (constants.Lens), the padded length of k, group). The valid length of a
      work item (VALID_LEN) is that of its keys.
    * State: the live index of the current unit, its batch element and that element's first live index (start,
      advance_to_next_work move it).
    """

    def __init__(self, params, current_work_linear_idx, grid_shape, lens, batch=None, base=None):
        super().__init__(params, current_work_linear_idx, grid_shape)
        self._lens = lens
        # the lengths are read as data that no thread writes (valid_len); own_loads() turns that off
        self._invariant = True
        self._batch = Int32(0) if batch is None else batch
        self._base = Int32(0) if base is None else base

    def _valid_len(self, b):
        """The valid keys of batch element b (the last element for a b past it)."""
        lens, seqlen, _ = self._lens
        return valid_len(
            lens.keys,
            cutlass.min(b, self._params.problem_shape_mhb[2] - 1),
            seqlen,
            self._invariant,
        )

    def _live(self, b):
        """Batch element b: (live Q block pairs per head, whole heads of the launch, live pairs of its partial head)."""
        m_all, h_all, _ = self._params.problem_shape_mhb
        lens, _, group = self._lens
        n = self._valid_len(b)
        # the Q block pairs below the valid queries, none without a valid key
        m_live = m_all
        if cutlass.const_expr(lens.queries is not None):
            n_q = query_len(
                lens,
                cutlass.min(b, self._params.problem_shape_mhb[2] - 1),
                m_all * 256,
                n,
                self._invariant,
            )
            m_live = cutlass.min((n_q + (256 * group - 1)) // (256 * group) * group, m_all)
        m_live = live_rows(lens, m_live, n)
        # the static order cuts the launch after n_full units: whole heads up to row_cut, m_cut pairs of that head
        row_cut = self._params.n_full // m_all
        m_cut = self._params.n_full - row_cut * m_all
        heads = cutlass.max(cutlass.min(row_cut - b * h_all, h_all), Int32(0))
        m_part = cutlass.select_(heads < h_all, cutlass.min(m_live, m_cut), Int32(0))
        m_part = cutlass.select_(row_cut >= b * h_all, m_part, Int32(0))
        return m_live, heads, m_part

    @cute.jit
    def _locate(self):
        """Move the batch element forward until it holds the current live index (or past the last element)."""
        b, base = self._batch, self._base
        n_batch = self._params.problem_shape_mhb[2]
        m_live, heads, m_part = self._live(b)
        while (b < n_batch) & (self._current_work_linear_idx >= base + heads * m_live + m_part):
            base = base + heads * m_live + m_part
            b = b + 1
            m_live, heads, m_part = self._live(b)
        self._batch, self._base = b, base

    def start(self):
        """The scheduler at the first work of the CTA."""
        self._locate()
        return self

    def get_current_work(self):
        is_valid = self._batch < self._params.problem_shape_mhb[2]
        m_live, heads, _ = self._live(self._batch)
        local = self._current_work_linear_idx - self._base
        h = local // cutlass.max(m_live, Int32(1))
        m = local - h * m_live
        # past the whole heads: the head the launch holds in part
        part = h >= heads
        h = cutlass.select_(part, heads, h)
        m = cutlass.select_(part, local - heads * m_live, m)
        # (m_block, 0, ((h_r=0, h), b), valid length of b)
        cur_tile_coord = (m, 0, (h, self._batch), self._valid_len(self._batch))
        return WorkTileInfo(cur_tile_coord, is_valid)

    def advance_to_next_work(self):
        self._current_work_linear_idx += self.num_persistent_sm
        self._locate()

    def __extract_mlir_values__(self):
        return extract_mlir_values([self._current_work_linear_idx, self._batch, self._base])

    def __new_from_mlir_values__(self, values):
        """This scheduler at another work position."""
        assert len(values) == 3
        idx, batch, base = new_from_mlir_values(
            [self._current_work_linear_idx, self._batch, self._base], values
        )
        new = type(self)(self._params, idx, self._grid_shape, self._lens, batch, base)
        new._invariant = self._invariant
        return new

    def own_loads(self):
        """This scheduler at the same work, reading every length with a load of its own."""
        new = self.__new_from_mlir_values__(self.__extract_mlir_values__())
        new._invariant = False
        return new


class SplitTileSchedParams(TileSchedParams):
    """Work items: n_full whole (Q-block pair, head, batch) units, then the tail units, each in n_parts KV ranges."""

    def __init__(self, problem_shape_mhb, n_full, n_parts, n_kv):
        super().__init__(problem_shape_mhb, n_full)
        self.n_parts = n_parts
        self.n_kv = n_kv

    def _objs(self):
        return [self.problem_shape_mhb, self.n_full, self.n_parts, self.n_kv]


class SplitTileScheduler(TileScheduler):
    """The split-KV scheduler: the whole units, then the KV pieces of the tail units.

    * lens: None, or (the addresses of the lengths (constants.Lens), the padded length of k). A unit of n valid keys
      then has the KV tiles below ceil(n / 128); its live pieces are those that hold one of them (they come first, and
      take the place of the unit's piece count in the work tile), the last one ending at the last of them.
    * The work of a piece that is not live, or of a unit without a valid query row, is not valid.
    """

    def __init__(self, params, current_work_linear_idx, grid_shape, lens=None):
        super().__init__(params, current_work_linear_idx, grid_shape)
        self._lens = lens

    def _block_count(self, params):
        """The whole units, then n_parts KV pieces of each remaining unit."""
        num_units = cute.size(self._problem_shape_mhb)
        return params.n_full + (num_units - params.n_full) * params.n_parts

    def get_current_work(self):
        idx = Int32(self._current_work_linear_idx)
        is_valid = idx < self._num_blocks
        n_full = Int32(self._params.n_full)
        n_parts = Int32(self._params.n_parts)
        n_kv = Int32(self._params.n_kv)
        is_split = idx >= n_full
        rel = cutlass.select_(is_split, idx - n_full, Int32(0))
        r = rel // n_parts
        part = cutlass.select_(is_split, rel - r * n_parts, Int32(0))
        nparts = cutlass.select_(is_split, n_parts, Int32(1))
        unit = cutlass.select_(is_split, n_full + r, idx)
        kv_begin = (part * n_kv) // nparts
        kv_end = ((part + 1) * n_kv) // nparts
        slot_base = r * n_parts
        blk_coord = self._problem_shape_mhb.get_hier_coord(unit)
        if self._lens is not None:
            lens, seqlen = self._lens
            b_len = cutlass.min(blk_coord[2], self._params.problem_shape_mhb[2] - 1)
            n = valid_len(lens.keys, b_len, seqlen)
            n_kv_live = key_tiles(n)
            # a unit with a query row below the valid queries, and a piece below n_kv_live (so a valid key)
            if cutlass.const_expr(lens.queries is not None):
                n_q = query_len(lens, b_len, self._params.problem_shape_mhb[0] * 256, n)
                is_valid = is_valid & (blk_coord[0] * 256 < n_q)
            is_valid = is_valid & (kv_begin < n_kv_live)
            kv_end = cutlass.min(kv_end, n_kv_live)
            # the pieces with kv_begin below n_kv_live
            nparts = (n_kv_live * nparts + n_kv - 1) // n_kv
        cur_tile_coord = (
            blk_coord[0],
            0,
            (blk_coord[1], blk_coord[2]),
            kv_begin,
            kv_end - kv_begin,
            part,
            nparts,
            slot_base,
        )
        if self._lens is not None:
            cur_tile_coord += (n,)
        return WorkTileInfo(cur_tile_coord, is_valid)

    def tiles_done(self):
        """Return the number of work items this CTA took before its current one (the first is at its block index
        after the n_full whole units, and each next one is num_persistent_sm further)."""
        first = cute.arch.block_idx()[0] + self._params.n_full
        return (Int32(self._current_work_linear_idx) - first) // self.num_persistent_sm

    def __new_from_mlir_values__(self, values):
        """This scheduler at another work position."""
        assert len(values) == 1
        idx = new_from_mlir_values(self._current_work_linear_idx, values)
        return type(self)(self._params, idx, self._grid_shape, self._lens)
