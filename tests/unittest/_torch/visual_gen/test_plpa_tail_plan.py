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
"""The split of the last wave of work tiles of the PLPA attention kernels (`tail_plan.py`), on
the CPU: `tail_work` runs on numpy scalars for every CTA and wave of a plan, and its work items
are checked against what the code that consumes them does with them. No DSL and no GPU.

The consumers, all under `cute_dsl_kernels/blackwell/plpa/` (restated below as `_key_range`,
`_partial_tile` and `_merge_reads`, because their modules import the DSL):

- C1, the scheduler (`PlpaTileScheduler` in `kernels/tile_scheduler.py`, which advances as
  `FmhaStaticTileScheduler` does) with the grid of `plan.grid` CTAs the kernels launch: CTA `c`
  asks for the linear work indices `c`, `c + plan.grid`, `c + 2 * plan.grid`, ...
- C2, the loops over work items, `while work.is_valid_tile` in every warp role of the three
  kernels: a CTA stops at its first invalid item.
- C3, `key_tile_range` of the kernel classes in `kernels/fp8_short.py`, `kernels/fp8_long.py`
  and `kernels/nvfp4_attention.py` (the same code in the three): the key tiles of a work item
  from its partial slot and the number of key tiles, which is the `key_tiles` the launchers
  (`fp8.py`, `nvfp4.py`) build the plan with.
- C4, the store of partial rows, `store_tiles` of the FP8 kernels and `finish_tile` of the NVFP4
  kernel: a work item with a positive partial slot writes one 256-row tile of the buffer of
  partial rows, tile `slot - 1`, or in STREAM tile `2 * stream_fragment_index(slot - 1) +
  (CTA & 1)`. The launchers allocate `plan[7]` tiles.
- C5, `_merge_tail` of the three kernel modules, one CTA column per work tile of the last wave:
  for work tile `t` of the last wave it reads the tiles `part * plan.tail_ctas + t` for every
  `part < plan.splits`, or in STREAM the tiles `2 * fragment + (t & 1)` of the fragments of its
  output cluster, at most `plan.splits` of them, and writes the output rows of work tile
  `plan.full_ctas + t`.
- C6, the K/V load with multicast (`_multicast_packed_kv` of the FP8 kernels, `kv_multicast` of
  the NVFP4 kernel): the first CTA of a cluster loads every key tile for all CTAs of the cluster.

The invariants, each a test below:

- I1 `test_full_waves_are_whole_work_tiles`: below `plan.full_ctas` a work item is the linear
  index itself, with partial slot 0 and valid, for every CTA (C1).
- I2 `test_every_cta_runs_out_of_work`: over the waves of the last wave a CTA's items are valid,
  then invalid for good, so that stopping at the first invalid one skips no work, and no CTA has
  work from the third wave on (C2).
- I3 `test_partial_tiles_are_distinct_and_inside_the_buffer`: no two valid items of the last
  wave write the same tile of partial rows, and every tile lies inside the buffer (C4).
- I4 `test_merge_reads_exactly_the_tiles_written`: the tiles written are exactly the tiles the
  merge reads, so every work tile of the last wave gets all its parts, and each tile was written
  for the work tile whose output the merge adds it to (C4, C5).
- I5 `test_every_key_tile_is_attended_once`: for every work tile of the last wave, the key tile
  ranges of its items cover the key tiles once each (C3).
- I6 `test_cluster_shares_validity_and_keys`: the CTAs of a launch cluster have, at every wave,
  the same validity and the same key tile range (C6).

Not covered: the KV head and the query rows of a work item (they come from the layout of the
work tiles and from `packed_tail`, in the DSL scheduler), and the choice of the plan itself.

`REAL_PLANS` are the values the `tail_config` functions of the kernel modules return, worked out
by hand because those modules import the DSL; the call is next to each plan, with the arguments
(SMs, batch, 256-row query tiles per head, query heads, KV heads, key tiles, packed query tail).
No `tail_config` returns a STREAM plan. `STREAM_PLAN` and `STREAM_PLAN_IDLE` are built by hand
to meet what C3, C4 and C5 need of one: `span <= key_tiles`, the intervals of the launch
clusters reach the end of the stream, `period` the least common multiple of `span` and
`key_tiles`, `splits` the most fragments of one output cluster and `partial_tiles` two per
fragment. They pin the arithmetic of the mode, not a plan a launcher makes.
"""

import importlib.util
import pathlib
from collections import defaultdict

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_only


def _load_tail_plan():
    source = (
        pathlib.Path(__file__).resolve().parents[4]
        / "tensorrt_llm/_torch/visual_gen/cute_dsl_kernels/blackwell/plpa/kernels/tail_plan.py"
    )
    spec = importlib.util.spec_from_file_location("_plpa_tail_plan_under_test", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tail_plan = _load_tail_plan()
TailMode = tail_plan.TailMode
TailPlan = tail_plan.TailPlan

# (plan, CTAs per cluster of the kernel)
REAL_PLANS = [
    # fp8_short.tail_config(148, 1, 20, 16, 16, 54, False): 2 of the 74 clusters idle.
    pytest.param(TailPlan(148, 296, 24, 6, 0, 54, 1, 144, -1), 2, id="slices-fp8_short"),
    # fp8_long.tail_config(148, 1, 20, 16, 16, 40, False): 1 of the 37 clusters idle.
    pytest.param(TailPlan(148, 296, 24, 6, 0, 40, 1, 144, -1), 4, id="slices-fp8_long"),
    # nvfp4_attention.tail_config(148, 1, 20, 16, 16, 40, False): 14 of the 74 clusters idle.
    pytest.param(TailPlan(148, 296, 24, 5, 0, 40, 1, 120, -1), 2, id="slices-nvfp4"),
    # nvfp4_attention.tail_config(148, 1, 3, 64, 8, 40, True)
    pytest.param(TailPlan(148, 148, 52, 2, 0, 40, 1, 104, -1), 2, id="slices-nvfp4-packed"),
    # fp8_short.tail_config(148, 1, 14, 16, 16, 54, False)
    pytest.param(TailPlan(148, 148, 76, 2, 0, 54, 1, 152, 34), 2, id="helpers-34-single"),
    # fp8_short.tail_config(148, 1, 10, 24, 24, 54, False)
    pytest.param(TailPlan(148, 148, 92, 2, 0, 54, 1, 184, 10), 2, id="helpers-10-single"),
    # fp8_short.tail_config(148, 1, 41, 6, 3, 30, False)
    pytest.param(TailPlan(148, 148, 98, 2, 0, 30, 1, 196, 1), 2, id="helpers-1-single"),
    # fp8_short.tail_config(12, 1, 10, 2, 2, 16, False)
    pytest.param(TailPlan(12, 12, 8, 2, 0, 16, 1, 16, 0), 2, id="helpers-0-single"),
]
# 8 clusters of 8 key tiles over 3 output clusters of 20: the fragments begin at key tiles 0, 8,
# 16, 20, 24, 32, 40, 48 and 56 of the stream, 40 is a boundary of both kinds, and the interval
# of the last cluster runs past the end of the stream.
STREAM_PLAN = TailPlan(
    grid=16,
    full_ctas=16,
    tail_ctas=6,
    splits=3,
    span=8,
    key_tiles=20,
    period=40,
    partial_tiles=18,
    single_helpers=-1,
)
# The same with 12 clusters over 4 output clusters: the fragments go on at 60, 64 and 72, and
# the last two clusters begin at and behind the end of the stream.
STREAM_PLAN_IDLE = STREAM_PLAN._replace(grid=24, full_ctas=24, tail_ctas=8, partial_tiles=24)
PLANS = REAL_PLANS + [
    pytest.param(STREAM_PLAN, 2, id="stream-hand-built"),
    pytest.param(STREAM_PLAN_IDLE, 2, id="stream-hand-built-idle-clusters"),
]
# Waves behind the full ones to walk: no mode has work past the second.
WAVES = 4


def _work(plan, cluster_ctas, cta, linear_idx):
    """`tail_work` on numpy scalars, as Python values."""
    work, slot, valid = tail_plan.tail_work(
        plan,
        cluster_ctas,
        np.int32(linear_idx),
        np.int32(cta),
        select=lambda condition, if_true, if_false: if_true if condition else if_false,
        int32=np.int32,
    )
    return int(work), int(slot), bool(valid)


def _tail_items(plan, cluster_ctas):
    """The items of the last wave each CTA reaches (C1, C2): (cta, wave, work tile, slot)."""
    items = []
    for cta in range(plan.grid):
        for wave in range(WAVES):
            work, slot, valid = _work(
                plan, cluster_ctas, cta, plan.full_ctas + wave * plan.grid + cta
            )
            if not valid:
                break
            items.append((cta, wave, work, slot))
    return items


def _stream_fragment_index(plan, first_key):
    """`stream_fragment_index` of `kernels/tile_scheduler.py`."""
    return first_key // plan.key_tiles + first_key // plan.span - first_key // plan.period


def _key_range(plan, slot):
    """C3 for a positive slot: (first key tile, end)."""
    key_tiles = plan.key_tiles
    if plan.mode is TailMode.STREAM:
        fragment = slot - 1
        first = fragment % key_tiles
        return first, min(first + plan.span - fragment % plan.span, key_tiles)
    part = (slot - 1) // plan.tail_ctas
    if plan.mode is TailMode.SLICES:
        return part * key_tiles // plan.splits, (part + 1) * key_tiles // plan.splits
    output_cluster = ((slot - 1) % plan.tail_ctas) // 2
    if output_cluster < plan.single_helpers:
        middle = (key_tiles + 1) // 2
    else:
        middle = (2 * key_tiles + 2) // 3
    return (0, middle) if part == 0 else (middle, key_tiles)


def _partial_tile(plan, cta, slot):
    """C4: the tile of the buffer of partial rows an item writes."""
    if plan.mode is TailMode.STREAM:
        return 2 * _stream_fragment_index(plan, slot - 1) + (cta & 1)
    return slot - 1


def _merge_reads(plan, tail):
    """C5: the tiles the merge reads for work tile `tail` of the last wave."""
    if plan.mode is TailMode.STREAM:
        first_key = (tail // 2) * plan.key_tiles
        first = _stream_fragment_index(plan, first_key)
        end = _stream_fragment_index(plan, first_key + plan.key_tiles)
        assert end - first <= plan.splits
        return [2 * (first + part) + (tail & 1) for part in range(end - first)]
    return [part * plan.tail_ctas + tail for part in range(plan.splits)]


@pytest.mark.parametrize("plan, cluster_ctas", PLANS)
def test_full_waves_are_whole_work_tiles(plan, cluster_ctas):
    for linear_idx in range(plan.full_ctas):
        cta = linear_idx % plan.grid
        assert _work(plan, cluster_ctas, cta, linear_idx) == (linear_idx, 0, True)


@pytest.mark.parametrize("plan, cluster_ctas", PLANS)
def test_every_cta_runs_out_of_work(plan, cluster_ctas):
    for cta in range(plan.grid):
        valid = [
            _work(plan, cluster_ctas, cta, plan.full_ctas + wave * plan.grid + cta)[2]
            for wave in range(WAVES)
        ]
        assert valid == sorted(valid, reverse=True), f"CTA {cta} has work after a gap: {valid}"
        assert not any(valid[2:]), f"CTA {cta} has work past the second wave: {valid}"


@pytest.mark.parametrize("plan, cluster_ctas", PLANS)
def test_partial_tiles_are_distinct_and_inside_the_buffer(plan, cluster_ctas):
    items = _tail_items(plan, cluster_ctas)
    assert all(slot > 0 for _, _, _, slot in items)
    tiles = [_partial_tile(plan, cta, slot) for cta, _, _, slot in items]
    assert len(set(tiles)) == len(tiles)
    assert min(tiles) >= 0 and max(tiles) < plan.partial_tiles


@pytest.mark.parametrize("plan, cluster_ctas", PLANS)
def test_merge_reads_exactly_the_tiles_written(plan, cluster_ctas):
    # The work tile of the last wave whose output the merge adds each tile to.
    reader = {}
    for tail in range(plan.tail_ctas):
        for tile in _merge_reads(plan, tail):
            assert tile not in reader
            reader[tile] = tail
    written = {}
    for cta, _, work, slot in _tail_items(plan, cluster_ctas):
        written[_partial_tile(plan, cta, slot)] = work - plan.full_ctas
    assert written == reader


@pytest.mark.parametrize("plan, cluster_ctas", PLANS)
def test_every_key_tile_is_attended_once(plan, cluster_ctas):
    ranges = defaultdict(list)
    for _, _, work, slot in _tail_items(plan, cluster_ctas):
        ranges[work - plan.full_ctas].append(_key_range(plan, slot))
    assert sorted(ranges) == list(range(plan.tail_ctas))
    for tail, parts in ranges.items():
        parts.sort()
        assert parts[0][0] == 0 and parts[-1][1] == plan.key_tiles, f"work tile {tail}: {parts}"
        for (_, end), (first, _) in zip(parts, parts[1:]):
            assert end == first, f"work tile {tail}: {parts}"


@pytest.mark.parametrize("plan, cluster_ctas", PLANS)
def test_cluster_shares_validity_and_keys(plan, cluster_ctas):
    for cluster in range(plan.grid // cluster_ctas):
        for wave in range(WAVES):
            seen = set()
            for cta in range(cluster * cluster_ctas, (cluster + 1) * cluster_ctas):
                _, slot, valid = _work(
                    plan, cluster_ctas, cta, plan.full_ctas + wave * plan.grid + cta
                )
                seen.add(_key_range(plan, slot) if valid else None)
            assert len(seen) == 1, f"cluster {cluster}, wave {wave}: {seen}"


def test_plan_is_the_nine_tuple_the_launchers_index():
    plan = TailPlan(148, 296, 24, 6, 0, 54, 1, 144, -1)
    assert len(plan) == 9
    assert plan[0] == plan.grid and plan[7] == plan.partial_tiles
    # The arguments `launch_merge_tail` takes from the plan, in its order.
    assert plan[1:7] == (
        plan.full_ctas,
        plan.tail_ctas,
        plan.splits,
        plan.span,
        plan.key_tiles,
        plan.period,
    )
    assert plan.mode is TailMode.SLICES
    assert plan._replace(single_helpers=0).mode is TailMode.HELPERS
    assert plan._replace(span=8, period=216).mode is TailMode.STREAM
    assert plan._replace(span=8, period=216, single_helpers=3).mode is TailMode.STREAM


@pytest.mark.parametrize("mode", list(TailMode))
def test_modes_with_pairs_of_ctas_refuse_other_cluster_sizes(mode):
    plan = {
        TailMode.STREAM: STREAM_PLAN,
        TailMode.SLICES: TailPlan(148, 296, 24, 6, 0, 40, 1, 144, -1),
        TailMode.HELPERS: TailPlan(148, 148, 76, 2, 0, 54, 1, 152, 34),
    }[mode]
    assert plan.mode is mode
    tail_plan.check_cluster_ctas(plan, 2)
    if mode is TailMode.SLICES:
        tail_plan.check_cluster_ctas(plan, 4)
    else:
        with pytest.raises(ValueError, match="2 CTAs per cluster"):
            tail_plan.check_cluster_ctas(plan, 4)


@pytest.mark.cpu_only
@pytest.mark.parametrize("cluster_ctas", [None, 0, 3, 6])
def test_cluster_ctas_must_be_a_power_of_two(cluster_ctas):
    """`tail_work` takes the place of a CTA in its cluster as `cta & (cluster_ctas - 1)`."""
    plan = TailPlan(148, 296, 24, 6, 0, 40, 1, 144, -1)
    with pytest.raises(ValueError, match="power of two"):
        tail_plan.check_cluster_ctas(plan, cluster_ctas)
