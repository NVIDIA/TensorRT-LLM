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
"""Split of the last wave of work tiles of a persistent PLPA attention kernel.

A persistent kernel launches `grid` CTAs, and CTA `c` takes the work tiles `c`, `c + grid`,
`c + 2 * grid`, ...: one wave of work tiles per step. When the work tiles do not fill the last
wave, the CTAs share its work tiles: each attends its query tile to a part of the key tiles only
and writes partial rows, which a second kernel merges into the output.

`TailPlan` holds the numbers of such a split and `tail_work` maps a CTA and a linear work index
to its work under the plan. This module imports no DSL: `tail_work` takes the DSL operations it
needs as arguments, so that it also runs on numpy scalars.
"""

import enum
from typing import NamedTuple


class TailMode(enum.Enum):
    """How the clusters of the launch share the work tiles of the last wave.

    The work tiles of the last wave form output clusters: as many consecutive work tiles as a
    cluster has CTAs. CTA `p` of a launch cluster always computes work tile `p` of an output
    cluster.
    """

    STREAM = enum.auto()
    """The key tiles of the output clusters form one stream, `key_tiles` per output cluster.
    Launch cluster `i` takes the `span` key tiles from `i * span`. Where that interval runs into
    the next output cluster, the cluster takes a second work item for the key tiles behind the
    boundary. Assumes 2 CTAs per cluster."""

    SLICES = enum.auto()
    """The key tiles of an output cluster are cut into `splits` slices. Launch cluster `i` takes
    slice `i // tail_clusters` of output cluster `i % tail_clusters`, one work item, and the
    clusters from `tail_clusters * splits` on take none. Holds for any number of CTAs per
    cluster."""

    HELPERS = enum.auto()
    """The first `tail_clusters` launch clusters each take the leading key tiles of their own
    output cluster; the others (helpers) take the trailing ones. Each of the first
    `single_helpers` helpers takes the trailing half of one output cluster; every later helper
    takes the trailing third of two successive output clusters, one work item each. Assumes 2
    CTAs per cluster."""


class TailPlan(NamedTuple):
    """The split of the last wave of work tiles. Counts of CTAs and of work tiles are multiples
    of the number of CTAs per cluster."""

    grid: int
    """CTAs of the launch."""
    full_ctas: int
    """Work tiles of the full waves: a linear work index below it is a whole work tile."""
    tail_ctas: int
    """Work tiles of the last wave."""
    splits: int
    """The most partial rows the merge combines into one output row."""
    span: int
    """STREAM: key tiles per launch cluster. 0 in the other modes."""
    key_tiles: int
    """Key tiles every work tile attends to."""
    period: int
    """STREAM: key tiles between two positions of the stream where the boundary of an output
    cluster and the boundary of a launch cluster's interval coincide. 1 in the other modes."""
    partial_tiles: int
    """256-row tiles of the buffer of partial rows."""
    single_helpers: int
    """HELPERS: helpers that take half of one output cluster (0 or more). Negative in SLICES."""

    @property
    def mode(self) -> TailMode:
        """The mode the values of `span` and `single_helpers` select."""
        if self.span != 0:
            return TailMode.STREAM
        if self.single_helpers < 0:
            return TailMode.SLICES
        return TailMode.HELPERS


def check_cluster_ctas(plan: TailPlan, cluster_ctas: int | None) -> None:
    """Raise ValueError unless `cluster_ctas` is a power of two and the arithmetic of
    `plan.mode` holds for clusters of that many CTAs."""
    if cluster_ctas is None or cluster_ctas < 1 or cluster_ctas & (cluster_ctas - 1):
        raise ValueError(
            f"A tail plan needs the number of CTAs per cluster, a power of two, got {cluster_ctas}."
        )
    if plan.mode in (TailMode.STREAM, TailMode.HELPERS) and cluster_ctas != 2:
        raise ValueError(
            f"A tail plan of mode {plan.mode.name} assumes 2 CTAs per cluster, got "
            f"{cluster_ctas}: only {TailMode.SLICES.name} plans hold for other cluster sizes."
        )


def tail_work(plan: TailPlan, cluster_ctas: int, linear_idx, cta, *, select, int32):
    """The work of CTA `cta` at the linear work index `linear_idx`, which is `cta` plus a
    multiple of `plan.grid`.

    Returns `(work, partial_slot, valid)`:

    - `work`: the linear index of the work tile to compute. `linear_idx` itself below
      `plan.full_ctas`; else `plan.full_ctas` plus the index of a work tile of the last wave.
    - `partial_slot`: 0 below `plan.full_ctas`, where the CTA attends to every key tile and
      writes the output. Positive in the last wave: it names the key tiles the CTA attends to
      and the place of its partial rows. In SLICES and HELPERS it is 1 + part * `plan.tail_ctas`
      + the index of the work tile in the last wave, part 0 being the leading key tiles. In
      STREAM it is 1 + the position in the stream of the first key tile.
    - `valid`: whether the CTA has work at `linear_idx`. A CTA stops at its first index without
      work.

    `cluster_ctas` is the number of CTAs per cluster of the launch, a power of two that
    `check_cluster_ctas` accepts for the plan. `linear_idx` and `cta` are DSL Int32 values, with
    `select` the DSL select and `int32` the DSL Int32; or numpy int32 scalars, with `int32` the
    numpy type and `select(condition, if_true, if_false)` a plain choice. Python integers do not
    work: `~` on their comparisons is not a logical negation.
    """
    grid, full_ctas, tail_ctas, splits = plan.grid, plan.full_ctas, plan.tail_ctas, plan.splits
    span, key_tiles, single_helpers = plan.span, plan.key_tiles, plan.single_helpers
    tail_wave = (linear_idx - full_ctas) // grid
    cluster = cta // cluster_ctas
    parity = cta & (cluster_ctas - 1)
    tail_clusters = tail_ctas // cluster_ctas
    mode = plan.mode
    if mode is TailMode.STREAM:
        # An interval may hold the end of one output cluster and the beginning of the next.
        begin = cluster * span
        crossing = (begin // key_tiles + 1) * key_tiles
        total = tail_clusters * key_tiles
        valid_tail = ((tail_wave == 0) & (begin < total)) | (
            (tail_wave == 1) & (crossing < begin + span) & (crossing < total)
        )
        fragment = int32(select(tail_wave == 0, begin, crossing))
        output_cta = 2 * (fragment // key_tiles) + parity
        partial_slot = fragment + 1
    elif mode is TailMode.SLICES:
        valid_tail = (tail_wave == 0) & (cluster < tail_clusters * splits)
        output_cta = cluster_ctas * (cluster % tail_clusters) + parity
        partial_slot = cluster // tail_clusters * tail_ctas + output_cta + 1
    else:
        helper = cluster - tail_clusters
        is_primary = helper < 0
        is_single = helper < single_helpers
        valid_tail = (tail_wave == 0) | ((tail_wave == 1) & (~is_single))
        output_cluster = int32(select(is_single, helper, 2 * helper - single_helpers + tail_wave))
        output_cluster = int32(select(is_primary, cluster, output_cluster))
        split = int32(select(is_primary, int32(0), int32(1)))
        output_cta = 2 * output_cluster + parity
        partial_slot = split * tail_ctas + output_cta + 1

    whole = linear_idx < full_ctas
    return (
        int32(select(whole, linear_idx, full_ctas + output_cta)),
        int32(select(whole, int32(0), partial_slot)),
        whole | valid_tail,
    )
