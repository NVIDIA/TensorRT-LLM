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
"""SM120 preparation helpers for KV addressing and per-head V scales."""

import cutlass
from cutlass import Int32, Int64

from ...common.mem import load_invariant
from ...constants import KEY_TILE, key_tiles
from ..valid_len import valid_len


def tok_addr(p, bb, row, hh, S, pitch):
    """Global address of the row of token `row` of (batch bb, head hh) of a raw [B, S, heads, 128] BF16 tensor at p
    whose tokens are `pitch` bytes apart (256 heads for a contiguous tensor, the row of the fused projection for a
    view)."""
    return p + (Int64(bb) * Int64(S) + Int64(row)) * Int64(pitch) + Int64(hh) * 256


def kv_rows(p, bb, row, hh, sk, pitch, offset, pages, page_size):
    """Addresses of rows row and row + 8 within a 16-key fragment, at byte offset within a head.
    A paged HND plane has contiguous BF16 rows within each head. A fragment needs a second
    lookup only for 8-token pages. Clamp speculative table reads in the last, partial tile.
    The two predicates zero-fill loads from invalid page IDs, including live ones.
    """
    if pages is None:
        base = tok_addr(p, bb, row, hh, sk, pitch) + offset
        return base, base + Int64(pitch) * 8, Int32(1), Int32(1)

    table_p, page_stride, num_pages = pages

    def address(r):
        logical = Int64(bb) * (sk // page_size) + cutlass.min(r, sk - 1) // page_size
        physical = load_invariant(Int32, table_p + logical * 4)
        valid = (physical >= 0) & (physical < num_pages)
        page = Int64(cutlass.select_(valid, physical, Int32(0)))
        in_page = hh * page_size + r % page_size
        return p + page * page_stride + Int64(in_page) * 256 + offset, Int32(valid)

    base, valid = address(row)
    base8, valid8 = address(row + 8) if page_size == 8 else (base + 8 * 256, valid)
    return base, base8, valid, valid8


def live_key_tiles(lens, batch, tiles):
    """Count tiles in a visible key prefix. The storage stride per head stays at full capacity."""
    return key_tiles(valid_len(lens, batch, tiles * KEY_TILE))


def v_scan_partition(cta, ncta, batch, heads, tiles, grouped):
    """Assign one scan grid per (batch, head) when each group has its own V scale."""
    if grouped:
        count = ncta // (batch * heads)
        return cta % count, count, tiles, cta // count
    return cta, ncta, batch * tiles * heads, None


def v_scan_coords(index, tiles, heads, group):
    """Decode a local tile or a flat (batch, tile, head) index."""
    if group is not None:
        return group // heads, group % heads, index
    tile = index // heads
    return tile // tiles, index % heads, tile % tiles


def v_partition(cta, ncta, nitems, tk, nspare, vmax_p, scale_p, grouped, lens, heads):
    """Local CTA index, scan slots, scale and tile range of one V-pass CTA."""
    start = Int32(0)
    if grouped:
        bh = nitems // tk
        ncta = ncta // bh
        group = cta // ncta
        cta = cta % ncta
        nspare = nspare // bh
        vmax_p = vmax_p + Int64(group * nspare) * 4
        scale_p = scale_p + Int64(group) * 4
        nitems = live_key_tiles(lens, group // heads, tk)
        start = group * tk
    lo = start + (cta * nitems) // ncta
    hi = start + ((cta + 1) * nitems) // ncta
    return cta, nspare, vmax_p, scale_p, lo, hi


def row_addr(p, bb, row, hh, S, H, pitch):
    """Global address of row `row` of (batch bb, head hh) of a [B, S, H] tensor of `pitch` bytes per row at p."""
    return p + ((Int64(bb) * Int64(S) + Int64(row)) * Int64(H) + Int64(hh)) * pitch
