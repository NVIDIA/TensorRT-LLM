# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family module ops/prefill_pad_rows (CPU): the prefill pad-row mask (its only user is the dep2ctx target).

- ``PrefillPadRows.begin`` writes ``mask[:rows] = arange(rows) >= live`` on padded steps and on every graph replay
  (a replay at its bucket's row count too, which clears the last step's pad rows), at small row counts and at the
  served 16384-row capacity (a light rank and an idle one).
- The view a capture takes reads every later write, and the buffer never moves.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import prefill_pad_rows as ppr

pytestmark = pytest.mark.cpu_only


def _state(capacity=16, in_graph=True):
    state = ppr.PrefillPadRows(capacity, in_graph=lambda: in_graph)
    state.allocate("cpu")
    return state


@pytest.mark.parametrize(
    ("capacity", "live", "rows", "padded", "graphed"),
    [
        pytest.param(16, 0, 8, True, False, id="padded-0of8"),
        pytest.param(16, 3, 8, True, False, id="padded-3of8"),
        pytest.param(16, 8, 8, True, False, id="padded-8of8"),
        pytest.param(16, 5, 16, True, False, id="padded-5of16"),
        pytest.param(16, 8, 8, False, True, id="replay-at-bucket"),
        pytest.param(16384, 4000, 16384, True, True, id="light-rank"),
        pytest.param(16384, 0, 13312, True, True, id="idle-rank"),
    ],
)
def test_begin_writes_the_live_prefix_mask(capacity, live, rows, padded, graphed):
    state = _state(capacity)
    want = (torch.arange(rows) >= live).to(torch.uint8)
    # The last step's mask, the opposite of this one: every row must be written.
    state._mask[:rows] = 1 - want
    state.begin(live, rows, padded=padded, graphed=graphed)
    assert torch.equal(state._mask[:rows], want)


def test_captured_views_read_later_writes():
    state = _state()
    state.begin(16, 16, padded=False, graphed=False)
    captured = state.mask_for(16, capturing=True)
    ptr = state._mask.data_ptr()
    for live in (3, 16, 0, 9):
        state.begin(live, 16, padded=False, graphed=True)
        assert torch.equal(captured, (torch.arange(16) >= live).to(torch.uint8))
        state.allocate("cpu")  # idempotent: the buffer never moves
        assert state._mask.data_ptr() == ptr
