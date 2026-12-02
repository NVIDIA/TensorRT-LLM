# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the spec/m3_shard_accept entry (greedy verify from this rank's logits shard) of the MiniMax-M3.1-Flash
sm_107 targets: every target's cells (``CELLS_BY_TP``: the tp2 and tp4 targets' 4-rank 50016-column shards, the tp8
target's 8-rank 25008-column shards), the guards against inputs the kernel misreads, and signed-zero maxima. The body
is ``_m3_shard_accept_cases``, shared with the MiniMax-M3 ModelCores' copies of the entry."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.spec.m3_shard_accept import (  # noqa: E501
    SHARD_ROWS,
    exchange_tokens,
    local_argmax,
    make_keys,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.spec.m3_shard_accept import (  # noqa: E501
    m3_shard_accept as op,
)

__extra_import_path__ = ["../../../..", "."]
import _m31_flash_spec_inputs  # noqa: E402 — needs the path declared above
from _m3_shard_accept_cases import (  # noqa: E402
    ShardAcceptKit,
    batch_index_past_the_requests,
    check_certified_cell,
    check_guard_refuses,
    check_signed_zero_maxima_take_the_lower_index,
    nan_logit,
)
from _validating import certifying  # noqa: E402, F401

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
    pytest.skip("the sm_107 targets run on SM107 only", allow_module_level=True)

KIT = ShardAcceptKit(
    op, _m31_flash_spec_inputs, SHARD_ROWS, local_argmax, make_keys, exchange_tokens
)

# Every target's cells; a shape two targets share runs once.
CELLS = []
for _tp, _cells in op.CELLS_BY_TP.items():
    CELLS += [(_tp, c) for c in _cells if all(c.spec != s.spec for _, s in CELLS)]


@pytest.mark.parametrize("tp,cell", CELLS, ids=[f"tp{tp}-{c.why[:40]}" for tp, c in CELLS])
def test_certified_cells(tp, cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    """Ties (within the shard and across ranks) go to the lowest global index on both sides."""
    # Tolerance: exact (derived at _m3_shard_accept_cases._assert_outputs_equal); the op does no floating point
    # arithmetic: it compares the BF16 logits it is given and integer tokens.
    check_certified_cell(KIT, cell, certifying)


@pytest.mark.parametrize(
    "seed,corrupt,match",
    [(1, nan_logit, "NaN"), (2, batch_index_past_the_requests, "batch_idx")],
    ids=["nan_logits", "batch_index_past_the_requests"],
)
def test_guard_refuses_inputs_the_kernel_misreads(seed, corrupt, match) -> None:
    """A NaN logit (its key beats every finite one: the row's token silently) and a batch index past the requests
    (read with no bound)."""
    check_guard_refuses(KIT, seed, corrupt, match)


@pytest.mark.parametrize("ties", [False, True], ids=["peer_rows", "peer_ties"])
def test_signed_zero_maxima_take_the_lower_index(ties) -> None:
    """-0.0 and +0.0 compare equal, so the lower index wins as with torch.argmax (also across ranks)."""
    check_signed_zero_maxima_take_the_lower_index(KIT, ties)
