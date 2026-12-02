# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the m3_shard_accept entry (greedy verify from this rank's logits shard).

The checks are the family-level ``_m3_shard_accept_cases``, on this ModelCore's entry and ``_m3_spec_inputs``. This
ModelCore's world-1 cells take the rank's own pick, and a call over more than SHARD_ROWS rows launches once per chunk.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.spec.m3_shard_accept import (  # noqa: E501
    SHARD_ROWS,
    exchange_tokens,
    local_argmax,
    make_keys,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.spec.m3_shard_accept import (  # noqa: E501
    m3_shard_accept as op,
)

__extra_import_path__ = ["../../../..", ".", "../../ops/spec"]
import _m3_spec_inputs  # noqa: E402 — needs the path declared above
from _m3_shard_accept_cases import (  # noqa: E402
    ShardAcceptKit,
    batch_index_past_the_requests,
    check_certified_cell,
    check_guard_refuses,
    check_signed_zero_maxima_take_the_lower_index,
    nan_logit,
)
from _validating import certifying  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("m3_shard_accept requires a CUDA device", allow_module_level=True)

KIT = ShardAcceptKit(
    op,
    _m3_spec_inputs,
    SHARD_ROWS,
    local_argmax,
    make_keys,
    exchange_tokens,
    single_rank_own_pick=True,
    chunked_launches=True,
)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    """Bit-exact: the op reduces BF16 logits without arithmetic, ties (within the shard and across ranks) go to
    the lowest global index on both sides."""
    check_certified_cell(KIT, cell, certifying)


@pytest.mark.parametrize(
    "seed,corrupt,match",
    [(1, nan_logit, "NaN"), (2, batch_index_past_the_requests, "batch_idx")],
    ids=["nan_logits", "batch_index_past_the_requests"],
)
def test_guard_refuses(seed, corrupt, match) -> None:
    """A NaN logit (the kernel's max would not pick torch.argmax's index); a batch index past the requests (the
    kernel would read past the drafts)."""
    check_guard_refuses(KIT, seed, corrupt, match)


@pytest.mark.parametrize("ties", [False, True], ids=["peer_rows", "peer_ties"])
def test_signed_zero_maxima_take_the_lower_index(ties) -> None:
    """-0.0 and +0.0 compare equal, so the lower index wins as with torch.argmax (also across ranks)."""
    check_signed_zero_maxima_take_the_lower_index(KIT, ties)
