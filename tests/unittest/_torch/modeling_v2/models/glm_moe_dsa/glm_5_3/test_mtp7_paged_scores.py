# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Each query atom must keep its request's KV row, including under graph padding."""

from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_3.indexer import mtp7_paged_scores


@pytest.mark.parametrize(
    "batch,atom,subtiles", [(1, 1, 1), (1, 2, 1), (1, 4, 1), (1, 4, 2), (7, 4, 2)]
)
def test_mtp7_atom_input_layout(batch, atom, subtiles):
    rows, atoms = 8 * batch, 8 * batch // atom
    q = torch.arange(rows * 32 * 128).remainder(251).to(torch.uint8).view(torch.float8_e4m3fn)
    q = q.view(rows, 32, 128)
    cache = torch.empty(8, 64, 1, 132, dtype=torch.uint8)
    weights = torch.arange(rows * 32, dtype=torch.float32).view(rows, 32)
    # Padded scheduler buffers are longer than this captured graph's inputs.
    table = torch.arange(4 * (atoms + 3), dtype=torch.int32).view(atoms + 3, 4)
    lengths = torch.arange(atoms + 3, dtype=torch.int32) + 97
    schedule = torch.ones(4, 2, dtype=torch.int32)
    with patch.object(torch.ops.trtllm, "cute_dsl_fp8_paged_mqa_logits", create=True) as scorer:
        result = mtp7_paged_scores(
            q,
            cache,
            weights,
            lengths,
            table,
            schedule,
            1048576,
            atom=atom,
            epilogue_subtiles=subtiles,
        )
    assert result is scorer.return_value
    (packed, actual_cache, actual_w, sliced_lengths, sliced_table, actual_sched, limit) = (
        scorer.call_args.args
    )
    assert packed.shape == (atoms, atom, 32, 128)
    assert packed.data_ptr() == q.data_ptr()
    assert torch.equal(packed.flatten().view(torch.uint8), q.flatten().view(torch.uint8))
    assert torch.equal(sliced_lengths, lengths[:atoms])
    assert torch.equal(sliced_table, table[:atoms])
    assert actual_cache is cache and actual_w is weights and actual_sched is schedule
    assert limit == 1048576 and scorer.call_args.kwargs == {"num_epi_subtiles": subtiles}


def test_rejects_partial_request():
    with pytest.raises(ValueError, match="one or seven requests"):
        mtp7_paged_scores(torch.empty(48, 32, 128), None, None, None, None, None, 1048576)
