# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the frozen BF16 W2 transition rows used by the TP16 sampled drafter."""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rows", [64, 79])
def test_checkpoint_transition_rows(rows):
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm.splitk_chunked import (
        run_chunked_splitk,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.spec.lookup_markov import (
        materialize_transition,
    )

    g = torch.Generator(device="cuda").manual_seed(37)
    w1 = torch.randn((rows, 512), device="cuda", dtype=torch.bfloat16, generator=g)
    w2 = torch.randn((256, 512), device="cuda", dtype=torch.bfloat16, generator=g)
    table = materialize_transition(w1, w2)
    # The decode kernel uses one K reduction and a BF16 conversion before adding logits.
    ids = torch.tensor([rows - 1, 1, 4, 18, 0, rows - 2, rows - 1, 3], device="cuda")
    expected = torch.empty((8, 256), device="cuda", dtype=torch.bfloat16)
    run_chunked_splitk(w1.index_select(0, ids), w2.T, expected, False, (128, 8, 1, 4))
    assert torch.equal(table.index_select(0, ids), expected)
