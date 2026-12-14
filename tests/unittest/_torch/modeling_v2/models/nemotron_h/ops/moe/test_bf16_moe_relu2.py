# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-GPU tests of the MTP BF16 expert window before collective reduction."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.moe.bf16_moe_relu2 import (
    bf16_moe_relu2 as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="requires an SM100 GPU",
)
@pytest.mark.parametrize("cell", op.CELLS, ids=lambda cell: cell.why)
def test_bf16_moe_relu2(cell, certifying):  # noqa: F811
    certifying(op)
    # Keep the full 512-expert top-22 routing geometry but shrink the projections.
    # Small integer projections and binary weights make both reductions exact.
    rank = cell.spec["ep_rank"]
    start = 128 * rank
    remote = 128 * ((rank + 1) % 4)
    latent = torch.zeros((3, 256), device="cuda", dtype=torch.bfloat16)
    latent[:, 0] = torch.tensor([2, -1, 1], device="cuda")
    up = latent.new_zeros((128, 512, 256))
    down = latent.new_zeros((128, 256, 512))
    up[0, 0, 0], up[-1, 0, 0] = 1, -2
    down[0, :, 0], down[-1, :, 0] = 2, 3
    ids = (torch.arange(22, device="cuda", dtype=torch.int32) + remote).repeat(3, 1)
    ids[:2, 0], ids[:2, 1] = start, start + 127
    weights = torch.full((3, 22), 0.125, device="cuda", dtype=torch.float32)
    weights[:, 0], weights[:, 1] = 0.5, 0.25
    args = (latent, ids, weights, up, down, 4, rank, cell.spec["fused"])
    expected = op.reference(*args)
    assert expected[:, 0].tolist() == [4, 3, 0]
    torch.testing.assert_close(op(*args), expected, atol=0, rtol=0)
