# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare causal ragged cuDNN outputs with a dense reference across plan reuse."""

from itertools import accumulate

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_ragged_prefill import (
    RaggedOffsets,
    RaggedWorkspace,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_ragged_prefill import (
    ergo_ragged_prefill as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_certified_cells(cell: Cell, certifying):  # noqa: F811
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    certifying(op)
    qs, kvs = cell.spec["q"], cell.spec["kv"]
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    dev = g.device
    ws = RaggedWorkspace(dev, len(qs), slots=1)
    q = torch.randn((sum(qs), 1280), device=dev, dtype=torch.bfloat16, generator=g)[:, :1024].view(
        -1, 8, 128
    )
    k, v = (
        torch.randn((sum(kvs), 1, 128), device=dev, dtype=q.dtype, generator=g) for _ in range(2)
    )
    for lengths in (kvs, tuple(n - 1 for n in kvs), kvs):
        n = sum(lengths)
        meta = RaggedOffsets(
            tuple(accumulate(qs, initial=0)), tuple(accumulate(lengths, initial=0))
        )
        out = torch.full(q.shape, torch.nan, device=dev, dtype=q.dtype)
        args = q, k[:n], v[:n], meta, ws, out
        expected = op.reference(*args)
        with validating(op):
            actual = op(*args)
        torch.testing.assert_close(actual, expected, rtol=0.017, atol=0.012)
