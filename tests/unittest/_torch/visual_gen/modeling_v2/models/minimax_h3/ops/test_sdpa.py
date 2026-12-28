# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops import sdpa
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.sdpa import (
    h3_flashinfer_cute_dsl_sdpa,
)

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("cell", h3_flashinfer_cute_dsl_sdpa.CELLS, ids=lambda c: c.why)
def test_sdpa_cells_cpu_reference_and_validation(cell) -> None:
    spec = cell.spec
    seq = min(int(spec["seq_len"]), 16)
    heads = int(spec["heads"])
    dim = int(spec["dim"])
    dtype = spec["dtype"]
    q = torch.randn(int(spec["batch"]), seq, heads, dim, dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    scale = dim**-0.5

    sdpa.h3_flashinfer_cute_dsl_sdpa.is_valid(q, k, v, scale)
    assert sdpa.h3_flashinfer_cute_dsl_sdpa.can_use(q, k, v) is False  # CPU tensors rejected
    out = sdpa.h3_flashinfer_cute_dsl_sdpa.reference(q, k, v, scale)
    assert out.shape == q.shape and out.dtype == dtype
    assert torch.isfinite(out).all()
