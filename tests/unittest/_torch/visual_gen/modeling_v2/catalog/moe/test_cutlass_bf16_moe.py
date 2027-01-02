# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.moe.cutlass_bf16_moe import cutlass_bf16_moe


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="certified on SM100",
)
@pytest.mark.parametrize("cell", cutlass_bf16_moe.CELLS, ids=lambda cell: cell.why)
def test_cutlass_bf16_moe(cell):
    spec = cell.spec
    rows, experts, hidden, inter = (spec[k] for k in ("rows", "experts", "hidden", "inter"))
    generator = torch.Generator(device="cuda").manual_seed(19)

    def randn(*shape, scale=1.0):
        return torch.randn(shape, device="cuda", generator=generator) * scale

    x = randn(rows, hidden).bfloat16()
    scores, ids = randn(rows, experts).sigmoid().topk(spec["top_k"])
    args = (
        x,
        ids.int(),
        scores,
        randn(experts, 2 * inter, hidden, scale=hidden**-0.5).bfloat16(),
        randn(experts, hidden, inter, scale=inter**-0.5).bfloat16(),
    )
    # Different constants per expert, with a limit that some activations reach.
    kwargs = dict(
        alpha=torch.linspace(1.0, 2.0, experts, device="cuda"),
        beta=torch.linspace(0.5, 1.5, experts, device="cuda"),
        limit=torch.linspace(1.5, 7.0, experts, device="cuda"),
        tune_max_num_tokens=rows,
    )
    cutlass_bf16_moe.is_valid(*args, **kwargs)
    actual = cutlass_bf16_moe(*args, **kwargs).float()
    expected = cutlass_bf16_moe.reference(*args, **kwargs).float()
    error = (actual - expected).norm(dim=1) / expected.norm(dim=1)
    assert error.max() < 0.02
