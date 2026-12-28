# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exactness coverage for the GLM-5.2 high-throughput balanced GVR TopK."""

import pytest
import torch


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 7)
    or torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count != 212,
    reason="The balanced GLM-5.2 GVR kernel requires a 212-SM SM107 GPU",
)
def test_balanced_gvr_topk_matches_torch_topk() -> None:
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput.kernels.attention import (  # noqa: E501
        gvr_topk,
    )

    rows, next_n, top_k = 54, 6, 2048
    max_seq_len, width = 1 << 20, 6144
    lengths = 4096 + 192 * torch.arange(rows // next_n, dtype=torch.int32, device="cuda")
    row = torch.arange(rows, device="cuda")
    ends = lengths[row // next_n] - next_n + row % next_n + 1
    padding = torch.arange(width, device="cuda") >= ends[:, None]

    # Tie-free scores let us compare index sets. The last valid column must win,
    # but every column past it, including the hidden row padding, scores higher.
    generator = torch.Generator(device="cuda").manual_seed(2026)
    values = torch.randperm(rows * width, generator=generator, device="cuda", dtype=torch.float32)
    values = values.view(rows, width)
    values[row, ends - 1] = rows * width
    expected = torch.topk(values.masked_fill(padding, -torch.inf), top_k).indices

    poison = 1e20
    arena = torch.full((rows, max_seq_len), poison, dtype=torch.float32, device="cuda")
    scores = arena[:, :width]
    scores.copy_(values.masked_fill(padding, poison))
    indices = torch.full((rows, top_k), -1, dtype=torch.int32, device="cuda")
    assert gvr_topk.supports(scores, lengths, indices, next_n, max_seq_len)

    gvr_topk.run(scores, lengths, indices, gvr_topk.workspace(scores), next_n)
    torch.testing.assert_close(indices.sort().values, expected.int().sort().values)
