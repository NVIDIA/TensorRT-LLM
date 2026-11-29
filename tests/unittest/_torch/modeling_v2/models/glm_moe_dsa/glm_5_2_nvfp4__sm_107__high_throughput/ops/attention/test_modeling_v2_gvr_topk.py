# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exactness coverage for the GLM-5.2 high-throughput balanced GVR TopK."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput.kernels.attention import (  # noqa: E501
    gvr_topk,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 7)
    or torch.cuda.get_device_properties(0).multi_processor_count != 212,
    reason="The balanced GLM-5.2 GVR kernel requires a 212-SM SM107 GPU",
)


def test_balanced_gvr_topk_matches_torch_topk() -> None:
    rows, next_n, top_k = 54, 6, 2048
    max_seq_len = 1 << 20
    visible_columns = 6144
    storage = torch.full(
        (rows * max_seq_len,), 3.0e38, dtype=torch.float32, device="cuda"
    )
    scores = storage.as_strided((rows, visible_columns), (max_seq_len, 1))
    lengths = torch.tensor(
        [4096 + 192 * request for request in range(rows // next_n)],
        dtype=torch.int32,
        device="cuda",
    )
    generator = torch.Generator(device="cuda").manual_seed(2026)
    effective_lengths = []
    for row in range(rows):
        length = int(lengths[row // next_n]) - next_n + row % next_n + 1
        effective_lengths.append(length)
        scores[row, :length].copy_(
            torch.randn(length, generator=generator, dtype=torch.float32, device="cuda")
        )

    indices = torch.full((rows, top_k), -1, dtype=torch.int32, device="cuda")
    assert gvr_topk.supports(scores, lengths, indices, next_n, max_seq_len)

    gvr_topk.run(scores, lengths, indices, gvr_topk.workspace(scores), next_n)
    torch.cuda.synchronize()

    for row, length in enumerate(effective_lengths):
        selected = indices[row].to(torch.int64)
        assert ((selected >= 0) & (selected < length)).all()
        assert selected.unique().numel() == top_k
        actual = scores[row, selected].sort(descending=True).values
        expected = scores[row, :length].topk(top_k).values
        assert torch.equal(actual, expected)
