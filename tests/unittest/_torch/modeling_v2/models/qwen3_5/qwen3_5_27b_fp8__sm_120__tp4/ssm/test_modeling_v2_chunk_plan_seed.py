# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The chunk plan seeded from host sequence lengths equals the plan computed from ``cu_seqlens``."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.ssm._fla import (
    index as fla_index,
)

CASES = [(100,), (70, 1, 130), (1024,), (64, 64), (1, 1, 1), (16, 17, 63, 65, 4096), (5, 0, 9)]


DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    ),
]


def _cu(lens, device="cpu"):
    return torch.cat(
        [torch.zeros(1, dtype=torch.int64), torch.tensor(lens, dtype=torch.int64).cumsum(0)]
    ).to(device)


@pytest.mark.parametrize("lens", CASES)
@pytest.mark.parametrize("chunk_size", [16, 64])
@pytest.mark.parametrize("device", DEVICES)
def test_seeded_plan_equals_computed(lens, chunk_size, device):
    computed = fla_index.prepare_chunk_indices(
        _cu(lens, device), chunk_size
    )  # unseeded tensor: the stock path
    cu = _cu(lens, device)
    fla_index.seed_chunk_plan(cu, list(lens))
    seeded = fla_index.prepare_chunk_indices(cu, chunk_size)
    assert seeded.dtype == computed.dtype and seeded.shape == computed.shape
    assert seeded.device == computed.device
    assert torch.equal(seeded.cpu(), computed.cpu())


@pytest.mark.parametrize("lens", CASES)
@pytest.mark.parametrize("chunk_size", [16, 64])
@pytest.mark.parametrize("device", DEVICES)
def test_seeded_offsets_equal_computed(lens, chunk_size, device):
    computed = fla_index.prepare_chunk_offsets(_cu(lens, device), chunk_size)
    cu = _cu(lens, device)
    fla_index.seed_chunk_plan(cu, list(lens))
    seeded = fla_index.prepare_chunk_offsets(cu, chunk_size)
    assert seeded.dtype == computed.dtype and seeded.device == computed.device
    assert torch.equal(seeded.cpu(), computed.cpu())


def test_seed_applies_only_to_its_tensor_and_is_replaced():
    a, b = _cu((10, 20)), _cu((10, 20))
    fla_index.seed_chunk_plan(a, [10, 20])
    assert id(a) in fla_index._SEEDED and id(b) not in fla_index._SEEDED
    fla_index.seed_chunk_plan(b, [10, 20])
    assert list(fla_index._SEEDED) == [id(b)]
