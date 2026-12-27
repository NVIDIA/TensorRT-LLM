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
@pytest.mark.parametrize("chunk_size", [16, 32, 64])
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
@pytest.mark.parametrize("chunk_size", [16, 32, 64])
@pytest.mark.parametrize("device", DEVICES)
def test_seeded_offsets_equal_computed(lens, chunk_size, device):
    computed = fla_index.prepare_chunk_offsets(_cu(lens, device), chunk_size)
    cu = _cu(lens, device)
    fla_index.seed_chunk_plan(cu, list(lens))
    seeded = fla_index.prepare_chunk_offsets(cu, chunk_size)
    assert seeded.dtype == computed.dtype and seeded.device == computed.device
    assert torch.equal(seeded.cpu(), computed.cpu())


@pytest.mark.parametrize("seed", [True, False])
@pytest.mark.parametrize("device", DEVICES)
def test_empty_sequence_keeps_the_index_of_the_later_ones(seed, device):
    """Lengths (5, 0, 9): the chunks belong to sequences 0 and 2, not 0 and 1."""
    cu = _cu((5, 0, 9), device)
    if seed:
        fla_index.seed_chunk_plan(cu, [5, 0, 9])
    plan = fla_index.prepare_chunk_indices(cu, 64).cpu()
    assert plan.tolist() == [[0, 0], [2, 0]]
    assert fla_index.prepare_chunk_offsets(cu, 64).cpu().tolist() == [0, 1, 1, 2]


@pytest.mark.parametrize("device", DEVICES)
def test_seed_applies_only_to_its_tensor_and_is_replaced(device):
    """Two tensors of equal total length and sequence count: a seed never answers for the other one."""
    a, b = _cu((10, 70), device), _cu((40, 40), device)
    fla_index.seed_chunk_plan(a, [10, 70])
    assert id(a) in fla_index._SEEDED and id(b) not in fla_index._SEEDED
    # b is not seeded: its plan is its own, whatever the seeded tensor holds
    assert fla_index.prepare_chunk_indices(b, 64).cpu().tolist() == [[0, 0], [1, 0]]
    assert fla_index.prepare_chunk_offsets(b, 64).cpu().tolist() == [0, 1, 2]
    assert fla_index.prepare_chunk_indices(a, 64).cpu().tolist() == [[0, 0], [1, 0], [1, 1]]
    assert fla_index.prepare_chunk_offsets(a, 64).cpu().tolist() == [0, 1, 3]
    fla_index.seed_chunk_plan(b, [40, 40])
    assert list(fla_index._SEEDED) == [id(b)]
    assert fla_index.prepare_chunk_indices(b, 64).cpu().tolist() == [[0, 0], [1, 0]]
    assert fla_index.prepare_chunk_offsets(b, 64).cpu().tolist() == [0, 1, 2]
    assert fla_index.prepare_chunk_indices(a, 64).cpu().tolist() == [[0, 0], [1, 0], [1, 1]]
    assert fla_index.prepare_chunk_offsets(a, 64).cpu().tolist() == [0, 1, 3]


@pytest.mark.parametrize("device", DEVICES)
def test_default_seed_covers_the_widths_the_output_kernel_picks(device):
    """A 17..32 token prefill runs the output kernel at BT=32; its plan must come from the seed."""
    cu = _cu((20,), device)
    fla_index.seed_chunk_plan(cu, [20])
    assert {16, 32, 64} <= set(fla_index._SEEDED[id(cu)][1])
