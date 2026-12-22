# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MNNVL workspace a default target builds holds every call it can make.

A target sizes the workspace once, for `max_num_tokens` rows, and the kernel
never checks the size. The one-shot / two-shot switch makes the need
non-monotonic in rows, so sizing for `max_rows` alone undersizes some smaller
calls. Plain arithmetic: no GPU, no workspace allocated.
"""

import pytest
import torch

from tensorrt_llm._torch.distributed import ops
from tensorrt_llm._torch.distributed.ops import MNNVLAllReduce
from tensorrt_llm._torch.modeling_v2.catalog.comm.mnnvl_allreduce import (
    one_shot_bytes,
    workspace_bytes,
    workspace_bytes_up_to,
)

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _default_one_shot_threshold(monkeypatch):
    """Every test starts at the default switch, whatever `TLLM_MNNVL_ONESHOT_THRESHOLD_BYTES`
    the process was started with."""
    monkeypatch.setattr(ops, "_MNNVL_ONE_SHOT_THRESHOLD_BYTES", 1 << 20)


# (hidden, world): the two default targets at their MNNVL sizes.
_SHAPES = [(2880, 8), (2880, 16), (7168, 8), (7168, 16)]


@pytest.mark.parametrize("hidden, world", _SHAPES)
def test_workspace_bytes_is_the_builtin_arithmetic(hidden, world):
    for rows in range(1, 513):
        assert workspace_bytes(rows, hidden, world, torch.bfloat16) == (
            MNNVLAllReduce.get_required_workspace_size(rows, hidden, world, torch.bfloat16)
        ), rows


@pytest.mark.parametrize("hidden, world", _SHAPES)
def test_every_call_up_to_max_rows_fits(hidden, world):
    last_one_shot = one_shot_bytes() // (hidden * world * 2)
    # Both sides of the switch, the band where two-shot needs less than the
    # largest one-shot call, and a full prefill chunk.
    for max_rows in sorted({1, last_one_shot, last_one_shot + 1, 64, 80, 81, 128, 8192}):
        have = workspace_bytes_up_to(max_rows, hidden, world, torch.bfloat16)
        need = max(
            workspace_bytes(r, hidden, world, torch.bfloat16) for r in range(1, max_rows + 1)
        )
        assert have == need, (max_rows, have, need)


def test_the_largest_one_shot_call_sets_the_size_below_the_band_edge():
    # gpt-oss at TP8 with max_num_tokens=64: 64 rows run two-shot over 737,280
    # bytes, 22 rows run one-shot over 1,013,760.
    assert workspace_bytes(64, 2880, 8, torch.bfloat16) == 737_280
    assert workspace_bytes(22, 2880, 8, torch.bfloat16) == 1_013_760
    assert workspace_bytes_up_to(64, 2880, 8, torch.bfloat16) == 1_013_760


def test_the_sizes_follow_the_threshold_override(monkeypatch):
    """`TLLM_MNNVL_ONESHOT_THRESHOLD_BYTES` moves the switch for the kernel and the built-in
    module; a workspace sized by the default would be too small for the one-shot calls."""
    # Ergo's MoE sum at TP8 with max_num_tokens=2048: 4096 rows of 8192. Two-shot at the
    # default threshold, one-shot once the threshold is 512 MiB.
    rows, hidden, world = 4096, 8192, 8
    assert workspace_bytes(rows, hidden, world, torch.bfloat16) == 128 << 20
    monkeypatch.setattr(ops, "_MNNVL_ONE_SHOT_THRESHOLD_BYTES", 512 << 20)
    assert one_shot_bytes() == 512 << 20
    assert workspace_bytes(rows, hidden, world, torch.bfloat16) == 512 << 20
    for max_rows in (rows - 1, rows, rows + 1, 2 * rows):
        have = workspace_bytes_up_to(max_rows, hidden, world, torch.bfloat16)
        need = max(
            MNNVLAllReduce.get_required_workspace_size(r, hidden, world, torch.bfloat16)
            for r in (max_rows, min(max_rows, rows))
        )
        assert have == need, (max_rows, have, need)
