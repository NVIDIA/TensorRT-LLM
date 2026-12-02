# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the family op spec/m3_fc_wait, the Eagle3 drafter fc fork's counter wait of the MiniMax-M3 sm_107
tp8 target: over its ``CELLS`` (the counter states the worker queues it in) against its reference.

Tolerance: integer counters, so they match the reference exactly. The ordering itself (the successor waits for a fork
on another stream, eagerly and on graph replays) is the kernel's test (``kernels/test_modeling_v2_m3_fc_wait.py``).
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.spec.m3_fc_wait import (  # noqa: E501
    m3_fc_wait as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import validating  # noqa: E402 — needs the path declared above

if not torch.cuda.is_available():
    pytest.skip("m3_fc_wait requires a CUDA device", allow_module_level=True)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    spec = cell.spec
    counts = torch.tensor([spec["forks"], spec["waited"], 0], dtype=torch.int64, device="cuda")
    args = (counts, spec["spins"]) if "spins" in spec else (counts,)
    expected = op.reference(*args)
    with validating(op):
        op(*args)
    torch.cuda.synchronize()
    assert counts.tolist() == expected.tolist()
