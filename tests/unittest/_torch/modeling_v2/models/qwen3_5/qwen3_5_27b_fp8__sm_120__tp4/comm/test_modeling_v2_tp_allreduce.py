# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""4-rank test for the variant's tp_allreduce entry (SM120 PCIe, TP4, hidden 5120 bf16).

Spawns one process per device through ``_tp_allreduce_op_matrix.py`` (the catalog allreduce matrix, bound to the
variant's entry): every cell of ``tp_allreduce.CELLS`` against the entry's fp32 reference within the ulp band,
untouched inputs, CUDA-graph replay at engine batch sizes, a gate that rejects a sum missing a rank, and the guards.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(get_sm_version() != 120, reason="certified on sm_120")


@pytest.mark.no_xdist
def test_tp_allreduce_four_ranks() -> None:
    if torch.cuda.device_count() < 4:
        pytest.skip("four visible GPUs are required")
    # Stay inside the caller's allocation: the first four inherited ids; 0-3 only when unrestricted.
    inherited = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    devices = ",".join(inherited[:4]) if inherited else "0,1,2,3"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices)
    script = Path(__file__).resolve().parent / "_tp_allreduce_op_matrix.py"
    proc = subprocess.run(
        [sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=1200
    )
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
    assert "OK" in proc.stdout
