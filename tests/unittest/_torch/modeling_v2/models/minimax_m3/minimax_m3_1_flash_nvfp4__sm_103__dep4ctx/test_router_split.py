# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep4ctx target's split router GEMM (ops/router_split.py).

CPU: the fixed launch configuration and the eligibility predicate. GPU (sm_103): the split logits equal the stock
`cublas_mm(cat([x] * 3, -1), split_weight.t())` bit for bit at the row counts the predicate admits.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

import tensorrt_llm


def _load_op(name: str):
    """The dep4ctx target's `ops/<name>.py`, by file path: the op modules import nothing from the target package, so
    the test needs neither the package nor its native library."""
    key = f"_dep4ctx_test_ops_{name}"
    module = sys.modules.get(key)
    if module is None:
        path = (
            Path(tensorrt_llm.__file__).resolve().parent
            / "_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx/ops"
            / f"{name}.py"
        )
        spec = importlib.util.spec_from_file_location(key, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return module


HIDDEN = 6144
EXPERTS = 128
TERMS = 3


@pytest.mark.cpu_only
def test_fixed_launch_config():
    rs = _load_op("router_split")
    assert (rs._BM, rs._BK, rs._NUM_WARPS, rs._NUM_STAGES) == (128, 64, 8, 5)
    assert rs.ROUTER_TRITON_ROWS == ((8625, 16384),)
    assert HIDDEN % rs._BK == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize("rows", [1, 8624, 8625, 16384, 16385])
def test_declines_cpu_tensors_and_rows_outside_window(rows):
    rs = _load_op("router_split")
    x = torch.empty((rows, HIDDEN), dtype=torch.bfloat16)
    w = torch.empty((EXPERTS, TERMS * HIDDEN), dtype=torch.bfloat16)
    # A host tensor never qualifies; rows outside the window decline before any device query.
    assert not rs.router_split_applies(x, w, HIDDEN)


@pytest.mark.cpu_only
def test_declines_wrong_rank_and_window():
    rs = _load_op("router_split")
    w = torch.empty((EXPERTS, TERMS * HIDDEN), dtype=torch.bfloat16)
    assert not rs.router_split_applies(torch.empty((HIDDEN,), dtype=torch.bfloat16), w, HIDDEN)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="sm_103 only (the row window was checked there)",
)
@pytest.mark.parametrize("rows", [8625, 12288, 16384])
def test_bitwise_equal_to_cublas(rows):
    import tensorrt_llm._torch.custom_ops  # noqa: F401  (registers torch.ops.trtllm)

    rs = _load_op("router_split")
    gen = torch.Generator(device="cuda").manual_seed(rows)
    x = torch.randn((rows, HIDDEN), generator=gen, device="cuda").to(torch.bfloat16)
    w = (torch.randn((EXPERTS, TERMS * HIDDEN), generator=gen, device="cuda") * 0.02).to(
        torch.bfloat16
    )
    assert rs.router_split_applies(x, w, HIDDEN)
    ref = torch.ops.trtllm.cublas_mm(
        torch.cat([x] * TERMS, dim=-1), w.t(), bias=None, out_dtype=torch.float32
    )
    out = rs.router_split_logits(x, w, HIDDEN)
    assert out.dtype == torch.float32 and out.shape == (rows, EXPERTS)
    assert torch.equal(out.view(torch.int32), ref.view(torch.int32))
