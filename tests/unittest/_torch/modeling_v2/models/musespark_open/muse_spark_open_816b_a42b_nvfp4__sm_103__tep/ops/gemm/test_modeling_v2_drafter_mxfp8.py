# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DFlash drafter's MXFP8 GEMM (``TRTLLM_DFLASH_DRAFTER_MXFP8``).

A call takes the MXFP8 path only while a CUDA graph is captured, from ``MIN_ROWS`` rows up, and
then matches the bf16 GEMM to the quantisation error; every other call is left to the caller.
"""

import pytest
import torch
from torch import nn

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep.ops.gemm import (  # noqa: E501
    drafter_mxfp8,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="needs a Blackwell GPU",
)

K, N = 1024, 512


def _linear():
    torch.manual_seed(0)
    module = nn.Linear(K, N, bias=False, dtype=torch.bfloat16, device="cuda")
    assert drafter_mxfp8.convert(module)
    return module


def _captured(module, x):
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            out = drafter_mxfp8.apply(module, x)
    graph.replay()
    torch.cuda.synchronize()
    return out


def test_switch_is_off_by_default(monkeypatch):
    monkeypatch.delenv(drafter_mxfp8.ENV, raising=False)
    assert not drafter_mxfp8.enabled()
    monkeypatch.setenv(drafter_mxfp8.ENV, "1")
    assert drafter_mxfp8.enabled()


def test_eager_call_stays_with_the_caller():
    module = _linear()
    x = torch.randn(drafter_mxfp8.MIN_ROWS, K, dtype=torch.bfloat16, device="cuda")
    assert drafter_mxfp8.apply(module, x) is None


def test_captured_call_matches_bf16():
    module = _linear()
    x = torch.randn(drafter_mxfp8.MIN_ROWS, K, dtype=torch.bfloat16, device="cuda")
    out = _captured(module, x)
    ref = x @ module.weight.t()
    assert out.shape == ref.shape
    rel = (out.float() - ref.float()).norm() / ref.float().norm()
    assert rel < 0.08


def test_captured_call_below_the_row_threshold_stays_with_the_caller():
    module = _linear()
    x = torch.randn(drafter_mxfp8.MIN_ROWS - 1, K, dtype=torch.bfloat16, device="cuda")
    assert _captured(module, x) is None


def test_module_without_a_copy_or_with_a_bias_is_not_converted():
    plain = nn.Linear(K, N, bias=False, dtype=torch.bfloat16, device="cuda")
    assert drafter_mxfp8.apply(plain, torch.zeros(1, K, device="cuda")) is None
    biased = nn.Linear(K, N, bias=True, dtype=torch.bfloat16, device="cuda")
    assert not drafter_mxfp8.convert(biased)
