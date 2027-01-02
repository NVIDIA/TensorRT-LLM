# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark draft's pinned cuBLASLt GEMMs on SM107 (``_draft_gemm_pinned``): F.linear's bits in every pinned row band
of the draft head and wo_b, eagerly and on a CUDA-graph replay with changed inputs."""

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.models import modeling_dspark as md

_HEAD = (129280, 5120)
_WO_B = (5120, 8192)


def _runner_or_skip():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("the draft GEMM pins are SM107's")
    md._draft_gemm_runner.cache_clear()
    if md._draft_gemm_runner() is None:
        pytest.skip("this build carries no CublasLtBf16GemmRunner")


@pytest.mark.parametrize(
    ("shape", "rows"),
    [
        (_HEAD, 561),
        (_HEAD, 600),
        (_HEAD, 640),
        (_HEAD, 705),
        (_HEAD, 744),
        (_HEAD, 768),
        (_WO_B, 705),
        (_WO_B, 768),
    ],
)
def test_pins_give_the_bits_of_f_linear(shape, rows) -> None:
    _runner_or_skip()
    g = torch.Generator(device="cuda").manual_seed(rows)
    n, k = shape
    weight = (torch.randn(n, k, generator=g, device="cuda") / k**0.5).bfloat16()
    x = torch.randn(rows, k, generator=g, device="cuda").bfloat16()
    got = md._draft_gemm_pinned(x.view(rows // 3, 3, k) if rows % 3 == 0 else x, weight)
    assert got is not None
    assert torch.equal(
        got.reshape(rows, n).view(torch.int16), F.linear(x, weight).view(torch.int16)
    )


@pytest.mark.parametrize(("shape", "rows"), [(_HEAD, 765), (_WO_B, 765), (_HEAD, 612)])
def test_graph_replays_keep_the_bits_on_changed_inputs(shape, rows) -> None:
    _runner_or_skip()
    g = torch.Generator(device="cuda").manual_seed(7 + rows)
    n, k = shape
    weight = (torch.randn(n, k, generator=g, device="cuda") / k**0.5).bfloat16()
    x = torch.randn(rows, k, generator=g, device="cuda").bfloat16()
    md._draft_gemm_pinned(x, weight)  # plans the algo before capture
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = md._draft_gemm_pinned(x, weight)
    for step in range(3):
        x.copy_(torch.randn(rows, k, generator=g, device="cuda").bfloat16() * (step + 1))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), F.linear(x, weight).view(torch.int16)), step
