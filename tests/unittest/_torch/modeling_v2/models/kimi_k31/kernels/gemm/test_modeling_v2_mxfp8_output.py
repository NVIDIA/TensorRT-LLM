# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify the lane-pair output transpose, including odd rows and CUDA graph replay."""

from dataclasses import replace

import pytest
import torch

__extra_import_path__ = ["../.."]
from _k31_utils import on_sm  # noqa: E402

pytestmark = on_sm(103)


@pytest.mark.parametrize(("rows", "use_pdl"), [(109, False), (239, True)])
def test_lane_pair_output(rows: int, use_pdl: bool) -> None:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import mxfp8_lowm_gemm as mx

    # Two feature tiles expose both lane ordering and the output row stride.
    features, k = 256, 512
    x = torch.randn((rows, k), device="cuda", dtype=torch.bfloat16)
    weights = torch.randn((features, k), device="cuda").to(torch.float8_e4m3fn)
    scales = torch.randint(120, 126, (features * k // 32,), device="cuda", dtype=torch.uint8)
    guarded = torch.full((rows + 2, features), 17, device="cuda", dtype=torch.bfloat16)
    out = guarded[1:-1]
    parent = mx.Mxfp8MidMTactic(mx.mid_mma_n_for(rows), 1, 2, 2)
    packed = replace(parent, packed_output=True)

    def reference() -> torch.Tensor:
        return mx.run_mxfp8_lowm_gemm(x, weights, scales, tactic=parent, use_pdl=use_pdl)

    def launch() -> None:
        mx.run_mxfp8_lowm_gemm(x, weights, scales, out=out, tactic=packed, use_pdl=use_pdl)

    launch()
    assert torch.equal(out.view(torch.int16), reference().view(torch.int16))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    x.neg_()
    out.fill_(float("nan"))
    graph.replay()
    assert torch.equal(out.view(torch.int16), reference().view(torch.int16))
    assert torch.all(guarded[0] == 17) and torch.all(guarded[-1] == 17)


@pytest.mark.parametrize(("rows", "split_k"), [(24, 1), (192, 2), (168, 1), (187, 1), (192, 1)])
def test_mxfp8_weight_panels(rows: int, split_k: int) -> None:
    """Panel packing and persistent tile reuse must preserve every output bit."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import mxfp8_lowm_gemm as mx

    features, k = 512, 512
    x = torch.randn((rows, k), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((features, k), device="cuda").to(torch.float8_e4m3fn)
    scales = torch.randint(120, 126, (features * k // 32,), device="cuda", dtype=torch.uint8)
    packed = mx.pack_mxfp8_weight_panels_inplace(w.clone())
    assert torch.equal(mx.unpack_mxfp8_weight_panels(packed).view(torch.uint8), w.view(torch.uint8))
    if rows <= mx.LOW_M_MAX:
        baseline = candidate = mx._build_low_tactic(rows, features, k, split_k)
    else:
        baseline = candidate = mx._build_mid_tactic(rows, features, k, split_k)
        if split_k == 1:
            # Two CTAs each process two different feature tiles.
            candidate = replace(baseline, packed_output=True, persistent_sms=2)
    expected = mx.run_mxfp8_lowm_gemm(x, w, scales, tactic=baseline)
    actual = mx.run_mxfp8_lowm_gemm(x, packed, scales, tactic=candidate)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    if isinstance(candidate, mx.Mxfp8MidMTactic) and candidate.persistent_sms:
        guarded = torch.full((rows + 2, features), 17, device="cuda", dtype=torch.bfloat16)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            mx.run_mxfp8_lowm_gemm(x, packed, scales, out=guarded[1:-1], tactic=candidate)
        x.neg_()
        graph.replay()
        expected = mx.run_mxfp8_lowm_gemm(x, w, scales, tactic=baseline)
        assert torch.equal(guarded[1:-1].view(torch.int16), expected.view(torch.int16))
        assert torch.all(guarded[0] == 17) and torch.all(guarded[-1] == 17)
