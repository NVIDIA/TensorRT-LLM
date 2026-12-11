# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Kimi K3.1 SM103 DEP MXFP4 W4A8 MegaMoE staging and ring-combine chunking."""

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch

_PKG = "tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__dep"


@pytest.mark.parametrize("m,cap,live", [(40, 40, 40), (84, 120, 60), (192, 192, 132)])
def test_stage_route_and_mxfp8_matches_mxfp8_quantize(m, cap, live):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    stage_route_and_mxfp8 = import_module(
        f"{_PKG}.kernels.moe.dep_mxfp4_stage"
    ).stage_route_and_mxfp8

    x = (torch.randn((m, 3584), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    logits = torch.randn((m, 896), device="cuda", dtype=torch.float32).contiguous()
    bias = torch.randn((896,), device="cuda", dtype=torch.float32).contiguous()
    ref_q, ref_sf = torch.ops.trtllm.mxfp8_quantize(x[:live], False, 32)
    ref_q = ref_q.view(torch.uint8)
    ref_sf = ref_sf.view(torch.uint8).view(live, 3584 // 32)
    bucket = SimpleNamespace(
        max_tokens=cap,
        activation=torch.zeros((cap, 3584), dtype=torch.uint8, device="cuda"),
        activation_sf=torch.zeros((cap, 3584 // 32), dtype=torch.uint8, device="cuda"),
        topk_idx=torch.zeros((cap, 16), dtype=torch.int64, device="cuda"),
        topk_weights=torch.ones((cap, 16), dtype=torch.float32, device="cuda"),
    )
    rr = torch.tensor([live], dtype=torch.int32, device="cuda") if live < m else None
    stage_route_and_mxfp8(logits, bias, 1.0, x, bucket, real_rows=rr)
    torch.cuda.synchronize()
    assert torch.equal(bucket.activation_sf[:live], ref_sf)
    assert torch.equal(bucket.activation[:live], ref_q)
    assert (bucket.topk_idx[:live] >= 0).all()
    if live < cap:
        assert (bucket.topk_idx[live:] == -1).all()
        assert (bucket.topk_weights[live:] == 0.0).all()


@pytest.mark.cpu_only
@pytest.mark.parametrize("rows", [0, 7, 8])
def test_ring_combine_redirects_only_full_local_chunks(rows):
    experts = import_module(f"{_PKG}.ops.moe.dep_mxfp4_megamoe").K31DepMxfp4MegaMoeExperts
    chunk = 4
    bucket = SimpleNamespace(tactic=SimpleNamespace(ring_token_blocks=32))
    workspace = SimpleNamespace(chunk_tokens=chunk, buckets=(bucket,))
    destinations = []

    def run_chunk(x, logits, chunk_max, *, first, last, output):
        destinations.append(output)
        assert chunk_max == chunk
        if output is None:
            return x + 1
        assert len(output) == chunk
        return torch.add(x, 1, out=output)

    layer = SimpleNamespace(_workspace=workspace, _run_chunk=run_chunk)
    x = torch.arange(rows * 2, dtype=torch.bfloat16).view(rows, 2)
    joined = experts.forward(layer, x, torch.empty((rows, 1)), [rows, 8])
    assert torch.equal(joined, x + 1)
    for start, dest in zip(range(0, 8, chunk), destinations, strict=True):
        if start + chunk <= rows:
            assert dest.data_ptr() == joined[start:].data_ptr()
        else:
            assert dest is None
