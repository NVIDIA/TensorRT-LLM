# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Kimi K3.1 SM103 DEP MXFP4 W4A8 MegaMoE staging and ring-combine chunking."""

from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from tensorrt_llm.mapping import Mapping

_PKG = "tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__dep"


@pytest.mark.cpu_only
def test_tray_process_group_keeps_nccl2_startup_policy(
    monkeypatch: pytest.MonkeyPatch, fresh_nccl_backend: None
) -> None:
    monkeypatch.delenv("TLLM_DISABLE_MPI", raising=False)
    tray_weights = import_module(f"{_PKG}.ops.gemm.tray_weights")
    create_group = Mock()
    monkeypatch.setattr(tray_weights, "ensure_cutedsl_torch_distributed", Mock())
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD=SimpleNamespace(bound_device_id=None)))
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(dist, "new_group", create_group)

    mapping = Mapping(world_size=8, rank=5, tp_size=8)
    assert tray_weights.tray_process_group(mapping) is create_group.return_value

    options = create_group.call_args.kwargs["pg_options"]
    assert getattr(options, "lazy_init", False) is hasattr(
        dist.ProcessGroupNCCL.Options(), "lazy_init"
    )
    create_group.assert_called_once_with(
        ranks=[4, 5, 6, 7],
        backend="nccl",
        use_local_synchronization=True,
        pg_options=options,
        device_id=torch.device("cuda", 1),
    )


@pytest.mark.parametrize("m,cap,live", [(40, 40, 40), (84, 120, 60), (192, 192, 132)])
def test_stage_route_and_mxfp8_matches_mxfp8_quantize(m, cap, live):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    stage_route_and_mxfp8 = import_module(
        f"{_PKG}.kernels.moe.dep_mxfp4_stage"
    ).stage_route_and_mxfp8

    x = (torch.randn((m, 3584), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    logits = torch.randn((m, 896), device="cuda", dtype=torch.float32).contiguous()
    # Separate winners from the cutoff even when sigmoid rounds to a tie.
    bias = torch.zeros(896, device="cuda")
    bias[::56] = 2.0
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
    ids, order = bucket.topk_idx[:live].sort(dim=-1)
    expected = torch.arange(0, 896, 56, device="cuda").expand(live, -1)
    assert torch.equal(ids, expected)
    scores = logits[:live].sigmoid().gather(1, expected)
    torch.testing.assert_close(
        bucket.topk_weights[:live].gather(1, order), scores / scores.sum(dim=1, keepdim=True)
    )
    if live < cap:
        assert (bucket.topk_idx[live:] == -1).all()
        assert (bucket.topk_weights[live:] == 0.0).all()
