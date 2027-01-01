# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reference tests for RubinNvfp4FusedMoe and RubinNvfp4FusedPreqMoe across certified CELLS."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import moe
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.moe.rubin_nvfp4_fused_moe import (
    rubin_nvfp4_fused_moe,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.moe.rubin_nvfp4_fused_preq_moe import (
    rubin_nvfp4_fused_preq_moe,
)


def _pack_expert_weights(experts: int, out_n: int, in_k: int, dev: torch.device):
    inv_s = torch.ones((1,), dtype=torch.float32, device=dev)
    alpha = torch.full((experts,), 0.125, dtype=torch.float32, device=dev)
    ws, sfs = [], []
    one = torch.ones((1,), dtype=torch.float32, device=dev)
    for _ in range(experts):
        w_bf16 = torch.randn((out_n, in_k), dtype=torch.bfloat16, device=dev) * 0.2
        wq, wsf = fp4_quantize(w_bf16, one, 16)
        ws.append(wq)
        sfs.append(wsf)
    return torch.stack(ws), torch.stack(sfs), inv_s, alpha


def _check_experts(op: OpWrapper, args: tuple) -> None:
    op.is_valid(*args)
    if args[-6].numel() > 1:
        with pytest.raises(AssertionError):
            op.is_valid(*args[:-6], args[-6][:-1], *args[-5:])
    with true_fp32_matmul():
        got = op(*args)
        with patch.object(moe, "_clamped_relu2_op", side_effect=AssertionError("not a reference")):
            ref = op.reference(*args)
    assert got.shape == (args[0].shape[0], args[-4])
    torch.testing.assert_close(got, ref, rtol=0.05, atol=0.05)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cell", rubin_nvfp4_fused_moe.CELLS, ids=lambda c: c.why)
def test_rubin_nvfp4_fused_moe_matches_reference(cell) -> None:
    if torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("SM107 required")
    s = cell.spec
    torch.manual_seed(42)
    dev = torch.device("cuda")
    x = torch.randn((s["tokens"], s["hidden"]), dtype=torch.bfloat16, device=dev) * 0.5
    ids = torch.topk(
        torch.randn((s["tokens"], s["num_slots"]), device=dev), s["topk"], dim=-1
    ).indices.to(torch.int32)
    scores = torch.softmax(torch.randn((s["tokens"], s["topk"]), device=dev), dim=-1).float()
    up_w, up_sf, up_inv, up_a = _pack_expert_weights(
        s["local_experts"], s["inter"], s["hidden"], dev
    )
    dn_w, dn_sf, dn_inv, dn_a = _pack_expert_weights(
        s["local_experts"], s["hidden"], s["inter"], dev
    )
    if "out_features" in s:
        dn_inv = torch.linspace(0.5, 1.25, s["local_experts"], device=dev)
    args = (
        x,
        ids,
        scores,
        up_w,
        up_sf,
        up_inv,
        up_a,
        dn_w,
        dn_sf,
        dn_inv,
        dn_a,
        s.get("out_features", s["hidden"]),
        s["num_slots"],
        s["ep_rank"],
        7.0,
    )
    _check_experts(rubin_nvfp4_fused_moe, args)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cell", rubin_nvfp4_fused_preq_moe.CELLS, ids=lambda c: c.why)
def test_rubin_nvfp4_fused_preq_moe_matches_reference(cell) -> None:
    if torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("SM107 required")
    s = cell.spec
    torch.manual_seed(43)
    dev = torch.device("cuda")
    x_bf16 = torch.randn((s["tokens"], s["hidden"]), dtype=torch.bfloat16, device=dev) * 0.5
    x_q, x_sf_mat = fp4_quantize(
        x_bf16, torch.ones((1,), dtype=torch.float32, device=dev), 16, False, False
    )
    x_sf = x_sf_mat.reshape(-1).view(torch.uint8)
    ids = torch.topk(
        torch.randn((s["tokens"], s["num_slots"]), device=dev), s["topk"], dim=-1
    ).indices.to(torch.int32)
    scores = torch.softmax(torch.randn((s["tokens"], s["topk"]), device=dev), dim=-1).float()
    up_w, up_sf, _, up_a = _pack_expert_weights(s["local_experts"], s["inter"], s["hidden"], dev)
    dn_w, dn_sf, dn_inv, dn_a = _pack_expert_weights(
        s["local_experts"], s["hidden"], s["inter"], dev
    )
    if "out_features" in s:
        dn_inv = torch.linspace(0.5, 1.25, s["local_experts"], device=dev)
    args = (
        x_q,
        x_sf,
        ids,
        scores,
        up_w,
        up_sf,
        up_a,
        dn_w,
        dn_sf,
        dn_inv,
        dn_a,
        s.get("out_features", s["hidden"]),
        s["num_slots"],
        s["ep_rank"],
        7.0,
    )
    _check_experts(rubin_nvfp4_fused_preq_moe, args)
    with pytest.raises(AssertionError):
        rubin_nvfp4_fused_preq_moe.is_valid(x_q, x_sf[:-1], *args[2:])
