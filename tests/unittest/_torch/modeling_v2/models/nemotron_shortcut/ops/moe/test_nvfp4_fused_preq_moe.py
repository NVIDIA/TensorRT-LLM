# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certify Nvfp4FusedPreQMoe against its independent per-expert reference."""

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.moe.nvfp4_fused_preq_moe import (
    nvfp4_fused_preq_moe,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="Nvfp4FusedPreQMoe requires Blackwell SM100/SM103",
)


def _pack_expert_bank(
    experts: int, rows: int, cols: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    ws, sfs = [], []
    inv = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    for _ in range(experts):
        w = torch.randn((rows, cols), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.25
        packed, sf = fp4_quantize(w, inv, 16)
        ws.append(packed)
        sfs.append(sf.reshape(-1).view(torch.uint8))
    alpha = torch.full((experts,), 1.0, device="cuda", dtype=torch.float32)
    return torch.stack(ws), torch.stack(sfs), alpha


@pytest.mark.parametrize("cell", nvfp4_fused_preq_moe.CELLS, ids=lambda cell: cell.why)
def test_nvfp4_fused_preq_moe_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    tokens = cell.spec["tokens"]
    local_experts = cell.spec["local_experts"]
    hidden = cell.spec["hidden"]
    inter = cell.spec["inter"]
    topk = cell.spec["topk"]
    ep_rank = cell.spec["ep_rank"]
    num_slots = cell.spec["num_slots"]
    batch_invariant = cell.spec["batch_invariant"]
    gen = torch.Generator(device="cuda").manual_seed(606 + tokens + ep_rank)
    x = torch.randn((tokens, hidden), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.5
    inv_in = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    x_q, x_sf = fp4_quantize(x, inv_in, 16, False, False)
    logits = torch.randn((tokens, num_slots), device="cuda", generator=gen)
    expert_ids = logits.topk(topk, dim=-1).indices.to(torch.int32).contiguous()
    scores = torch.rand((tokens, topk), device="cuda", dtype=torch.float32, generator=gen)
    up_w, up_sf, up_alpha = _pack_expert_bank(local_experts, inter, hidden, 700 + ep_rank)
    down_w, down_sf, down_alpha = _pack_expert_bank(local_experts, hidden, inter, 800 + ep_rank)
    down_inv = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    args = (
        x_q,
        x_sf,
        expert_ids,
        scores,
        up_w,
        up_sf,
        up_alpha,
        down_w,
        down_sf,
        down_inv,
        down_alpha,
        hidden,
        num_slots,
        ep_rank,
        7.0,
        batch_invariant,
    )
    certifying(nvfp4_fused_preq_moe)
    with true_fp32_matmul():
        actual = nvfp4_fused_preq_moe(*args)
        expected = nvfp4_fused_preq_moe.reference(*args)
    torch.testing.assert_close(actual, expected, rtol=0.05, atol=0.05)


@pytest.mark.parametrize("batch_invariant", [False, True])
def test_nvfp4_fused_preq_moe_sentinel_ids_and_duplicate_rejection(batch_invariant: bool) -> None:
    """Allow repeated -1 and num_slots sentinels with zero contribution while rejecting real duplicates."""
    local_experts, hidden, inter, num_slots = 4, 256, 256, 4
    gen = torch.Generator(device="cuda").manual_seed(909)
    x = torch.randn((3, hidden), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.5
    inv_in = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    x_q, x_sf = fp4_quantize(x, inv_in, 16, False, False)
    expert_ids = torch.tensor(
        [[-1, -1], [num_slots, num_slots], [0, -1]], device="cuda", dtype=torch.int32
    ).contiguous()
    scores = torch.tensor(
        [[0.7, 0.3], [0.6, 0.4], [0.8, 0.2]], device="cuda", dtype=torch.float32
    ).contiguous()
    up_w, up_sf, up_alpha = _pack_expert_bank(local_experts, inter, hidden, 910)
    down_w, down_sf, down_alpha = _pack_expert_bank(local_experts, hidden, inter, 911)
    down_inv = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    args = (
        x_q,
        x_sf,
        expert_ids,
        scores,
        up_w,
        up_sf,
        up_alpha,
        down_w,
        down_sf,
        down_inv,
        down_alpha,
        hidden,
        num_slots,
        0,
        7.0,
        batch_invariant,
    )
    nvfp4_fused_preq_moe.is_valid(*args)
    with true_fp32_matmul():
        actual = nvfp4_fused_preq_moe(*args)
        expected = nvfp4_fused_preq_moe.reference(*args)
    torch.testing.assert_close(actual[:2], torch.zeros_like(actual[:2]), rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0.05, atol=0.05)

    dup_ids = torch.tensor([[0, 0], [1, 2], [0, -1]], device="cuda", dtype=torch.int32).contiguous()
    bad_args = (*args[:2], dup_ids, *args[3:])
    with pytest.raises(AssertionError):
        nvfp4_fused_preq_moe.is_valid(*bad_args)
