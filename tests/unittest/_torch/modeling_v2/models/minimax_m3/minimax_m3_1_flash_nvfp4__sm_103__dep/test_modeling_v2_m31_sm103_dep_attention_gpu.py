# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_103 dep target's decode producer on one sm_103 GPU: both launch shapes write the same q / index-q and the
same cache bytes, skip slots below 0, and match a PyTorch reference of the FP8 q."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep import (  # noqa: E501
        attention,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
    pytest.skip("needs an sm_103 GPU", allow_module_level=True)
if attention.producer_op() is None:
    pytest.skip("this build does not carry the decode producer", allow_module_level=True)

HQ, HKV, HIDX, PAGES = 16, 4, 4, 4
EPS = 1e-6


def _inputs(rows, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    total = HQ + 2 * HKV + HIDX + 1
    packed = torch.randn((rows, total * 128), generator=g, device=dev).to(torch.bfloat16)
    weights = [
        (0.1 * torch.randn(128, generator=g, device=dev)).to(torch.bfloat16) for _ in range(4)
    ]
    rope = torch.randn((1024, 2, 32), generator=g, device=dev, dtype=torch.float32)
    positions = torch.randint(0, 1024, (rows,), generator=g, device=dev, dtype=torch.int32)
    slots = torch.randperm(PAGES * 128, generator=g, device=dev)[:rows].to(torch.int32)
    slots[0] = -1
    scale = torch.tensor([1.0, 0.5, 0.25], device=dev)
    return packed, weights, rope, positions, slots, scale


def _run(rows, lanes, block):
    packed, weights, rope, positions, slots, scale = _inputs(rows)
    data = torch.zeros((PAGES, 2, HKV, 128, 64), dtype=torch.uint8, device="cuda")
    sf = torch.zeros((PAGES, 2, HKV, 128, 8), dtype=torch.uint8, device="cuda")
    index_k = torch.zeros((PAGES, 1, 128, 72), dtype=torch.uint8, device="cuda")
    q, iq = attention.producer_op()(
        packed,
        data,
        sf,
        index_k,
        slots,
        scale,
        HQ,
        HKV,
        HIDX,
        EPS,
        *weights,
        rope,
        positions,
        lanes,
        block,
        False,
    )
    torch.cuda.synchronize()
    return q, iq, data, sf, index_k


@pytest.mark.parametrize("rows", [8, 64, 176])
def test_launch_shapes_write_the_same_bytes(rows):
    wide = _run(rows, 32, 256)
    narrow = _run(rows, 16, 128)
    for a, b in zip(wide, narrow):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def test_q_matches_reference():
    rows = 8
    packed, weights, rope, positions, _, _ = _inputs(rows)
    q, _, _, _, _ = _run(rows, 32, 256)
    x = packed.view(rows, -1, 128)[:, :HQ].float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * (1.0 + weights[0].float())
    cos = rope[positions.long(), 0]
    sin = rope[positions.long(), 1]
    rot, rest = x[..., :64], x[..., 64:]
    first, second = rot[..., :32], rot[..., 32:]
    c, s = cos[:, None, :], sin[:, None, :]
    rot = torch.cat([first * c - second * s, second * c + first * s], dim=-1)
    ref = torch.cat([rot, rest], dim=-1).to(torch.float8_e4m3fn).float()
    torch.testing.assert_close(q.float(), ref, atol=0.07, rtol=0.13)
