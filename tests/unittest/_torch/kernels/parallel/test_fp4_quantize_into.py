# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``fp4_quantize.into``: NVFP4 quantization into caller-owned buffers matches ``fp4_quantize`` byte for byte."""

import pytest
import torch
from utils.util import getSMVersion, skip_pre_blackwell


@skip_pre_blackwell
@pytest.mark.parametrize("reserved_sms", [0, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows,bucket,hidden", [(37, 64, 7168), (64, 64, 7168), (1, 8, 1024)])
def test_fp4_quantize_into_writes_what_fp4_quantize_returns(
    rows, bucket, hidden, dtype, reserved_sms
):
    """The rows land in the first rows of a bucket's buffers, with or without SMs left to other
    work; the rest stays untouched."""
    torch.manual_seed(rows)
    x = torch.randn(rows, hidden, device="cuda", dtype=dtype)
    scale = torch.tensor([1.7], device="cuda")
    want, want_sf = torch.ops.trtllm.fp4_quantize(x, scale, 16, False, False)
    act = torch.full((bucket, hidden // 2), 9, dtype=torch.uint8, device="cuda")
    act_sf = torch.full((bucket, hidden // 16), 9, dtype=torch.uint8, device="cuda")
    torch.ops.trtllm.fp4_quantize.into(x, scale, act[:rows], act_sf[:rows], False, reserved_sms)
    assert torch.equal(act[:rows], want)
    assert torch.equal(act_sf[:rows].view(-1), want_sf.view(-1))
    assert (act[rows:] == 9).all() and (act_sf[rows:] == 9).all()
    with pytest.raises(RuntimeError):  # a buffer short of the rows
        torch.ops.trtllm.fp4_quantize.into(x, scale, act[: rows - 1], act_sf[:rows], False)


@skip_pre_blackwell
@pytest.mark.parametrize("rows,hidden", [(37, 1056), (130, 7168)])
def test_fp4_quantize_into_swizzled_writes_what_fp4_quantize_returns(rows, hidden):
    """The swizzled layout fills the padded 128 x 4 block as ``fp4_quantize`` does, and no more."""
    torch.manual_seed(rows)
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    scale = torch.tensor([1.7], device="cuda")
    want, want_sf = torch.ops.trtllm.fp4_quantize(x, scale, 16, False, True)
    act = torch.empty((rows, hidden // 2), dtype=torch.uint8, device="cuda")
    tail = 64
    act_sf = torch.full((want_sf.numel() + tail,), 9, dtype=torch.uint8, device="cuda")
    torch.ops.trtllm.fp4_quantize.into(x, scale, act, act_sf, True)
    assert torch.equal(act, want)
    assert torch.equal(act_sf[: want_sf.numel()], want_sf.view(torch.uint8))
    assert (act_sf[want_sf.numel() :] == 9).all()
    with pytest.raises(RuntimeError, match=r"out_sf must be"):
        torch.ops.trtllm.fp4_quantize.into(x, scale, act, act_sf[: want_sf.numel() - 1], True)


@skip_pre_blackwell
def test_fp4_quantize_into_fp16_tail_warp_independent_bytes():
    """FP16 K=1600 exercises 6 full warps plus an 8-lane partial tail warp on the
    8-elements-per-thread path (200 threads = 6 * 32 + 8). Adjacent 16-element groups carry
    distinct power-of-two maxima placed in alternating 8-element halves so both full-warp and
    partial-warp group reductions are verified byte-for-byte against an independent reference."""
    rows, hidden = 5, 1600
    num_groups = hidden // 16

    e2m1_nibbles = {
        0.0: 0x0,
        0.5: 0x1,
        1.0: 0x2,
        1.5: 0x3,
        2.0: 0x4,
        3.0: 0x5,
        4.0: 0x6,
        6.0: 0x7,
        -0.5: 0x9,
        -1.0: 0xA,
        -1.5: 0xB,
        -2.0: 0xC,
        -3.0: 0xD,
        -4.0: 0xE,
        -6.0: 0xF,
    }
    # Even groups put the group max (6.0) in the first 8-element half (lane 2g); odd groups put
    # it (-6.0) in the second 8-element half (lane 2g + 1) while the other half stays <= 3.0.
    even_codes = [
        6.0, -3.0, 2.0, -1.5, 1.0, -0.5, 0.0, 4.0,
        0.5, -1.0, 1.5, -2.0, 3.0, -0.5, 1.0, -1.5,
    ]
    odd_codes = [
        0.5, -1.0, 1.5, -2.0, 3.0, -0.5, 1.0, -1.5,
        -6.0, 3.0, -2.0, 1.5, -1.0, 0.5, 0.0, -4.0,
    ]
    scale_cycle = torch.tensor([0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0], dtype=torch.float32)

    row_idx = torch.arange(rows).unsqueeze(1)
    grp_idx = torch.arange(num_groups).unsqueeze(0)
    group_scales = scale_cycle[(row_idx * 3 + grp_idx) % scale_cycle.numel()]

    codes = (
        torch.tensor(
            [even_codes if g % 2 == 0 else odd_codes for g in range(num_groups)],
            dtype=torch.float32,
        )
        .unsqueeze(0)
        .expand(rows, num_groups, 16)
    )
    x = (
        (codes * group_scales.unsqueeze(-1))
        .reshape(rows, hidden)
        .to(device="cuda", dtype=torch.float16)
    )

    # Independent reference bytes: exact E4M3 scale factors and packed E2M1 FP4 nibbles.
    even_packed = [
        (e2m1_nibbles[even_codes[i + 1]] << 4) | e2m1_nibbles[even_codes[i]]
        for i in range(0, 16, 2)
    ]
    odd_packed = [
        (e2m1_nibbles[odd_codes[i + 1]] << 4) | e2m1_nibbles[odd_codes[i]]
        for i in range(0, 16, 2)
    ]
    expected_fp4 = (
        torch.tensor(
            [even_packed if g % 2 == 0 else odd_packed for g in range(num_groups)],
            dtype=torch.uint8,
            device="cuda",
        )
        .unsqueeze(0)
        .expand(rows, num_groups, 8)
        .reshape(rows, hidden // 2)
    )
    expected_sf = group_scales.to(device="cuda", dtype=torch.float8_e4m3fn).view(torch.uint8)

    global_scale = torch.ones(1, device="cuda", dtype=torch.float32)
    out, out_sf = torch.ops.trtllm.fp4_quantize(x, global_scale, 16, False, False)
    assert torch.equal(out, expected_fp4)
    assert torch.equal(out_sf.view(rows, num_groups), expected_sf)

    act = torch.full((rows, hidden // 2), 9, dtype=torch.uint8, device="cuda")
    act_sf = torch.full((rows, num_groups), 9, dtype=torch.uint8, device="cuda")
    torch.ops.trtllm.fp4_quantize.into(x, global_scale, act, act_sf, False)
    assert torch.equal(act, expected_fp4)
    assert torch.equal(act_sf, expected_sf)


@skip_pre_blackwell
@pytest.mark.parametrize("swizzled", [False, True])
def test_fp4_quantize_into_schema_and_fake(swizzled):
    rows, hidden = 5, 1024
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    scale = torch.tensor([1.7], device="cuda")
    _, want_sf = torch.ops.trtllm.fp4_quantize(x, scale, 16, False, swizzled)
    act = torch.empty((rows, hidden // 2), dtype=torch.uint8, device="cuda")
    act_sf = torch.empty(
        want_sf.numel() if swizzled else (rows, hidden // 16), dtype=torch.uint8, device="cuda"
    )
    torch.library.opcheck(
        torch.ops.trtllm.fp4_quantize.into,
        (x, scale, act, act_sf, swizzled),
        test_utils=("test_schema", "test_faketensor"),
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or getSMVersion() >= 100,
    reason="the refusal is for CUDA GPUs below SM100",
)
def test_fp4_quantize_into_refuses_gpus_below_sm100():
    """Regression: below SM100 the quantization kernel compiles to nothing, so ``.into`` returned
    with the caller's buffers unwritten."""
    rows, hidden = 4, 1024
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    scale = torch.tensor([1.7], device="cuda")
    act = torch.full((rows, hidden // 2), 9, dtype=torch.uint8, device="cuda")
    act_sf = torch.full((rows, hidden // 16), 9, dtype=torch.uint8, device="cuda")
    with pytest.raises(RuntimeError, match="needs SM100 or newer"):
        torch.ops.trtllm.fp4_quantize.into(x, scale, act, act_sf, False)
    assert (act == 9).all() and (act_sf == 9).all()
