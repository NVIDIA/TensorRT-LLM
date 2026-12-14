# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.spec import (
    pdl_verify_bookkeeping as pdl,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.spec.dspark_verify_bookkeeping import (
    finish_single_verify,
    prepare_single_verify,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dflash2_step_bookkeeping import (
    k31_dflash2_accept_record,
)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_verify_prologue_loads_signed_slot_and_strided_target_rows(dtype):
    device = torch.device("cuda")
    raw = (
        torch.arange(8 * 1032, device=device, dtype=torch.float32)
        .reshape(8, 1032)[:, :1025]
        .to(dtype)
    )
    drafts = torch.arange(7, device=device, dtype=torch.int64).reshape(1, 7)
    slot = torch.tensor([5], device=device, dtype=torch.int64)
    offset = torch.tensor([2**33 - 7], device=device, dtype=torch.int64)
    for dummy in (-1, 0, 5, 9):
        expected = prepare_single_verify(raw, drafts, slot, offset, dummy, 513)
        actual = pdl.prepare(raw, drafts, slot, offset, dummy, 513)
        for x, y in zip(actual, expected):
            torch.testing.assert_close(x, y, atol=0, rtol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)
def test_verify_commit_keeps_dummies_and_advances_fractional_counter_once():
    d = torch.device("cuda")
    slots = torch.tensor([2], dtype=torch.int64, device=d)
    dummy = torch.zeros(1, dtype=torch.bool, device=d)
    ids = torch.arange(100, 107, device=d, dtype=torch.int32).reshape(1, 7)
    pool = torch.tensor(
        [0.05, 0.95, 0.15, 0.55, 0.21, 0.08, 0.0, 0.88], device=d, dtype=torch.float32
    )
    for force, draw, is_dummy in [
        (False, False, False),
        (True, False, True),
        (True, True, False),
        (True, True, True),
    ]:
        dummy.fill_(is_dummy)

        def buffers():
            return (
                torch.full((1, 8), 17, dtype=torch.int32, device=d),
                torch.tensor([2], dtype=torch.int32, device=d),
                torch.tensor([12], dtype=torch.int64, device=d),
                torch.full((4, 3), 4, dtype=torch.int32, device=d)[:, 1],
                torch.tensor([1001], dtype=torch.int32, device=d),
            )

        def params(c):
            return (
                (3, 8, 0.16, pool if draw else None, c if draw else None, 3, 0, 8)
                if force
                else None
            )

        a, ac, ca, av, ak = buffers()
        b, bc, cb, bv, bk = buffers()
        finish_single_verify(a, ac, ids, params(ca))
        ra = k31_dflash2_accept_record(ac, slots, dummy, av, ak)
        rb = pdl.finish(b, bc, ids, params(cb), (slots, dummy, bv, bk))
        for x, y in zip((a, ac, ca, av, ak, ra), (b, bc, cb, bv, bk, rb)):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
