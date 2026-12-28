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


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)
@pytest.mark.parametrize(("batch", "k"), [(3, 5), (8, 7)])
def test_batched_verify_replay(batch: int, k: int) -> None:
    device = torch.device("cuda")
    index = torch.arange(batch, device=device)
    drafts = torch.arange(batch * k, device=device).reshape(batch, k)
    logits = torch.arange(batch * (k + 1) * 12, device=device, dtype=torch.float32).view(-1, 12)
    logits = logits[:, :9]
    offsets = 2**33 + index
    slots = (index + 1) % batch
    is_dummy = slots == 0
    # Padding may have non-finite logits. The state index and sampler slot are independent.
    logits.view(batch, k + 1, -1)[is_dummy] = float("nan")
    state_indices = index.flip(0).int()
    previous = torch.full((batch, 3), -1, device=device, dtype=torch.int32)[:, 1]
    lengths = (index + 200_000).int()
    tokens = torch.full((batch, k + 1), -1, device=device, dtype=torch.int32)
    counts = torch.ones(batch, device=device, dtype=torch.int32)
    counter = torch.zeros(1, device=device, dtype=torch.int64)
    pool = torch.arange(16, device=device, dtype=torch.float32) / 16
    params = (3, k + 1, 0.81, pool, counter, 6007, 1009, 16)
    record = (state_indices, is_dummy, previous, lengths)

    def step() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target, ids, rng = pdl.prepare(logits, drafts, slots + 1, offsets, 1, 513)
        rewind = pdl.finish(tokens, counts, ids, params, record)
        return target, rng, rewind

    step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        target, rng, rewind = step()
    for iteration in range(2, 6):
        drafts.add_(7)
        offsets.add_(11)
        graph.replay()
        expected = 3 + (pool[(iteration * 6007 + index * 1009) & 15] < 0.81).int()
        assert counter.item() == iteration
        assert torch.equal(counts, expected)
        assert torch.equal(tokens[:, 1:], drafts.int())
        assert (tokens[:, 0] == -1).all()
        assert torch.equal(rng, offsets + 513)
        assert torch.equal(target, logits.view_as(target).nan_to_num())
        assert torch.equal(previous[state_indices], (expected - 1).masked_fill(is_dummy, -1))
        assert torch.equal(lengths, index + 200_000 + iteration)
        assert torch.equal(rewind, 1 - expected)
