# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dspark_step_fold import (
    K31DrafterStepFold,
)
from tensorrt_llm._torch.utils import make_weak_ref


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)
@pytest.mark.parametrize(
    "row_dtype,width,rewind", [(torch.int32, 8, False), (torch.int64, 16, True)]
)
def test_drafter_store_and_next_inputs_share_the_replayed_tokens(row_dtype, width, rewind):
    def buffer(*shape):
        return torch.full(shape, -91, device="cuda", dtype=torch.int32)

    sampler = SimpleNamespace(
        new_tokens=buffer(width, 3, 1),
        next_new_tokens=buffer(width, 3, 1),
        next_draft_tokens=buffer(3, width - 1),
        new_tokens_lens=buffer(3),
    )
    inputs = (buffer(10), buffer(10), buffer(10), buffer(2))
    fold = K31DrafterStepFold()
    fold.bind_engine_buffers(*inputs, 1)
    fold.bind_sampler_store(sampler)
    kv = buffer(1)
    delta = buffer(1)
    accepted = buffer(1, 8)
    draft = buffer(1, 7)
    row = torch.zeros(1, device="cuda", dtype=row_dtype)
    count = torch.zeros(1, device="cuda", dtype=torch.int32)
    assert fold.finish(kv[:0], delta[:0], accepted, row, count, draft, True) is None
    fold.finish(kv, delta, accepted, row, count, draft, rewind)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fold.finish(kv, delta, accepted, row, count, draft, rewind)
        outputs = dict(
            new_tokens=accepted, new_tokens_lens=count, next_draft_tokens=draft, next_new_tokens=out
        )
        fold.tag_outputs(outputs)
    replayed = make_weak_ref(outputs)
    assert replayed["new_tokens"] is not accepted
    last = None
    for visit, (slot, n) in enumerate(((1, 0), (1, 8), (None, 3), (2, 1), (2, 5))):
        armed = None if slot is None else [slot]
        assert fold.begin_step(armed, 1) == (slot is not None and slot == last)
        count.fill_(n)
        kv.fill_(19)
        delta.fill_(3)
        accepted.copy_((torch.arange(8, device="cuda") + visit * 23).view(1, 8))
        draft.copy_((torch.arange(7, device="cuda") + 73 + visit * 31).view(1, 7))
        for tensor in (
            *inputs,
            sampler.new_tokens,
            sampler.next_new_tokens,
            sampler.new_tokens_lens,
            sampler.next_draft_tokens,
        ):
            tensor.fill_(-91)
        graph.replay()
        torch.cuda.synchronize()
        expected = torch.cat((accepted[:, (n - 1) % 8].view(1, 1), draft), dim=1)
        assert torch.equal(replayed["next_new_tokens"], expected)
        assert kv.item() == (16 if rewind else 19)
        assert fold.sampler_rows_stored(replayed, 0, [] if armed is None else armed) == (
            armed is not None
        )
        if slot is None:
            assert all(
                (t == -91).all()
                for t in (
                    *inputs,
                    sampler.new_tokens,
                    sampler.next_new_tokens,
                    sampler.new_tokens_lens,
                    sampler.next_draft_tokens,
                )
            )
        else:
            assert torch.equal(sampler.new_tokens[:8, slot, 0], accepted[0])
            assert torch.equal(sampler.next_new_tokens[:8, slot, 0], expected[0])
            assert torch.equal(sampler.next_draft_tokens[slot, :7], draft[0])
            assert sampler.new_tokens_lens[slot].item() == n
            assert (sampler.new_tokens[8:, slot, 0] == 0).all() and (
                sampler.next_new_tokens[8:, slot, 0] == 0
            ).all()
            assert (sampler.next_draft_tokens[slot, 7:] == 0).all()
            assert torch.equal(inputs[0][:8], expected[0]) and torch.equal(inputs[1][:7], draft[0])
            assert (inputs[2][:8] == n).all() and inputs[3][0].item() == n - 8
        last = slot
    fold.bind_sampler_store(sampler)
    assert not fold.begin_step([2], 1)
    assert not fold.sampler_rows_stored(replayed, 0, [2])


def test_single_request_step_fold_respects_pdl_and_draft_scheduling(monkeypatch):
    mapping = SimpleNamespace(tp_size=16, pp_size=1, enable_attention_dp=False)
    spec = SimpleNamespace(
        max_draft_len=7, enable_confidence_scheduling=False, draft_len_schedule=None
    )
    config = SimpleNamespace(mapping=mapping, max_batch_size=1, spec_config=spec)
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "0")
    assert not K31DrafterStepFold.supports(config)
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    assert K31DrafterStepFold.supports(config)
    spec.enable_confidence_scheduling = True
    assert not K31DrafterStepFold.supports(config)
    spec.enable_confidence_scheduling = False
    spec.draft_len_schedule = {1: 7, 2: 0}
    assert not K31DrafterStepFold.supports(config)
