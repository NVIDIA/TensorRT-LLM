# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Check linear logit edits and history updates on changed graph inputs."""

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.sampler.penalties import PenaltyState
from tensorrt_llm._torch.speculative.fused_logit_edits import (
    commit_single_request,
    edit_single_request,
)
from tensorrt_llm._torch.speculative.logit_edits import LogitEditState


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@torch.inference_mode()
def test_history_and_edits_follow_the_replayed_slot() -> None:
    # The final biased token occupies a partial second tile.
    vocab = 8201
    penalty = PenaltyState.create(slot_capacity=2, vocab_size=vocab)
    edits = LogitEditState.create(slot_capacity=2, vocab_size=vocab)
    slots = torch.zeros(1, device="cuda", dtype=torch.int64)
    scores = torch.zeros((9, vocab), device="cuda")
    scores[:, 0] = -0.0
    scores[:, 31] = 2.0
    scores[:, -1] = 1.5
    original = scores.clone()
    drafts = torch.tensor([[31, 1, 1, 3, -2, 5, 6, 7]], dtype=torch.int32, device="cuda")
    tokens = torch.tensor([[31, 2, 2, -1, vocab, 0, 0, 2, 2]], dtype=torch.int32, device="cuda")
    length = torch.zeros(1, dtype=torch.int32, device="cuda")

    def step() -> torch.Tensor:
        edited = edit_single_request(scores, drafts, slots, penalty, edits)
        assert edited is not None
        assert commit_single_request(tokens, length, slots, penalty, edits)
        return edited

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = step()

    # Enable penalties and both sparse tables after capture.
    penalty.active[1] = True
    penalty.counts[1, 31] = 3
    penalty.repetition[1] = 2.0
    penalty.presence[1] = 1.0
    penalty.frequency[1] = 0.125
    edits.bias_ids[1, :3] = torch.tensor([0, 31, vocab - 1], device="cuda")
    edits.bias_values[1, :3] = torch.tensor([1.0, 0.5, -0.25], device="cuda")
    edits.ban_tokens[1, :2] = vocab - 1
    edits.ban_valid[1, :2] = True
    edits.ban_prefixes[1, :2, -1] = 31
    counts = penalty.counts.clone()
    tail = edits.tail.clone()
    for slot, n in ((1, 6), (0, 9), (edits.dummy_row, 2), (1, 1)):
        slots.fill_(slot)
        length.fill_(n)
        graph.replay()
        # Ignore out-of-vocabulary IDs in the counts. Keep their positions in the tail.
        if slot == 1:
            counts[slot, 31] += 1
            if n == 6:
                counts[slot, 2] += 2
                counts[slot, 0] += 1
                assert out[0, 0] == 1.0
                assert out[0, 31] == -0.125
                assert out[1, 31] == -0.25
            assert out[0, -1] == 1.25 and torch.isneginf(out[1, -1])
        else:
            assert torch.equal(out, original)
            assert not torch.signbit(out[0, 0])
        tail[slot] = torch.cat((tail[slot], tokens[0, :n]))[-tail.shape[1] :]
        assert torch.equal(penalty.counts, counts)
        assert torch.equal(edits.tail, tail)
        assert torch.equal(scores.view(torch.int32), original.view(torch.int32))

    assert not commit_single_request(tokens[:, :-1], length, slots, penalty, edits)
    assert torch.equal(penalty.counts, counts) and torch.equal(edits.tail, tail)
