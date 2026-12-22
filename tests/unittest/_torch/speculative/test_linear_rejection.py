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
"""Regression tests for slot-indexed linear rejection sampling."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata
from tensorrt_llm._torch.speculative.dspark import DSparkWorker
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode, SpecWorkerBase
from tensorrt_llm._torch.speculative.linear_block_emission import sample_block_emission
from tensorrt_llm._torch.speculative.linear_block_verify import (
    draft_rng_offsets,
    zero_padding_rows_inplace,
)
from tensorrt_llm._torch.speculative.linear_target_probs import target_probs
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

_VOCAB = 262144


def _worker() -> DSparkWorker:
    worker = DSparkWorker.__new__(DSparkWorker)
    torch.nn.Module.__init__(worker)
    worker._d2t = None
    worker.force_num_accepted_tokens = 0.0
    return worker


@pytest.mark.cpu_only
def test_linear_sampling_requires_opt_in_and_cuda() -> None:
    """Decline CPU inputs before touching logits or advancing a request."""
    worker = _worker()
    assert not worker._linear_rejection_enabled
    worker.enable_linear_rejection_sampling()
    assert worker._linear_rejection_enabled and not _worker()._linear_rejection_enabled
    logits = torch.ones(9, 1024)
    slots = torch.tensor([0])
    zeros = torch.zeros(9)
    assert zero_padding_rows_inplace(logits, slots, 1, 9) is None
    assert draft_rng_offsets(slots, 0, 1, 8, 9, 32) is None
    assert target_probs(logits, zeros, zeros.int(), zeros, zeros) is None
    assert sample_block_emission(logits[:1], slots, slots) is None
    assert torch.all(logits == 1)


@pytest.mark.cpu_only
def test_force_keeps_the_unforced_suffix() -> None:
    """A handoff can have real probabilities while its length must remain natural."""
    worker = _worker()
    drafts = torch.arange(16, dtype=torch.int32).reshape(2, 8)
    result = torch.full((2, 9), -1, dtype=torch.int32)
    result[:, 0] = 41
    meta = SimpleNamespace(real_draft_rows=torch.tensor([False, True]), is_cuda_graph=False)
    untouched = result.clone()
    worker._fill_forced_drafts(result, drafts, meta)
    assert torch.equal(result, untouched)
    worker.force_num_accepted_tokens = 3.0
    worker._fill_forced_drafts(result, drafts, meta)
    counts = worker._apply_force_accepted_tokens(
        torch.tensor([2, 1], dtype=torch.int32), 0, 8, spec_metadata=meta
    )
    assert counts.tolist() == [2, 4]
    assert torch.equal(result[0], untouched[0])
    assert torch.equal(result[1, 1:], drafts[1])
    assert result[1, 0] == 41


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_draft_rng_and_padding_replay() -> None:
    """Read changed RNG offsets and zero only padding after graph capture."""
    slots = torch.tensor([0], device="cuda")
    offsets = torch.tensor([32, 64], device="cuda")
    logits = torch.ones((8, 1024), device="cuda")

    def launch() -> torch.Tensor:
        assert zero_padding_rows_inplace(logits, slots, 2, 8) is logits
        values = draft_rng_offsets(offsets, 1, 2, 8, 9, 32)
        assert values is not None
        return values

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = launch()
    for i, slot in enumerate((1, 2, 0)):
        slots.fill_(slot)
        offsets[1] = (1 << 40) + 576 * i
        logits.fill_(float("nan") if slot == 2 else 3.0)
        graph.replay()
        assert torch.all(logits == (0.0 if slot == 2 else 3.0))
        expected = offsets[1] + torch.arange(9, 17, device="cuda") * 32
        assert torch.equal(result, expected[:, None])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_slot_rejection_graph() -> None:
    """Compare the actual worker against the reference on slot changes and fixed suffixes."""
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (props.major, props.minor) != (10, 3) or props.multi_processor_count < 144:
        pytest.skip("requires 144 SM103 multiprocessors")
    meta = DFlashSpecMetadata(
        max_num_requests=1,
        num_seq_slots=2,
        max_draft_len=8,
        max_total_draft_tokens=8,
        runtime_draft_len=8,
        num_generations=1,
        spec_dec_mode=SpeculativeDecodingMode.DSPARK,
        vocab_size=_VOCAB,
        enable_penalty=True,
        use_rejection_sampling=True,
        rejection_sample_method="block",
        is_all_greedy_sample=False,
        advanced_sampling_mode=AdvancedSamplingMode.FULL,
    )
    meta.prepare_rejection_sampling_buffers()
    meta.prepare_penalty_buffers()
    meta.prepare_logit_edit_buffers()
    meta.temperatures = torch.ones(9, device="cuda")
    meta.top_ks = torch.full((9,), torch.iinfo(torch.int32).max, dtype=torch.int32, device="cuda")
    meta.top_ps = torch.full((9,), 0.99, device="cuda")
    meta.min_ps = torch.zeros(9, device="cuda")
    meta.request_seeds = torch.tensor([17], device="cuda")
    meta.request_offsets = torch.zeros_like(meta.request_seeds)
    meta.batch_slot_ids.zero_()
    meta.draft_tokens = torch.full((8,), 5, dtype=torch.int32, device="cuda")
    meta.draft_prob_lens = torch.tensor([8], dtype=torch.int32, device="cuda")
    meta.draft_probs.zero_()
    meta.draft_probs[0, :, 5] = 1.0
    meta.draft_probs[1, :, 7] = 1.0
    logits = torch.full((9, _VOCAB), -torch.inf, device="cuda")
    logits[:, 5] = 1.0
    # Exercise different device-side filter branches in a single target launch.
    logits[:, 7] = 1.0
    logits[:, 11] = 0.0
    meta.temperatures[0] = 1e-5
    meta.top_ks[1] = 1
    meta.top_ps[2] = 0.25
    meta.min_ps[3] = 0.5
    meta.top_ps[4] = 1.0
    args = (logits, meta.temperatures, meta.top_ks, meta.top_ps, meta.min_ps)
    prob = target_probs(*args)
    assert prob is not None
    expected = SpecWorkerBase._compute_probs_from_logits(AdvancedSamplingMode.FULL, *args)
    torch.testing.assert_close(prob, expected, rtol=2e-6, atol=1e-7)
    assert prob[0, 5] == 1 and prob[0, 7] == 0
    meta.temperatures.fill_(1.0)
    meta.top_ks.fill_(torch.iinfo(torch.int32).max)
    meta.top_ps.fill_(0.99)
    meta.min_ps.zero_()
    logits[:, 7] = logits[:, 11] = -torch.inf
    attn = SimpleNamespace(num_seqs=1, num_contexts=0)
    reference, actual = _worker(), _worker()
    actual.enable_fused_logit_edits()
    actual.enable_fused_block_verify()
    actual.enable_linear_rejection_sampling()
    assert meta.logit_edit_state is not None
    meta.logit_edit_state.shift_rows.zero_()

    def run(worker: DSparkWorker) -> tuple[torch.Tensor, torch.Tensor]:
        return worker.sample_and_accept_draft_tokens(logits, attn, meta)

    # Fail when the tested graph silently declines to the gathered verifier.
    with patch.object(
        SpecWorkerBase, "_sample_and_accept_draft_tokens_rejection", side_effect=AssertionError
    ):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run(actual)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run(actual)

    for slot, length, accepted in ((0, 8, 8), (1, 8, 4), (0, 3, 7), (1, 0, 0)):
        token = 5 if slot == 0 else 7
        meta.batch_slot_ids.fill_(slot)
        meta.draft_prob_lens.fill_(length)
        meta.draft_tokens.fill_(token)
        meta.draft_probs[slot, length:].fill_(float("nan"))
        meta.request_seeds.fill_(17 if slot == 0 else -1)
        meta.request_offsets.add_(576)
        logits.fill_(-torch.inf)
        logits[:accepted, token] = 1.0
        logits[accepted:, 13] = 1.0
        before, proposals = logits.clone(), meta.draft_probs.clone()
        want = run(reference)
        assert int(want[1]) == accepted + 1
        graph.replay()
        torch.testing.assert_close(captured, want, rtol=0, atol=0)
        torch.testing.assert_close(logits, before, rtol=0, atol=0)
        torch.testing.assert_close(meta.draft_probs, proposals, rtol=0, atol=0, equal_nan=True)
