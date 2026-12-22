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
"""The filtered Markov chain must publish the proposals it samples, including on replay."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.speculative import filtered_markov
from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata
from tensorrt_llm._torch.speculative.dspark import DSparkWorker
from tensorrt_llm._torch.speculative.filtered_markov import FilteredMarkovSampler
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode


def _worker() -> DSparkWorker:
    worker = DSparkWorker.__new__(DSparkWorker)
    torch.nn.Module.__init__(worker)
    worker.spec_config = SimpleNamespace(use_ancestral_draft_sampling=True, max_draft_len=8)
    worker.mapping = None
    return worker


@pytest.mark.cpu_only
def test_filtered_markov_preserves_other_deployments() -> None:
    worker = _worker()
    draft = SimpleNamespace(has_markov_head=True)
    assert not worker.enable_fused_ancestral_sampling(draft)
    worker.mapping = SimpleNamespace(
        tp_size=8, enable_attention_dp=False, tp_group_shares_requests=True
    )
    worker.enable_tp_sample_sync()
    assert not worker.enable_fused_ancestral_sampling(draft)
    assert worker._tp_sample_mapping is worker.mapping
    worker = _worker()
    worker.mapping = SimpleNamespace(tp_size=16, enable_attention_dp=True)
    assert not worker.enable_fused_ancestral_sampling(draft)
    worker.mapping.enable_attention_dp = False
    worker.spec_config.max_draft_len = 4
    assert not worker.enable_fused_ancestral_sampling(draft)
    assert worker._ancestral_sampler is None


@pytest.mark.cpu_only
def test_filtered_markov_allocates_with_the_agreed_communicator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch import cute_dsl_utils, flashinfer_utils
    from tensorrt_llm._torch.distributed import ll_exchange, mnnvl_memory
    from tensorrt_llm.mapping import Mapping

    mapping = Mapping(world_size=16, tp_size=16, gpus_per_node=4)
    comm = Mock()
    ranks = [(rank, True, True, True) for rank in range(16)]
    comm.allgather.side_effect = [ranks, [True] * 16, [True] * 16]
    # A second local probe would decline the allocation while other ranks enter it.
    probe = Mock(side_effect=[True, False])
    peers = SimpleNamespace(peer_ptrs=list(range(16)), local_ptr=0)
    allocate = Mock(return_value=peers)
    monkeypatch.setattr(mnnvl_memory.TpMnnvlMemory, "get_comm", lambda _: comm)
    monkeypatch.setattr(mnnvl_memory.MnnvlMemory, "supports_mnnvl", probe)
    monkeypatch.setattr(ll_exchange._PeerBuffers, "create_mnnvl", allocate)
    monkeypatch.setattr(cute_dsl_utils, "IS_CUTLASS_DSL_AVAILABLE", True)
    monkeypatch.setattr(flashinfer_utils, "get_env_enable_pdl", lambda: True)
    monkeypatch.setattr(filtered_markov, "mpi_disabled", lambda: False)
    monkeypatch.setattr(filtered_markov, "_supported_weights", lambda *_: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, 3))
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(multi_processor_count=160)
    )
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def init(self, device, pdl, buffers=None, rank=0) -> None:
        self.buffers = buffers

    monkeypatch.setattr(FilteredMarkovSampler, "__init__", init)
    weight = torch.empty(0)
    plan = FilteredMarkovSampler.prepare(mapping, weight, weight)
    assert plan is not None and plan.buffers is peers
    probe.assert_called_once_with()
    allocate.assert_called_once_with(mapping, 2 * 8 * 262144 * 2, 0xFF, comm)

    # If any rank declines the transport, all ranks must use the replicated projection.
    probe.side_effect = [True]
    ranks[-1] = (15, True, False, True)
    comm.allgather.side_effect = [ranks]
    plan = FilteredMarkovSampler.prepare(mapping, weight, weight)
    assert plan is not None and plan.buffers is None
    assert allocate.call_count == 1


@pytest.mark.cpu_only
def test_filtered_markov_cannot_fall_back_on_a_local_alignment_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = FilteredMarkovSampler.__new__(FilteredMarkovSampler)
    plan.device = torch.device("cpu")
    plan.distributed = True
    monkeypatch.setattr(filtered_markov, "_supported_weights", lambda *_: True)
    vocab = 262144
    logits = torch.empty(8 * vocab + 1)[1:].view(1, 8, vocab)
    assert logits.is_contiguous() and logits.data_ptr() % 16 != 0
    ids = torch.zeros(1, dtype=torch.long)
    metadata = SimpleNamespace(
        batch_slot_ids=ids,
        draft_probs=torch.empty(2, 8, vocab),
        dummy_slot_row=1,
        request_seeds=ids,
        request_offsets=ids,
    )
    params = (ids.float(), ids.int(), ids.float(), ids.float())
    args = (ids, torch.empty(0), torch.empty(0), metadata, params)
    # A shorter window is shared by the group and can take the ordinary loop.
    assert plan.sample(logits[:, :7], *args) is None
    with pytest.raises(RuntimeError, match="TP16 Markov sampler"):
        plan.sample(logits, *args)
    plan.distributed = False
    assert plan.sample(logits, *args) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs an SM103 GPU")
@torch.inference_mode()
def test_filtered_markov_graph_replays_and_slot_guards() -> None:
    """Use exact BF16 projections and a sparse distribution far from the nucleus boundary."""
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("Filtered Markov sampling requires SM103")
    device = torch.device("cuda", torch.cuda.current_device())
    vocab = 262144
    md = DFlashSpecMetadata(
        max_num_requests=1,
        num_seq_slots=2,
        max_draft_len=8,
        max_total_draft_tokens=8,
        runtime_draft_len=8,
        num_generations=1,
        spec_dec_mode=SpeculativeDecodingMode.DSPARK,
        vocab_size=vocab,
        draft_vocab_size=vocab,
        use_rejection_sampling=True,
        is_all_greedy_sample=False,
        advanced_sampling_mode=AdvancedSamplingMode.FULL,
        rejection_sample_method="block",
    )
    md.prepare_rejection_sampling_buffers()
    md.request_seeds = torch.tensor([17], device=device)
    md.request_offsets = torch.tensor([0], device=device)
    md.request_temperatures = torch.ones(1, device=device)
    md.request_top_ks = torch.full((1,), 2**31 - 1, dtype=torch.int32, device=device)
    md.request_top_ps = torch.full((1,), 0.99, device=device)
    md.request_min_ps = torch.zeros(1, device=device)
    md.batch_slot_ids.zero_()
    w1 = torch.zeros((vocab, 256), dtype=torch.bfloat16, device=device)
    w2 = torch.zeros_like(w1)
    active = torch.tensor([1, 3, vocab - 1], device=device)
    w1[active, 0] = torch.tensor([1.0, -1.0, 0.5], device=device, dtype=w1.dtype)
    w2[active, 0] = torch.tensor([0.125, -0.5, 0.25], device=device, dtype=w2.dtype)
    draft = SimpleNamespace(markov_w1=w1, markov_w2=w2, has_markov_head=True)
    logits = torch.full((1, 8, vocab), -torch.inf, device=device)
    logits[:, :, active] = torch.tensor([1.0, 0.5, -0.75], device=device)
    logits[:, :, 7] = -10.0
    previous = torch.tensor([-1], dtype=torch.int32, device=device)
    ordinary, worker = _worker(), _worker()
    worker._ancestral_sampler = FilteredMarkovSampler(device, pdl=False)

    def sample(obj: DSparkWorker) -> torch.Tensor:
        ids, stored = obj._sample_block_draft_tokens(
            draft, logits, None, {"first_prev_tokens": previous}, md, 0, 1
        )
        assert stored == md.draft_probs_last_dim == vocab
        return ids

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        sample(worker)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        tokens = sample(worker)

    for slot, anchor, offset in ((0, -1, 0), (1, 3, 2**40 + 288)):
        previous.fill_(anchor)
        md.batch_slot_ids.fill_(slot)
        md.request_offsets.fill_(offset)
        md.draft_probs.fill_(-7.0)
        expected = sample(ordinary)
        expected_q = md.draft_probs[slot].clone()
        md.draft_probs.fill_(-7.0)
        graph.replay()
        assert torch.equal(tokens, expected)
        q = md.draft_probs[slot]
        assert torch.equal(q > 0, expected_q > 0)
        torch.testing.assert_close(q, expected_q, atol=1e-7, rtol=1e-6)
        assert (md.draft_probs[1 - slot] == -7).all() and (
            md.draft_probs[md.dummy_slot_row] == -7
        ).all()
        # Compute each distribution on the actual prefix without invoking another sampler.
        prefix = torch.cat((previous.long(), tokens[0, :-1].long()))
        embeddings = w1[prefix.clamp_min(0), 0].double().masked_fill(prefix < 0, 0.0)
        reference = (
            logits[0, :, active].double() + embeddings[:, None] * w2[active, 0].double()
        ).softmax(-1)
        torch.testing.assert_close(q[:, active].double(), reference, atol=1e-7, rtol=1e-6)
        assert (q > 0).sum() == 24
    for invalid in (-1, 3, (1 << 32) + 1):
        md.batch_slot_ids.fill_(invalid)
        md.draft_probs.fill_(-7.0)
        graph.replay()
        assert torch.equal(tokens, expected)
        assert torch.all(md.draft_probs == -7)

    md.batch_slot_ids.zero_()
    md.request_temperatures.fill_(1e-4)
    logits.fill_(-torch.inf)
    logits[0, 1:, 5:7] = 1.0
    graph.replay()
    assert int(tokens[0, 0]) == 0 and (tokens[0, 1:] == 5).all()
    q = md.draft_probs[0]
    assert (q.sum(-1) == 1).all() and (q.gather(1, tokens.long().T) == 1).all()
