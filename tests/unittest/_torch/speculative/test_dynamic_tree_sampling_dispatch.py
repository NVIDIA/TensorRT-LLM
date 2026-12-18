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
"""Target sampling of the Eagle3 dynamic-tree worker under ``AdvancedSamplingMode.FULL``."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tensorrt_llm._torch.speculative.eagle3_dynamic_tree import Eagle3OneModelDynamicTreeWorker
from tensorrt_llm._torch.speculative.interface import SpecMetadata
from tensorrt_llm._torch.speculative.mtp_dynamic_tree import MTPEagleDynamicTreeWorker
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

DEV = "cuda"
VOCAB = 4096
NODES = 3
DISABLE_TOPK = torch.iinfo(torch.int32).max


def _worker(
    batch: int,
    cls: type[
        Eagle3OneModelDynamicTreeWorker | MTPEagleDynamicTreeWorker
    ] = Eagle3OneModelDynamicTreeWorker,
) -> Eagle3OneModelDynamicTreeWorker | MTPEagleDynamicTreeWorker:
    worker = object.__new__(cls)
    worker.spec_config = SimpleNamespace(max_draft_len=1)
    worker.force_num_accepted_tokens = 0.0
    worker.tokens_per_gen_step = NODES
    worker._max_batch_size = batch
    worker._max_path_len = 2
    worker._accepted_tokens_buf = torch.zeros(batch, 2, dtype=torch.int32, device=DEV)
    worker._num_accepted_tokens_buf = torch.ones(batch, dtype=torch.int32, device=DEV)
    worker._accepted_draft_indices_tensor = torch.full(
        (batch, 1), -1, dtype=torch.int32, device=DEV
    )
    worker._target_tokens_buf = torch.zeros(batch * NODES, dtype=torch.int64, device=DEV)
    worker.spec_tree_manager = None
    return worker


def _metadata(rows: int, seeds: torch.Tensor, *, min_p: float = 0.0) -> SimpleNamespace:
    """Per-row sampling params for ``rows`` context requests, one logits row each."""
    temperatures = torch.ones(rows, dtype=torch.float32, device=DEV)
    top_ks = torch.full((rows,), DISABLE_TOPK, dtype=torch.int32, device=DEV)
    top_ps = torch.ones(rows, dtype=torch.float32, device=DEV)
    min_ps = torch.full((rows,), min_p, dtype=torch.float32, device=DEV)
    return SimpleNamespace(
        advanced_sampling_mode=AdvancedSamplingMode.FULL,
        is_all_greedy_sample=False,
        is_cuda_graph=False,
        temperatures=temperatures,
        top_ks=top_ks,
        top_ps=top_ps,
        min_ps=min_ps,
        seeds=seeds,
        offsets=torch.zeros(rows, dtype=torch.int64, device=DEV),
    )


def _sample_contexts(rejection: bool, logits: torch.Tensor, metadata) -> torch.Tensor:
    rows = logits.shape[0]
    worker = _worker(rows)
    method = (
        worker._sample_and_accept_dynamic_tree_rejection
        if rejection
        else worker._sample_and_accept_dynamic_tree
    )
    accepted, _ = method(logits, None, metadata, rows, rows, 0)
    return accepted[:, 0].clone()


@pytest.mark.parametrize("rejection", [False, True], ids=["plain", "rejection"])
def test_context_token_follows_its_own_seed_wherever_it_sits(rejection: bool) -> None:
    rows = 8
    gen = torch.Generator(device=DEV).manual_seed(0)
    logits = torch.randn(rows, VOCAB, device=DEV, generator=gen)
    seeds = torch.arange(100, 100 + rows, dtype=torch.int64, device=DEV)
    perm = torch.randperm(rows, generator=torch.Generator().manual_seed(1)).to(DEV)

    tokens = _sample_contexts(rejection, logits, _metadata(rows, seeds))
    permuted = _sample_contexts(rejection, logits[perm], _metadata(rows, seeds[perm]))

    assert torch.equal(permuted, tokens[perm])


@pytest.mark.parametrize("rejection", [False, True], ids=["plain", "rejection"])
def test_context_token_respects_min_p(rejection: bool) -> None:
    rows = 512
    logits = torch.zeros(rows, VOCAB, device=DEV)
    logits[:, :4] = 4.0
    probs = torch.softmax(logits[0], dim=-1)
    filtered = probs < 0.5 * probs.max()
    seeds = torch.arange(rows, dtype=torch.int64, device=DEV)

    unfiltered = _sample_contexts(rejection, logits, _metadata(rows, seeds))
    with_min_p = _sample_contexts(rejection, logits, _metadata(rows, seeds, min_p=0.5))

    assert filtered[unfiltered.long()].any()
    assert not filtered[with_min_p.long()].any()


def test_rejection_target_probs_use_each_request_params() -> None:
    num_gens = 2
    gen = torch.Generator(device=DEV).manual_seed(2)
    logits = torch.randn(num_gens * NODES, VOCAB, device=DEV, generator=gen)
    min_ps = torch.tensor([0.5, 0.0], dtype=torch.float32, device=DEV)

    worker = _worker(num_gens)
    worker.spec_tree_manager = SimpleNamespace(
        slot_storage=SimpleNamespace(
            all_ids_buf=torch.arange(num_gens, device=DEV),
            has_tree=torch.ones(num_gens, dtype=torch.bool, device=DEV),
            next_links_from_slots=lambda ids, n: (None, None),
        )
    )
    worker.tree_ops_converter = MagicMock()
    worker.force_num_accepted_tokens = 1.0
    worker.tree_ops_converter.verify_dynamic_tree_rejection_out.return_value = (
        torch.zeros((2, 2), dtype=torch.int32, device=DEV),
        torch.zeros(2, dtype=torch.int32, device=DEV),
        torch.tensor([[4, 5], [6, 7]], dtype=torch.int32, device=DEV),
    )
    worker._relocate_kv_eagerly = MagicMock()
    metadata = SpecMetadata(
        max_num_requests=num_gens,
        max_draft_len=worker.spec_config.max_draft_len,
        max_total_draft_tokens=NODES - 1,
        num_generations=num_gens,
        is_spec_dec_tree=True,
        is_spec_dec_dynamic_tree=True,
        advanced_sampling_mode=AdvancedSamplingMode.FULL,
        is_cuda_graph=False,
        request_temperatures=torch.ones(num_gens, dtype=torch.float32, device=DEV),
        request_top_ks=torch.full((num_gens,), DISABLE_TOPK, dtype=torch.int32, device=DEV),
        request_top_ps=torch.ones(num_gens, dtype=torch.float32, device=DEV),
        request_min_ps=min_ps,
        request_seeds=torch.zeros(num_gens, dtype=torch.int64, device=DEV),
        request_offsets=torch.zeros(num_gens, dtype=torch.int64, device=DEV),
        draft_tokens=torch.tensor([8, 9, 10, 11], dtype=torch.int32, device=DEV),
        real_draft_rows=torch.tensor([False, True], device=DEV),
        use_rejection_sampling=True,
        is_all_greedy_sample=False,
    )
    attn = SimpleNamespace(num_contexts=0, num_seqs=num_gens)
    tokens, counts = worker.sample_and_accept_draft_tokens(None, logits, attn, metadata)
    assert tokens.tolist() == [[4, 5], [6, 10]]
    assert counts.tolist() == [1, 2]

    target_probs = worker.tree_ops_converter.verify_dynamic_tree_rejection_out.call_args.args[1]
    softmax = torch.softmax(logits, dim=-1).reshape(num_gens, NODES, VOCAB)
    kept = softmax >= 0.5 * softmax.amax(dim=-1, keepdim=True)
    assert target_probs.shape == (num_gens, NODES, VOCAB)
    assert torch.all(target_probs[0][~kept[0]] == 0)
    torch.testing.assert_close(target_probs[1], softmax[1])


def test_mtp_forces_only_after_the_first_tree_is_available() -> None:
    """A context row has no tree on its first generation step."""
    worker = _worker(1, MTPEagleDynamicTreeWorker)
    worker.force_num_accepted_tokens = 1.0
    worker._target_predict_buf = torch.empty((1, NODES), dtype=torch.int32, device=DEV)
    worker._candidates_buf = torch.empty_like(worker._target_predict_buf)
    has_tree = torch.zeros(1, dtype=torch.bool, device=DEV)
    worker.spec_tree_manager = SimpleNamespace(
        slot_storage=SimpleNamespace(
            all_ids_buf=torch.zeros(1, dtype=torch.long, device=DEV),
            has_tree=has_tree,
            pack_retrieve_from_slots=lambda ids, n: None,
        )
    )
    worker.tree_ops_converter = MagicMock()
    worker.tree_ops_converter.verify_dynamic_tree_greedy_out_packed.return_value = (
        torch.tensor([[0, 1]], device=DEV),
        torch.zeros(1, dtype=torch.int32, device=DEV),
        torch.tensor([[1, 2]], device=DEV),
    )
    metadata = SimpleNamespace(
        draft_tokens=torch.ones(NODES - 1, dtype=torch.int32, device=DEV),
        real_draft_rows=torch.tensor([True], device=DEV),
        is_cuda_graph=False,
    )
    attn = SimpleNamespace(num_contexts=1, num_seqs=1)
    logits = torch.tensor([[0.0, 1.0]] * NODES, device=DEV)
    worker.sample_and_accept_draft_tokens(None, logits[:1], metadata, attn)
    attn.num_contexts = 0
    tokens, counts = worker.sample_and_accept_draft_tokens(None, logits, metadata, attn)
    assert counts.item() == 1
    assert tokens.tolist() == [[1, 0]]

    has_tree.fill_(True)
    metadata.is_cuda_graph = True
    assert worker.sample_and_accept_draft_tokens(None, logits, metadata, attn)[1].item() == 1
    metadata.is_cuda_graph = False
    assert worker.sample_and_accept_draft_tokens(None, logits, metadata, attn)[1].item() == 2
