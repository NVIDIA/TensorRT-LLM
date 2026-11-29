# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DFlash2 worker's target-token selection and acceptance through the family spec operations.

The target's DFlashWorker overrides SpecWorkerBase's selection / acceptance methods only to call the
engine kernels through operations. Each override must return what the base method returns, bit for
bit, on the inputs the target hands it: a greedy batch and a sampled (single-rank) vocab-sharded
batch.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_10x__default.modeling import (
    K31DFlashWorker,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dflash2_sampling import (
    dflash2_proposal_store,
)
from tensorrt_llm._torch.speculative.interface import SpecMetadata, SpecWorkerBase
from tensorrt_llm._torch.speculative.vocab_parallel import (
    VocabParallelHead,
    VocabShardedLogits,
    _PairExchange,
)
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode, DFlashDecodingConfig
from tensorrt_llm.mapping import Mapping

__extra_import_path__ = [".."]
from _k31_utils import on_sm

pytestmark = on_sm(103, 107)

VOCAB = 163840


class _SingleRankHead:
    """A vocab-parallel head over one rank (no exchange), running the engine's token selection."""

    def __init__(self, vocab: int):
        self.col_base = 0
        self.vocab_size = vocab
        self._exchange = _PairExchange(None, 1, 0)

    argmax = VocabParallelHead.argmax
    sample = VocabParallelHead.sample


def _worker() -> K31DFlashWorker:
    worker = object.__new__(K31DFlashWorker)
    worker.mapping = None
    # The base __init__ sets it: no forced acceptance rate.
    worker.force_num_accepted_tokens = 0.0
    # Identity: the forced-acceptance hook is the same call on both sides.
    worker._apply_force_accepted_tokens = lambda num, num_contexts, k, spec_metadata=None: num
    return worker


def _metadata(rows: int, greedy: bool, mode: AdvancedSamplingMode, seed: int = 0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return SimpleNamespace(
        is_all_greedy_sample=greedy,
        is_ragged_verify=False,
        sharded_target_logits=False,
        is_cuda_graph=False,
        advanced_sampling_mode=mode,
        temperatures=torch.rand(rows, generator=gen, device="cuda") + 0.5,
        top_ks=torch.full((rows,), 64, dtype=torch.int32, device="cuda"),
        top_ps=torch.full((rows,), 0.95, dtype=torch.float32, device="cuda"),
        min_ps=torch.zeros(rows, dtype=torch.float32, device="cuda"),
        seeds=torch.full((rows,), 1234 + seed, dtype=torch.int64, device="cuda"),
        offsets=torch.arange(rows, dtype=torch.int64, device="cuda") * 17,
    )


def _logits(rows: int, seed: int, dtype=torch.float32) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(rows, VOCAB, generator=gen, device="cuda") * 3.0).to(dtype)


def test_sampled_block_verification_applies_edits_and_commits_emitted_tokens() -> None:
    config = DFlashDecodingConfig(
        max_draft_len=1,
        attention_backend="VANILLA",
        use_rejection_sampling=True,
        enable_penalty=True,
    )
    worker = K31DFlashWorker(
        config,
        Mapping(world_size=1, tp_size=1, rank=0),
    )
    draft_model = torch.nn.Module()
    draft_model.dflash_attention_backend = "VANILLA"
    draft_model.has_candidate_selector = True
    draft_model.candidate_selector = SimpleNamespace(top_k=32)
    worker.set_draft_model(draft_model)
    proposed_token, emitted_token, prompt_token = 3, 7, 11
    logits = torch.full((2, 64), float("-inf"), device="cuda")
    logits[:, proposed_token] = 0.0
    logits[:, emitted_token] = -100.0
    metadata = SpecMetadata(
        max_num_requests=1,
        max_draft_len=1,
        max_total_draft_tokens=1,
        runtime_draft_len=1,
        draft_tokens=torch.tensor([[proposed_token]], dtype=torch.int32, device="cuda"),
        use_rejection_sampling=config.use_rejection_sampling,
        enable_penalty=config.enable_penalty,
        vocab_size=logits.shape[1],
        is_all_greedy_sample=False,
        advanced_sampling_mode=AdvancedSamplingMode.FULL,
        temperatures=torch.ones(2, device="cuda"),
        top_ks=torch.zeros(2, dtype=torch.int32, device="cuda"),
        top_ps=torch.ones(2, device="cuda"),
        min_ps=torch.zeros(2, device="cuda"),
        request_temperatures=torch.ones(1, device="cuda"),
        request_seeds=torch.tensor([1234], dtype=torch.int64, device="cuda"),
        request_offsets=torch.zeros(1, dtype=torch.int64, device="cuda"),
        batch_slot_ids=torch.zeros(1, dtype=torch.int64, device="cuda"),
        num_seq_slots=1,
    )
    metadata.prepare_logit_edit_buffers()
    edit_state = metadata.logit_edit_state
    assert edit_state is not None
    edit_state.observe(
        [
            SimpleNamespace(
                py_seq_slot=0,
                py_bad_words=[[prompt_token, proposed_token]],
                get_tokens=lambda beam_idx: [prompt_token],
            )
        ]
    )
    initial_tail = edit_state.tail[0].tolist()
    proposal_probs = torch.zeros((1, 1, 32), device="cuda")
    proposal_probs[0, 0, proposed_token] = 1.0
    store = dflash2_proposal_store(worker, metadata)
    store.store(
        metadata.batch_slot_ids,
        torch.arange(32, device="cuda").reshape(1, 1, 32),
        proposal_probs,
        metadata.draft_tokens,
    )

    tokens, counts = worker.sample_and_accept_draft_tokens(
        logits, SimpleNamespace(num_seqs=1, num_contexts=0), metadata
    )

    assert counts.tolist() == [1]
    assert tokens[0, 0].item() == emitted_token
    assert edit_state.tail[0].tolist() == initial_tail[1:] + [emitted_token]


@pytest.mark.parametrize(
    "greedy, sharded", [(True, False), (False, True)], ids=["greedy", "sampled-sharded"]
)
def test_select_and_accept_match_base(greedy, sharded):
    # Contexts and generations mixed in one batch.
    num_contexts, num_gens, k = 2, 3, 7
    batch_size = num_contexts + num_gens
    rows = num_contexts + num_gens * (k + 1)
    worker = _worker()
    md = _metadata(rows, greedy=greedy, mode=AdvancedSamplingMode.FULL, seed=rows)
    local = _logits(rows, 7 * rows + num_contexts, torch.bfloat16 if sharded else torch.float32)
    logits = VocabShardedLogits(_SingleRankHead(VOCAB), local) if sharded else local
    if sharded and not greedy:
        # The vocab-parallel draw is temperature-only.
        md.top_ks.fill_(0)
        md.top_ps.fill_(1.0)

    ours = K31DFlashWorker._sample_tokens_for_batch(worker, logits, md, num_contexts, batch_size)
    base = SpecWorkerBase._sample_tokens_for_batch(worker, logits, md, num_contexts, batch_size)
    assert torch.equal(ours, base)

    gen = torch.Generator(device="cuda").manual_seed(batch_size)
    draft_tokens = torch.randint(0, VOCAB, (num_gens, k), generator=gen, device="cuda").int()
    # Make some drafts agree with the target so acceptance counts vary.
    target = ours.view(-1)[num_contexts:].view(num_gens, k + 1)[:, :k].int()
    draft_tokens[: num_gens // 2 + 1, : k // 2] = target[: num_gens // 2 + 1, : k // 2]
    ours_accept = K31DFlashWorker._sample_and_accept_draft_tokens_base(
        worker, logits, draft_tokens, num_contexts, batch_size, md
    )
    base_accept = SpecWorkerBase._sample_and_accept_draft_tokens_base(
        worker, logits, draft_tokens, num_contexts, batch_size, md
    )
    (ours_tokens, ours_num), (base_tokens, base_num) = ours_accept, base_accept
    assert torch.equal(ours_num, base_num)
    # Only the accepted prefix of each row is defined (the rest of the buffer is never written).
    valid = torch.arange(k + 1, device="cuda").unsqueeze(0) < base_num.unsqueeze(1)
    assert torch.equal(ours_tokens[valid], base_tokens[valid])
