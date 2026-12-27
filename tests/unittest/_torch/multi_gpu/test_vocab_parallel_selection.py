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
"""Vocab-parallel token selection must match selection on the gathered logits.

Every rank holds a vocab shard of the logits. The vocab-parallel argmax and the
DSpark Markov chain must give the ids ``torch.argmax`` gives on the gathered
logits (ties to the lowest global index, NaN first), and the Gumbel-max sampler
the draw a single shard holding the whole vocab gives, on every rank, eagerly
and under CUDA-graph replay, over the MNNVL and the default all-reduce.
"""

import os
import pickle
import platform
import sys
import traceback
from types import SimpleNamespace
from typing import Callable

import cloudpickle
import pytest
import torch
from _torch.helpers import collective_checks, dspark_markov_chain_logits_reference
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor
from utils.util import skip_pre_hopper

import tensorrt_llm
from tensorrt_llm._torch.distributed import AllReduce, AllReduceStrategy
from tensorrt_llm._torch.distributed.allreduce_helper import CustomAllReduceHelper
from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
from tensorrt_llm._torch.distributed.ops import allgather
from tensorrt_llm._torch.modules.embedding import Embedding, LMHead
from tensorrt_llm._torch.modules.linear import TensorParallelMode
from tensorrt_llm._torch.nccl_window_graph import nccl_window_graph_capture
from tensorrt_llm._torch.nccl_window_tensor_scope import discard_nccl_window_tensor_outputs
from tensorrt_llm._torch.speculative.interface import SpecWorkerBase
from tensorrt_llm._torch.speculative.vocab_parallel import (
    EAGLE3_EMBEDDING_EXCHANGE_ENV_VAR,
    VocabParallelHead,
    VocabShardedLogits,
    _PairExchange,
    _select_tokens,
    markov_chain_logits,
    markov_sampled_chain,
    shard_argmax_with_embedding,
    supports_argmax_embedding_exchange,
    tp_pair_exchange,
)
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(
    cloudpickle.dumps,
    cloudpickle.loads,
    pickle.HIGHEST_PROTOCOL,
)

pytestmark = pytest.mark.threadleak(enabled=False)

# The MNNVL all-reduce needs fabric-backed NVLink memory (GB200/GB300).
_MNNVL = pytest.param(
    True,
    id="mnnvl",
    marks=pytest.mark.skipif(
        platform.machine().lower() != "aarch64" or not MnnvlMemory.supports_mnnvl(),
        reason="needs fabric-backed MNNVL",
    ),
)
_EXCHANGES = [pytest.param(False, id="auto"), _MNNVL]

HIDDEN = 256
SHARD = 3000  # not a multiple of the 2048-wide kernel tile


def _run(fn, *args):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    # _make_head sets TLLM_TEST_MNNVL in this pooled MPI worker; later tasks on
    # the same worker must see the value it had before.
    saved_mnnvl = os.environ.get("TLLM_TEST_MNNVL")
    try:
        # The exchanges may return NCCL-window tensors, whose leases must end in a
        # tensor scope and whose graph captures need a window graph-pool owner (the
        # model engine and its CUDA-graph runner provide both). The scope is only
        # active with a CUDA tensor among its inputs.
        with discard_nccl_window_tensor_outputs(torch.empty(1, device="cuda")):
            fn(rank, *args)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        if saved_mnnvl is None:
            os.environ.pop("TLLM_TEST_MNNVL", None)
        else:
            os.environ["TLLM_TEST_MNNVL"] = saved_mnnvl
    return True


def _make_head(rank, tp, mnnvl):
    # Selects MNNVL for the pair all-reduce on a single node.
    os.environ["TLLM_TEST_MNNVL"] = "1" if mnnvl else "0"
    mapping = Mapping(world_size=tp, tp_size=tp, rank=rank)
    vocab = SHARD * tp
    lm_head = LMHead(
        vocab,
        HIDDEN,
        dtype=torch.bfloat16,
        mapping=mapping,
        tensor_parallel_mode=TensorParallelMode.COLUMN,
        gather_output=True,
    ).cuda()
    gen = torch.Generator(device="cuda").manual_seed(7)
    full = (torch.randn(vocab, HIDDEN, device="cuda", generator=gen) * 0.05).to(torch.bfloat16)
    lm_head.weight.data.copy_(full[rank * SHARD : (rank + 1) * SHARD])
    assert VocabParallelHead.supports(lm_head)
    head = VocabParallelHead(lm_head)
    assert (head._exchange.all_reduce.mnnvl_allreduce is not None) == mnnvl
    return head, vocab


def _capture(fn, inputs):
    """A CUDA graph of ``fn()`` and its output, captured as the CUDA-graph runner does.

    An eager warm-up whose NCCL-window buffers are released first, then the capture
    under a window graph-pool owner, which reuses those buffers.
    """
    with discard_nccl_window_tensor_outputs(inputs):
        fn()
    graph = torch.cuda.CUDAGraph()
    with nccl_window_graph_capture(graph, torch.cuda.graph_pool_handle()):
        out = fn()
    return graph, out


def _shard(full, rank):
    return full[..., rank * SHARD : (rank + 1) * SHARD].contiguous()


def _special_rows(full):
    """Ties across shards, all -inf, NaN and +inf rows."""
    vocab = full.shape[-1]
    full[0] = 1.0
    full[1] = -float("inf")
    full[2, vocab - 1] = float("nan")
    full[2, SHARD + 5] = float("nan")
    full[3, 2 * SHARD - 1] = float("inf")
    full[3, vocab - 2] = float("inf")
    full[4] = 0.0
    full[4, vocab - 1] = 2.0
    full[4, 1] = 2.0
    return full


@torch.inference_mode()
def _argmax_embedding_check(rank, tp, mnnvl):
    head, vocab = _make_head(rank, tp, mnnvl)
    embedding = Embedding(
        vocab,
        HIDDEN,
        dtype=torch.bfloat16,
        mapping=head.lm_head.mapping,
        tensor_parallel_mode=TensorParallelMode.COLUMN,
    ).cuda()
    assert supports_argmax_embedding_exchange(head.lm_head, embedding)
    full_embedding = torch.arange(vocab * HIDDEN, device="cuda", dtype=torch.int32)
    full_embedding = (full_embedding % 4093).to(torch.bfloat16).reshape(vocab, HIDDEN)
    embedding.weight.copy_(full_embedding[rank * SHARD : (rank + 1) * SHARD])

    gen = torch.Generator(device="cuda").manual_seed(9)
    full = _special_rows(torch.randn(7, vocab, device="cuda", generator=gen))
    local = _shard(full, rank)

    def select():
        return shard_argmax_with_embedding(local, embedding)

    def check(result):
        tokens, selected = result
        expected_tokens = full.argmax(dim=-1)
        assert tokens.dtype == torch.int32
        assert torch.equal(tokens, expected_tokens.to(torch.int32))
        assert torch.equal(
            selected.view(torch.int16), full_embedding[expected_tokens].view(torch.int16)
        )

    check(select())
    graph, output = _capture(select, local)
    graph.replay()
    check(output)
    # Move the winning tokens to the other rank while reusing the same graph.
    full.fill_(0)
    full[::2, SHARD + 1] = 2
    full[1::2, 1] = 2
    local.copy_(_shard(full, rank))
    graph.replay()
    check(output)


@torch.inference_mode()
def _eagle3_embedding_handoff_check(rank, tp, mnnvl):
    from unittest import mock

    from tensorrt_llm._torch.distributed.mnnvl_memory import TpMnnvlMemory
    from tensorrt_llm._torch.models.checkpoints.model_hooks import walk_cache_state
    from tensorrt_llm._torch.models.modeling_speculative import (
        Eagle3DraftModel,
        SpecDecOneEngineForCausalLM,
    )
    from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
    from tensorrt_llm._torch.speculative.eagle3 import Eagle3OneModelWorker
    from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode

    head, vocab = _make_head(rank, tp, mnnvl)
    lm_head = head.lm_head
    embedding = Embedding(
        vocab,
        HIDDEN,
        dtype=torch.bfloat16,
        mapping=lm_head.mapping,
        tensor_parallel_mode=TensorParallelMode.COLUMN,
    ).cuda()
    token_ids = ([1, SHARD + 2, 3], [SHARD + 4, 5, SHARD + 6])
    full_embedding = torch.arange(vocab, device="cuda", dtype=torch.int32)
    full_embedding = (full_embedding % 173).to(torch.bfloat16)
    full_embedding = full_embedding[:, None].repeat(1, HIDDEN)
    embedding.weight.copy_(full_embedding[rank * SHARD : (rank + 1) * SHARD])
    lm_head.weight.zero_()
    for column, token in enumerate(token_ids[0] + token_ids[1]):
        if rank == token // SHARD:
            lm_head.weight[token % SHARD, column] = 1

    # Feed chosen hidden vectors through the real LM head while recording the
    # embeddings that reach the real Eagle3 draft forward's decoder layer.
    hidden = torch.eye(HIDDEN, device="cuda", dtype=torch.bfloat16)[:3].clone()
    seen_embeddings = []
    lookups = []

    def decoder_layer(*, embeds, **kwargs):
        step = len(seen_embeddings)
        seen_embeddings.append(embeds)
        return hidden[step].expand(embeds.shape[0], -1), None

    model = object.__new__(Eagle3DraftModel)
    torch.nn.Module.__init__(model)
    model.embed_tokens = embedding
    model.midlayer = decoder_layer
    model.norm = lambda states, residual: (states, states)
    model.num_layers = 1
    model.supports_pick_rows = False
    model.dtype = torch.bfloat16
    model._eh_proj_before_attn = False
    model._return_hidden_post_norm = False
    draft_model = SimpleNamespace(model=model, lm_head=lm_head, logits_processor=LogitsProcessor())
    spec_config = SimpleNamespace(
        spec_dec_mode=SpeculativeDecodingMode.EAGLE3_ONE_MODEL,
        max_draft_len=3,
        _use_shared_kv_cache=False,
    )
    target = object.__new__(SpecDecOneEngineForCausalLM)
    torch.nn.Module.__init__(target)
    target.spec_config = spec_config
    target.draft_model = draft_model

    def load_worker():
        worker = Eagle3OneModelWorker(spec_config, mapping=lm_head.mapping)
        assert worker.enable_vocab_parallel_argmax(lm_head, key_exchange=None)
        worker.set_draft_model(draft_model)
        target.spec_worker = worker
        # The GMS reader uses this cache walk without post_load_weights.
        walk_cache_state(target)
        return worker

    lengths = torch.tensor([4], device="cuda", dtype=torch.int32)
    metadata = SimpleNamespace(
        seq_lens_cuda=lengths,
        _seq_lens_cuda=lengths,
        _seq_lens=torch.tensor([4], dtype=torch.int32),
        num_ctx_tokens=0,
        kv_cache_manager=None,
        use_spec_decoding=True,
        all_rank_num_tokens=None,
        on_update=lambda: None,
    )
    spec_metadata = SimpleNamespace(
        runtime_draft_len=3,
        is_all_greedy_sample=True,
        wants_advanced_draft_sampling=False,
        batch_indices_cuda=torch.zeros(1, device="cuda", dtype=torch.int32),
        all_rank_num_tokens=None,
        subseq_all_rank_num_tokens=None,
    )
    first_tokens = torch.tensor([7, 8, 9, 10], device="cuda", dtype=torch.int32)
    positions = torch.arange(4, device="cuda", dtype=torch.int32)
    accepted = torch.ones(1, device="cuda", dtype=torch.int32)

    def run():
        seen_embeddings.clear()
        lookups.clear()
        lengths.fill_(4)
        metadata._seq_lens.fill_(4)
        metadata.use_spec_decoding = True
        tokens, _ = worker._forward_linear_draft_loop(
            {
                "input_ids": first_tokens,
                "position_ids": positions,
                "hidden_states": hidden[0].expand(4, -1),
                "spec_metadata": spec_metadata,
            },
            metadata,
            spec_metadata,
            draft_model,
            None,
            0,
            1,
            accepted,
            None,
        )
        return tokens, tuple(seen_embeddings), len(lookups)

    def check(result, ids, expected_lookups):
        tokens, seen, num_lookups = result
        assert torch.equal(tokens, tokens.new_tensor([ids]))
        assert num_lookups == expected_lookups
        assert len(seen) == 3
        assert torch.equal(seen[0], full_embedding[first_tokens])
        for value, token in zip(seen[1:], ids[:2]):
            assert torch.equal(value, full_embedding[token : token + 1])

    with pytest.MonkeyPatch.context() as patch:
        handle = embedding.register_forward_pre_hook(lambda *_: lookups.append(True))
        try:
            # Both disabled and a mixed setting must use the same fallback.
            for flag in ("0", str(rank)):
                patch.setenv(EAGLE3_EMBEDDING_EXCHANGE_ENV_VAR, flag)
                worker = load_worker()
                check(run(), token_ids[0], 3)

            patch.setenv(EAGLE3_EMBEDDING_EXCHANGE_ENV_VAR, "1")
            # Both tables are eligible locally, but their packet signatures differ.
            if rank == 1:
                model.embed_tokens = Embedding(
                    vocab,
                    HIDDEN,
                    dtype=torch.float16,
                    mapping=lm_head.mapping,
                    tensor_parallel_mode=TensorParallelMode.COLUMN,
                ).cuda()
            assert supports_argmax_embedding_exchange(lm_head, model.embed_tokens)
            assert not load_worker()._exchange_draft_embeddings
            model.embed_tokens = embedding

            worker = load_worker()
            assert worker._exchange_draft_embeddings
            # Rebuilding caches for a refit keeps the startup agreement.
            with mock.patch.object(TpMnnvlMemory, "get_comm") as get_comm:
                walk_cache_state(target)
            get_comm.assert_not_called()
            assert worker._exchange_draft_embeddings
            check(run(), token_ids[0], 1)
            graph, replayed = _capture(run, hidden)
            graph.replay()
            check(replayed, token_ids[0], 1)

            # Change the winner of every pass, including its owning rank.
            hidden.copy_(torch.eye(HIDDEN, device="cuda", dtype=torch.bfloat16)[3:6])
            graph.replay()
            check(replayed, token_ids[1], 1)
        finally:
            handle.remove()


@torch.inference_mode()
def _argmax_check(rank, tp, mnnvl):
    head, vocab = _make_head(rank, tp, mnnvl)
    for rows in (1, 7, 64, 300):
        gen = torch.Generator(device="cuda").manual_seed(rows)
        full = torch.randint(-4, 4, (rows, vocab), device="cuda", generator=gen).to(torch.bfloat16)
        if rows >= 5:
            full = _special_rows(full)
        local = _shard(full, rank)
        expected = torch.argmax(full.float(), dim=-1)
        assert torch.equal(head.argmax(local), expected)
        assert torch.equal(head.argmax(local, out_dtype=torch.int32), expected.to(torch.int32))
        # The gather fallback reproduces the gathered logits bit for bit.
        assert torch.equal(
            head.gather_logits(local).view(torch.int32), full.float().view(torch.int32)
        )
    # Through the real LM head, and under CUDA-graph replay.
    hidden = torch.randn(48, HIDDEN, device="cuda").to(torch.bfloat16)
    expected = torch.argmax(head.lm_head(hidden).float(), dim=-1)
    assert torch.equal(head.argmax(head.local_logits(hidden)), expected)
    graph, out = _capture(lambda: head.argmax(head.local_logits(hidden)), hidden)
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, expected)


@torch.inference_mode()
def _sample_check(rank, tp, mnnvl):
    # A Triton kernel holds a lock, so cloudpickle cannot ship it as a global of this check.
    from tensorrt_llm._torch.speculative.vocab_parallel import _local_sample_kernel

    head, vocab = _make_head(rank, tp, mnnvl)
    for rows in (1, 64, 257):
        gen = torch.Generator(device="cuda").manual_seed(rows)
        full = (torch.randn(rows, vocab, device="cuda", generator=gen) * 2).to(torch.bfloat16)
        temps = torch.full((rows,), 0.9, device="cuda")
        temps[::4] = 1e-5  # greedy rows inside a sampled batch
        seeds = torch.randint(0, 1 << 40, (rows,), device="cuda", generator=gen)
        offsets = torch.arange(rows, dtype=torch.int64, device="cuda") * 32
        out = head.sample(_shard(full, rank), temps, seeds, offsets, 1e-4)
        # The draw of one shard holding the whole vocab: the noise is keyed by
        # the global vocab id, so the split over ranks cannot change it.
        single = _select_tokens(
            _local_sample_kernel,
            full,
            (temps, seeds, offsets, 1e-4),
            0,
            _PairExchange(None, 1, 0),
            torch.int64,
        )
        assert torch.equal(out, single)
        assert torch.equal(out[::4], torch.argmax(full.float(), dim=-1)[::4])
        gathered = MPI.COMM_WORLD.allgather(out.cpu())
        assert all(torch.equal(g, gathered[0]) for g in gathered)
    # Through the spec-worker wrapper.
    sharded = VocabShardedLogits(head, _shard(full, rank))
    md = SimpleNamespace(
        is_all_greedy_sample=True, temperatures=temps, seeds=seeds, offsets=offsets
    )
    assert torch.equal(sharded.select_tokens(md), torch.argmax(full.float(), dim=-1))
    md.is_all_greedy_sample = False
    assert torch.equal(sharded.select_tokens(md), single)


def _markov_reference(full, anchors, w1, w2):
    biased = dspark_markov_chain_logits_reference(full.float(), anchors, w1, w2)
    return torch.argmax(biased, dim=-1).to(torch.int32)


@torch.inference_mode()
def _markov_check(rank, tp, mnnvl):
    head, vocab = _make_head(rank, tp, mnnvl)
    gen = torch.Generator(device="cuda").manual_seed(11)
    w1 = torch.randn(vocab, 256, device="cuda", generator=gen).to(torch.bfloat16)
    w2 = (torch.randn(vocab, 256, device="cuda", generator=gen) * 0.1).to(torch.bfloat16)
    for num_reqs, block in ((1, 1), (1, 7), (4, 7), (32, 6), (128, 6)):
        full = (torch.randn(num_reqs, block, vocab, device="cuda", generator=gen) * 3).to(
            torch.bfloat16
        )
        anchors = torch.randint(0, vocab, (num_reqs,), device="cuda", generator=gen)
        if num_reqs > 1:
            anchors[0] = -1  # out-of-vocab anchor: zero bias
        expected = _markov_reference(full, anchors, w1, w2)
        assert torch.equal(head.markov_tokens(_shard(full, rank), anchors, w1, w2), expected)

    # The biased shard logits of a vocab-sharded draft head.
    def global_argmax(step_logits):
        gathered = MPI.COMM_WORLD.allgather(step_logits.cpu())
        return torch.cat(gathered, dim=-1).argmax(dim=-1).cuda()

    exchange = tp_pair_exchange(head.lm_head.mapping, AllReduceStrategy.NCCL)
    full = torch.randn(6, 7, vocab, device="cuda", generator=gen) * 3
    anchors = torch.randint(0, vocab, (6,), device="cuda", generator=gen)
    local = _shard(full, rank)
    biased = markov_chain_logits(local, anchors, w1, w2, exchange)
    # The eager chain on the shard: this rank's markov_w2 rows, global argmax.
    expected = dspark_markov_chain_logits_reference(
        local, anchors, w1, w2[rank * SHARD : (rank + 1) * SHARD], argmax_fn=global_argmax
    )
    assert torch.equal(biased.view(torch.int32), expected.view(torch.int32))
    # Quantized logits and a zero bias make many cross-shard ties.
    full = torch.randint(0, 3, (16, 6, vocab), device="cuda", generator=gen).to(torch.bfloat16)
    anchors = torch.randint(0, vocab, (16,), device="cuda", generator=gen)
    zero_w2 = torch.zeros_like(w2)
    assert torch.equal(
        head.markov_tokens(_shard(full, rank), anchors, w1, zero_w2),
        _markov_reference(full, anchors, w1, zero_w2),
    )
    # CUDA-graph replay.
    full = (torch.randn(8, 6, vocab, device="cuda", generator=gen) * 3).to(torch.bfloat16)
    local = _shard(full, rank)
    anchors = torch.randint(0, vocab, (8,), device="cuda", generator=gen)
    expected = _markov_reference(full, anchors, w1, w2)
    graph, out = _capture(lambda: head.markov_tokens(local, anchors, w1, w2), (local, anchors))
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, expected)


@torch.inference_mode()
def _markov_sampled_check(rank, tp, mnnvl):
    """The sampled Markov chain draws the same tokens and stores the same proposals on every
    rank, from the TP-gathered FP32 draft logits and BF16 Markov weights, as one GPU does
    from the full logits."""
    del mnnvl  # The chain runs on the gathered logits; no pair exchange is involved.
    vocab = SHARD * tp
    mapping = Mapping(world_size=tp, tp_size=tp, rank=rank)
    gen = torch.Generator(device="cuda").manual_seed(13)
    w1 = torch.randn(vocab, 256, device="cuda", generator=gen).to(torch.bfloat16)
    w2 = (torch.randn(vocab, 256, device="cuda", generator=gen) * 0.1).to(torch.bfloat16)
    num_reqs, block = 8, 7
    full = torch.randn(num_reqs, block, vocab, device="cuda", generator=gen) * 3
    anchors = torch.randint(0, vocab, (num_reqs,), device="cuda", generator=gen)
    anchors[0] = -1  # out-of-vocab anchor: zero bias
    temperatures = torch.tensor([0.0, 0.6, 1.0, 1.0, 1.5, 0.3, 1.0, 2.0], device="cuda")
    seeds = torch.randint(0, 2**31, (num_reqs,), device="cuda", generator=gen)
    offsets = torch.randint(0, 2**20, (block, num_reqs), device="cuda", generator=gen)
    slots = torch.randperm(num_reqs + 2, device="cuda", generator=gen)[:num_reqs]

    def chain(logits):
        probs = torch.zeros(num_reqs + 2, block, vocab + 64, device="cuda")
        tokens = markov_sampled_chain(
            logits, anchors, w1, w2, temperatures, seeds, offsets, probs, slots
        )
        return tokens, probs[slots, :, :vocab]

    # The worker gathers the TP-sharded draft logits before the chain.
    gathered = allgather(_shard(full, rank).view(-1, SHARD), mapping, dim=-1)
    assert isinstance(gathered, torch.Tensor)
    tokens, probs = chain(gathered.view(num_reqs, block, vocab))
    ref_tokens, ref_probs = chain(full)
    assert torch.equal(tokens, ref_tokens)
    assert torch.equal(probs.view(torch.int32), ref_probs.view(torch.int32))
    # Every rank holds the same draws and proposals.
    all_tokens = MPI.COMM_WORLD.allgather(tokens.cpu())
    all_probs = MPI.COMM_WORLD.allgather(probs.cpu())
    for other_tokens, other_probs in zip(all_tokens, all_probs):
        assert torch.equal(other_tokens, all_tokens[0])
        assert torch.equal(other_probs.view(torch.int32), all_probs[0].view(torch.int32))
    # The greedy row stores its one-hot; sampled rows are normalized and hold their draws.
    assert torch.equal(
        probs[0], torch.nn.functional.one_hot(tokens[0].long(), vocab).to(probs.dtype)
    )
    torch.testing.assert_close(probs.sum(-1), torch.ones(num_reqs, block, device="cuda"))
    assert (probs.gather(-1, tokens.long().unsqueeze(-1)) > 0).all()


@torch.inference_mode()
def _worker_accept_check(rank, tp, mnnvl):
    """Strict acceptance on shard logits equals acceptance on gathered logits."""

    class _Worker(SpecWorkerBase):
        @property
        def max_draft_len(self):
            return 8

        def _forward_impl(self, *args, **kwargs):
            raise NotImplementedError

    head, vocab = _make_head(rank, tp, mnnvl)
    num_ctx, num_gens, draft_len = 2, 6, 6
    rows = num_ctx + num_gens * (draft_len + 1)
    gen = torch.Generator(device="cuda").manual_seed(5)
    full = torch.randint(0, 5, (rows, vocab), device="cuda", generator=gen).to(torch.bfloat16)
    target = torch.argmax(full.float(), dim=-1)[num_ctx:].view(num_gens, draft_len + 1)
    draft = target[:, :draft_len].clone().to(torch.int32)
    draft[1::2, 2] = (draft[1::2, 2] + 1) % vocab
    md = SimpleNamespace(
        is_all_greedy_sample=True,
        is_cuda_graph=False,
        is_ragged_verify=False,
        sharded_target_logits=False,
    )
    worker = _Worker()
    batch = num_ctx + num_gens
    ref = worker._sample_and_accept_draft_tokens_base(full.float(), draft, num_ctx, batch, md)
    out = worker._sample_and_accept_draft_tokens_base(
        VocabShardedLogits(head, _shard(full, rank)), draft, num_ctx, batch, md
    )
    assert torch.equal(out[0][:num_ctx, 0], ref[0][:num_ctx, 0])
    assert torch.equal(out[0][num_ctx:], ref[0][num_ctx:])
    assert torch.equal(out[1], ref[1])


@torch.inference_mode()
def _worker_argmax_check(rank, tp, mnnvl):
    """The vocab-parallel greedy argmax of the stock one-model workers
    (``SpecWorkerBase.enable_vocab_parallel_argmax``), through the TP key
    exchange and through the NCCL pair exchange: target and draft tokens equal
    ``torch.argmax`` over the gathered logits, ties included, eagerly and under
    CUDA-graph replay."""
    from tensorrt_llm._torch.distributed.ll_exchange import TPKeyExchange
    from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor

    class _Worker(SpecWorkerBase):
        verifies_on_target_shard = True

        @property
        def max_draft_len(self):
            return 4

        def _forward_impl(self, *args, **kwargs):
            raise NotImplementedError

    head, vocab = _make_head(rank, tp, mnnvl)
    lm_head = head.lm_head
    mapping = lm_head.mapping
    key_exchange = TPKeyExchange.create(mapping, max_rows=512)
    assert key_exchange is not None, "no peer memory for the key exchange"
    with collective_checks(
        rank, barrier=MPI.COMM_WORLD.barrier, close=key_exchange.close
    ) as checks:
        for use_key_exchange in (True, False):
            worker = _Worker()
            assert worker.enable_vocab_parallel_argmax(
                lm_head, key_exchange if use_key_exchange else None
            )
            assert (worker.key_exchange is not None) == use_key_exchange
            assert worker._target_head_mapping is mapping
            worker.mapping = mapping  # the draft head's TP rank
            for rows in (1, 7, 64, 300):
                gen = torch.Generator(device="cuda").manual_seed(rows)
                full = torch.randint(-4, 4, (rows, vocab), device="cuda", generator=gen).to(
                    torch.bfloat16
                )
                if rows >= 5:
                    full = _special_rows(full)
                    # NaN logits do not occur in decoding; the key exchange
                    # orders them by their bit pattern.
                    full[2] = 0.0
                expected = torch.argmax(full.float(), dim=-1).to(torch.int32)
                checks.require(
                    torch.equal(worker._sharded_argmax(_shard(full, rank)), expected),
                    ("sharded_argmax", use_key_exchange, rows),
                )

            # Through target_logits and the target sampler, from the real head.
            md = SimpleNamespace(
                is_all_greedy_sample=True,
                temperature_only=False,
                enable_penalty=False,
                sharded_target_logits=False,
                is_cuda_graph=False,
                is_ragged_verify=False,
            )
            hidden = torch.randn(48, HIDDEN, device="cuda").to(torch.bfloat16)
            expected = torch.argmax(lm_head(hidden).float(), dim=-1).to(torch.int32)

            def target_tokens():
                logits = worker.target_logits(hidden, lm_head, LogitsProcessor(), None, md, None)
                checks.require(
                    md.sharded_target_logits and logits.shape[-1] == SHARD,
                    ("target_logits_shape", use_key_exchange),
                )
                return worker._sample_tokens_for_batch(logits, md, 0, hidden.shape[0])

            checks.require(
                torch.equal(target_tokens(), expected), ("target_tokens", use_key_exchange)
            )
            graph, out = _capture(target_tokens, hidden)
            for replay in range(3):
                graph.replay()
                torch.cuda.synchronize()
                checks.require(
                    torch.equal(out, expected), ("target_tokens_replay", use_key_exchange, replay)
                )

            # Greedy draft tokens of a vocab-sharded draft head, then d2t.
            gen = torch.Generator(device="cuda").manual_seed(3)
            full = torch.randint(-4, 4, (33, vocab), device="cuda", generator=gen).to(
                torch.bfloat16
            )
            full[0] = 1.0  # tied across every shard: id 0
            full[1, SHARD - 1] = full[1, vocab - 1] = 9.0  # tied across shards: id SHARD - 1
            worker._d2t = torch.arange(vocab, device="cuda") % 7
            draft_md = SimpleNamespace(
                wants_advanced_draft_sampling=False,
                draft_vocab_size=vocab,
                vocab_size=vocab,
                is_cuda_graph=False,
            )
            greedy = torch.argmax(full.float(), dim=-1)
            checks.require(greedy[:2].tolist() == [0, SHARD - 1], ("draft_ties", use_key_exchange))
            draft = worker.sample_draft_tokens(_shard(full, rank), draft_md, full.shape[0])
            checks.require(
                torch.equal(draft, (greedy + worker._d2t[greedy]).to(torch.int32)),
                ("draft_d2t", use_key_exchange),
            )
            gathered = MPI.COMM_WORLD.allgather(draft.cpu())
            checks.require(
                all(torch.equal(g, gathered[0]) for g in gathered),
                ("draft_allgather", use_key_exchange),
            )


@torch.inference_mode()
def _worker_temperature_check(rank, tp, mnnvl):
    """Temperature-only target tokens of the stock one-model workers
    (``SpecWorkerBase.enable_vocab_parallel_argmax`` with the TP key exchange):
    the Gumbel-max draw on the shard equals the draw over the gathered logits
    with the same noise, on every rank, with the device seed advancing once per
    step; greedy rows of the batch take the argmax; greedy and temperature-only
    CUDA graphs replayed in any order keep their own path; and the draws follow
    ``softmax(logits / T)``."""
    from unittest import mock

    from _torch.helpers import chi_square, gumbel_max_reference

    from tensorrt_llm._torch.distributed.ll_exchange import TPKeyExchange
    from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
    from tensorrt_llm._torch.pyexecutor.sampler.ops.vanilla import GREEDY_TEMPERATURE_THRESHOLD
    from tensorrt_llm._torch.speculative.vocab_parallel import VOCAB_PARALLEL_TEMPERATURE_ENV_VAR

    class _Worker(SpecWorkerBase):
        verifies_on_target_shard = True

        @property
        def max_draft_len(self):
            return 4

        def _forward_impl(self, *args, **kwargs):
            raise NotImplementedError

    head, vocab = _make_head(rank, tp, mnnvl)
    lm_head = head.lm_head
    key_exchange = TPKeyExchange.create(lm_head.mapping, max_rows=512)
    assert key_exchange is not None, "no peer memory for the key exchange"
    with collective_checks(
        rank, barrier=MPI.COMM_WORLD.barrier, close=key_exchange.close
    ) as checks:
        worker = _Worker()
        # The opt-in switch is read once, when the path is enabled; the pooled MPI worker runs
        # later tasks, so it is restored right away.
        with mock.patch.dict(os.environ, {VOCAB_PARALLEL_TEMPERATURE_ENV_VAR: "1"}):
            assert worker.enable_vocab_parallel_argmax(lm_head, key_exchange)
        assert worker.samples_sharded_temperature
        worker.cache_derived_state()

        def metadata(greedy):
            return SimpleNamespace(
                is_all_greedy_sample=greedy,
                temperature_only=not greedy,
                enable_penalty=False,
                sharded_target_logits=False,
                is_cuda_graph=False,
                is_ragged_verify=False,
                temperatures=temps,
            )

        # Four groups of identical rows: a near-greedy, a moderate and a large
        # temperature, and greedy rows (sentinel temperature) inside the batch.
        rows, groups = 256, 4
        group_temps = torch.tensor([0.05, 1.0, 20.0, 1e-5], device="cuda")
        temps = group_temps.repeat_interleave(rows // groups)
        gen = torch.Generator(device="cuda").manual_seed(13)
        # The near-greedy group's logits are scaled down to the same spread of logits / T.
        scale = torch.tensor([0.05, 4.0, 4.0, 4.0], device="cuda")[:, None]
        hidden = (torch.randn(groups, HIDDEN, device="cuda", generator=gen) * scale).to(
            torch.bfloat16
        )
        hidden = hidden.repeat_interleave(rows // groups, dim=0)
        gathered = lm_head(hidden)
        greedy_tokens = torch.argmax(gathered.float(), dim=-1).to(torch.int32)
        greedy_md, temperature_md = metadata(True), metadata(False)

        def target_tokens(md):
            logits = worker.target_logits(hidden, lm_head, LogitsProcessor(), None, md, None)
            checks.require(
                md.sharded_target_logits and logits.shape[-1] == SHARD, "target_logits_shape"
            )
            return worker._sample_tokens_for_batch(logits, md, 0, rows)

        def expected_draw():
            return gumbel_max_reference(
                gathered, temps, worker._gumbel_seed, GREEDY_TEMPERATURE_THRESHOLD
            )

        sampled_rows = temps >= GREEDY_TEMPERATURE_THRESHOLD
        for step in (1, 2):
            tokens = target_tokens(temperature_md)
            checks.require(int(worker._gumbel_seed) == step, ("seed", step))
            checks.require(torch.equal(tokens, expected_draw()), ("expected_draw", step))
            checks.require(
                torch.equal(tokens[~sampled_rows], greedy_tokens[~sampled_rows]),
                ("greedy_rows", step),
            )
            gathered_tokens = MPI.COMM_WORLD.allgather(tokens.cpu())
            checks.require(
                all(torch.equal(t, gathered_tokens[0]) for t in gathered_tokens),
                ("allgather", step),
            )
        checks.require(torch.equal(target_tokens(greedy_md), greedy_tokens), "greedy_md")
        checks.require(int(worker._gumbel_seed) == 2, "seed_after_greedy")

        # One graph per key, replayed interleaved as mixed traffic would.
        greedy_graph, greedy_out = _capture(lambda: target_tokens(greedy_md), hidden)
        temperature_graph, temperature_out = _capture(lambda: target_tokens(temperature_md), hidden)
        seed = int(worker._gumbel_seed)
        counts = torch.zeros((groups - 1, vocab), dtype=torch.int64, device="cuda")
        for step, graph in enumerate("gttgtgtt" + "t" * 40):
            if graph == "g":
                greedy_graph.replay()
                torch.cuda.synchronize()
                checks.require(torch.equal(greedy_out, greedy_tokens), ("greedy_replay", step))
                checks.require(int(worker._gumbel_seed) == seed, ("greedy_seed", step))
                continue
            temperature_graph.replay()
            torch.cuda.synchronize()
            seed += 1
            checks.require(int(worker._gumbel_seed) == seed, ("temp_seed", step))
            checks.require(torch.equal(temperature_out, expected_draw()), ("temp_replay", step))
            if (
                temperature_out.numel()
                and int(temperature_out.min()) >= 0
                and int(temperature_out.max()) < vocab
            ):
                for group in range(groups - 1):
                    counts[group] += torch.bincount(
                        temperature_out.view(groups, -1)[group].long(), minlength=vocab
                    )
        checks.require(
            torch.equal(temperature_out[~sampled_rows], greedy_tokens[~sampled_rows]),
            "replay_greedy_rows",
        )
        for group in range(groups - 1):
            row = group * (rows // groups)
            probs = torch.softmax(gathered[row].double() / group_temps[group].double(), dim=-1)
            stat, crit = chi_square(counts[group].cpu(), probs.cpu())
            checks.require(stat < crit, (float(group_temps[group]), stat, crit))


FUSED_HIDDEN = 2560  # a multiple of 512, not of 1024: the 512-element pipeline stages
FUSED_SHARD = 5000


def _fused_draft_head_check(rank, tp):
    from unittest import mock

    from tensorrt_llm._torch.modules import bf16_draft_head

    # The test shard is far below the production minimum; restored however the check ends (the
    # pooled MPI worker runs later tasks).
    with mock.patch.object(bf16_draft_head, "MIN_SHARD_BYTES", 0):
        _fused_draft_head_body(rank, tp)


@torch.inference_mode()
def _fused_draft_head_body(rank, tp):
    """The fused BF16 draft head (``trtllm::lm_head_argmax``) on a TP key-exchange channel shared
    with the GEMM + shard argmax path: the same greedy draft tokens as that path and as
    ``torch.argmax`` over the gathered logits (ties to the lowest global id), for 1..max rows,
    with d2t, a late rank, and under CUDA-graph replay; the fallbacks decline the head."""
    from tensorrt_llm._torch.distributed.ll_exchange import TPKeyExchange

    class _Worker(SpecWorkerBase):
        verifies_on_target_shard = True

        @property
        def max_draft_len(self):
            return 4

        def _forward_impl(self, *args, **kwargs):
            raise NotImplementedError

        def _fused_draft_lm_head(self, draft_model):
            return draft_model.lm_head

    mapping = Mapping(world_size=tp, tp_size=tp, rank=rank)
    vocab = FUSED_SHARD * tp
    lm_head = LMHead(
        vocab,
        FUSED_HIDDEN,
        dtype=torch.bfloat16,
        mapping=mapping,
        tensor_parallel_mode=TensorParallelMode.COLUMN,
        gather_output=True,
    ).cuda()
    # Small integers times a power of two: every dot product is exact in fp32, so the bf16 logits
    # of any GEMM are the same and their (many) ties are real.
    gen = torch.Generator(device="cuda").manual_seed(11)
    full = torch.randint(-2, 3, (vocab, FUSED_HIDDEN), device="cuda", generator=gen) / 16.0
    full[[3, FUSED_SHARD - 1, vocab - 1]] = 2 / 16.0  # the largest row, on several shards
    lm_head.weight.data.copy_(full[rank * FUSED_SHARD : (rank + 1) * FUSED_SHARD])
    key_exchange = TPKeyExchange.create(mapping, max_rows=512)
    assert key_exchange is not None, "no peer memory for the key exchange"
    with collective_checks(
        rank, barrier=MPI.COMM_WORLD.barrier, close=key_exchange.close
    ) as checks:
        worker = _Worker()
        assert worker.enable_vocab_parallel_argmax(lm_head, key_exchange)
        worker.mapping = mapping  # the draft head's TP rank
        worker.build_fused_draft_head(SimpleNamespace(lm_head=lm_head))
        head = worker.fused_draft_head
        assert head is not None
        checks.require(head.max_rows == 8, ("max_rows", head.max_rows))
        draft_md = SimpleNamespace(
            wants_advanced_draft_sampling=False,
            draft_vocab_size=vocab,
            vocab_size=vocab,
            is_cuda_graph=False,
        )

        def gemm_path(x):
            return worker.sample_draft_tokens(lm_head(x, gather_output=False), draft_md, x.shape[0])

        for rows in range(1, head.max_rows + 1):
            gen = torch.Generator(device="cuda").manual_seed(rows)
            x = torch.randint(-3, 4, (rows, FUSED_HIDDEN), device="cuda", generator=gen).to(
                torch.bfloat16
            )
            x[0] = 1.0  # rows 3, FUSED_SHARD - 1 and vocab - 1 tie at the maximum: id 3
            expected = torch.argmax(lm_head(x).float(), dim=-1).to(torch.int32)
            checks.require(expected[0].item() == 3, ("tie_expected", rows))
            checks.require(worker._fused_draft_head_for(rows, draft_md) is head, ("head_for", rows))
            if rank == rows % tp:
                torch.cuda._sleep(5_000_000)  # a late rank: the others poll for its keys
            # The fused head and the GEMM path take turns on the same exchange channel.
            fused = worker._fused_draft_tokens(head, x)
            checks.require(torch.equal(gemm_path(x), expected), ("gemm_path", rows))
            checks.require(torch.equal(fused, expected), (rows, fused, expected))
            gathered = MPI.COMM_WORLD.allgather(fused.cpu())
            checks.require(
                all(torch.equal(g, gathered[0]) for g in gathered), ("fused_allgather", rows)
            )

        # Strided rows, a caller's output buffer, and d2t after the global argmax.
        x = torch.randn(16, FUSED_HIDDEN, device="cuda").to(torch.bfloat16)[::2]
        expected = torch.argmax(lm_head(x).float(), dim=-1)
        out = torch.empty(x.shape[0], dtype=torch.int32, device="cuda")
        checks.require(worker._fused_draft_tokens(head, x, out=out) is out, "caller_out_buffer")
        checks.require(torch.equal(out, expected.to(torch.int32)), "caller_out_values")
        worker._d2t = torch.arange(vocab, device="cuda") % 7
        checks.require(
            torch.equal(
                worker._fused_draft_tokens(head, x),
                (expected + worker._d2t[expected]).to(torch.int32),
            ),
            "d2t_values",
        )
        checks.require(torch.equal(worker._fused_draft_tokens(head, x), gemm_path(x)), "d2t_gemm")
        worker._d2t = None

        # CUDA-graph replay of both paths on the shared channel.
        x = torch.randn(4, FUSED_HIDDEN, device="cuda").to(torch.bfloat16)
        expected = torch.argmax(lm_head(x).float(), dim=-1).to(torch.int32)
        graph, outs = _capture(
            lambda: (worker._fused_draft_tokens(head, x), gemm_path(x), head.sample(x)), x
        )
        for replay in range(3):
            graph.replay()
            torch.cuda.synchronize()
            checks.require(all(torch.equal(o, expected) for o in outs), ("graph_replay", replay))
        # A weight refit (in place, then the rebuild) keeps the head the graph holds: replays
        # see the new weights.
        lm_head.weight.data.neg_()
        worker.build_fused_draft_head(SimpleNamespace(lm_head=lm_head))
        checks.require(worker.fused_draft_head is head, "refit_keeps_head")
        expected = torch.argmax(lm_head(x).float(), dim=-1).to(torch.int32)
        for replay in range(2):
            graph.replay()
            torch.cuda.synchronize()
            checks.require(all(torch.equal(o, expected) for o in outs), ("refit_replay", replay))
        lm_head.weight.data.neg_()

        # Fallbacks: more rows than a launch takes, advanced draft sampling, guided decoding.
        checks.require(
            worker._fused_draft_head_for(head.max_rows + 1, draft_md) is None, "max_rows+1"
        )
        draft_md.wants_advanced_draft_sampling = True
        checks.require(worker._fused_draft_head_for(1, draft_md) is None, "advanced_sampling")
        draft_md.wants_advanced_draft_sampling = False
        worker.guided_decoder = object()
        checks.require(worker._fused_draft_head_for(1, draft_md) is None, "guided_decoder")
        worker.guided_decoder = None
        # Without the vocab-parallel argmax (kill switch), no fused head is built.
        plain = _Worker()
        plain.build_fused_draft_head(SimpleNamespace(lm_head=lm_head))
        checks.require(plain.fused_draft_head is None, "kill_switch")


@pytest.mark.timeout(300, method="thread")
@skip_pre_hopper
@pytest.mark.parametrize(
    "mpi_pool_executor",
    [
        pytest.param(2, marks=pytest.mark.skipif(torch.cuda.device_count() < 2, reason="2 GPUs")),
        pytest.param(4, marks=pytest.mark.skipif(torch.cuda.device_count() < 4, reason="4 GPUs")),
    ],
    indirect=True,
)
def test_fused_draft_head(mpi_pool_executor):
    tp = mpi_pool_executor.num_workers
    results = mpi_pool_executor.map(_run, *zip(*[(_fused_draft_head_check, tp)] * tp))
    assert all(results)


_CHECKS = {
    "argmax": _argmax_check,
    "argmax_embedding": _argmax_embedding_check,
    "eagle3_embedding_handoff": _eagle3_embedding_handoff_check,
    "sample": _sample_check,
    "markov": _markov_check,
    "markov_sampled": _markov_sampled_check,
    "worker_accept": _worker_accept_check,
    "worker_argmax": _worker_argmax_check,
    "worker_temperature": _worker_temperature_check,
}
# Checks that run at TP2 only: what they add over the other checks (the worker
# plumbing) does not depend on the TP size.
_TP2_ONLY_CHECKS = {"argmax_embedding", "eagle3_embedding_handoff", "worker_argmax"}


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
@pytest.mark.parametrize("mnnvl", _EXCHANGES)
@pytest.mark.parametrize("check", list(_CHECKS))
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_vocab_parallel_selection_tp2(check, mnnvl, mpi_pool_executor):
    tp = mpi_pool_executor.num_workers
    results = mpi_pool_executor.map(_run, *zip(*[(_CHECKS[check], tp, mnnvl)] * tp))
    assert all(results)


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs 4 GPUs")
@pytest.mark.parametrize("mnnvl", _EXCHANGES)
@pytest.mark.parametrize("check", [c for c in _CHECKS if c not in _TP2_ONLY_CHECKS])
@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
def test_vocab_parallel_selection_tp4(check, mnnvl, mpi_pool_executor):
    tp = mpi_pool_executor.num_workers
    results = mpi_pool_executor.map(_run, *zip(*[(_CHECKS[check], tp, mnnvl)] * tp))
    assert all(results)


# About 10 ms of GPU time: long enough for the other rank's Lamport kernel to
# read the late rank's part of its buffer before that rank writes it.
_LATE_RANK_SLEEP_CYCLES = 20_000_000
_MODEL_HIDDEN = 6144


@torch.inference_mode()
def _after_large_allreduce_check(rank: int, tp: int, order: str) -> None:
    """The pair exchange right after a large bf16 one-shot all-reduce, and the reverse.

    The model's bf16 all-reduces and the float32 pair exchange share the
    mapping's Lamport workspace, and each call clears the sub-buffer of the
    call before it by the size that call left there. ``bf16_then_fp32`` runs
    the exchange right after a bf16 call filling 0.9x the workspace, where
    clearing more than the bf16 call wrote runs into a live sub-buffer.
    ``fp32_then_bf16`` runs a large exchange, then small bf16 calls and a
    large bf16 call on the exchange's sub-buffer, where clearing less leaves
    stale values that the large call takes as already arrived. One rank per
    round starts each call late, so the other rank reads its part of the
    buffer before it arrives and takes any stale value.
    """
    head, vocab = _make_head(rank, tp, mnnvl=False)
    mapping = head.lm_head.mapping
    # Untuned AUTO runs the exchange on NCCL; the autotuner profiles it on the
    # one-shot kernel at warm-up, right after the model's bf16 all-reduces.
    head._exchange = tp_pair_exchange(mapping, AllReduceStrategy.ONESHOT)
    model_allreduce = AllReduce(mapping, strategy=AllReduceStrategy.ONESHOT, dtype=torch.bfloat16)
    max_bytes = CustomAllReduceHelper.max_workspace_size_auto(tp, support_deterministic=False)
    big_rows = int(0.9 * max_bytes) // (_MODEL_HIDDEN * torch.bfloat16.itemsize)

    def exchange(rows: int, seed: int) -> tuple[Callable[[], torch.Tensor], torch.Tensor]:
        gen = torch.Generator(device="cuda").manual_seed(seed)
        full = torch.randint(-4, 4, (rows, vocab), device="cuda", generator=gen).to(torch.bfloat16)
        expected = torch.argmax(full.float(), dim=-1)
        return lambda: head.argmax(_shard(full, rank)), expected

    def model(rows: int, seed: int) -> tuple[Callable[[], torch.Tensor], torch.Tensor]:
        # Small integers sum exactly in bf16, so any stale or cleared element
        # shows up.
        parts = [
            torch.randint(
                -8,
                9,
                (rows, _MODEL_HIDDEN),
                device="cuda",
                generator=torch.Generator(device="cuda").manual_seed(seed + r),
            ).to(torch.bfloat16)
            for r in range(tp)
        ]
        expected = torch.stack(parts).float().sum(dim=0).to(torch.bfloat16)
        return lambda: model_allreduce(parts[rank]), expected

    if order == "bf16_then_fp32":
        calls = [(model, big_rows), (exchange, 64), (exchange, 1), (model, 8)]
    else:
        # The large call lands on the exchange's sub-buffer three calls later.
        calls = [(exchange, 8192), (model, 8), (model, 8), (model, big_rows), (model, 8)]
    for step, (make, rows) in enumerate(calls * 3):
        run, expected = make(rows, 100 * step)
        if rank == step // len(calls) % tp:
            torch.cuda._sleep(_LATE_RANK_SLEEP_CYCLES)
        out = run()
        torch.cuda.synchronize()
        assert torch.equal(out, expected), (
            f"step {step} {make.__name__} rows={rows}: "
            f"{(out != expected).sum().item()} of {expected.numel()} differ"
        )


# A wrong clear size can hang the ranks inside the kernel; the thread method
# ends the session with a failure instead of waiting on the MPI pool.
@pytest.mark.timeout(300, method="thread")
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
@pytest.mark.parametrize("order", ["bf16_then_fp32", "fp32_then_bf16"])
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_vocab_parallel_exchange_after_large_allreduce(
    order: str, mpi_pool_executor: MPIPoolExecutor, mpi_pool_size: int
) -> None:
    tp = mpi_pool_size
    results = mpi_pool_executor.map(_run, *zip(*[(_after_large_allreduce_check, tp, order)] * tp))
    assert all(results)
