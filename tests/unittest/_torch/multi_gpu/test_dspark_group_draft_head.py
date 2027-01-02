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
"""The DSpark draft head split by vocabulary over a node-local attention-DP group proposes exactly the
replicated head's tokens, eager and from CUDA-graph replays, with ties across slices and NaN rows,
from the BF16 head as stored or from its MXFP8 copy."""

import pickle
import sys

import cloudpickle
import pytest
import torch
from mpi4py import MPI

from tensorrt_llm._torch.custom_ops.torch_custom_ops import IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE
from tensorrt_llm._torch.models.modeling_dspark import CompactTPArgmax
from tensorrt_llm._torch.models.modeling_speculative import VanillaMarkov
from tensorrt_llm._torch.modules.embedding import LMHead
from tensorrt_llm._torch.modules.linear import TensorParallelMode
from tensorrt_llm._torch.speculative.group_sharded_draft_head import GroupShardedDraftHead
from tensorrt_llm._utils import get_sm_version, mpi_allgather, mpi_rank, mpi_world_size
from tensorrt_llm.executor.mpi_session import create_mpi_pool_executor
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

VOCAB, HIDDEN, MARKOV_RANK, BLOCK = 129280, 1024, 256, 5


def _init_worker(paths: list[str]) -> None:
    sys.path[:] = paths


@torch.inference_mode()
def _run(world_size: int, mxfp8_head_copy: bool) -> list[str]:
    rank = mpi_rank()
    torch.cuda.set_device(rank % torch.cuda.device_count())
    mapping = Mapping(
        world_size=world_size,
        rank=rank,
        gpus_per_node=world_size,
        tp_size=world_size,
        enable_attention_dp=True,
        enable_lm_head_tp_in_adp=True,
    )
    # The same head and Markov weights on every rank, as attention DP replicates them.
    gen = torch.Generator(device="cuda").manual_seed(1234)
    weight = (torch.randn(VOCAB, HIDDEN, generator=gen, device="cuda") * 0.05).bfloat16()
    head = LMHead(
        VOCAB,
        HIDDEN,
        dtype=torch.bfloat16,
        mapping=mapping,
        tensor_parallel_mode=TensorParallelMode.COLUMN,
        gather_output=True,
    )
    head.load_weights([dict(weight=weight)])
    head = head.cuda()
    markov = VanillaMarkov(vocab_size=VOCAB, markov_rank=MARKOV_RANK).cuda()
    markov.markov_w1.weight.data = (
        torch.randn(VOCAB, MARKOV_RANK, generator=gen, device="cuda") * 0.1
    ).bfloat16()
    markov.markov_w2.weight.data = (
        torch.randn(VOCAB, MARKOV_RANK, generator=gen, device="cuda") * 0.05
    ).bfloat16()
    # Exact ties across slices (a head row and its Markov row copied): the smaller id must win.
    tied = VOCAB - 3
    head.weight.data[tied] = head.weight.data[7]
    markov.markov_w2.weight.data[tied] = markov.markov_w2.weight.data[7]
    replicated, split = (CompactTPArgmax(mxfp8_head_copy=mxfp8_head_copy) for _ in range(2))
    split.group = GroupShardedDraftHead.create(mapping, VOCAB, HIDDEN, 25 * BLOCK)
    hit = 0
    if split.group is not None:
        original = split.group.propose

        def record_propose(*args, **kwargs):
            nonlocal hit
            hit += 1
            return original(*args, **kwargs)

        split.group.propose = record_propose
    problems = [] if split.group is not None else ["no group head"]

    def inputs(requests, seed):
        g = torch.Generator(device="cuda").manual_seed(seed + 7919 * rank)
        x = torch.randn(requests, BLOCK, HIDDEN, generator=g, device="cuda").bfloat16()
        if seed % 3 == 0:
            x[0, seed % BLOCK] = head.weight[7] * 40
        if seed % 4 == 1:
            x[requests - 1, 2] = float("nan")
        bonus = torch.randint(-1, VOCAB + 2, (requests,), generator=g, device="cuda")
        return x, bonus

    def propose(model, x, bonus, *, counts=None, logits=False):
        if counts is None:
            counts = [x.shape[0] * BLOCK] * world_size
        return model.try_propose(
            head,
            markov,
            x,
            bonus,
            block_size=BLOCK,
            temperature=0.0,
            return_logits=logits,
            all_rank_num_tokens=counts,
        )

    # An unequal-count group must stay out of the exchange, even if only one
    # rank needs logits. It can return to the split path on a later step.
    counts = [BLOCK, 2 * BLOCK] + [BLOCK] * (world_size - 2)
    x, bonus = inputs(counts[rank] // BLOCK, 992)
    want = propose(replicated, x, bonus, logits=rank == 0)
    got = propose(split, x, bonus, counts=counts, logits=rank == 0)
    matches = (
        got is None
        if rank == 0
        else got is not None and want is not None and torch.equal(got, want)
    )
    if hit or not matches:
        problems.append("unequal-count step did not fall back")

    # Every member runs every call with the same rows before any assertion.
    for step in range(30):
        x, bonus = inputs((1, 4, 25)[step % 3], 1000 + step)
        want, got = propose(replicated, x, bonus), propose(split, x, bonus)
        if got is None or not torch.equal(got, want):
            problems.append(f"eager step {step} differs")
    if hit != 30:
        problems.append(f"expected 30 eager split-head calls, got {hit}")

    graphs = {}
    for requests in (1, 25):
        x, bonus = inputs(requests, 3000 + requests)
        propose(split, x, bonus)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = propose(split, x, bonus)
        graphs[requests] = (graph, x, bonus, out)
    for step in range(30):
        graph, x, bonus, got = graphs[(1, 25)[step % 2]]
        new_x, new_bonus = inputs(x.shape[0], 4000 + step)
        x.copy_(new_x)
        bonus.copy_(new_bonus)
        graph.replay()
        if not torch.equal(got, propose(replicated, new_x, new_bonus)):
            problems.append(f"replay {step} differs")
    torch.cuda.synchronize()
    return mpi_allgather(problems)


def _check_group_split_draft_head(world_size: int, mxfp8_head_copy: bool) -> None:
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"Requires {world_size} GPUs")
    if mpi_world_size() > 1:
        pytest.skip("Spawns its own worker processes")
    with create_mpi_pool_executor(
        max_workers=world_size, initializer=_init_worker, initargs=(sys.path,)
    ) as pool:
        futures = [pool.submit(_run, world_size, mxfp8_head_copy) for _ in range(world_size)]
        results = [f.result() for f in futures]
    problems = [p for per_rank in results[0] for p in per_rank]
    assert not problems, problems


@pytest.mark.threadleak(enabled=False)
@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.skipif(
    not IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE, reason="Requires FlashInfer MXFP8 CuTe DSL"
)
@pytest.mark.skipif(get_sm_version() not in (100, 103), reason="MXFP8 draft head on SM100/SM103")
def test_group_split_draft_head_matches_replicated(world_size: int) -> None:
    _check_group_split_draft_head(world_size, mxfp8_head_copy=True)


@pytest.mark.threadleak(enabled=False)
@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.skipif(get_sm_version() not in (100, 103), reason="Group draft head on SM100/SM103")
def test_group_split_bf16_draft_head_matches_replicated(world_size: int) -> None:
    """The split head reads the BF16 head as stored (SM103 makes no MXFP8 copy)."""
    _check_group_split_draft_head(world_size, mxfp8_head_copy=False)
