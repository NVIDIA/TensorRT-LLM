# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The TP16 low-latency decode's half-shard LM head and its non-finite verify-row flag end to end, on a real 16-rank
MNNVL group.

Every rank's head gives the logits of the whole vocabulary: each rank's half projection at its vocabulary shard, bit
for bit. The head flags its verify rows and its multicast gather ORs the 16 flags; the speculative worker hands
them to the sampler, whose store update and host copy carry them to `update_requests`. A NaN planted in one rank's rows
fails that step's request on every rank, through CUDA-graph replays of the head and the worker's step; the steps
before and after it, with finite rows, fail none.

Run 16 ranks, four per tray: `srun -N 4 --ntasks-per-node 4 --mpi pmix python -m pytest <this file>`."""

from types import SimpleNamespace

import pytest
import torch
from mpi4py import MPI

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__tep8_moe_tp4_ep2.kernels.tp16_logit_gather import (  # noqa: E501
    WIDTH,
    logical_shard,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__tep8_moe_tp4_ep2.modeling import (
    _configure_peer_logits,
    _configure_replica_logits,
    _VerifyRowFlags,
)
from tensorrt_llm._torch.modules.embedding import LMHead
from tensorrt_llm._torch.modules.linear import TensorParallelMode
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._torch.pyexecutor.sampler.sampler import TorchSampler
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.speculative.interface import (
    NONFINITE_REQUEST_FLAGS_KEY,
    SpecMetadata,
    SpecWorkerBase,
)
from tensorrt_llm._torch.speculative.spec_sampler_base import SpecSampler
from tensorrt_llm.bindings import SamplingConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 3)
    or MPI.COMM_WORLD.Get_size() != 16,
    reason="SM103, an MPI job of 16 ranks, four per tray",
)

HIDDEN, VOCAB, ROWS, DRAFTS, SLOT = 5120, 129280, 6, 5, 1
BAD_RANK, BAD_ROW = 11, 3  # a rank of the second replica, one of the draft rows


class _Worker(SpecWorkerBase):
    """A worker whose step returns fixed outputs, so ``SpecWorkerBase.forward`` alone is under test."""

    def __init__(self, outputs: dict) -> None:
        torch.nn.Module.__init__(self)
        self.outputs = outputs

    @property
    def max_draft_len(self) -> int:
        return DRAFTS

    def _forward_impl(self, *args: object, **kwargs: object) -> dict:
        return self.outputs


@torch.inference_mode()
def test_a_planted_nan_fails_the_request_on_every_rank():
    rank = MPI.COMM_WORLD.Get_rank()
    gpn = torch.cuda.device_count()
    torch.cuda.set_device(rank % gpn)
    world = Mapping(
        world_size=16, tp_size=16, rank=rank, gpus_per_node=gpn, moe_tp_size=4, moe_ep_size=4
    )
    replica = world.split_tp_replicas(2, moe_tp_size=4, moe_ep_size=2)
    head = LMHead(
        VOCAB, HIDDEN, dtype=torch.bfloat16, mapping=replica,
        tensor_parallel_mode=TensorParallelMode.COLUMN, gather_output=True, reduce_output=False,
    ).cuda()  # fmt: skip
    # Replica rank r holds shard r on both replicas.
    gen = torch.Generator(device="cpu").manual_seed(replica.tp_rank)
    head.weight.copy_((torch.randn(head.weight.shape, generator=gen) * 0.05).to(torch.bfloat16))
    # What the target's load reads: the mapping and the batch-one DSpark k5 step.
    config = SimpleNamespace(
        mapping=world, spec_config=SimpleNamespace(tokens_per_gen_step=ROWS, block_size=DRAFTS)
    )
    head.enable_logits_gather_op(_configure_peer_logits(config, head))
    replica_logits = _configure_replica_logits(config, head)
    assert replica_logits is not None and replica_logits.multicast is not None, (
        "every rank takes the multicast head"
    )
    head.enable_logits_projection_op(replica_logits)
    # Each rank's half projection, gathered in vocabulary order: the head's logits bit for bit.
    x = torch.randn(
        ROWS, HIDDEN, generator=torch.Generator(device="cuda").manual_seed(5), device="cuda"
    )
    x = x.bfloat16()
    logits = head(x)
    half = torch.nn.functional.linear(
        x, head.weight.narrow(0, replica_logits.first, replica_logits.rows)
    )
    want = torch.empty_like(logits)
    for world_rank, part in enumerate(MPI.COMM_WORLD.allgather(half.view(torch.int16).cpu())):
        first = logical_shard(world_rank) * WIDTH
        want[:, first : first + WIDTH] = part.cuda().view(torch.bfloat16)
    assert torch.equal(logits.view(torch.int16), want.view(torch.int16))
    replica_logits.row_flags = _VerifyRowFlags(replica_logits.multicast, replica_logits.shapes[0])

    outputs = {
        "new_tokens": torch.full((1, ROWS), 7, dtype=torch.int32, device="cuda"),
        "new_tokens_lens": torch.ones(1, dtype=torch.int32, device="cuda"),
        "next_draft_tokens": torch.zeros((1, DRAFTS), dtype=torch.int32, device="cuda"),
        "next_new_tokens": torch.zeros((1, ROWS), dtype=torch.int32, device="cuda"),
    }
    worker = _Worker(outputs)
    worker.mapping = replica
    worker.enable_carried_nonfinite_flags(replica_logits.row_flags)
    hidden = torch.zeros(ROWS, HIDDEN, dtype=torch.bfloat16, device="cuda")
    spec_metadata = SpecMetadata(
        max_num_requests=1,
        max_draft_len=DRAFTS,
        max_total_draft_tokens=DRAFTS,
        gather_ids=torch.arange(ROWS, device="cuda"),
        skip_verify_row_gather=True,
        runtime_tokens_per_gen_step=ROWS,
    )
    attn_metadata = SimpleNamespace(
        num_contexts=0, num_tokens=ROWS, has_spec_dec_saved_state=False, mapping=replica
    )

    def step() -> None:
        head(hidden)  # the verify head: the flag of its rows rides on its multicast gather
        worker(hidden_states=hidden, attn_metadata=attn_metadata, spec_metadata=spec_metadata)

    step()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    assert outputs[NONFINITE_REQUEST_FLAGS_KEY] is replica_logits.row_flags.any

    sampler = SpecSampler(
        TorchSampler.Args(
            max_seq_len=64,
            max_draft_len=DRAFTS,
            max_num_sequences=SLOT + 1,
            max_beam_width=1,
            max_total_draft_tokens=DRAFTS,
            disable_overlap_scheduler=True,
        )
    )
    sampler.enable_store_nonfinite_flags()
    sampler.stores_on_side_stream = True
    sampler.fail_nonfinite_logits = True
    gen = torch.Generator(device="cuda").manual_seed(16)
    for request_id, bad in enumerate((False, True, False)):
        hidden.copy_(torch.randn(ROWS, HIDDEN, generator=gen, device="cuda").bfloat16())
        if bad and rank == BAD_RANK:
            hidden[BAD_ROW, 77] = float("nan")
        torch.cuda.synchronize()
        MPI.COMM_WORLD.Barrier()
        graph.replay()
        request = LlmRequest(
            request_id=request_id,
            max_new_tokens=8,
            input_tokens=[1, 2, 3],
            sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
            seq_slot=SLOT,
            is_streaming=False,
        )
        request.py_draft_tokens = [7] * DRAFTS
        batch = ScheduledRequests()
        batch.generation_requests = [request]
        state = sampler.sample_async(batch, outputs, num_context_logits_prefix_sum=[0])
        sampler.update_requests(state)
        # The flags reached the host in the store's copy.
        assert state.host.nonfinite_slot_flags is not None
        assert state.host.nonfinite_request_flags is None
        assert state.nonfinite_requests == ([request] if bad else [])
