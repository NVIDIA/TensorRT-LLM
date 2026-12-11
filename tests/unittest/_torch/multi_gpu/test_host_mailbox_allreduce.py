# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Four-rank check (SM120, ``host_allreduce_config``) that the host-memory all-reduce matches the NCCL all-reduce
for bf16 decode batches, gives every rank the same bits, and reports no error flag.

Needs four SM120 GPUs, which no multi-GPU CI stage provides, so it is local / QA-only and not in a test list.
"""

import pickle
import sys

import cloudpickle
import pytest
import torch
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor

import tensorrt_llm
from tensorrt_llm._torch.distributed import AllReduce, AllReduceStrategy
from tensorrt_llm._torch.distributed.host_mailbox_allreduce import HostMailboxAllReduce
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.llmapi.llm_args import HostAllReduceConfig
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

# The shared MPI executor keeps its worker thread alive between tests.
pytestmark = [
    pytest.mark.threadleak(enabled=False),
    pytest.mark.skipif(torch.cuda.device_count() < 4 or get_sm_version() != 120,
                       reason="needs four SM120 GPUs"),
]

HIDDEN = 5120  # Qwen3.6-27B hidden size
TOKENS = (1, 2, 4, 5, 8, 16)


@torch.inference_mode()
def _run_rank(tensor_parallel_size: int) -> list:
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    mapping = Mapping(world_size=tensor_parallel_size, tp_size=tensor_parallel_size, rank=rank)
    host = HostMailboxAllReduce.create(mapping, HostAllReduceConfig(enabled=True), HIDDEN)
    nccl = AllReduce(mapping=mapping, strategy=AllReduceStrategy.NCCL)
    results = []
    try:
        for step in range(40):
            tokens = TOKENS[step % len(TOKENS)]
            g = torch.Generator(device="cuda").manual_seed(1000 * step + rank)
            x = torch.randn(tokens, HIDDEN, generator=g, device="cuda").bfloat16()
            assert host.supports(x)
            got = host(x)
            want = nccl(x.clone())
            torch.cuda.synchronize()
            # Same sum, different order: within a few bf16 ulps of NCCL.
            torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=0.25)
            results.append(got.cpu())
        assert int(host.error_flag.item()) == 0
        assert not host.supports(torch.empty(17, HIDDEN, dtype=torch.bfloat16, device="cuda"))
        assert not host.supports(torch.empty(4, HIDDEN, dtype=torch.float16, device="cuda"))
    finally:
        host.close()
    return results


@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
def test_host_allreduce_matches_nccl_and_is_rank_consistent(mpi_pool_executor: MPIPoolExecutor):
    per_rank = list(mpi_pool_executor.map(_run_rank, [mpi_pool_executor.num_workers] * 4))
    for step in range(len(per_rank[0])):
        for rank in range(1, 4):
            assert torch.equal(per_rank[rank][step], per_rank[0][step]), (
                f"rank {rank} differs from rank 0 at step {step}")
