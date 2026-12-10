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
"""TorchDist.allgather enters the same collective on every rank.

Two gloo processes on CPU build a real TorchDist (only the C++ process-group
registration and local-comm discovery are stubbed, as in
test_torchdist_object_collectives.py) and gather payloads whose kind or shape
differs across ranks, which MPIDist.allgather already supports.
"""

import datetime
import multiprocessing
import os
import socket
from unittest import mock

import pytest
import torch
import torch.distributed as dist

pytestmark = pytest.mark.cpu_only

WORLD_SIZE = 2
TIMEOUT_S = 60

# Per-rank payloads; every case mixes kinds or shapes across ranks.
CASES = {
    "tensor_and_none": [torch.tensor([1, 2]), None],
    "tensor_and_dict": [torch.tensor([1.0]), {"rank": 1}],
    "tensor_shapes_differ": [torch.arange(2), torch.arange(5)],
    "same_shape_tensors": [torch.arange(3), torch.arange(3) + 10],
}


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _plain(value):
    # Keep the kind and dtype, so a tensor that comes back as a list fails.
    if isinstance(value, torch.Tensor):
        return ("tensor", str(value.dtype), value.tolist())
    return value


def _worker(rank, port, case, results):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=WORLD_SIZE,
        timeout=datetime.timedelta(seconds=TIMEOUT_S),
    )
    try:
        from tensorrt_llm._torch.distributed import communicator
        from tensorrt_llm.mapping import Mapping

        mapping = Mapping(world_size=WORLD_SIZE, tp_size=WORLD_SIZE, rank=rank)

        def fake_setup_local_comm(self):
            self.local_comm = dist.group.WORLD

        with (
            mock.patch.object(communicator.TorchDist, "setup_local_comm", fake_setup_local_comm),
            # With init_pg stubbed, TorchDist has no CUDA object process
            # groups, so allgather takes the dist.all_gather_object branch.
            # The _cuda_allgather_object branch (CUDA tensors through pickle)
            # needs GPUs and is not covered here.
            mock.patch.object(communicator, "init_pg", lambda *args, **kwargs: None),
        ):
            td = communicator.TorchDist(mapping)
        # Plain values: a tensor sent back to the parent would live in this
        # process's shared memory, which goes away when it exits.
        results[rank] = [_plain(v) for v in td.allgather(CASES[case][rank])]
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("case", sorted(CASES))
def test_allgather_mixed_payloads(case):
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with ctx.Manager() as manager:
        results = manager.dict()
        procs = [
            ctx.Process(target=_worker, args=(rank, port, case, results))
            for rank in range(WORLD_SIZE)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(TIMEOUT_S)
        hung = [p.pid for p in procs if p.is_alive()]
        for p in procs:
            if p.is_alive():
                p.kill()
        assert not hung, f"ranks hung in allgather: {hung}"
        assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
        gathered = dict(results)

    expected = [_plain(v) for v in CASES[case]]
    for rank in range(WORLD_SIZE):
        assert gathered[rank] == expected
