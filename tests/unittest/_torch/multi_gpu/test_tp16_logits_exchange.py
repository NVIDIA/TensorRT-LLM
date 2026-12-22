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
"""Run on four SM103 nodes in one NVLink domain with 16 MPI ranks."""

from types import SimpleNamespace

import torch

from tensorrt_llm._torch.modules.embedding import LMHead
from tensorrt_llm._torch.modules.linear import TensorParallelMode
from tensorrt_llm._torch.speculative.dspark import DSparkWorker
from tensorrt_llm._torch.speculative.ll_logits_ag import _LogitsGather, bind_tp16_logits_gather
from tensorrt_llm._utils import mpi_barrier, mpi_rank, mpi_world_size
from tensorrt_llm.mapping import Mapping


@torch.inference_mode()
def _check_replay() -> None:
    assert mpi_world_size() == 16
    rank = mpi_rank()
    torch.cuda.set_device(rank % 4)
    assert torch.cuda.get_device_capability() == (10, 3)
    mapping = Mapping(world_size=16, tp_size=16, rank=rank, gpus_per_node=4)
    worker = DSparkWorker.__new__(DSparkWorker)
    torch.nn.Module.__init__(worker)
    worker.mapping = mapping
    meta = SimpleNamespace(is_all_greedy_sample=False, draft_vocab_size=262144)
    head = LMHead(
        262144,
        32,
        dtype=torch.bfloat16,
        output_dtype=torch.float32,
        mapping=mapping,
        tensor_parallel_mode=TensorParallelMode.COLUMN,
        gather_output=True,
    ).cuda()
    assert bind_tp16_logits_gather(head, worker)
    gather = head.logits_gather_op
    assert isinstance(gather, _LogitsGather)
    assert worker._draft_logits_gather_op is gather
    columns = torch.arange(16384, device="cuda")
    head.weight.zero_()
    head.weight[:, 0] = rank + 1
    head.weight[:, 1] = columns % 128
    head.weight[:, 2] = columns // 128
    hidden = torch.zeros((9, 32), dtype=torch.bfloat16, device="cuda")
    hidden[:, 0] = 1
    hidden[:, 2] = 128

    def project() -> tuple[torch.Tensor, torch.Tensor]:
        target = head(hidden)
        shard = head(hidden[:8], gather_output=False)
        draft = worker.maybe_gather_sharded_draft_logits(shard.view(1, 8, -1), meta)
        return target, draft

    try:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                project()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                target, draft = project()
            epochs = gather.exchange._state.clone()
            for i in range(6):
                hidden[:, 1] = torch.arange(9, device="cuda") + i
                graph.replay()
                local = (columns % 128) * hidden[:, 1:2].float() + (columns // 128) * 128
                expected = torch.cat([local + r + 1 for r in range(16)], dim=-1)
                assert torch.equal(target, expected)
                assert torch.equal(draft, expected[:8].unsqueeze(0))
                # The first 512 blocks carry both heads. The final 64 carry only the target.
                epochs[:, :512] += 2
                epochs[:, 512:] += 1
                assert torch.equal(gather.exchange._state, epochs)
            # The transport escapes the all-ones NaN sentinel and preserves all finite words.
            shard = torch.zeros((9, 16384), device="cuda")
            shard.view(torch.int32)[:, 0] = -1
            shard[:, 1:4] = torch.tensor([-0.0, torch.inf, -torch.inf], device="cuda")
            full = gather(shard)
            assert full is not None
            parts = full.view(9, 16, 16384)
            assert parts[:, :, 0].isnan().all()
            assert torch.equal(
                parts[:, :, 1:].view(torch.int32),
                shard[:, None, 1:].expand(-1, 16, -1).view(torch.int32),
            )
        stream.synchronize()
        mpi_barrier()
    finally:
        gather.exchange.close()


def test_tp16_logits_exchange() -> None:
    if (
        mpi_world_size() != 16
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (10, 3)
    ):
        import pytest

        pytest.skip("Requires 16 SM103 MPI ranks on four NVLink-connected nodes")
    _check_replay()


if __name__ == "__main__":
    _check_replay()
    if mpi_rank() == 0:
        print("TP16_LOGITS_REPLAY_PASS 16 6 576 512", flush=True)
