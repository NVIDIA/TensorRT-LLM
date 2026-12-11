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
"""Load a checkpoint with the real Model Streamer on two ranks of one node.

The two MPI ranks join the intra-node distributed streaming over the temporary
NCCL group that the load sets up. The node streams only the tensors that its
ranks need, in the batches that the model's plan asks for, and each rank loads
only the tensors it needs.
"""

import importlib.util
import pickle
import sys
import traceback

import cloudpickle
import pytest
import torch
import torch.distributed as dist
from mpi4py import MPI
from safetensors.torch import save_file
from torch import nn

import tensorrt_llm
from tensorrt_llm._torch.models.checkpoints.model_streamer import model_loading
from tensorrt_llm._torch.models.checkpoints.model_streamer.model_loading import (
    ModelStreamerMetricNames,
    ModelStreamerPlan,
)

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

pytestmark = pytest.mark.threadleak(enabled=False)

# shape [8], float32: a tensor that both ranks need.
_NORM = torch.arange(8, dtype=torch.float32)


def _shard(rank: int) -> torch.Tensor:
    """The checkpoint tensor that only ``rank`` needs, shape [4, 8], float32."""
    return torch.full((4, 8), float(rank + 1))


class _TwoRankModel(nn.Module):
    """Each rank keeps its own shard and the norm weight that both ranks need."""

    def __init__(self, rank: int) -> None:
        super().__init__()
        self.rank = rank
        # shape [4, 8], float32
        self.shard = nn.Parameter(torch.empty(4, 8, device="cuda"), requires_grad=False)
        # shape [8], float32
        self.norm = nn.Parameter(torch.empty(8, device="cuda"), requires_grad=False)

    def plan_model_streamer_load(self, checkpoint_keys: set[str]) -> ModelStreamerPlan:
        return ModelStreamerPlan(
            groups=[
                ([f"layers.{self.rank}.weight"], self._load_shard),
                (["norm.weight"], self._load_norm),
            ],
            # The norm streams first and the shards second, so the load has two batches.
            batch_index=lambda name: 0 if name == "norm.weight" else 1,
        )

    def _load_shard(self, tensors: dict[str, torch.Tensor]) -> None:
        self.shard.copy_(tensors[f"layers.{self.rank}.weight"])

    def _load_norm(self, tensors: dict[str, torch.Tensor]) -> None:
        self.norm.copy_(tensors["norm.weight"])


def _load_on_this_rank(checkpoint_dir: str) -> dict:
    """Run by each MPI worker: stream the checkpoint into this rank's model."""
    rank = tensorrt_llm.mpi_rank()
    world_size = tensorrt_llm.mpi_world_size()
    torch.cuda.set_device(rank)
    model = _TwoRankModel(rank)
    try:
        metrics = model_loading._run_model_streamer(
            model, checkpoint_dir, rank=rank, world_size=world_size
        )
        torch.cuda.synchronize()
    except Exception:
        traceback.print_exc()
        raise
    return {
        "rank": rank,
        "shard": model.shard.cpu(),
        "norm": model.norm.cpu(),
        "node_tensors": metrics[ModelStreamerMetricNames.NODE_TENSORS],
        "rank_tensors": metrics[ModelStreamerMetricNames.RANK_TENSORS],
        "batches": metrics[ModelStreamerMetricNames.BATCHES],
        "group_kept": dist.is_initialized(),
    }


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
@pytest.mark.skipif(
    importlib.util.find_spec("runai_model_streamer") is None,
    reason="needs runai-model-streamer",
)
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_two_ranks_join_intra_node_distributed_streaming(tmp_path, mpi_pool_executor) -> None:
    # Rank 0's shard and the norm are in one file, and rank 1's shard is in the
    # other, next to a tensor that no rank needs.
    save_file(
        {"layers.0.weight": _shard(0), "norm.weight": _NORM},
        str(tmp_path / "model-00001-of-00002.safetensors"),
    )
    save_file(
        {"layers.1.weight": _shard(1), "unused.weight": torch.zeros(16)},
        str(tmp_path / "model-00002-of-00002.safetensors"),
    )

    results = sorted(
        mpi_pool_executor.map(_load_on_this_rank, [str(tmp_path)] * 2),
        key=lambda result: result["rank"],
    )

    assert [result["rank"] for result in results] == [0, 1]
    for result in results:
        torch.testing.assert_close(result["shard"], _shard(result["rank"]))
        torch.testing.assert_close(result["norm"], _NORM)
        # Each rank streamed the 3 tensors that the ranks of the node need, but
        # not the unused one, so both ranks joined the intra-node distributed
        # streaming. If a rank had fallen back to the non-distributed mode, the
        # load would have raised.
        assert result["node_tensors"] == 3
        assert result["rank_tensors"] == 2
        assert result["batches"] == 2
        # The process group that the load set up ended with it.
        assert not result["group_kept"]
