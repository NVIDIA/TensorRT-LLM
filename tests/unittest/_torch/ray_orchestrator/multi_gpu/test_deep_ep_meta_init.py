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
"""Native DeepEP startup under meta model initialization and the Ray orchestrator."""

import os
from datetime import timedelta

import pytest
import torch

try:
    import ray
except ModuleNotFoundError:
    from tensorrt_llm.executor.ray import stub as ray


@ray.remote(num_gpus=1)
class DeepEPWorker:
    def __init__(self, rank: int):
        self.rank = rank
        from tensorrt_llm.executor.ray.gpu_worker import RayWorkerWrapper

        torch.cuda.set_device(RayWorkerWrapper.physical_to_local_id(int(ray.get_gpu_ids()[0])))

    def open_store(self) -> int:
        self.store = torch.distributed.TCPStore(
            "127.0.0.1",
            0,
            2,
            True,
            wait_for_workers=False,
            timeout=timedelta(seconds=60),
        )
        return self.store.port

    def setup(self, port: int) -> None:
        from tensorrt_llm._torch.distributed.communicator import TorchDist
        from tensorrt_llm.mapping import Mapping

        if self.rank != 0:
            self.store = torch.distributed.TCPStore("127.0.0.1", port, 2, False)
        torch.distributed.init_process_group(
            "cuda:nccl,cpu:gloo",
            store=self.store,
            rank=self.rank,
            world_size=2,
            timeout=timedelta(seconds=60),
        )
        # The executor's mesh has TP only; the model introduces EP below.
        TorchDist(Mapping(world_size=2, rank=self.rank, tp_size=2, gpus_per_node=2))
        self.mapping = Mapping(
            world_size=2,
            rank=self.rank,
            tp_size=2,
            gpus_per_node=2,
            moe_ep_size=2,
            moe_tp_size=1,
            enable_attention_dp=True,
        )

    def supported(self, low_latency: bool) -> bool:
        from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
        from tensorrt_llm._torch.moe.fused_moe.communication.deep_ep import DeepEP
        from tensorrt_llm._torch.moe.fused_moe.communication.deep_ep_low_latency import (
            DeepEPLowLatency,
        )

        # The test NVSHMEM build can abort during Hopper IBGDA initialization.
        if low_latency and torch.cuda.get_device_capability() == (9, 0):
            return False
        MnnvlMemory.initialize()
        backend = DeepEPLowLatency if low_latency else DeepEP
        return backend.is_platform_supported()

    def run(self, low_latency: bool) -> bool:
        from tensorrt_llm._torch.models.modeling_utils import MetaInitMode
        from tensorrt_llm._torch.moe.fused_moe.communication.deep_ep import DeepEP
        from tensorrt_llm._torch.moe.fused_moe.communication.deep_ep_low_latency import (
            DeepEPLowLatency,
        )

        with MetaInitMode():
            if low_latency:
                strategy = DeepEPLowLatency(
                    self.mapping,
                    4,
                    4096,
                    torch.bfloat16,
                    None,
                    max_num_tokens=4,
                    moe_max_num_tokens=4,
                )
            else:
                strategy = DeepEP(self.mapping, 4, 4096, torch.bfloat16, None)
        buffer = strategy.deep_ep_buffer
        x = torch.full((4, 4096), self.rank + 1, dtype=torch.bfloat16, device="cuda")
        # Every token goes to the other rank, making an accidental singleton visible.
        indices = torch.full((4, 1), (1 - self.rank) * 2, dtype=torch.int32, device="cuda")
        weights = torch.ones((4, 1), dtype=torch.float32, device="cuda")
        if low_latency:
            received, recv_count, handle = buffer.low_latency_dispatch(x, indices, 4, 4)
            assert recv_count.tolist() == [4, 0]
            torch.testing.assert_close(
                received[0, :4], torch.full_like(x, 2 - self.rank), rtol=0, atol=0
            )
            combined = buffer.low_latency_combine(received, indices, weights, handle)
        else:
            received, _, _, _, handle = buffer.dispatch(
                x,
                indices,
                weights,
                4,
                self.rank * 2,
                4,
                2,
                False,
            )
            assert received.shape == x.shape
            torch.testing.assert_close(received, torch.full_like(x, 2 - self.rank), rtol=0, atol=0)
            combined = buffer.combine(received, handle)
        torch.testing.assert_close(combined, x, rtol=0, atol=0)
        torch.cuda.synchronize()
        del buffer
        strategy.destroy()
        return True


@pytest.mark.gpu2
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two NVLink-connected GPUs")
@pytest.mark.parametrize("low_latency", [False, True], ids=["normal", "low_latency"])
def test_deepep_meta_bootstrap(setup_ray_cluster, low_latency: bool) -> None:
    # One small cross-rank round trip per native backend; no model weights needed.
    env = os.environ.copy()
    env["TLLM_DISABLE_MPI"] = "1"
    workers = [
        DeepEPWorker.options(runtime_env={"env_vars": env}).remote(rank) for rank in range(2)
    ]
    try:
        port = ray.get(workers[0].open_store.remote(), timeout=60)
        ray.get([w.setup.remote(port) for w in workers], timeout=120)
        if not all(ray.get([w.supported.remote(low_latency) for w in workers], timeout=60)):
            pytest.skip("DeepEP backend is not supported on this hardware")
        assert all(ray.get([w.run.remote(low_latency) for w in workers], timeout=120))
    finally:
        for worker in workers:
            ray.kill(worker)
