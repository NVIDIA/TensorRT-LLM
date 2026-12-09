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

import asyncio
import os
import time
from collections.abc import Generator
from types import SimpleNamespace
from typing import Any

import pytest
import ray
import torch
from ray.util.placement_group import placement_group, remove_placement_group

from tensorrt_llm.executor.postproc_worker import PostprocWorkerConfig
from tensorrt_llm.executor.ray.executor import RayExecutor
from tensorrt_llm.executor.rpc import RPCServer
from tensorrt_llm.llmapi.llm_args import RayPlacementConfig


def _wait_for_gpus(min_gpus: int, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if ray.available_resources().get("GPU", 0.0) >= min_gpus:
            return
        time.sleep(0.1)
    available = ray.available_resources().get("GPU", 0.0)
    raise TimeoutError(
        f"Timed out after {timeout}s waiting for {min_gpus} GPUs; available={available}"
    )


@pytest.fixture(scope="module")
def ray_cluster() -> Generator[int, None, None]:
    os.environ.setdefault("RAY_raylet_start_wait_time_s", "120")
    ray_init_args: dict[str, Any] = {
        "include_dashboard": False,
        "namespace": "test",
        "ignore_reinit_error": True,
        "runtime_env": {
            "env_vars": {
                "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
            },
        },
    }
    max_retries = 3
    for attempt in range(max_retries):
        try:
            ray.init(address="local", **ray_init_args)
            break
        except (ray.exceptions.RayError, ConnectionError, RuntimeError, TimeoutError):
            if ray.is_initialized():
                ray.shutdown()
            if attempt == max_retries - 1:
                raise
            time.sleep(5)
    try:
        gcs_addr = ray.get_runtime_context().gcs_address
        port = int(gcs_addr.split(":")[1])
        yield port
    finally:
        if ray.is_initialized():
            ray.shutdown()


class _LightweightWorker:
    """Minimal worker exercising RayWorkerWrapper's TCPStore, PG init, and RPCServer bind."""

    def __init__(
        self,
        device_id: int,
        rpc_addr: str,
        hmac_key: bytes = b"",
        **_worker_kwargs: Any,
    ) -> None:
        self.device_id = device_id
        self.rpc_addr = rpc_addr
        self.rank = torch.distributed.get_rank()
        self.world_size = torch.distributed.get_world_size()
        self.rpc_server: RPCServer | None = None
        if self.rank == 0:
            self.rpc_server = RPCServer(self, num_workers=1, hmac_key=hmac_key)
            self.rpc_server.bind(rpc_addr)
            self.rpc_server.start()

    def ping(self) -> str:
        return self.rpc_addr

    def verify_collective(self) -> tuple[int, int]:
        tensor = torch.tensor([self.rank + 1], device="cuda", dtype=torch.int64)
        torch.distributed.all_reduce(tensor)
        expected = self.world_size * (self.world_size + 1) // 2
        actual = int(tensor.item())
        assert actual == expected, (
            f"all_reduce mismatch on rank {self.rank}: got {actual}, expected {expected}"
        )
        return self.rank, self.device_id

    def shutdown(self) -> None:
        if self.rpc_server is not None:
            self.rpc_server.shutdown()
            self.rpc_server = None
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


class _LightweightRayExecutor(RayExecutor):
    """RayExecutor variant that spawns _LightweightWorker instead of loading a model."""

    def create_workers(self, worker_cls: Any, worker_kwargs: dict[str, Any]) -> None:
        del worker_cls
        super().create_workers(_LightweightWorker, worker_kwargs)

    async def rebootstrap_distributed_async(self) -> int:
        port: int = (
            await asyncio.gather(
                *self.call_all_ray_workers("setup_tcp_store", leader_only=True, async_call=True)
            )
        )[0]
        await asyncio.gather(
            *self.call_all_ray_workers(
                "setup_distributed_env_and_worker",
                leader_only=False,
                async_call=True,
                port=port,
            )
        )
        return port


async def _verify_executor(
    executor: _LightweightRayExecutor, tp_size: int
) -> tuple[str, list[str]]:
    rpc_reply = executor.rpc_client.ping().remote(timeout=30.0)
    assert rpc_reply == executor.rpc_addr
    collective_results = await executor.collective_rpc_async("verify_collective")
    ranks = sorted(rank for rank, _ in collective_results)
    assert ranks == list(range(tp_size))
    device_ids = executor.report_device_ids()
    assert len(device_ids) == tp_size
    return executor.rpc_addr, device_ids


async def _run_concurrent_bootstrap_rounds(
    executors: list[_LightweightRayExecutor],
    tp_size: int,
    num_instances: int,
    num_gpus: int,
    rounds: int,
) -> None:
    await asyncio.gather(*(ex.init_workers_async() for ex in executors))

    for round_idx in range(rounds):
        if round_idx > 0:
            # Tear down only the PG + RPCServer on each warm RayWorkerWrapper,
            # then re-run concurrent TCPStore port binding and PG bootstrap.
            await asyncio.gather(
                *(
                    asyncio.gather(
                        *ex.call_all_ray_workers("shutdown", leader_only=False, async_call=True)
                    )
                    for ex in executors
                )
            )
            store_ports = await asyncio.gather(
                *(ex.rebootstrap_distributed_async() for ex in executors)
            )
            assert len(set(store_ports)) == num_instances, (
                f"Duplicate TCPStore ports in round {round_idx}: {store_ports}"
            )

        results = await asyncio.gather(*(_verify_executor(ex, tp_size) for ex in executors))

        rpc_addrs = [addr for addr, _ in results]
        assert len(set(rpc_addrs)) == num_instances, f"Duplicate RPC addresses: {rpc_addrs}"

        all_device_ids = [dev_id for _, dev_ids in results for dev_id in dev_ids]
        assert len(all_device_ids) == num_gpus
        assert len(set(all_device_ids)) == num_gpus, (
            f"Overlapping GPU assignments across instances: {all_device_ids}"
        )


@pytest.mark.parametrize(
    "tp_size, num_instances", [(2, 2), (1, 4)], ids=["tp2_2instances", "tp1_4instances"]
)
def test_multi_instance(
    ray_cluster: int,
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    num_instances: int,
) -> None:
    """Test that multiple RayExecutor instances start concurrently without port conflicts.

    Exercises concurrent placement-group scheduling, TCPStore ephemeral port binding,
    NCCL/Gloo process-group initialization, and per-instance ZMQ RPC server binding
    across repeated bootstrap rounds without loading model weights.
    """
    port = ray_cluster
    num_gpus = tp_size * num_instances
    available_gpus = torch.cuda.device_count()
    if num_gpus > 8:
        raise ValueError(
            f"Number of GPUs ({num_gpus}) is greater than 8. This script only supports single node."
        )
    if available_gpus < num_gpus:
        raise ValueError(
            f"Number of GPUs ({available_gpus}) is less than number of GPUs required ({num_gpus})."
        )
    _wait_for_gpus(num_gpus)

    monkeypatch.setenv("TLLM_RAY_FORCE_LOCAL_CLUSTER", "0")
    monkeypatch.setenv("RAY_ADDRESS", f"localhost:{port}")

    pg = None
    executors: list[_LightweightRayExecutor] = []
    try:
        pg = placement_group(
            [{"GPU": 1, "CPU": 2} for _ in range(num_gpus)], strategy="STRICT_PACK"
        )
        ray.get(pg.ready())

        for i in range(num_instances):
            llm_args = SimpleNamespace(
                backend="pytorch",
                env_overrides={},
                moe_config=None,
                ray_worker_nsight_options=None,
                ray_placement_config=RayPlacementConfig(
                    placement_groups=[pg],
                    placement_bundle_indices=[list(range(i * tp_size, (i + 1) * tp_size))],
                    per_worker_gpu_share=0.5,
                    defer_workers_init=True,
                ),
            )
            executors.append(
                _LightweightRayExecutor(
                    worker_kwargs={"llm_args": llm_args},
                    model_world_size=tp_size,
                    postproc_worker_config=PostprocWorkerConfig(),
                    is_llm_executor=True,
                    tp_size=tp_size,
                )
            )

        asyncio.run(
            _run_concurrent_bootstrap_rounds(
                executors=executors,
                tp_size=tp_size,
                num_instances=num_instances,
                num_gpus=num_gpus,
                rounds=5,
            )
        )
    finally:
        for ex in executors:
            try:
                ex.shutdown()
            except (ray.exceptions.RayError, RuntimeError):
                pass
        if pg is not None:
            remove_placement_group(pg)
        _wait_for_gpus(num_gpus)
