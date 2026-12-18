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
from collections.abc import Callable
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

    def ping(self, round_idx: int) -> tuple[str, int]:
        return self.rpc_addr, round_idx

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

    def __init__(
        self,
        worker_kwargs: dict[str, Any],
        model_world_size: int,
        postproc_worker_config: PostprocWorkerConfig,
        is_llm_executor: bool,
        tp_size: int = 1,
    ) -> None:
        self.tcp_store_port: int | None = None
        super().__init__(
            worker_kwargs=worker_kwargs,
            model_world_size=model_world_size,
            postproc_worker_config=postproc_worker_config,
            is_llm_executor=is_llm_executor,
            tp_size=tp_size,
        )

    def create_workers(self, worker_cls: Any, worker_kwargs: dict[str, Any]) -> None:
        del worker_cls
        super().create_workers(_LightweightWorker, worker_kwargs)

    def call_all_ray_workers(
        self, func: str, leader_only: bool, async_call: bool, *args: Any, **kwargs: Any
    ) -> Any:
        if func == "setup_distributed_env_and_worker" and "port" in kwargs:
            self.tcp_store_port = kwargs["port"]
        return super().call_all_ray_workers(func, leader_only, async_call, *args, **kwargs)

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
    executor: _LightweightRayExecutor, tp_size: int, round_idx: int
) -> tuple[int, list[str]]:
    rpc_reply = await asyncio.to_thread(executor.rpc_client.ping(round_idx).remote, timeout=30.0)
    assert rpc_reply == (executor.rpc_addr, round_idx)
    collective_results = await executor.collective_rpc_async("verify_collective")
    ranks = sorted(rank for rank, _ in collective_results)
    assert ranks == list(range(tp_size))
    device_ids = sorted(
        await asyncio.gather(
            *executor.call_all_ray_workers("report_device_id", leader_only=False, async_call=True)
        )
    )
    assert len(device_ids) == tp_size
    assert executor.tcp_store_port is not None
    return executor.tcp_store_port, device_ids


async def _run_concurrent_bootstrap_rounds(
    executors: list[_LightweightRayExecutor],
    tp_size: int,
    num_instances: int,
    num_gpus: int,
    rounds: int,
) -> None:
    rpc_addrs = [ex.rpc_addr for ex in executors]
    assert len(set(rpc_addrs)) == num_instances, f"Duplicate RPC addresses: {rpc_addrs}"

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
            await asyncio.gather(*(ex.rebootstrap_distributed_async() for ex in executors))

        results = await asyncio.gather(
            *(_verify_executor(ex, tp_size, round_idx) for ex in executors)
        )

        store_ports = [port for port, _ in results]
        assert len(set(store_ports)) == num_instances, (
            f"Duplicate TCPStore ports in round {round_idx}: {store_ports}"
        )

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
    wait_for_gpus: Callable[..., bool],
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
    wait_for_gpus(num_gpus)

    module_dir = os.path.dirname(os.path.abspath(__file__))
    existing_pythonpath = os.environ.get("PYTHONPATH", "")
    paths = [p for p in existing_pythonpath.split(os.pathsep) if p]
    if module_dir not in paths:
        paths.insert(0, module_dir)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(paths))
    monkeypatch.setenv("TLLM_RAY_FORCE_LOCAL_CLUSTER", "0")
    monkeypatch.setenv("RAY_ADDRESS", f"localhost:{port}")

    pg = None
    executors: list[_LightweightRayExecutor] = []
    failed = False
    try:
        pg = placement_group(
            [{"GPU": 1, "CPU": 2} for _ in range(num_gpus)], strategy="STRICT_PACK"
        )
        ray.get(pg.ready())

        for i in range(num_instances):
            llm_args = SimpleNamespace(
                backend="pytorch",
                disable_overlap_scheduler=False,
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
    except BaseException:
        failed = True
        raise
    finally:
        shutdown_errors: list[Exception] = []
        for ex in executors:
            try:
                ex.shutdown()
            except Exception as err:
                shutdown_errors.append(err)
        if pg is not None and ray.is_initialized():
            try:
                remove_placement_group(pg)
            except Exception as err:
                shutdown_errors.append(err)
        if ray.is_initialized():
            wait_for_gpus(num_gpus, raise_on_timeout=not failed and not shutdown_errors)
        if not failed and shutdown_errors:
            raise shutdown_errors[0]
