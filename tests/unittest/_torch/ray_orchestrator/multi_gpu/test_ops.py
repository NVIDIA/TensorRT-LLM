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

import os
import threading
from collections.abc import Callable, Generator
from operator import attrgetter
from typing import Any

import pytest
import torch

try:
    import ray
except ModuleNotFoundError:
    from tensorrt_llm.executor.ray import stub as ray

from tensorrt_llm._torch.distributed.communicator import TorchDist
from tensorrt_llm.functional import AllReduceFusionOp, AllReduceStrategy
from tensorrt_llm.mapping import DeviceMeshTopology, Mapping

_PG_OP_SHAPES: tuple[tuple[int, int], ...] = ((16, 128), (64, 1024))
_NCCL_WINDOW_ALLOCATION_TAG = 1030
_CP_TENSOR_SHAPES: tuple[tuple[int, int], ...] = ((16, 128), (32, 512))
_CP_BROADCAST_OBJECTS: tuple[Any, ...] = (
    {
        "key1": "value1",
        "key2": [1, 2, 3],
    },
    ["item1", "item2", {
        "nested": True,
    }],
    "simple_string",
)


def _worker_runtime_env() -> Any:
    module_dir = os.path.dirname(os.path.abspath(__file__))
    existing = os.environ.get("PYTHONPATH", "")
    paths = [p for p in existing.split(os.pathsep) if p]
    if module_dir not in paths:
        paths.insert(0, module_dir)
    runtime_env = ray.runtime_env.RuntimeEnv()
    runtime_env["env_vars"] = os.environ.copy()
    runtime_env["env_vars"].update({
        "TLLM_DISABLE_MPI": "1",
        "MASTER_ADDR": "127.0.0.1",
        "PYTHONPATH": os.pathsep.join(paths),
    })
    return runtime_env


def _start_workers(actor_cls: Any, worker_args: list[tuple[Any, ...]],
                   wait_for_gpus: Callable[..., bool]) -> list[Any]:
    wait_for_gpus(len(worker_args))
    runtime_env = _worker_runtime_env()
    workers = [
        actor_cls.options(runtime_env=runtime_env).remote(*args)
        for args in worker_args
    ]
    try:
        ray.get([worker.__ray_ready__.remote() for worker in workers])
        port = ray.get(workers[0].setup_tcp_store.remote())
        ray.get(
            [worker.setup_distributed_env.remote(port) for worker in workers])
    except BaseException:
        _stop_workers(workers,
                      len(worker_args),
                      wait_for_gpus,
                      raise_on_timeout=False)
        raise
    return workers


def _stop_workers(workers: list[Any],
                  expected_gpus: int,
                  wait_for_gpus: Callable[..., bool],
                  *,
                  raise_on_timeout: bool = True) -> None:
    try:
        ray.get([worker.shutdown.remote() for worker in workers], timeout=30.0)
    except (ray.exceptions.RayError, TimeoutError, RuntimeError):
        pass
    for worker in workers:
        try:
            ray.kill(worker, no_restart=True)
        except (ray.exceptions.RayError, RuntimeError):
            pass
    if ray.is_initialized():
        wait_for_gpus(expected_gpus, raise_on_timeout=raise_on_timeout)


class _DistributedRayWorkerBase:

    def __init__(self, rank: int, world_size: int) -> None:
        self.rank = rank
        self.world_size = world_size
        self.master_address = os.environ["MASTER_ADDR"]
        self.store: torch.distributed.TCPStore | None = None

        assert len(ray.get_gpu_ids()) == 1
        self.gpu = int(ray.get_gpu_ids()[0])
        from tensorrt_llm.executor.ray.gpu_worker import RayWorkerWrapper

        local_gpu = RayWorkerWrapper.physical_to_local_id(self.gpu)
        torch.cuda.set_device(local_gpu)

    def _create_tcp_store(self,
                          port: int | None = None
                          ) -> torch.distributed.TCPStore:
        actual_port = port if port is not None else 0
        return torch.distributed.TCPStore(
            host_name=self.master_address,
            port=actual_port,
            world_size=self.world_size,
            is_master=(self.rank == 0),
            wait_for_workers=False,
        )

    def setup_tcp_store(self) -> int:
        if self.rank != 0:
            raise RuntimeError("Only the master worker can setup TCP store")
        self.store = self._create_tcp_store()
        return self.store.port

    def _init_process_group(self, port: int) -> None:
        if self.rank != 0:
            self.store = self._create_tcp_store(port)
        assert self.store is not None
        torch.distributed.init_process_group(
            backend="cuda:nccl,cpu:gloo",
            store=self.store,
            world_size=self.world_size,
            rank=self.rank,
        )

    def shutdown(self) -> None:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


@ray.remote(num_gpus=1)
class PgOpTest(_DistributedRayWorkerBase):

    def __init__(self, rank: int, world_size: int) -> None:
        super().__init__(rank, world_size)
        self.mapping: Mapping | None = None

    def setup_distributed_env(self, port: int) -> None:
        self._init_process_group(port)
        self.mapping = Mapping(
            world_size=self.world_size,
            gpus_per_node=self.world_size,
            tp_size=self.world_size,
            rank=self.rank,
        )
        TorchDist(self.mapping)

    def run(
        self,
        pg_op_name: str,
        test_tensor: torch.Tensor,
        expected_result: torch.Tensor,
        **additional_kwargs: Any,
    ) -> bool:
        assert self.mapping is not None
        additional_kwargs.update({
            "group": self.mapping.tp_group,
        })
        if pg_op_name == "allreduce_pg":
            additional_kwargs.update({"pg": self.mapping.tp_group_pg.boxed()})
        else:
            additional_kwargs.update(
                {"process_group": self.mapping.tp_group_pg.boxed()})
        test_tensor = test_tensor.cuda()
        expected_result = expected_result.cuda()
        pg_op_func = attrgetter(f"ops.trtllm.{pg_op_name}")(torch)
        output = pg_op_func(test_tensor, **additional_kwargs)
        result_tensor = output[0] if isinstance(output,
                                                (list, tuple)) else output
        torch.testing.assert_close(
            result_tensor,
            expected_result,
            rtol=0.05,
            atol=0.15,
        )
        return True

    def run_window_preallocate(self) -> tuple[bool, int]:
        assert self.mapping is not None
        assert self.store is not None
        store = self.store
        release_key = "test_nccl_window_preallocate_pg_release"
        recv_work = None
        recv_tensor = torch.full((1, ), -1, dtype=torch.int32)
        allreduce_work = None
        allreduce_tensor = torch.tensor(
            [2 if self.rank == 0 else 3],
            dtype=torch.int32,
        )
        rank1_thread: threading.Thread | None = None
        rank1_error: list[BaseException] = []

        if self.rank == 0:
            recv_work = torch.distributed.irecv(recv_tensor,
                                                src=1,
                                                tag=_NCCL_WINDOW_ALLOCATION_TAG)
            allreduce_work = torch.distributed.all_reduce(
                allreduce_tensor,
                op=torch.distributed.ReduceOp.MIN,
                async_op=True,
            )
            allreduce_future = allreduce_work.get_future()
            allreduce_future.add_done_callback(
                lambda _fut: store.set(release_key, "1"))
        else:

            def _run_rank1_allreduce() -> None:
                try:
                    store.wait([release_key])
                    torch.distributed.all_reduce(
                        allreduce_tensor,
                        op=torch.distributed.ReduceOp.MIN,
                    )
                except BaseException as exc:
                    rank1_error.append(exc)

            rank1_thread = threading.Thread(target=_run_rank1_allreduce,
                                            daemon=True)

        torch.distributed.all_reduce(
            torch.zeros((1, ), dtype=torch.int32, device="cuda"))
        if rank1_thread is not None:
            rank1_thread.start()

        tensor = torch.empty((16, 128), dtype=torch.bfloat16, device="cuda")
        allgather_op = attrgetter("ops.trtllm.allgather")(torch)
        try:
            allgather_op(tensor, None, self.mapping.tp_group)
        finally:
            if self.rank == 0:
                store.set(release_key, "1")

        if self.rank == 1:
            assert rank1_thread is not None
            rank1_thread.join()
            if rank1_error:
                raise rank1_error[0]
            send_tensor = torch.zeros((1, ), dtype=torch.int32)
            torch.distributed.send(send_tensor,
                                   dst=0,
                                   tag=_NCCL_WINDOW_ALLOCATION_TAG)
        elif self.rank == 0:
            assert recv_work is not None
            recv_work.wait()
            assert int(recv_tensor.item()) == 0
            assert allreduce_work is not None
            allreduce_work.wait()

        assert int(allreduce_tensor.item()) == 2, (
            f"full-world registration collided with pending host all_reduce "
            f"(rank {self.rank} got {int(allreduce_tensor.item())}, expected 2)"
        )

        prealloc_op = attrgetter(
            "ops.trtllm.preallocate_nccl_window_buffer.bytes")(torch)
        ok = bool(prealloc_op(
            tensor,
            self.mapping.tp_group,
            1,
            tensor.nbytes,
        ))
        return ok, self.gpu

    def run_compiled_collective(
        self,
        op_name: str,
        test_tensor: torch.Tensor | list[torch.Tensor],
        expected_result: torch.Tensor | list[torch.Tensor],
        sizes: list[int] | None = None,
    ) -> bool:
        from tensorrt_llm._torch.distributed import (AllReduce, allgather,
                                                     reducescatter)

        assert isinstance(self.mapping, DeviceMeshTopology)
        assert self.mapping.tp_group_name
        mapping = self.mapping
        if op_name == "allreduce":
            allreduce_op = AllReduce(mapping, strategy=AllReduceStrategy.NCCL)

            def run(value: Any) -> Any:
                return allreduce_op(value)
        else:
            collective = allgather if op_name == "allgather" else reducescatter

            def run(value: Any) -> Any:
                return collective(value, mapping, dim=0, sizes=sizes)

        torch._dynamo.reset()
        compiled = torch.compile(run, backend="eager", fullgraph=True)
        test_input = ([value.cuda() for value in test_tensor] if isinstance(
            test_tensor, list) else test_tensor.cuda())
        expected = ([value.cuda() for value in expected_result] if isinstance(
            expected_result, list) else expected_result.cuda())
        output = compiled(test_input)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        return True


@ray.remote(num_gpus=1)
class CpBroadcastTest(_DistributedRayWorkerBase):
    """Test worker for cp_broadcast operations with context parallelism."""

    def __init__(self, rank: int, world_size: int, tp_size: int,
                 cp_size: int) -> None:
        super().__init__(rank, world_size)
        self.tp_size = tp_size
        self.cp_size = cp_size
        self.mapping: Mapping | None = None
        self.dist: TorchDist | None = None

    def setup_distributed_env(self, port: int) -> None:
        self._init_process_group(port)
        self.mapping = Mapping(
            world_size=self.world_size,
            gpus_per_node=self.world_size,
            tp_size=self.tp_size,
            cp_size=self.cp_size,
            rank=self.rank,
        )
        self.dist = TorchDist(self.mapping)

    def run_tensor_broadcast(self,
                             root_tensor: torch.Tensor,
                             root: int = 0) -> bool:
        """Test broadcasting a tensor via cp_broadcast."""
        assert self.mapping is not None and self.dist is not None
        cp_rank = self.mapping.cp_rank
        if cp_rank == root:
            # Root rank has the tensor to broadcast.
            tensor = root_tensor.cuda()
        else:
            # Non-root ranks start with zeros.
            tensor = torch.zeros_like(root_tensor).cuda()

        result = self.dist.cp_broadcast(tensor, root=root)

        # After broadcast, all CP ranks should have the same tensor.
        expected = root_tensor.cuda()
        return bool(torch.allclose(result, expected))

    def run_object_broadcast(self, root_obj: Any, root: int = 0) -> bool:
        """Test broadcasting a non-tensor object via cp_broadcast."""
        assert self.mapping is not None and self.dist is not None
        obj = root_obj if self.mapping.cp_rank == root else None
        result = self.dist.cp_broadcast(obj, root=root)
        return bool(result == root_obj)

    def run_tp_cp_broadcast(self, root_obj: Any, root: int = 0) -> bool:
        """Test broadcasting an object via tp_cp_broadcast."""
        assert self.mapping is not None and self.dist is not None
        # For tp_cp_broadcast, only rank 0 in both TP and CP should have the object.
        if self.mapping.tp_rank == root and self.mapping.cp_rank == root:
            obj = root_obj
        else:
            obj = None
        result = self.dist.tp_cp_broadcast(obj, root=root)
        return bool(result == root_obj)

    def run_compiled_cp_allgather(self) -> bool:
        from tensorrt_llm._torch.distributed import cp_allgather

        assert isinstance(self.mapping, DeviceMeshTopology)
        assert self.mapping.cp_group_name
        mapping = self.mapping

        def run(value: torch.Tensor) -> torch.Tensor:
            return cp_allgather(value, mapping, dim=0)

        local = torch.full(
            (4, 8),
            mapping.cp_rank,
            dtype=torch.bfloat16,
            device="cuda",
        )
        torch._dynamo.reset()
        output = torch.compile(run, backend="eager", fullgraph=True)(local)
        expected = torch.cat(
            [torch.full_like(local, rank) for rank in range(mapping.cp_size)])
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        return True


class TestPgOps:

    @pytest.fixture(scope="class")
    def pg_workers(
        self,
        ray_cluster: int,
        wait_for_gpus: Callable[..., bool],
        request: pytest.FixtureRequest,
    ) -> Generator[list[Any], None, None]:
        del ray_cluster
        world_size = 2
        failures_before = request.session.testsfailed
        workers = _start_workers(
            PgOpTest,
            [(rank, world_size) for rank in range(world_size)],
            wait_for_gpus,
        )
        try:
            yield workers
        finally:
            failed = request.session.testsfailed > failures_before
            _stop_workers(workers,
                          world_size,
                          wait_for_gpus,
                          raise_on_timeout=not failed)

    @pytest.mark.parametrize("var_len", [True, False],
                             ids=lambda x: f"var_len:{x}")
    def test_allgather_pg_op(self, pg_workers: list[Any],
                             var_len: bool) -> None:
        torch.manual_seed(42)
        dtype = torch.bfloat16
        world_size = len(pg_workers)
        for seq_len, hidden_size in _PG_OP_SHAPES:
            if var_len:
                test_tensor_list = [
                    torch.randn((seq_len * (i + 1), hidden_size), dtype=dtype)
                    for i in range(world_size)
                ]
                expected_result = torch.cat(test_tensor_list, dim=0)
                sizes: list[int] | None = [
                    seq_len * (i + 1) for i in range(world_size)
                ]
                results = ray.get([
                    worker.run.remote(
                        "allgather_pg",
                        test_tensor,
                        expected_result,
                        sizes=sizes,
                    )
                    for worker, test_tensor in zip(pg_workers, test_tensor_list)
                ])
            else:
                test_tensor = torch.randn((seq_len, hidden_size), dtype=dtype)
                expected_result = test_tensor.repeat(world_size, 1)
                results = ray.get([
                    worker.run.remote(
                        "allgather_pg",
                        test_tensor,
                        expected_result,
                        sizes=None,
                    ) for worker in pg_workers
                ])
            assert all(r is True for r in results)

    @pytest.mark.parametrize("var_len", [True, False],
                             ids=lambda x: f"var_len:{x}")
    def test_reducescatter_pg_op(self, pg_workers: list[Any],
                                 var_len: bool) -> None:
        torch.manual_seed(42)
        dtype = torch.bfloat16
        world_size = len(pg_workers)
        for seq_len, hidden_size in _PG_OP_SHAPES:
            if var_len:
                sizes: list[int] | None = [
                    seq_len * (i + 1) for i in range(world_size)
                ]
                total_seq_len = sum(sizes)
                test_tensor = torch.randn((total_seq_len, hidden_size),
                                          dtype=dtype)
                expected_result_list = []
                offset = 0
                for size in sizes:
                    expected_result_list.append(
                        test_tensor[offset:offset + size] * world_size)
                    offset += size
            else:
                test_tensor = torch.randn((seq_len * world_size, hidden_size),
                                          dtype=dtype)
                expected_result_list = [
                    test_tensor[i * seq_len:(i + 1) * seq_len] * world_size
                    for i in range(world_size)
                ]
                sizes = None

            results = ray.get([
                worker.run.remote(
                    "reducescatter_pg",
                    test_tensor,
                    expected_result,
                    sizes=sizes,
                ) for worker, expected_result in zip(pg_workers,
                                                     expected_result_list)
            ])
            assert all(r is True for r in results)

    def test_nccl_window_preallocate_pg(self, pg_workers: list[Any]) -> None:
        from tensorrt_llm.executor.ray.gpu_worker import RayWorkerWrapper

        refs = [worker.run_window_preallocate.remote() for worker in pg_workers]
        pending = list(refs)
        while pending:
            ready, pending = ray.wait(pending, num_returns=1)
            ray.get(ready)
        results = ray.get(refs)
        assigned_devs = [
            RayWorkerWrapper.physical_to_local_id(gpu) for _, gpu in results
        ]
        all_p2p = all(
            torch.cuda.can_device_access_peer(dev_a, dev_b)
            for dev_a in assigned_devs for dev_b in assigned_devs
            if dev_a != dev_b)
        expected = all_p2p and torch.cuda.nccl.version() >= (2, 28, 0)
        assert [ok for ok, _ in results] == [expected] * len(pg_workers)

    def test_allreduce_pg_op(self, pg_workers: list[Any]) -> None:
        torch.manual_seed(42)
        dtype = torch.bfloat16
        world_size = len(pg_workers)
        for seq_len, hidden_size in _PG_OP_SHAPES:
            test_tensor = torch.randn((seq_len, hidden_size), dtype=dtype)
            expected_result = test_tensor * world_size
            results = ray.get([
                worker.run.remote(
                    "allreduce_pg",
                    test_tensor,
                    expected_result,
                    residual=None,
                    norm_weight=None,
                    scale=None,
                    bias=None,
                    workspace=None,
                    strategy=AllReduceStrategy.NCCL,
                    op=AllReduceFusionOp.NONE,
                    eps=1e-5,
                    trigger_completion_at_end=True,
                    rank=i,
                ) for i, worker in enumerate(pg_workers)
            ])
            assert all(r is True for r in results)

    @pytest.mark.parametrize(
        ("op_name", "var_len", "as_list"),
        [
            pytest.param("allreduce", False, False),
            pytest.param("allgather", False, False),
            pytest.param("allgather", True, False),
            pytest.param("allgather", False, True),
            pytest.param("reducescatter", False, False),
            pytest.param("reducescatter", True, False),
            pytest.param("reducescatter", False, True),
        ],
    )
    def test_compiled_pg_collectives(
        self,
        pg_workers: list[Any],
        op_name: str,
        var_len: bool,
        as_list: bool,
    ) -> None:
        """Run ProcessGroup collectives under full-graph compilation."""
        torch.manual_seed(42)
        world_size = len(pg_workers)
        seq_len = 8
        hidden_size = 16
        sizes = ([seq_len * (rank + 1)
                  for rank in range(world_size)] if var_len else None)

        if op_name == "allreduce":
            inputs: list[Any] = [
                torch.full((seq_len, hidden_size), rank, dtype=torch.bfloat16)
                for rank in range(world_size)
            ]
            expected = torch.full_like(inputs[0], sum(range(world_size)))
            expected_results: list[Any] = [expected] * world_size
        elif op_name == "allgather":
            if sizes is None:
                inputs = [
                    torch.full((seq_len, hidden_size),
                               rank,
                               dtype=torch.bfloat16)
                    for rank in range(world_size)
                ]
            else:
                inputs = [
                    torch.full((sizes[rank], hidden_size),
                               rank,
                               dtype=torch.bfloat16)
                    for rank in range(world_size)
                ]
            expected = torch.cat(inputs, dim=0)
            expected_results = [expected] * world_size
        else:
            total_seq_len = (sum(sizes) if sizes is not None else seq_len *
                             world_size)
            value = torch.arange(total_seq_len * hidden_size,
                                 dtype=torch.bfloat16).reshape(
                                     total_seq_len, hidden_size)
            inputs = [value] * world_size
            split_sizes = sizes or [seq_len] * world_size
            expected_results = [
                chunk * world_size for chunk in value.split(split_sizes, dim=0)
            ]

        if as_list:
            inputs = [[value, value + 10] for value in inputs]
            output_shift = 10 if op_name == "allgather" else 10 * world_size
            expected_results = [[value, value + output_shift]
                                for value in expected_results]

        results = ray.get([
            worker.run_compiled_collective.remote(op_name, value, expected,
                                                  sizes) for worker, value,
            expected in zip(pg_workers, inputs, expected_results)
        ])
        assert all(results)


class TestCpBroadcastOps:

    @pytest.fixture(scope="class")
    def cp_workers(
        self,
        ray_cluster: int,
        wait_for_gpus: Callable[..., bool],
        request: pytest.FixtureRequest,
    ) -> Generator[list[Any], None, None]:
        del ray_cluster
        world_size = 2
        tp_size = 1
        cp_size = 2
        failures_before = request.session.testsfailed
        workers = _start_workers(
            CpBroadcastTest,
            [(rank, world_size, tp_size, cp_size)
             for rank in range(world_size)],
            wait_for_gpus,
        )
        try:
            yield workers
        finally:
            failed = request.session.testsfailed > failures_before
            _stop_workers(workers,
                          world_size,
                          wait_for_gpus,
                          raise_on_timeout=not failed)

    def test_cp_broadcast_tensor(self, cp_workers: list[Any]) -> None:
        """Test TorchDist.cp_broadcast with tensor data."""
        torch.manual_seed(42)
        dtype = torch.bfloat16
        for seq_len, hidden_size in _CP_TENSOR_SHAPES:
            root_tensor = torch.randn((seq_len, hidden_size), dtype=dtype)
            results = ray.get([
                worker.run_tensor_broadcast.remote(root_tensor, root=0)
                for worker in cp_workers
            ])
            assert all(r is True for r in results), (
                f"Tensor broadcast from root=0 failed for shape "
                f"{(seq_len, hidden_size)}")

    def test_compiled_cp_allgather(self, cp_workers: list[Any]) -> None:
        """Test cp_allgather under full-graph compilation."""
        results = ray.get([
            worker.run_compiled_cp_allgather.remote() for worker in cp_workers
        ])
        assert all(r is True for r in results), "Compiled CP all-gather failed"

    @pytest.mark.parametrize(
        "broadcast_method",
        [
            "run_object_broadcast",
            "run_tp_cp_broadcast",
        ],
        ids=["cp_broadcast", "tp_cp_broadcast"],
    )
    def test_cp_tp_broadcast_object(self, cp_workers: list[Any],
                                    broadcast_method: str) -> None:
        """Test TorchDist.cp_broadcast and tp_cp_broadcast with non-tensor objects.

        This tests both cp_broadcast (for context parallelism only) and tp_cp_broadcast
        (for combined TP+CP broadcast used in helix parallelism).
        """
        for test_object in _CP_BROADCAST_OBJECTS:
            results = ray.get([
                getattr(worker, broadcast_method).remote(test_object, root=0)
                for worker in cp_workers
            ])
            assert all(r is True for r in results), (
                f"{broadcast_method} from root=0 failed for {type(test_object)}"
            )
