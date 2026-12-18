# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""DWDP group formation: MPI_COMM_WORLD ranks (unchanged) and TRTLLM_DWDP_RANK over a TCPStore (CPU only)."""

import ast
import threading
import time
from datetime import timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from tensorrt_llm._torch.distributed import MPIDist
from tensorrt_llm._torch.pyexecutor import dwdp as dwdp_module
from tensorrt_llm.llmapi.llm_args import DwdpConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

ENV = (
    "TRTLLM_DWDP_RANK",
    "TRTLLM_DWDP_MASTER_ADDR",
    "TRTLLM_DWDP_MASTER_PORT",
    "TRTLLM_DWDP_RENDEZVOUS_TIMEOUT_S",
    "TLLM_AUTOTUNER_CACHE_PATH",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in ENV:
        monkeypatch.delenv(key, raising=False)
    dwdp_module.set_global_dwdp_manager(None)
    yield
    dwdp_module.set_global_dwdp_manager(None)


def _manager(global_rank, world=8, dwdp_size=4, num_groups=2):
    config = DwdpConfig(
        dwdp_size=dwdp_size,
        num_groups=num_groups,
        num_experts_per_worker=64,
        num_prefetch_experts=64,
    )
    comm_world = MagicMock()
    comm_world.Get_size.return_value = world
    with (
        patch.object(dwdp_module, "global_mpi_rank", return_value=global_rank),
        patch.object(dwdp_module, "COMM_WORLD", comm_world),
    ):
        mapping = Mapping(
            world_size=1,
            tp_size=1,
            dwdp_size=dwdp_size,
            dwdp_rank=dwdp_module.dwdp_global_rank() % dwdp_size,
        )
        manager = dwdp_module.DwdpManager(config, MagicMock(spec=MPIDist), mapping)
    return manager, comm_world


def test_mpi_path_groups_come_from_comm_world():
    manager, comm_world = _manager(global_rank=5)
    assert manager.rank == 5 and manager.dwdp_rank == 1
    comm_world.Get_size.assert_called_once_with()
    comm_world.group.Incl.assert_called_once_with([4, 5, 6, 7])
    comm_world.Create_group.assert_called_once_with(comm_world.group.Incl.return_value)
    assert manager.dwdp_group is comm_world.Create_group.return_value


def test_mpi_path_world_too_small_still_rejected():
    with pytest.raises(ValueError, match="MPI world size is only 4"):
        _manager(global_rank=1, world=4)


def test_mpi_path_keeps_an_explicit_autotuner_path(monkeypatch):
    monkeypatch.setenv("TLLM_AUTOTUNER_CACHE_PATH", "/cache/dwdp-autotuner-r1.json")
    _manager(global_rank=5)
    assert dwdp_module.os.environ["TLLM_AUTOTUNER_CACHE_PATH"] == "/cache/dwdp-autotuner-r1.json"


def test_env_path_forms_the_same_group_over_the_store(monkeypatch):
    monkeypatch.setenv("TRTLLM_DWDP_RANK", "6")
    store = MagicMock()
    with patch.object(dwdp_module, "_dwdp_store", return_value=store) as make_store:
        manager, comm_world = _manager(global_rank=0, world=1)
    make_store.assert_called_once_with(6)
    comm_world.Create_group.assert_not_called()
    assert manager.rank == 6 and manager.dwdp_rank == 2
    group = manager.dwdp_group
    assert isinstance(group, dwdp_module.StoreComm)
    assert (group.Get_rank(), group.Get_size(), group._prefix) == (2, 4, "dwdp/g1")
    manager.cleanup()
    assert manager.dwdp_group is None


def test_autotuner_path_takes_the_dwdp_rank_in_setup(monkeypatch):
    monkeypatch.setenv("TRTLLM_DWDP_RANK", "6")
    with patch.object(dwdp_module, "_dwdp_store", return_value=MagicMock()):
        manager, _ = _manager(global_rank=0, world=1)
    # set after the manager exists, as the deployment defaults are (while the model is built)
    monkeypatch.setenv("TLLM_AUTOTUNER_CACHE_PATH", "/cache/dwdp-autotuner-r{dwdp_rank}.json")
    with (
        patch.object(dwdp_module, "setup_dwdp"),
        patch.object(dwdp_module.torch.cuda, "current_device", return_value=0),
    ):
        manager.setup(torch.nn.Linear(1, 1))
    assert dwdp_module.os.environ["TLLM_AUTOTUNER_CACHE_PATH"] == "/cache/dwdp-autotuner-r2.json"


def test_manager_constructor_reads_only_the_launch_variables():
    """DwdpManager is built before the model, so before the deployment defaults are set: any other variable read
    there (TRTLLM_DWDP_JIT_FORM_LAYERS and the autotuner path were) would miss a profile's value."""
    tree = ast.parse(Path(dwdp_module.__file__).read_text())
    consts = {
        t.id: n.value.value
        for n in tree.body
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DwdpManager")
    funcs.update({f"self.{n.name}": n for n in cls.body if isinstance(n, ast.FunctionDef)})

    def key(arg):
        return consts.get(arg.id) if isinstance(arg, ast.Name) else getattr(arg, "value", arg)

    reads, seen, todo = set(), set(), ["self.__init__"]
    while todo:  # __init__ and the functions of dwdp.py it calls
        name = todo.pop()
        if name in seen or name not in funcs:
            continue
        seen.add(name)
        for node in ast.walk(funcs[name]):
            if isinstance(node, ast.Call):
                todo.append(ast.unparse(node.func))
                if ast.unparse(node.func) in ("os.environ.get", "os.getenv"):
                    reads.add(key(node.args[0]))
            elif isinstance(node, ast.Subscript) and ast.unparse(node.value) == "os.environ":
                reads.add(key(node.slice))
    assert {"dwdp_env_rank", "self._create_dwdp_comm", "_dwdp_store"} <= seen
    assert reads == {
        "TRTLLM_DWDP_RANK",
        "TRTLLM_DWDP_MASTER_ADDR",
        "TRTLLM_DWDP_MASTER_PORT",
        "TRTLLM_DWDP_RENDEZVOUS_TIMEOUT_S",
    }


def test_env_rank_outside_the_groups_is_rejected(monkeypatch):
    monkeypatch.setenv("TRTLLM_DWDP_RANK", "8")
    with patch.object(dwdp_module, "_dwdp_store"), pytest.raises(ValueError, match="group_id=2"):
        _manager(global_rank=0, world=1)


def test_env_rank_in_a_larger_mpi_world_is_rejected(monkeypatch):
    monkeypatch.setenv("TRTLLM_DWDP_RANK", "1")
    with (
        patch.object(dwdp_module, "_dwdp_store") as make_store,
        pytest.raises(RuntimeError, match="MPI world of 8 ranks"),
    ):
        _manager(global_rank=1, world=8)
    make_store.assert_not_called()


@pytest.mark.parametrize("raw", ["-1", "x", "1.5"])
def test_env_rank_must_be_a_rank(monkeypatch, raw):
    monkeypatch.setenv("TRTLLM_DWDP_RANK", raw)
    with pytest.raises(ValueError, match="integer >= 0"):
        dwdp_module.dwdp_env_rank()


def test_env_rank_needs_the_master_address(monkeypatch):
    monkeypatch.setenv("TRTLLM_DWDP_RANK", "1")
    with pytest.raises(RuntimeError, match="TRTLLM_DWDP_MASTER_ADDR"):
        dwdp_module._dwdp_store(1)


def _master(timeout_s=30.0):
    from torch.distributed import TCPStore

    return TCPStore(
        "127.0.0.1", 0, is_master=True, wait_for_workers=False, timeout=timedelta(seconds=timeout_s)
    )


def _client(master, timeout_s=30.0):
    from torch.distributed import TCPStore

    return TCPStore("127.0.0.1", master.port, is_master=False, timeout=timedelta(seconds=timeout_s))


def _run_ranks(fn, ranks):
    """fn(rank) on one thread per rank; returns {rank: result}, raising the first rank's error."""
    results, errors = {}, {}

    def one(rank):
        try:
            results[rank] = fn(rank)
        except BaseException as e:  # noqa: BLE001 - re-raised below
            errors[rank] = e

    threads = [threading.Thread(target=one, args=(r,)) for r in ranks]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not any(t.is_alive() for t in threads), "a rank hung"
    for rank in sorted(errors):
        raise errors[rank]
    return results


def test_store_comm_allgather_and_barrier_over_one_store():
    """Two groups of two ranks share rank 0's store, as the DWDP ranks of one deployment do."""
    master = _master()
    size = 2

    def rank_fn(rank):
        comm = dwdp_module.StoreComm(_client(master), f"dwdp/g{rank // size}", rank % size, size)
        first = comm.allgather({"rank": rank, "payload": bytes([rank]) * 3})
        comm.Barrier()
        second = comm.allgather(torch.full((2,), float(rank)))
        comm.Free()
        return (
            [x["rank"] for x in first],
            [x["payload"] for x in first],
            [t.tolist() for t in second],
        )

    for rank, (ranks, payloads, tensors) in _run_ranks(rank_fn, range(4)).items():
        members = [rank // size * size, rank // size * size + 1]
        assert ranks == members
        assert payloads == [bytes([m]) * 3 for m in members]
        assert tensors == [[float(m)] * 2 for m in members]


def test_a_restarted_rank_fails_instead_of_reading_its_earlier_run():
    master = _master()
    _run_ranks(
        lambda r: dwdp_module.StoreComm(_client(master), "dwdp/g0", r, 2).allgather(r), range(2)
    )
    again = dwdp_module.StoreComm(
        _client(master), "dwdp/g0", 1, 2
    )  # rank 1 again, rank 0's store still up
    with pytest.raises(RuntimeError, match="rank 1 joined twice"):
        again.allgather("new")


def test_after_the_first_exchange_a_missing_peer_fails_fast():
    """The first exchange waits out the peers' load skew; later ones only setup_timeout_s."""
    master = _master()

    def rank_fn(rank):
        comm = dwdp_module.StoreComm(
            _client(master, timeout_s=10), "dwdp/g0", rank, 2, setup_timeout_s=0.5
        )
        if rank == 1:
            time.sleep(1.5)  # longer than setup_timeout_s: the first exchange still completes
        comm.allgather(rank)
        if rank == 1:
            return None  # rank 1 dies here: rank 0's next exchange must not wait the 10 s
        t0 = time.monotonic()
        with pytest.raises(RuntimeError):
            comm.allgather(rank)
        return time.monotonic() - t0

    assert _run_ranks(rank_fn, range(2))[0] < 5


def test_ranks_whose_calls_differ_fail_instead_of_pairing_payloads():
    master = _master()

    def rank_fn(rank):
        comm = dwdp_module.StoreComm(_client(master), "dwdp/g0", rank, 2)
        assert comm.allgather(rank) == [0, 1]  # same call on both ranks
        with pytest.raises(RuntimeError, match="call 1 is .* the ranks' setup sequences differ"):
            if rank == 0:
                comm.Barrier()
            else:
                comm.allgather(rank)

    _run_ranks(rank_fn, range(2))


def test_store_is_hosted_by_dwdp_rank_0(monkeypatch):
    monkeypatch.setenv("TRTLLM_DWDP_MASTER_ADDR", "10.0.0.1")
    monkeypatch.setenv("TRTLLM_DWDP_MASTER_PORT", "29611")
    monkeypatch.setenv("TRTLLM_DWDP_RENDEZVOUS_TIMEOUT_S", "120")
    with patch("torch.distributed.TCPStore") as tcp_store:
        for rank in (0, 3):
            dwdp_module._dwdp_store(rank)
    assert [c.kwargs for c in tcp_store.call_args_list] == [
        dict(
            host_name="10.0.0.1",
            port=29611,
            is_master=is_master,
            timeout=timedelta(seconds=120),
            wait_for_workers=False,
        )
        for is_master in (True, False)
    ]
