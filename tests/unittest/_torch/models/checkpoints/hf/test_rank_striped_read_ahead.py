# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import json
import os
import pickle
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cloudpickle
import pytest
import torch
from mpi4py import MPI
from safetensors.torch import save_file

from tensorrt_llm._torch import mmap_utils
from tensorrt_llm._torch.models.checkpoints.hf import rank_striped_read_ahead as read_ahead
from tensorrt_llm._torch.models.checkpoints.hf import weight_loader as weight_loader_module
from tensorrt_llm._torch.models.checkpoints.hf.weight_loader import HfWeightLoader
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(
    cloudpickle.dumps,
    cloudpickle.loads,
    pickle.HIGHEST_PROTOCOL,
)


# The real function, which `_isolated_loader_environment` replaces in every test.
_EFFECTIVE_AVAILABLE_HOST_MEMORY = read_ahead.effective_available_host_memory


@pytest.fixture(autouse=True)
def _isolated_loader_environment(monkeypatch):
    monkeypatch.delenv("TRTLLM_HF_WEIGHT_CACHE", raising=False)
    monkeypatch.delenv("TLLM_OVERRIDE_LAYER_NUM", raising=False)
    monkeypatch.setattr(weight_loader_module, "ENABLE_MULTI_DEVICE", False)
    monkeypatch.setattr(weight_loader_module, "effective_available_host_memory", lambda: 1 << 40)
    monkeypatch.setattr(read_ahead, "effective_available_host_memory", lambda: 1 << 40)
    # Make `auto` independent of the file system that holds tmp_path.
    monkeypatch.setattr(weight_loader_module, "is_nfs_file", lambda path: False)


def _write_checkpoint(tmp_path: Path) -> tuple[Path, dict[str, torch.Tensor]]:
    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    expected = {
        "model.embed_tokens.weight": torch.arange(24, dtype=torch.float32).reshape(6, 4),
        "model.norm.weight": torch.linspace(0.0, 1.0, 4),
        "model.layers.0.weight": torch.linspace(0.0, 1.0, 6, dtype=torch.bfloat16),
        "model.layers.0.packed": torch.arange(3, dtype=torch.uint8),
        "model.layers.0.scale": torch.tensor(7, dtype=torch.int64),
        "model.layers.0.block_scale": torch.ones(4, dtype=torch.float8_e8m0fnu),
        "model.layers.0.empty": torch.empty(0, 4),
    }
    save_file(expected, str(checkpoint_dir / "model.safetensors"))
    return checkpoint_dir, expected


def _rank_striped_loader(*, partial_model_loading: bool = False) -> HfWeightLoader:
    return HfWeightLoader(
        checkpoint_io_policy="read_ahead",
        partial_model_loading=partial_model_loading,
    )


def _native_load_mock(loader: HfWeightLoader, weights: dict) -> mock.Mock:
    """Mock `_load_weights_native` for checkpoint files that fit in host memory.

    As `_load_weights_native` does, the mock records the policy that read the
    checkpoint: `prefetch` when the load can prefetch, else `native`.
    """

    def load(*args, _allow_prefetch: bool = False, **kwargs) -> dict:
        del args, kwargs
        loader._last_checkpoint_io_status.effective = "prefetch" if _allow_prefetch else "native"
        return weights

    return mock.Mock(side_effect=load)


def test_subclass_without_super_init_uses_prefetch_compatibility_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _LegacyLoader(HfWeightLoader):
        def __init__(self) -> None:
            self.custom_state = True

    loader = _LegacyLoader()
    initial_status = loader.last_checkpoint_io_status
    assert loader.checkpoint_io_policy == "prefetch"
    assert initial_status.requested == "prefetch"
    assert initial_status.selected == "prefetch"
    assert initial_status.effective == "none"
    assert loader._partial_model_loading is False

    native_weights = {"native": object()}
    native_load = _native_load_mock(loader, native_weights)
    reader_start = mock.Mock(side_effect=AssertionError("must not start"))
    monkeypatch.setattr(loader, "_load_weights_native", native_load)
    monkeypatch.setattr(read_ahead.RankStripedReadAheadSession, "start", reader_start)

    weights = loader.load_weights("/unused", mapping=Mapping())

    assert weights is native_weights
    native_load.assert_called_once()
    assert native_load.call_args.kwargs["_allow_prefetch"] is True
    assert loader.last_checkpoint_io_status.effective == "prefetch"
    reader_start.assert_not_called()


@pytest.mark.parametrize("policy", ["read_ahead", "rank_striped_read_ahead"])
def test_sessionless_rank_striped_load_uses_prefetch_io(
    monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    # "rank_striped_read_ahead" is another name for "read_ahead".
    loader = HfWeightLoader(checkpoint_io_policy=policy)
    assert loader.checkpoint_io_policy == "read_ahead"
    native_weights = {"native": object()}
    native_load = _native_load_mock(loader, native_weights)
    reader_start = mock.Mock(side_effect=AssertionError("must not start"))
    open_weight_session = mock.Mock(side_effect=AssertionError("must not open a session"))
    warning = mock.Mock(side_effect=AssertionError("must not warn"))
    log_info = mock.Mock()
    monkeypatch.setattr(loader, "_load_weights_native", native_load)
    monkeypatch.setattr(loader, "open_weight_session", open_weight_session)
    monkeypatch.setattr(read_ahead.RankStripedReadAheadSession, "start", reader_start)
    monkeypatch.setattr(weight_loader_module.logger, "warning", warning)
    monkeypatch.setattr(weight_loader_module.logger, "info", log_info)
    mapping = Mapping()

    weights = loader.load_weights("/unused", mapping=mapping)

    assert weights is native_weights
    native_load.assert_called_once_with("/unused", mapping, False, _allow_prefetch=True)
    status = loader.last_checkpoint_io_status
    assert status.requested == "read_ahead"
    assert status.selected == "prefetch"
    assert status.activated is False
    assert status.effective == "prefetch"
    assert "open_weight_session" in status.fallback_reason
    open_weight_session.assert_not_called()
    reader_start.assert_not_called()
    warning.assert_not_called()
    assert any(
        "requested=read_ahead" in message
        and "selected=prefetch" in message
        and "open_weight_session" in message
        for message, *_ in (call.args for call in log_info.call_args_list)
    )


def test_checkpoint_io_status_log_escapes_multiline_fallback_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loader = _rank_striped_loader()
    loader._last_checkpoint_io_status.fallback_reason = "first line\r\nsecond line"
    log_info = mock.Mock()
    monkeypatch.setattr(weight_loader_module.logger, "info", log_info)

    loader._log_checkpoint_io_status()

    message = log_info.call_args.args[0]
    assert "\r" not in message
    assert "\n" not in message
    assert r"fallback_reason=first line\r\nsecond line." in message


def test_extent_plan_is_complete_disjoint_and_fair(tmp_path, monkeypatch):
    monkeypatch.setattr(read_ahead, "_CHUNK_SIZE", 4)
    monkeypatch.setattr(read_ahead, "_WORKERS_PER_LOAD_GROUP", 3)
    monkeypatch.setattr(read_ahead, "_WORKERS_PER_RANK", 2)
    files = [(str(tmp_path / "a"), 0, 10), (str(tmp_path / "b"), 0, 7)]
    plans = [read_ahead.build_local_plan(files, rank, 4) for rank in range(4)]

    expected = {
        read_ahead.ReadAheadExtent(str(tmp_path / "a"), 0, 4),
        read_ahead.ReadAheadExtent(str(tmp_path / "a"), 4, 4),
        read_ahead.ReadAheadExtent(str(tmp_path / "a"), 8, 2),
        read_ahead.ReadAheadExtent(str(tmp_path / "b"), 0, 4),
        read_ahead.ReadAheadExtent(str(tmp_path / "b"), 4, 3),
    }
    assigned = [extent for plan in plans for extent in plan.extents]
    assert set(assigned) == expected
    assert len(assigned) == len(expected)
    assert [plan.workers for plan in plans] == [1, 1, 1, 0]

    monkeypatch.setattr(read_ahead, "_WORKERS_PER_LOAD_GROUP", 64)
    monkeypatch.setattr(read_ahead, "_WORKERS_PER_RANK", 16)
    workers = read_ahead.distribute_worker_budget(65)
    assert sum(workers) == 64
    assert max(workers) - min(workers) == 1


@pytest.mark.parametrize(
    ("cgroup", "expected"),
    [
        (
            {
                "/proc/self/cgroup": "0::/jobs/worker\n",
                "/sys/fs/cgroup/jobs/worker/memory.current": "500\n",
                "/sys/fs/cgroup/jobs/worker/memory.max": "1000\n",
                "/sys/fs/cgroup/jobs/worker/memory.high": "700\n",
                "/sys/fs/cgroup/jobs/memory.current": "800\n",
                "/sys/fs/cgroup/jobs/memory.max": "900\n",
            },
            100,
        ),
        (
            {
                "/proc/self/cgroup": "5:memory:/host/path\n",
                "/sys/fs/cgroup/memory/memory.usage_in_bytes": "300\n",
                "/sys/fs/cgroup/memory/memory.limit_in_bytes": "750\n",
            },
            450,
        ),
    ],
)
def test_cgroup_admission_honors_high_ancestors_and_namespaces(monkeypatch, cgroup, expected):
    _fake_files(monkeypatch, cgroup)
    assert read_ahead.cgroup_available_host_memory() == expected


def _fake_files(monkeypatch, files):
    """Serve `files` through `Path`: a file's text, or an exception that reading it raises.

    A key ending in `/` holds an exception that listing that directory raises.
    """

    def read_text(path, *args, **kwargs):
        del args, kwargs
        try:
            content = files[str(path)]
        except KeyError as error:
            raise FileNotFoundError(path) from error
        if isinstance(content, BaseException):
            raise content
        return content

    def iterdir(path):
        prefix = f"{path}/"
        if isinstance(files.get(prefix), BaseException):
            raise files[prefix]
        names = {name[len(prefix) :].split("/", 1)[0] for name in files if name.startswith(prefix)}
        if not names:
            raise FileNotFoundError(path)
        return iter(sorted(path / name for name in names))

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(Path, "iterdir", iterdir)


@pytest.mark.parametrize(
    ("cgroup", "expected"),
    [
        pytest.param(
            {
                "/proc/self/cgroup": "0::/jobs/worker\n",
                "/sys/fs/cgroup/jobs/worker/memory.current": "500\n",
                "/sys/fs/cgroup/jobs/worker/memory.max": "1000\n",
                "/sys/fs/cgroup/jobs/worker/memory.stat": (
                    "anon 100\nactive_file 150\ninactive_file 200\nshmem 50\n"
                ),
                "/sys/fs/cgroup/jobs/memory.current": "800\n",
                "/sys/fs/cgroup/jobs/memory.max": "900\n",
                "/sys/fs/cgroup/jobs/memory.stat": "active_file 300\ninactive_file 100\n",
            },
            500,
            id="v2-leaf-and-ancestor",
        ),
        pytest.param(
            {
                "/proc/self/cgroup": "5:memory:/host/path\n",
                "/sys/fs/cgroup/memory/memory.usage_in_bytes": "300\n",
                "/sys/fs/cgroup/memory/memory.limit_in_bytes": "750\n",
                "/sys/fs/cgroup/memory/memory.stat": (
                    "active_file 5\ninactive_file 5\ntotal_active_file 40\ntotal_inactive_file 60\n"
                ),
            },
            550,
            id="v1-hierarchical-totals",
        ),
        pytest.param(
            {
                "/proc/self/cgroup": "5:memory:/host/path\n",
                "/sys/fs/cgroup/memory/memory.usage_in_bytes": "300\n",
                "/sys/fs/cgroup/memory/memory.limit_in_bytes": "750\n",
                "/sys/fs/cgroup/memory/memory.stat": "active_file 20\ninactive_file 30\n",
            },
            500,
            id="v1-without-totals",
        ),
        pytest.param(
            {
                "/proc/self/cgroup": "0::/jobs/worker\n",
                "/sys/fs/cgroup/jobs/worker/memory.current": "500\n",
                "/sys/fs/cgroup/jobs/worker/memory.max": "1000\n",
                "/sys/fs/cgroup/jobs/worker/memory.stat": "active_file x\ninactive_file 100\n",
            },
            600,
            id="malformed-entry-ignored",
        ),
        pytest.param(
            {
                "/proc/self/cgroup": "0::/jobs/worker\n",
                "/sys/fs/cgroup/jobs/worker/memory.current": "500\n",
                "/sys/fs/cgroup/jobs/worker/memory.max": "1000\n",
                "/sys/fs/cgroup/jobs/worker/memory.stat": "active_file 400\ninactive_file 400\n",
            },
            1000,
            id="usage-never-below-zero",
        ),
        pytest.param(
            {
                "/proc/self/cgroup": "0::/jobs/worker\n",
                # Under the limit of `jobs`, the process's own cgroup protects all 200 of its page
                # cache, and the sibling protects 600 of its 800.
                "/sys/fs/cgroup/jobs/worker/memory.min": "1000\n",
                "/sys/fs/cgroup/jobs/worker/memory.current": "300\n",
                "/sys/fs/cgroup/jobs/worker/memory.stat": "active_file 200\n",
                "/sys/fs/cgroup/jobs/memory.current": "1100\n",
                "/sys/fs/cgroup/jobs/memory.max": "1280\n",
                "/sys/fs/cgroup/jobs/memory.stat": "active_file 700\ninactive_file 300\n",
                "/sys/fs/cgroup/jobs/sibling/memory.min": "600\n",
                "/sys/fs/cgroup/jobs/sibling/memory.stat": "active_file 800\n",
            },
            380,
            id="v2-protected-child-cache-not-credited",
        ),
        pytest.param(
            {
                "/proc/self/cgroup": "0::/jobs/worker\n",
                # Reclaim for the cgroup's own limit ignores the cgroup's own protection.
                "/sys/fs/cgroup/jobs/worker/memory.min": "1000\n",
                "/sys/fs/cgroup/jobs/worker/memory.current": "500\n",
                "/sys/fs/cgroup/jobs/worker/memory.max": "1000\n",
                "/sys/fs/cgroup/jobs/worker/memory.stat": "active_file 150\ninactive_file 200\n",
            },
            850,
            id="v2-own-limit-ignores-own-protection",
        ),
        pytest.param(
            {
                "/proc/self/cgroup": "0::/jobs/worker\n",
                "/sys/fs/cgroup/jobs/memory.current": "1500\n",
                "/sys/fs/cgroup/jobs/memory.max": "1600\n",
                "/sys/fs/cgroup/jobs/memory.stat": "active_file 900\ninactive_file 300\n",
                "/sys/fs/cgroup/jobs/a/memory.low": "max\n",
                "/sys/fs/cgroup/jobs/a/memory.stat": "active_file 500\ninactive_file 100\n",
                "/sys/fs/cgroup/jobs/b/memory.min": "100\n",
                "/sys/fs/cgroup/jobs/b/memory.low": "50\n",
                "/sys/fs/cgroup/jobs/b/memory.stat": "inactive_file 300\n",
                "/sys/fs/cgroup/jobs/c/memory.stat": "inactive_file 300\n",
            },
            600,
            id="v2-protection-up-to-min-low-or-max",
        ),
        pytest.param(
            {
                "/proc/self/cgroup": "0::/jobs/worker\n",
                "/sys/fs/cgroup/jobs/memory.current": "1100\n",
                "/sys/fs/cgroup/jobs/memory.max": "1280\n",
                "/sys/fs/cgroup/jobs/memory.stat": "active_file 700\ninactive_file 300\n",
                # Without the sibling's protection, none of the page cache counts.
                "/sys/fs/cgroup/jobs/sibling/memory.min": PermissionError("memory.min"),
                "/sys/fs/cgroup/jobs/sibling/memory.stat": "active_file 800\n",
            },
            180,
            id="v2-unreadable-protection-gives-no-credit",
        ),
        pytest.param(
            {
                "/proc/self/cgroup": "0::/jobs/worker\n",
                "/sys/fs/cgroup/jobs/memory.current": "1100\n",
                "/sys/fs/cgroup/jobs/memory.max": "1280\n",
                "/sys/fs/cgroup/jobs/memory.stat": "active_file 700\ninactive_file 300\n",
                "/sys/fs/cgroup/jobs/sibling/memory.min": "600\n",
                "/sys/fs/cgroup/jobs/sibling/memory.stat": PermissionError("memory.stat"),
            },
            180,
            id="v2-unreadable-protected-cache-gives-no-credit",
        ),
        pytest.param(
            {
                "/proc/self/cgroup": "0::/jobs/worker\n",
                # The children's protection is unknown when they cannot be listed.
                "/sys/fs/cgroup/jobs/": PermissionError("jobs"),
                "/sys/fs/cgroup/jobs/memory.current": "1100\n",
                "/sys/fs/cgroup/jobs/memory.max": "1280\n",
                "/sys/fs/cgroup/jobs/memory.stat": "active_file 700\ninactive_file 300\n",
            },
            180,
            id="v2-unlistable-children-give-no-credit",
        ),
    ],
)
def test_cgroup_admission_counts_reclaimable_file_cache(monkeypatch, cgroup, expected):
    _fake_files(monkeypatch, cgroup)
    assert read_ahead.cgroup_available_host_memory() == expected


def test_kv_cache_host_tier_counts_reclaimable_file_cache(monkeypatch):
    # KV cache manager V2 sizes its automatic pinned host tier with the same accounting, so the
    # job's cached checkpoints count as available under its cgroup limit there too.
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2

    monkeypatch.setattr(
        read_ahead, "effective_available_host_memory", _EFFECTIVE_AVAILABLE_HOST_MEMORY
    )
    gib = 1 << 30
    monkeypatch.setattr(
        read_ahead.psutil, "virtual_memory", lambda: SimpleNamespace(available=4096 * gib)
    )
    monkeypatch.setattr(
        kv_cache_manager_v2,
        "Distributed",
        SimpleNamespace(get=lambda mapping: SimpleNamespace(local_world_size=4)),
    )
    _fake_files(
        monkeypatch,
        {
            "/proc/self/cgroup": "0::/job\n",
            "/sys/fs/cgroup/job/memory.current": f"{900 * gib}\n",
            "/sys/fs/cgroup/job/memory.max": f"{1000 * gib}\n",
            "/sys/fs/cgroup/job/memory.stat": (
                f"active_file {500 * gib}\ninactive_file {300 * gib}\n"
            ),
        },
    )

    limits = kv_cache_manager_v2.get_host_memory_limits(Mapping())

    # 800 of the 900 GiB charged to the job are page cache, so 900 GiB of its 1000 GiB limit
    # remain available, not 100 GiB.
    assert limits.mem_available == 900 * gib
    assert limits.local_ranks == 4


def test_mapping_mismatch_coordinates_fallback_before_reader_setup(monkeypatch):
    class _Communicator:
        @staticmethod
        def Get_size():
            return 2

        @staticmethod
        def allgather(value):
            return [value, None]

    monkeypatch.setattr(weight_loader_module, "ENABLE_MULTI_DEVICE", True)
    monkeypatch.setattr(weight_loader_module, "mpi_disabled", lambda: False)
    monkeypatch.setattr(weight_loader_module, "mpi_comm", _Communicator)

    loader = _rank_striped_loader()
    native_weights = {"native": object()}
    native_load = _native_load_mock(loader, native_weights)
    reader_start = mock.Mock(side_effect=AssertionError("must not start"))
    warning = mock.Mock()
    monkeypatch.setattr(loader, "_load_weights_native", native_load)
    monkeypatch.setattr(read_ahead.RankStripedReadAheadSession, "start", reader_start)
    monkeypatch.setattr(weight_loader_module.logger, "warning", warning)

    with loader.open_weight_session("/unused", mapping=Mapping(world_size=1)) as weights:
        assert weights is native_weights

    native_load.assert_called_once()
    assert native_load.call_args.kwargs["_allow_prefetch"] is False
    status = loader.last_checkpoint_io_status
    assert status.selected == "native"
    assert status.effective == "native"
    assert "mapping.world_size" in status.fallback_reason
    # The fallback load is preparation. The exchange of the copy result finishes the session.
    assert status.preparation_seconds > 0
    assert status.finalization_seconds > 0
    reader_start.assert_not_called()
    warning.assert_called_once()


@pytest.mark.parametrize("failing_rank", [0, 1])
def test_read_ahead_fallback_exchanges_the_copy_result(
    monkeypatch: pytest.MonkeyPatch, failing_rank: int
) -> None:
    # Without a session, a rank whose copy fails leaves the with-block alone.
    # The ranks exchange the copy result, so the peer raises too and does not
    # wait for it in the next collective of the load.
    peer_messages = iter([None, "RuntimeError: peer copy failure" if failing_rank == 1 else None])
    sent = []

    class _Communicator:
        @staticmethod
        def Get_size():
            return 2

        @staticmethod
        def allgather(value):
            sent.append(value)
            return [value, next(peer_messages)]

    monkeypatch.setattr(weight_loader_module, "ENABLE_MULTI_DEVICE", True)
    monkeypatch.setattr(weight_loader_module, "mpi_disabled", lambda: False)
    monkeypatch.setattr(weight_loader_module, "mpi_comm", _Communicator)
    loader = _rank_striped_loader()
    weights = {"weight": object()}
    monkeypatch.setattr(
        loader, "_start_rank_striped_read_ahead", mock.Mock(return_value=(weights, None))
    )

    if failing_rank == 0:
        expected = pytest.raises(RuntimeError, match="^rank-local copy failure$")
    else:
        expected = pytest.raises(
            RuntimeError,
            match="^Rank 1 failed during model materialization: RuntimeError: peer copy failure$",
        )
    with expected:
        with loader.open_weight_session(
            "/unused", mapping=Mapping(world_size=2, tp_size=2)
        ) as loaded:
            assert loaded is weights
            if failing_rank == 0:
                raise RuntimeError("rank-local copy failure")

    # One exchange checks the mapping, and one exchanges the copy result.
    copy_message = "RuntimeError: rank-local copy failure" if failing_rank == 0 else None
    assert sent == [None, copy_message]
    assert loader.last_checkpoint_io_status.finalization_seconds > 0


def test_communicator_failure_does_not_fall_back_locally(monkeypatch):
    class _Communicator:
        @staticmethod
        def Get_size():
            raise RuntimeError("MPI communicator failure")

    monkeypatch.setattr(weight_loader_module, "ENABLE_MULTI_DEVICE", True)
    monkeypatch.setattr(weight_loader_module, "mpi_disabled", lambda: False)
    monkeypatch.setattr(weight_loader_module, "mpi_comm", _Communicator)

    loader = _rank_striped_loader()
    native_load = mock.Mock()
    monkeypatch.setattr(loader, "_load_weights_native", native_load)

    with pytest.raises(RuntimeError, match="MPI communicator failure"):
        with loader.open_weight_session("/unused", mapping=Mapping()):
            pass

    native_load.assert_not_called()


@pytest.mark.parametrize("enable_multi_device", [True, False])
def test_mpi_disabled_distributed_fallback_preserves_prefetch(
    monkeypatch: pytest.MonkeyPatch, enable_multi_device: bool
) -> None:
    monkeypatch.setattr(weight_loader_module, "ENABLE_MULTI_DEVICE", enable_multi_device)
    monkeypatch.setattr(weight_loader_module, "mpi_disabled", lambda: True)
    monkeypatch.setattr(
        weight_loader_module,
        "mpi_comm",
        mock.Mock(side_effect=AssertionError("must not communicate")),
    )

    loader = HfWeightLoader(
        checkpoint_io_policy="read_ahead",
        requested_checkpoint_io_policy="auto",
    )
    native_weights = {"native": object()}
    native_load = _native_load_mock(loader, native_weights)
    reader_start = mock.Mock(side_effect=AssertionError("must not start"))
    monkeypatch.setattr(loader, "_load_weights_native", native_load)
    monkeypatch.setattr(read_ahead.RankStripedReadAheadSession, "start", reader_start)

    with loader.open_weight_session("/unused", mapping=Mapping(world_size=2, tp_size=2)) as weights:
        assert weights is native_weights

    native_load.assert_called_once()
    assert native_load.call_args.kwargs["_allow_prefetch"] is True
    assert native_load.call_args.kwargs["_local_communicator"] is None
    status = loader.last_checkpoint_io_status
    assert status.requested == "auto"
    assert status.selected == "prefetch"
    assert status.effective == "prefetch"
    assert "active MPI communicator" in status.fallback_reason
    reader_start.assert_not_called()


def test_collective_prefetch_fallback_failure_reaches_the_consensus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active_communicator = mock.Mock()
    active_communicator.Get_size.return_value = 2
    active_communicator.allgather.side_effect = lambda value: [value, None]
    node_communicator = mock.Mock()
    node_communicator.Get_size.return_value = 2

    loader = _rank_striped_loader()
    native_load = mock.Mock(side_effect=OSError("rank-local prefetch failure"))
    close_node_communicator = mock.Mock()
    monkeypatch.setattr(loader, "_load_weights_native", native_load)
    monkeypatch.setattr(weight_loader_module, "close_node_communicator", close_node_communicator)

    with pytest.raises(
        RuntimeError,
        match="^Rank 0 failed during rank-striped fallback load: "
        "OSError: rank-local prefetch failure$",
    ):
        loader._fallback_from_read_ahead(
            "/unused",
            Mapping(world_size=2, tp_size=2),
            False,
            "runtime fallback",
            active_communicator,
            node_communicator,
            allow_prefetch=True,
        )

    native_load.assert_called_once()
    assert native_load.call_args.kwargs["_local_communicator"] is node_communicator
    assert native_load.call_args.kwargs["_allow_prefetch"] is True
    status = loader.last_checkpoint_io_status
    assert (status.selected, status.effective) == ("prefetch", "none")
    # The prefetch runs its node collectives on every rank, also after a local
    # error. So the failure goes to the consensus after the node cleanup.
    close_node_communicator.assert_called_once_with(node_communicator)
    assert active_communicator.allgather.call_args_list == [
        mock.call(None),
        mock.call("OSError: rank-local prefetch failure"),
        mock.call(None),
    ]


@pytest.mark.parametrize("requested_policy", ["auto", "read_ahead"])
@pytest.mark.parametrize("partial,available", [(True, 1 << 40), (False, 0)])
def test_ineligible_request_uses_exact_prefetch_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    requested_policy: str,
    partial: bool,
    available: int,
) -> None:
    checkpoint_dir, _ = _write_checkpoint(tmp_path)
    loader = HfWeightLoader(
        checkpoint_io_policy="read_ahead",
        requested_checkpoint_io_policy=requested_policy,
        partial_model_loading=partial,
    )
    native_weights = {"native": object()}
    native_load = _native_load_mock(loader, native_weights)
    reader_start = mock.Mock(side_effect=AssertionError("must not start"))
    warning = mock.Mock()
    info = mock.Mock()
    monkeypatch.setattr(loader, "_load_weights_native", native_load)
    monkeypatch.setattr(read_ahead.RankStripedReadAheadSession, "start", reader_start)
    monkeypatch.setattr(weight_loader_module.logger, "warning", warning)
    monkeypatch.setattr(weight_loader_module.logger, "info", info)
    monkeypatch.setattr(weight_loader_module, "effective_available_host_memory", lambda: available)

    with loader.open_weight_session(str(checkpoint_dir), mapping=Mapping()) as weights:
        assert weights is native_weights

    native_load.assert_called_once()
    assert native_load.call_args.kwargs["_allow_prefetch"] is True
    status = loader.last_checkpoint_io_status
    assert status.selected == "prefetch"
    assert not status.activated
    # The fallback keeps the policy that the load records.
    assert status.effective == "prefetch"
    assert status.fallback_reason
    # The fallback load is preparation; without read-ahead there is nothing to finish.
    assert status.preparation_seconds > 0
    assert status.finalization_seconds == 0.0
    reader_start.assert_not_called()
    if requested_policy == "read_ahead":
        warning.assert_called_once()
        assert "falling back before model materialization" in warning.call_args.args[0]
    else:
        warning.assert_not_called()
        assert any(
            "falling back before model materialization" in call.args[0]
            for call in info.call_args_list
        )


@pytest.mark.parametrize(
    "requested_policy,on_nfs,uses_prefetch",
    [
        ("auto", True, True),
        ("auto", False, False),
        ("read_ahead", True, False),
    ],
)
def test_auto_selects_prefetch_for_a_checkpoint_on_nfs_that_fits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    requested_policy: str,
    on_nfs: bool,
    uses_prefetch: bool,
) -> None:
    checkpoint_dir, _ = _write_checkpoint(tmp_path)
    loader = HfWeightLoader(
        checkpoint_io_policy="read_ahead",
        requested_checkpoint_io_policy=requested_policy,
    )
    native_weights = {"native": object()}
    native_load = _native_load_mock(loader, native_weights)
    warning = mock.Mock()
    monkeypatch.setattr(loader, "_load_weights_native", native_load)
    monkeypatch.setattr(weight_loader_module.logger, "warning", warning)
    monkeypatch.setattr(weight_loader_module, "is_nfs_file", lambda path: on_nfs)

    with loader.open_weight_session(str(checkpoint_dir), mapping=Mapping()) as weights:
        assert (weights is native_weights) is uses_prefetch

    status = loader.last_checkpoint_io_status
    if uses_prefetch:
        native_load.assert_called_once()
        assert native_load.call_args.kwargs["_allow_prefetch"] is True
        assert status.selected == "prefetch"
        assert not status.activated
        assert status.effective == "prefetch"
        assert status.fallback_reason == weight_loader_module._AUTO_NFS_PREFETCH_REASON
        # A selection of auto is not a fallback of an explicit read_ahead.
        warning.assert_not_called()
    else:
        native_load.assert_not_called()
        assert status.selected == "read_ahead"
        assert status.activated
        assert status.effective == "read_ahead"


@pytest.mark.parametrize("load", ["auto_session", "sessionless"])
def test_prefetch_skip_reason_follows_the_selection_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load: str
) -> None:
    checkpoint_dir, expected = _write_checkpoint(tmp_path)
    if load == "auto_session":
        # The preflight admits the checkpoint on NFS. The prefetch then finds no free host memory.
        monkeypatch.setattr(weight_loader_module, "is_nfs_file", lambda path: True)
        loader = HfWeightLoader(
            checkpoint_io_policy="read_ahead", requested_checkpoint_io_policy="auto"
        )
        load_weights_native = loader._load_weights_native

        def load_without_memory(*args, **kwargs):
            monkeypatch.setattr(weight_loader_module, "effective_available_host_memory", lambda: 0)
            return load_weights_native(*args, **kwargs)

        monkeypatch.setattr(loader, "_load_weights_native", load_without_memory)
        with loader.open_weight_session(str(checkpoint_dir), mapping=Mapping()) as weights:
            loaded = {name: weights[name].clone() for name in expected}
        causes = (weight_loader_module._AUTO_NFS_PREFETCH_REASON, "available host memory (0)")
    else:
        monkeypatch.setenv("TLLM_OVERRIDE_LAYER_NUM", "1")
        loader = HfWeightLoader(checkpoint_io_policy="read_ahead")
        weights = loader.load_weights(str(checkpoint_dir), mapping=Mapping())
        loaded = {name: weights[name] for name in expected}
        causes = ("open_weight_session()", "TLLM_OVERRIDE_LAYER_NUM is set")

    status = loader.last_checkpoint_io_status
    assert (status.selected, status.effective) == ("prefetch", "native")
    # The reason gives the cause of the selection, then why the prefetch did not read the files.
    selection_reason, prefetch_reason = status.fallback_reason.split("; ")
    assert causes[0] in selection_reason and causes[1] in prefetch_reason
    for name, tensor in expected.items():
        assert torch.equal(loaded[name], tensor)


def test_disabled_weight_cache_does_not_force_fallback(tmp_path, monkeypatch):
    checkpoint_dir, _ = _write_checkpoint(tmp_path)
    monkeypatch.setenv("TRTLLM_HF_WEIGHT_CACHE", "1")
    monkeypatch.setenv("TRTLLM_HF_WEIGHT_CACHE_MAX_ENTRIES", "0")

    loader = _rank_striped_loader()
    with loader.open_weight_session(str(checkpoint_dir), mapping=Mapping()):
        pass

    assert loader.last_checkpoint_io_status.activated


def test_reader_start_failure_cleans_up_and_falls_back(tmp_path, monkeypatch):
    checkpoint_dir, _ = _write_checkpoint(tmp_path)
    loader = _rank_striped_loader()
    native_weights = {"native": object()}
    native_load = _native_load_mock(loader, native_weights)
    monkeypatch.setattr(loader, "_load_weights_native", native_load)
    close_file_descriptors = []
    original_close = read_ahead.RankStripedReadAheadSession._close_file_descriptors

    def record_close(session):
        close_file_descriptors.append(True)
        return original_close(session)

    monkeypatch.setattr(
        read_ahead.RankStripedReadAheadSession,
        "_close_file_descriptors",
        record_close,
    )
    monkeypatch.setattr(
        read_ahead.threading.Thread,
        "start",
        mock.Mock(side_effect=RuntimeError("start failed")),
    )

    with loader.open_weight_session(str(checkpoint_dir), mapping=Mapping()) as weights:
        pass

    assert weights is native_weights
    assert close_file_descriptors
    native_load.assert_called_once()
    assert native_load.call_args.kwargs["_allow_prefetch"] is True
    status = loader.last_checkpoint_io_status
    assert status.selected == "prefetch"
    assert not status.activated
    assert status.effective == "prefetch"
    assert "start failed" in status.fallback_reason


def test_session_overlaps_materialization_and_cancels_tail(tmp_path, monkeypatch):
    checkpoint_dir, _ = _write_checkpoint(tmp_path)
    loader = _rank_striped_loader()
    started = threading.Event()
    stopped = threading.Event()

    def wait_for_cancel(session, _extent):
        started.set()
        assert session._cancel.wait(timeout=5)
        stopped.set()
        return 0

    monkeypatch.setattr(read_ahead.RankStripedReadAheadSession, "_read_extent", wait_for_cancel)

    with loader.open_weight_session(str(checkpoint_dir), mapping=Mapping()) as weights:
        assert started.wait(timeout=5)
        assert not stopped.is_set()
        assert "model.norm.weight" in weights

    assert stopped.is_set()
    status = loader.last_checkpoint_io_status
    assert status.effective == "read_ahead"
    # Preparation started the readers; finalization waited for them to stop.
    assert status.preparation_seconds > 0
    assert status.finalization_seconds > 0


def test_node_major_page_faults_reads_vmstat(monkeypatch):
    vmstat = "pgpgin 1\npgmajfault 1234\npgrefill 5\n"
    monkeypatch.setattr(
        read_ahead, "open", lambda *args, **kwargs: io.StringIO(vmstat), raising=False
    )
    assert read_ahead.node_major_page_faults() == 1234

    def unavailable(*args, **kwargs):
        raise FileNotFoundError("/proc/vmstat")

    monkeypatch.setattr(read_ahead, "open", unavailable, raising=False)
    assert read_ahead.node_major_page_faults() is None


def _two_file_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault_counts: Callable[[], int | None],
    *,
    checkpoint_bytes: int | None = None,
) -> tuple[read_ahead.RankStripedReadAheadSession, list[str], list[str]]:
    """Build a one-rank session over two files whose node fault counts the test controls."""
    paths = []
    for name in ("a.safetensors", "b.safetensors"):
        path = tmp_path / name
        path.write_bytes(b"\1" * 8)
        paths.append(str(path))
    plan = read_ahead.ReadAheadPlan(
        tuple(read_ahead.ReadAheadExtent(path, 0, 8) for path in paths), workers=2
    )
    reads = []
    real_read_extent = read_ahead.RankStripedReadAheadSession._read_extent

    def recording_read_extent(session, extent):
        completed = real_read_extent(session, extent)
        reads.append(extent.path)
        return completed

    monkeypatch.setattr(read_ahead, "_RESIDENCY_POLL_SECONDS", 0.01)
    monkeypatch.setattr(read_ahead, "node_major_page_faults", fault_counts)
    monkeypatch.setattr(read_ahead, "effective_available_host_memory", lambda: 1 << 40)
    monkeypatch.setattr(
        read_ahead.RankStripedReadAheadSession, "_read_extent", recording_read_extent
    )
    session = read_ahead.RankStripedReadAheadSession(
        None,
        None,
        plan,
        checkpoint_bytes=plan.assigned_bytes if checkpoint_bytes is None else checkpoint_bytes,
    )
    return session, paths, reads


def _wait_until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.01)


def test_major_faults_after_first_pass_reread_the_extents(tmp_path, monkeypatch):
    # The first count is the baseline taken after the first pass. The next poll
    # sees enough new major faults to mean the cache dropped pages; the count
    # then stays flat, so exactly one re-read pass follows.
    counts = iter([0])
    session, paths, reads = _two_file_session(
        tmp_path, monkeypatch, lambda: next(counts, read_ahead._REFRESH_MAJOR_FAULTS)
    )
    session.start()
    _wait_until(lambda: len(reads) >= 4)

    assert session.finish(None) is None
    assert sorted(reads[:2]) == sorted(paths)
    assert sorted(reads[2:]) == sorted(paths)


def test_no_major_faults_after_first_pass_reads_nothing_more(tmp_path, monkeypatch):
    counts = iter([7])
    session, paths, reads = _two_file_session(
        tmp_path, monkeypatch, lambda: next(counts, 7 + read_ahead._REFRESH_MAJOR_FAULTS - 1)
    )
    session.start()
    _wait_until(lambda: len(reads) == 2)
    time.sleep(0.2)

    assert session.finish(None) is None
    assert sorted(reads) == sorted(paths)


def test_fault_counter_loss_stops_session_without_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fault_counts = mock.Mock(side_effect=[123, None])
    session, paths, reads = _two_file_session(tmp_path, monkeypatch, fault_counts)
    descriptors = list(session._file_descriptors.values())

    try:
        session.start()
        assert session._thread is not None
        session._thread.join(timeout=5)
        assert not session._thread.is_alive()
        assert fault_counts.call_count == 2
        assert session.finish(None) is None
        assert sorted(reads) == sorted(paths)
        assert not session._file_descriptors
        for descriptor in descriptors:
            with pytest.raises(OSError):
                os.fstat(descriptor)
    finally:
        session.cancel_and_close()


def _run_refresh_timeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault_count: Callable[[float], int],
    stop_at: float,
    read_duration: float = 0,
    *,
    checkpoint_bytes: int | None = None,
    available_memory: Callable[[float], int] | None = None,
) -> tuple[list[tuple[float, float]], mock.Mock]:
    now = 0.0
    passes = []
    session, _, _ = _two_file_session(
        tmp_path, monkeypatch, lambda: fault_count(now), checkpoint_bytes=checkpoint_bytes
    )
    if available_memory is not None:
        monkeypatch.setattr(
            read_ahead, "effective_available_host_memory", lambda: available_memory(now)
        )
    monkeypatch.setattr(read_ahead, "_RESIDENCY_POLL_SECONDS", 5.0)
    monkeypatch.setattr(read_ahead, "time", SimpleNamespace(monotonic=lambda: now), raising=False)
    warning = mock.Mock()
    monkeypatch.setattr(read_ahead.logger, "warning", warning)
    real_read_pass = session._read_pass

    def advance(timeout: float) -> bool:
        nonlocal now
        assert timeout == 5.0
        now += timeout
        if now > stop_at:
            session._cancel.set()
        return session._cancel.is_set()

    def read_pass(
        executor: ThreadPoolExecutor, extents: tuple[read_ahead.ReadAheadExtent, ...]
    ) -> None:
        nonlocal now
        started = now
        real_read_pass(executor, extents)
        now += read_duration
        passes.append((started, now))

    monkeypatch.setattr(session._cancel, "wait", advance)
    monkeypatch.setattr(session, "_read_pass", read_pass)
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            real_read_pass(executor, session._plan.extents)
            session._refresh_dropped_pages(executor)
    finally:
        assert session.finish(None) is None
    return passes, warning


def test_refresh_cooldown_uses_completion_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    passes, warning = _run_refresh_timeline(
        tmp_path,
        monkeypatch,
        lambda now: int(now / 5) * 1024,
        stop_at=220,
        read_duration=3,
    )

    assert passes == [(5, 8), (18, 21), (41, 44), (84, 87), (147, 150), (210, 213)]
    assert [current[0] - previous[1] for previous, current in zip(passes, passes[1:])] == [
        10,
        20,
        40,
        60,
        60,
    ]
    warning.assert_called_once()
    assert "60" in warning.call_args.args[0]


def test_refresh_cooldown_coalesces_a_burst(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    passes, warning = _run_refresh_timeline(
        tmp_path,
        monkeypatch,
        lambda now: 1024 * ((now >= 5) + (now >= 10)),
        stop_at=100,
    )

    assert passes == [(5, 5), (15, 15)]
    warning.assert_not_called()


def test_refresh_cooldown_keeps_subthreshold_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    passes, warning = _run_refresh_timeline(
        tmp_path,
        monkeypatch,
        lambda now: 0 if now < 5 else 1024 + int((now - 5) / 5) * 600,
        stop_at=100,
    )

    assert passes == [(5, 5)]
    warning.assert_not_called()


def test_refresh_after_quiet_period_keeps_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    passes, _ = _run_refresh_timeline(
        tmp_path,
        monkeypatch,
        lambda now: 1024 * sum(now >= trigger for trigger in (5, 10, 600, 605)),
        stop_at=700,
    )

    assert passes == [(5, 5), (15, 15), (600, 600), (640, 640)]


def test_refresh_memory_admission_uses_checkpoint_total(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint_bytes = 64 << 30
    available_bytes = 40 << 30
    assert read_ahead.memory_admission(16, available_bytes)[0]
    assert not read_ahead.memory_admission(checkpoint_bytes, available_bytes)[0]
    admission = mock.Mock(wraps=read_ahead.memory_admission)
    monkeypatch.setattr(read_ahead, "memory_admission", admission)
    passes, warning = _run_refresh_timeline(
        tmp_path,
        monkeypatch,
        lambda now: 1024 if now >= 5 else 0,
        stop_at=20,
        checkpoint_bytes=checkpoint_bytes,
        available_memory=lambda now: available_bytes,
    )

    assert passes == []
    assert admission.call_args_list == [mock.call(checkpoint_bytes, available_bytes)] * 4
    warning.assert_called_once()


def test_refresh_memory_recovery_preserves_cooldown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probes = []

    def available_memory(now: float) -> int:
        probes.append(now)
        return (40 if now in (5, 10, 25, 30) else 128) << 30

    passes, warning = _run_refresh_timeline(
        tmp_path,
        monkeypatch,
        lambda now: 1024 * sum(now >= trigger for trigger in (5, 20, 40)),
        stop_at=55,
        checkpoint_bytes=64 << 30,
        available_memory=available_memory,
    )

    assert passes == [(15, 15), (35, 35), (55, 55)]
    assert probes == [5, 10, 15, 25, 30, 35, 55]
    assert warning.call_count == 2


@pytest.mark.parametrize("error_type", [OSError, ValueError, read_ahead.psutil.Error])
def test_refresh_memory_probe_failure_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_type: type[Exception]
) -> None:
    probes = []

    def available_memory(now: float) -> int:
        probes.append(now)
        if now < 15:
            raise error_type("injected memory probe failure")
        return 128 << 30

    passes, warning = _run_refresh_timeline(
        tmp_path,
        monkeypatch,
        lambda now: 1024 if now >= 5 else 0,
        stop_at=25,
        checkpoint_bytes=64 << 30,
        available_memory=available_memory,
    )

    assert passes == [(15, 15)]
    assert probes == [5, 10, 15]
    warning.assert_called_once()


@pytest.mark.parametrize("error_type", [TypeError, KeyboardInterrupt])
def test_refresh_memory_probe_does_not_suppress_unexpected_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_type: type[BaseException]
) -> None:
    def available_memory(now: float) -> int:
        raise error_type("unexpected memory probe failure")

    with pytest.raises(error_type, match="unexpected memory probe failure"):
        _run_refresh_timeline(
            tmp_path,
            monkeypatch,
            lambda now: 1024 if now >= 5 else 0,
            stop_at=20,
            available_memory=available_memory,
        )


def test_finish_cancels_memory_deferred_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    counts = iter([0])
    session, _, reads = _two_file_session(
        tmp_path,
        monkeypatch,
        lambda: next(counts, read_ahead._REFRESH_MAJOR_FAULTS),
        checkpoint_bytes=64 << 30,
    )
    descriptors = list(session._file_descriptors.values())
    probed = threading.Event()
    waiting = threading.Event()
    real_wait = session._cancel.wait

    def available_memory() -> int:
        probed.set()
        return 0

    def wait(timeout: float) -> bool:
        if probed.is_set():
            waiting.set()
            return real_wait(10)
        return real_wait(timeout)

    monkeypatch.setattr(read_ahead, "effective_available_host_memory", available_memory)
    monkeypatch.setattr(session._cancel, "wait", wait)
    try:
        session.start()
        assert waiting.wait(timeout=5)
        with ThreadPoolExecutor(max_workers=1) as executor:
            assert executor.submit(session.finish, None).result(timeout=2) is None
        assert len(reads) == 2
        assert not session._thread.is_alive()
        assert not session._file_descriptors
        for descriptor in descriptors:
            with pytest.raises(OSError):
                os.fstat(descriptor)
    finally:
        session.cancel_and_close()


@pytest.mark.parametrize("phase", ["wait", "read"])
def test_finish_cancels_refresh_and_closes_descriptors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    counts = iter([0])
    session, _, _ = _two_file_session(
        tmp_path, monkeypatch, lambda: next(counts, read_ahead._REFRESH_MAJOR_FAULTS)
    )
    descriptors = list(session._file_descriptors.values())
    entered = threading.Event()
    release = threading.Event()
    pass_count = 0
    real_read_pass = session._read_pass
    real_wait = session._cancel.wait
    real_pread = os.pread

    def read_pass(
        executor: ThreadPoolExecutor, extents: tuple[read_ahead.ReadAheadExtent, ...]
    ) -> None:
        nonlocal pass_count
        pass_count += 1
        real_read_pass(executor, extents)

    def wait(timeout: float) -> bool:
        if phase == "wait" and pass_count == 2:
            entered.set()
            return real_wait(10)
        return real_wait(timeout)

    def pread(descriptor: int, size: int, offset: int) -> bytes:
        if phase == "read" and pass_count == 2:
            entered.set()
            assert release.wait(timeout=5)
        return real_pread(descriptor, size, offset)

    monkeypatch.setattr(session, "_read_pass", read_pass)
    monkeypatch.setattr(session._cancel, "wait", wait)
    monkeypatch.setattr(read_ahead, "os", SimpleNamespace(pread=pread, close=os.close))
    try:
        session.start()
        assert entered.wait(timeout=5)
        with ThreadPoolExecutor(max_workers=1) as executor:
            finished = executor.submit(session.finish, None)
            try:
                if phase == "read":
                    assert session._cancel.wait(timeout=5)
                    assert not finished.done()
                    for descriptor in descriptors:
                        os.fstat(descriptor)
                    release.set()
                assert finished.result(timeout=2) is None
            finally:
                release.set()
        assert not session._thread.is_alive()
        assert not session._file_descriptors
        for descriptor in descriptors:
            with pytest.raises(OSError):
                os.fstat(descriptor)
    finally:
        release.set()
        session.cancel_and_close()


def test_advisory_read_failure_keeps_materialized_weights(tmp_path, monkeypatch):
    checkpoint_dir, expected = _write_checkpoint(tmp_path)
    loader = _rank_striped_loader()
    native_load = mock.Mock(side_effect=AssertionError("must not reload"))
    monkeypatch.setattr(loader, "_load_weights_native", native_load)
    monkeypatch.setattr(
        read_ahead.RankStripedReadAheadSession,
        "_read_extent",
        mock.Mock(side_effect=OSError("injected read failure")),
    )

    with loader.open_weight_session(str(checkpoint_dir), mapping=Mapping()) as weights:
        pass

    assert torch.equal(weights["model.norm.weight"], expected["model.norm.weight"])
    native_load.assert_not_called()
    status = loader.last_checkpoint_io_status
    assert status.activated
    assert status.effective == "native"
    assert "injected read failure" in status.fallback_reason


def test_mapping_and_materialization_failures_never_retry(tmp_path, monkeypatch):
    checkpoint_dir, _ = _write_checkpoint(tmp_path)
    loader = _rank_striped_loader()
    native_load = mock.Mock(side_effect=AssertionError("must not reload"))
    monkeypatch.setattr(loader, "_load_weights_native", native_load)
    monkeypatch.setattr(
        loader, "_map_safetensors_files", mock.Mock(side_effect=RuntimeError("mapping failed"))
    )

    with pytest.raises(RuntimeError, match="mapping failed"):
        with loader.open_weight_session(str(checkpoint_dir), mapping=Mapping()):
            pass
    native_load.assert_not_called()

    loader = _rank_striped_loader()
    native_load = mock.Mock(side_effect=AssertionError("must not reload"))
    error_log = mock.Mock()
    monkeypatch.setattr(loader, "_load_weights_native", native_load)
    monkeypatch.setattr(weight_loader_module.logger, "error", error_log)
    with pytest.raises(RuntimeError, match="materialization failed"):
        with loader.open_weight_session(str(checkpoint_dir), mapping=Mapping()):
            raise RuntimeError("materialization failed")
    native_load.assert_not_called()
    status = loader.last_checkpoint_io_status
    assert status.effective == "none"
    assert status.fallback_reason == (
        "model materialization failed: RuntimeError: materialization failed"
    )
    # Finishing read-ahead is timed even when the with-block fails.
    assert status.finalization_seconds > 0
    assert "model materialization failed" in error_log.call_args.args[0]
    assert "cleanup failure" not in error_log.call_args.args[0]


def test_native_and_rank_striped_outputs_match(tmp_path, monkeypatch):
    # CPU-only CI has no CUDA device from which local_mpi_rank can derive a
    # rank. Model the single-rank environment explicitly; this test validates
    # loader output parity, not MPI rank discovery.
    monkeypatch.setattr(weight_loader_module, "local_mpi_rank", lambda: 0)
    monkeypatch.setattr(weight_loader_module, "local_mpi_size", lambda: 1)

    checkpoint_dir, expected = _write_checkpoint(tmp_path)
    native_loader = HfWeightLoader(checkpoint_io_policy="native")
    monkeypatch.setattr(
        native_loader, "prefetch_files", mock.Mock(side_effect=AssertionError("must not prefetch"))
    )
    native = native_loader.load_weights(str(checkpoint_dir), mapping=Mapping())
    prefetch_loader = HfWeightLoader()
    prefetch_files = mock.Mock(wraps=prefetch_loader.prefetch_files)
    monkeypatch.setattr(prefetch_loader, "prefetch_files", prefetch_files)
    prefetched = prefetch_loader.load_weights(str(checkpoint_dir), mapping=Mapping())
    striped_loader = _rank_striped_loader()
    with striped_loader.open_weight_session(str(checkpoint_dir), mapping=Mapping()) as striped:
        pass

    assert native_loader.last_checkpoint_io_status.effective == "native"
    prefetch_files.assert_called_once()
    assert prefetch_loader.last_checkpoint_io_status.effective == "prefetch"
    assert striped_loader.last_checkpoint_io_status.effective == "read_ahead"
    assert set(native) == set(prefetched) == set(striped) == set(expected)
    for name, expected_tensor in expected.items():
        assert torch.equal(native[name], expected_tensor)
        assert torch.equal(prefetched[name], expected_tensor)
        assert torch.equal(striped[name], expected_tensor)

    # The lazy loader's pread slices (whole, rows, a column shard); only partial row reads drop pages.
    advised = []
    monkeypatch.setattr(
        os, "posix_fadvise", lambda fd, offset, length, advice: advised.append(length)
    )
    lazy = native_loader._load_lazy_safetensors(str(checkpoint_dir))
    for name, tensor in expected.items():
        rows = slice(1, None) if tensor.dim() else ...
        assert torch.equal(lazy[name][...], tensor) and torch.equal(lazy[name][rows], tensor[rows])
    embed = expected["model.embed_tokens.weight"]
    assert torch.equal(lazy["model.embed_tokens.weight"][:, 1:3], embed[:, 1:3])
    assert advised == [t[1:].nbytes for t in expected.values() if t.dim() and len(t) > 1]

    # Lazily loaded families are read ahead too, and their pages are kept while the session runs.
    (checkpoint_dir / "config.json").write_text(json.dumps({"model_type": "kimi_linear"}))
    shard = [str(checkpoint_dir / "model.safetensors")]
    with _rank_striped_loader().open_weight_session(str(checkpoint_dir), mapping=Mapping()) as lazy:
        assert torch.equal(lazy["model.norm.weight"][...], expected["model.norm.weight"])
        assert mmap_utils.release_file_page_cache(shard) == 0
        # A second session on the same directory closes first. The first session keeps the pages.
        with _rank_striped_loader().open_weight_session(str(checkpoint_dir), mapping=Mapping()):
            assert mmap_utils.release_file_page_cache(shard) == 0
        assert mmap_utils.release_file_page_cache(shard) == 0
    assert mmap_utils.release_file_page_cache(shard) > 0

    # The other ranks of a node read the prefetched pages too, so a prefetch keeps them until the
    # model has copied the weights: in the session where auto selects prefetch, and around the copy
    # after a load without a session. A load that did not prefetch keeps nothing.
    monkeypatch.setattr(weight_loader_module, "is_nfs_file", lambda path: True)
    auto_loader = HfWeightLoader(
        checkpoint_io_policy="read_ahead", requested_checkpoint_io_policy="auto"
    )
    with auto_loader.open_weight_session(str(checkpoint_dir), mapping=Mapping()) as lazy:
        assert auto_loader.last_checkpoint_io_status.effective == "prefetch"
        assert torch.equal(lazy["model.norm.weight"][...], expected["model.norm.weight"])
        assert mmap_utils.release_file_page_cache(shard) == 0
    assert mmap_utils.release_file_page_cache(shard) > 0
    prefetch_loader.load_weights(str(checkpoint_dir), mapping=Mapping())
    assert prefetch_loader.last_checkpoint_io_status.effective == "prefetch"
    with prefetch_loader.keep_prefetched_page_cache(str(checkpoint_dir)):
        assert mmap_utils.release_file_page_cache(shard) == 0
    with native_loader.keep_prefetched_page_cache(str(checkpoint_dir)):
        assert mmap_utils.release_file_page_cache(shard) > 0
    assert mmap_utils.release_file_page_cache(shard) > 0


def test_loader_passes_full_checkpoint_bytes_to_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint_dir, _ = _write_checkpoint(tmp_path)
    checkpoint_bytes = sum(path.stat().st_size for path in checkpoint_dir.glob("*.safetensors"))
    monkeypatch.setattr(read_ahead, "_CHUNK_SIZE", 8)
    monkeypatch.setattr(
        weight_loader_module,
        "build_local_plan",
        lambda files, rank, size: read_ahead.build_local_plan(files, 0, 2),
    )
    session_factory = mock.Mock(wraps=read_ahead.RankStripedReadAheadSession)
    monkeypatch.setattr(weight_loader_module, "RankStripedReadAheadSession", session_factory)

    with _rank_striped_loader().open_weight_session(str(checkpoint_dir), mapping=Mapping()):
        pass

    session_factory.assert_called_once()
    plan = session_factory.call_args.args[2]
    assert plan.assigned_bytes < checkpoint_bytes
    assert session_factory.call_args.kwargs["checkpoint_bytes"] == checkpoint_bytes


@pytest.mark.parametrize(
    "checkpoint_fits,requested_policy",
    [(True, "read_ahead"), (False, "read_ahead"), (False, "auto")],
)
def test_read_ahead_reads_only_the_node_ranks_stages_and_experts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, checkpoint_fits: bool, requested_policy: str
) -> None:
    # PP2 x EP2: this node holds rank 0 (layers 0-1, experts 0-1) and rank 3 (layers 2-3, experts 2-3).
    # Shard names sort layer 2 before layer 0.
    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    for shard, layers in {"model-1": [2, 3], "model-2": [0, 1]}.items():
        tensors = {"model.embed_tokens.weight": torch.ones(64)} if 0 in layers else {}
        for layer in layers:
            tensors[f"model.layers.{layer}.input_layernorm.weight"] = torch.ones(64)
            for expert in range(4):
                tensors[f"model.layers.{layer}.mlp.experts.{expert}.down_proj.weight"] = torch.ones(
                    64
                )
        save_file(tensors, str(checkpoint_dir / f"{shard}.safetensors"))
    whole, node = [], []  # every byte, and the bytes ranks 0 and 3 load, in layer order
    for shard in ["model-2", "model-1"]:
        path = str(checkpoint_dir / f"{shard}.safetensors")
        file_size, header_bytes, header = weight_loader_module._read_safetensors_header(path)
        whole += [(path, offset) for offset in range(file_size)]
        offsets = []
        for name, info in header.items():
            parts = name.split(".")
            if name != "__metadata__" and (
                "experts" not in parts or (parts[2] < "2") == (parts[5] < "2")
            ):
                offsets += range(*(8 + header_bytes + offset for offset in info["data_offsets"]))
        node += [(path, offset) for offset in sorted(offsets)]

    config = SimpleNamespace(num_hidden_layers=4)
    model = SimpleNamespace(
        model_config=SimpleNamespace(pretrained_config=config, moe_load_balancer=None)
    )

    def mapping(rank: int) -> Mapping:
        return Mapping(world_size=4, rank=rank, tp_size=2, pp_size=2, moe_ep_size=2)

    peer = weight_loader_module._rank_read_set(mapping(3), model)
    node_communicator = mock.Mock()
    node_communicator.Get_rank.return_value = 0
    node_communicator.Get_size.return_value = 2
    node_communicator.allgather.side_effect = lambda value: [value, (*value[:2], peer)]
    active_communicator = mock.Mock()
    active_communicator.Get_size.return_value = 4
    active_communicator.allgather.side_effect = lambda value: [value] * 4
    active_communicator.Split_type.return_value = node_communicator
    monkeypatch.setattr(weight_loader_module, "ENABLE_MULTI_DEVICE", True)
    monkeypatch.setattr(weight_loader_module, "mpi_disabled", lambda: False)
    monkeypatch.setattr(weight_loader_module, "mpi_comm", lambda: active_communicator)
    # Whole files when the checkpoint fits, else only the node's share; either way in layer order.
    read_offsets = whole if checkpoint_fits else node
    available = len(read_offsets) + read_ahead._HOST_MEMORY_HEADROOM_BYTES
    monkeypatch.setattr(weight_loader_module, "effective_available_host_memory", lambda: available)
    plan_factory = mock.Mock(wraps=read_ahead.build_local_plan)
    monkeypatch.setattr(weight_loader_module, "build_local_plan", plan_factory)
    # On NFS, auto selects prefetch only when the whole checkpoint fits; a node
    # whose share fits keeps read-ahead.
    monkeypatch.setattr(weight_loader_module, "is_nfs_file", lambda path: True)

    loader = HfWeightLoader(
        checkpoint_io_policy="read_ahead", requested_checkpoint_io_policy=requested_policy
    )
    monkeypatch.setattr(
        loader, "_load_weights_native", mock.Mock(side_effect=AssertionError("must not fall back"))
    )
    with loader.open_weight_session(str(checkpoint_dir), mapping=mapping(0), model=model):
        pass

    assert loader.last_checkpoint_io_status.selected == "read_ahead"
    assert loader.last_checkpoint_io_status.activated
    plan = plan_factory.call_args.args[0]
    assert [(p, o) for p, start, n in plan for o in range(start, start + n)] == read_offsets


def _run_real_mpi_scenarios(checkpoint_dir: str, bin_checkpoint_dir: str) -> dict:
    from tensorrt_llm._torch.models.checkpoints.hf import rank_striped_read_ahead, weight_loader
    from tensorrt_llm._utils import mpi_comm, set_thread_local_mpi_comm

    communicator = mpi_comm()
    rank = communicator.Get_rank()
    world_size = communicator.Get_size()
    mapping = Mapping(world_size=world_size, rank=rank, tp_size=world_size)
    weight_loader.effective_available_host_memory = lambda: 1 << 40
    rank_striped_read_ahead._CHUNK_SIZE = 8

    success_loader = _rank_striped_loader()
    with success_loader.open_weight_session(checkpoint_dir, mapping=mapping) as success_weights:
        pass
    success = success_loader.last_checkpoint_io_status.effective
    communicator.Barrier()

    fallback_failure_loader = _rank_striped_loader()
    if rank == world_size - 1:
        original_native_load = fallback_failure_loader._load_weights_native

        def fail_after_native_load(*args, **kwargs):
            original_native_load(*args, **kwargs)
            raise RuntimeError("rank-local native fallback failure")

        fallback_failure_loader._load_weights_native = fail_after_native_load
    fallback_failure_error = None
    try:
        with fallback_failure_loader.open_weight_session(
            checkpoint_dir, mapping=Mapping(world_size=1, rank=0, tp_size=1)
        ):
            pass
    except BaseException as error:
        fallback_failure_error = str(error)
    communicator.Barrier()

    subgroup = communicator.Split(color=rank, key=0)
    set_thread_local_mpi_comm(subgroup)
    subgroup_effective = None
    subgroup_weights = None
    subgroup_error = None
    try:
        subgroup_loader = _rank_striped_loader(partial_model_loading=rank == 0)
        with subgroup_loader.open_weight_session(
            checkpoint_dir, mapping=Mapping(world_size=1, rank=0, tp_size=1)
        ) as subgroup_weights:
            pass
        subgroup_effective = subgroup_loader.last_checkpoint_io_status.effective
    except BaseException as error:
        subgroup_error = f"{type(error).__name__}: {error}"
    finally:
        set_thread_local_mpi_comm(None)
        subgroup.Free()
    subgroup_errors = communicator.allgather(subgroup_error)
    if any(error is not None for error in subgroup_errors):
        raise RuntimeError(f"Subgroup fallback scenario failed: {subgroup_errors}")

    body_loader = _rank_striped_loader()
    body_error = None
    try:
        with body_loader.open_weight_session(checkpoint_dir, mapping=mapping) as weights:
            assert weights
            if rank == world_size - 1:
                raise RuntimeError("rank-local body failure")
    except RuntimeError as error:
        body_error = str(error)
    communicator.Barrier()

    original_read_extent = rank_striped_read_ahead.RankStripedReadAheadSession._read_extent
    original_run = rank_striped_read_ahead.RankStripedReadAheadSession._run
    read_error_recorded = threading.Event()
    if rank == world_size - 1:

        def fail_read(_session, _extent):
            raise OSError("rank-local read failure")

        def run_and_record_error(session):
            original_run(session)
            if session._read_error is not None:
                read_error_recorded.set()

        rank_striped_read_ahead.RankStripedReadAheadSession._read_extent = fail_read
        rank_striped_read_ahead.RankStripedReadAheadSession._run = run_and_record_error
    read_loader = _rank_striped_loader()
    try:
        with read_loader.open_weight_session(checkpoint_dir, mapping=mapping) as read_weights:
            local_error_recorded = rank != world_size - 1 or read_error_recorded.wait(timeout=5)
            error_recorded = communicator.allgather(local_error_recorded)
            if not all(error_recorded):
                raise RuntimeError("Timed out waiting for the injected read failure.")
        read_status = read_loader.last_checkpoint_io_status
    finally:
        rank_striped_read_ahead.RankStripedReadAheadSession._read_extent = original_read_extent
        rank_striped_read_ahead.RankStripedReadAheadSession._run = original_run
    communicator.Barrier()

    # Only one of the two files holds the prefix; a rank that cannot read headers reads both.
    original_read_header = weight_loader._read_safetensors_header
    if rank == world_size - 1:

        def fail_header(_path):
            raise ValueError("rank-local header failure")

        weight_loader._read_safetensors_header = fail_header
    header_loader = _rank_striped_loader()
    try:
        with header_loader.open_weight_session(
            checkpoint_dir, mapping=mapping, key_prefixes=("model.norm.",)
        ) as header_weights:
            pass
        header_status = header_loader.last_checkpoint_io_status
    finally:
        weight_loader._read_safetensors_header = original_read_header
    communicator.Barrier()

    # auto on NFS: prefetch only when each rank prefers it ("dissent": the last
    # rank is not on NFS), and a rank-local error in the prefetch must not stop
    # the other rank in a collective of the prefetch ("size_error", "read_error",
    # "thread_error"). A rank-local error before the prefetch ("config_error"),
    # after it ("map_error") or in the copy ("body_error") stops the load on
    # every rank. The prefetch reads the files that the ranks agreed on, also
    # when the listing of a rank changes after the agreement ("listing").
    original_is_nfs_file = weight_loader.is_nfs_file
    original_backing_file = weight_loader.HfWeightLoader.__dict__["_backing_file"]
    original_model_type = weight_loader.HfWeightLoader.__dict__["_checkpoint_model_type"]
    original_prefetch_one_file = weight_loader.HfWeightLoader._prefetch_one_file
    original_map_files = weight_loader.HfWeightLoader._map_safetensors_files
    original_fallback = weight_loader.HfWeightLoader._fallback_from_read_ahead
    original_glob = weight_loader.glob.glob
    last_rank = rank == world_size - 1
    nfs_results = {}
    try:
        for scenario in (
            "prefetch",
            "dissent",
            "size_error",
            "read_error",
            "map_error",
            "listing",
            "config_error",
            "thread_error",
            "body_error",
        ):
            on_nfs = not (scenario == "dissent" and last_rank)
            weight_loader.is_nfs_file = lambda _path, on_nfs=on_nfs: on_nfs
            if scenario == "size_error" and last_rank:
                failures = [OSError("rank-local stat failure")]

                def fail_stat(path, failures=failures):
                    if failures:
                        raise failures.pop()
                    return original_backing_file.__func__(path)

                weight_loader.HfWeightLoader._backing_file = staticmethod(fail_stat)
            if scenario == "read_error" and last_rank:

                def fail_prefetch(_loader, _file_name, _report_progress=None):
                    raise OSError("rank-local prefetch failure")

                weight_loader.HfWeightLoader._prefetch_one_file = fail_prefetch
            if scenario == "map_error" and last_rank:

                def fail_map(_loader, _weight_files):
                    raise OSError("rank-local map failure")

                weight_loader.HfWeightLoader._map_safetensors_files = fail_map
            if scenario == "listing" and last_rank:

                def fallback_without_listing(*args, **kwargs):
                    def glob_without_safetensors(pattern, *glob_args, **glob_kwargs):
                        if pattern.endswith("*.safetensors"):
                            return []
                        return original_glob(pattern, *glob_args, **glob_kwargs)

                    weight_loader.glob.glob = glob_without_safetensors
                    try:
                        return original_fallback(*args, **kwargs)
                    finally:
                        weight_loader.glob.glob = original_glob

                weight_loader.HfWeightLoader._fallback_from_read_ahead = fallback_without_listing
            if scenario == "config_error" and last_rank:

                def fail_config(_checkpoint_dir):
                    raise OSError("rank-local config failure")

                weight_loader.HfWeightLoader._checkpoint_model_type = staticmethod(fail_config)
            if scenario == "thread_error" and last_rank:

                def fail_thread(_loader, _file_name, _report_progress=None):
                    raise RuntimeError("rank-local thread failure")

                weight_loader.HfWeightLoader._prefetch_one_file = fail_thread
            nfs_loader = HfWeightLoader(
                checkpoint_io_policy="read_ahead", requested_checkpoint_io_policy="auto"
            )
            nfs_sum, nfs_error = None, None
            try:
                with nfs_loader.open_weight_session(checkpoint_dir, mapping=mapping) as nfs_weights:
                    nfs_sum = float(nfs_weights["model.norm.weight"].sum())
                    if scenario == "body_error" and last_rank:
                        raise RuntimeError("rank-local body failure")
            except RuntimeError as error:
                if scenario not in ("config_error", "map_error", "body_error"):
                    raise
                nfs_error = str(error)
            finally:
                weight_loader.HfWeightLoader._backing_file = original_backing_file
                weight_loader.HfWeightLoader._checkpoint_model_type = original_model_type
                weight_loader.HfWeightLoader._prefetch_one_file = original_prefetch_one_file
                weight_loader.HfWeightLoader._map_safetensors_files = original_map_files
                weight_loader.HfWeightLoader._fallback_from_read_ahead = original_fallback
            nfs_status = nfs_loader.last_checkpoint_io_status
            nfs_results[scenario] = {
                "selected": str(nfs_status.selected),
                "effective": str(nfs_status.effective),
                "reason": nfs_status.fallback_reason,
                "sum": nfs_sum,
                "error": nfs_error,
            }
            communicator.Barrier()
    finally:
        weight_loader.is_nfs_file = original_is_nfs_file

    # A checkpoint of bin files falls back with prefetch allowed, and its load
    # runs no node collective: a rank-local error stops the load on every rank.
    bin_loader = _rank_striped_loader()
    if last_rank:

        def fail_bin(_file):
            raise OSError("rank-local bin failure")

        bin_loader._load_bin_or_path_file = fail_bin
    bin_error = None
    try:
        with bin_loader.open_weight_session(bin_checkpoint_dir, mapping=mapping):
            pass
    except RuntimeError as error:
        bin_error = str(error)
    communicator.Barrier()

    return {
        "bin_error": bin_error,
        "nfs": nfs_results,
        "rank": rank,
        "success": success,
        "sum": float(success_weights["model.norm.weight"].sum()),
        "fallback_failure_error": fallback_failure_error,
        "subgroup_effective": subgroup_effective,
        "subgroup_sum": float(subgroup_weights["model.norm.weight"].sum()),
        "body_error": body_error,
        "read_effective": read_status.effective,
        "read_reason": read_status.fallback_reason,
        "read_sum": float(read_weights["model.norm.weight"].sum()),
        "header_effective": header_status.effective,
        "header_reason": header_status.fallback_reason,
        "header_sum": float(header_weights["model.norm.weight"].sum()),
        "header_read_both_files": "lm_head.weight" in header_weights,
    }


@pytest.mark.skipif(
    not weight_loader_module.ENABLE_MULTI_DEVICE or weight_loader_module.mpi_disabled(),
    reason="requires an MPI-enabled TensorRT-LLM build",
)
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
# A rank that waits in a collective for a failed peer hangs: fail the test instead.
@pytest.mark.timeout(300)
def test_real_mpi_success_and_rank_local_failures(tmp_path, mpi_pool_executor):
    checkpoint_dir, expected = _write_checkpoint(tmp_path)
    save_file(
        {"lm_head.weight": torch.ones(6, 4)}, str(checkpoint_dir / "model-lm-head.safetensors")
    )
    bin_checkpoint_dir = tmp_path / "bin_checkpoint"
    bin_checkpoint_dir.mkdir()
    torch.save(
        {"model.norm.weight": expected["model.norm.weight"]},
        str(bin_checkpoint_dir / "pytorch_model.bin"),
    )
    results = list(
        mpi_pool_executor.map(
            _run_real_mpi_scenarios,
            [str(checkpoint_dir)] * mpi_pool_executor.num_workers,
            [str(bin_checkpoint_dir)] * mpi_pool_executor.num_workers,
        )
    )

    expected_sum = float(expected["model.norm.weight"].sum())
    assert {result["rank"] for result in results} == {0, 1}
    assert all(result["success"] == "read_ahead" for result in results)
    assert all(result["sum"] == expected_sum for result in results)
    assert all(
        "rank-local native fallback failure" in result["fallback_failure_error"]
        for result in results
    )
    # The partial rank falls back to prefetch; the other rank reads ahead.
    assert {result["subgroup_effective"] for result in results} == {
        "prefetch",
        "read_ahead",
    }
    assert all(result["subgroup_sum"] == expected_sum for result in results)
    assert all(result["body_error"] is not None for result in results)
    assert all(result["read_effective"] == "native" for result in results)
    assert all("rank-local read failure" in result["read_reason"] for result in results)
    assert all(result["read_sum"] == expected_sum for result in results)
    # The ranks selected different files, so no rank prefetches.
    assert all(result["header_effective"] == "native" for result in results)
    assert all("rank-local header failure" in result["header_reason"] for result in results)
    assert all(
        "local ranks selected different checkpoint files" in result["header_reason"]
        for result in results
    )
    assert all(result["header_sum"] == expected_sum for result in results)
    assert {result["rank"]: result["header_read_both_files"] for result in results} == {
        0: False,
        1: True,
    }
    nfs_reason = weight_loader_module._AUTO_NFS_PREFETCH_REASON
    for result in results:
        nfs = result["nfs"]
        loaded = [
            outcome
            for scenario, outcome in nfs.items()
            if scenario not in ("config_error", "map_error", "body_error")
        ]
        assert all(
            outcome["sum"] == expected_sum and outcome["error"] is None for outcome in loaded
        )
        # Each rank prefers prefetch, and each rank reads its share.
        assert nfs["prefetch"] == {
            "selected": "prefetch",
            "effective": "prefetch",
            "reason": nfs_reason,
            "sum": expected_sum,
            "error": None,
        }
        # A rank-local error after the prefetch stops the load on both ranks.
        map_error = (
            "Rank 1 failed during rank-striped fallback load: OSError: rank-local map failure"
        )
        assert (nfs["map_error"]["effective"], nfs["map_error"]["sum"]) == ("none", None)
        assert nfs["map_error"]["error"] == map_error
        # A rank-local error before the prefetch joins both of its collectives.
        # Then the load stops on both ranks.
        config_error = (
            "Rank 0 failed during rank-striped fallback load: RuntimeError: Local rank 1 "
            "failed to prepare the checkpoint prefetch: OSError: rank-local config failure"
        )
        assert (nfs["config_error"]["effective"], nfs["config_error"]["sum"]) == ("none", None)
        assert nfs["config_error"]["error"] == config_error
        # A rank-local error in the copy stops the load on both ranks. The
        # failing rank keeps its own error.
        body_error = "rank-local body failure"
        if result["rank"] == 0:
            body_error = f"Rank 1 failed during model materialization: RuntimeError: {body_error}"
        assert (nfs["body_error"]["sum"], nfs["body_error"]["error"]) == (expected_sum, body_error)
        # A listing that changes after the agreement does not change the files.
        assert nfs["listing"] == nfs["prefetch"]
        # A rank-local error in a load of bin files stops the load on both ranks.
        assert result["bin_error"] == (
            "Rank 1 failed during rank-striped fallback load: OSError: rank-local bin failure"
        )
        # One rank that is not on NFS keeps every rank on read-ahead.
        assert (nfs["dissent"]["selected"], nfs["dissent"]["effective"]) == (
            "read_ahead",
            "read_ahead",
        )
        # A rank-local error stops only the prefetch, and both ranks report it.
        for scenario, error in (
            ("size_error", "cannot read the size of the checkpoint files (OSError)"),
            ("read_error", "reading the checkpoint files failed (OSError)"),
            ("thread_error", "reading the checkpoint files failed (RuntimeError)"),
        ):
            outcome = nfs[scenario]
            assert (outcome["selected"], outcome["effective"]) == ("prefetch", "native")
            cause = error if result["rank"] == 1 else f"local rank 1: {error}"
            assert outcome["reason"] == f"{nfs_reason}; {cause}"
