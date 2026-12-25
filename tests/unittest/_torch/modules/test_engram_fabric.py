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
"""Host Engram handle exchange and read-only GPU mappings."""

import gc
import json
import os
import socket
import stat
import threading
import uuid
from collections.abc import Callable
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import pytest
import torch
from cuda.bindings import driver as cuda
from utils.util import skip_single_gpu

from tensorrt_llm._torch.modules.engram import _fabric, _host_memory, _node_share
from tensorrt_llm._torch.modules.engram import engram as module
from tensorrt_llm.llmapi.llm_args import EngramFabricConfig, EngramRuntimeConfig


@pytest.mark.cpu_only
@pytest.mark.parametrize("without_path", [False, True])
def test_handle_exchange(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, without_path: bool
) -> None:
    if without_path:
        monkeypatch.delattr(os, "O_PATH", raising=False)
    shard = _fabric.FabricShard(str(tmp_path), "checkpoint", 0, 0, 100, 1)
    host = Mock(size=4096, granularity=4096)
    host.export_fabric.return_value = bytes(range(64))
    with pytest.raises(TimeoutError):
        next(shard.candidates(4095, 0))
    shard.publish(host, 0)
    (path,) = tmp_path.iterdir()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert next(shard.candidates(4095, 0)) == (bytes(range(64)), 4096, 4096)
    assert not list(shard.candidates(4097, 0))
    original = path.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", Mock(side_effect=OSError("disk error")))
        with pytest.raises(OSError):
            shard.publish(host, 0)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == original
    path.write_bytes(original[:-1])
    assert not list(shard.candidates(4095, 0))
    path.write_bytes(bytes(32) + original[32:])
    assert not list(shard.candidates(4095, 0))
    path.write_bytes(original)
    replacement = Mock(size=4096, granularity=4096)
    replacement.export_fabric.return_value = bytes(64)
    shard.publish(replacement, 0)
    assert {entry[0] for entry in shard.candidates(4095, 0)} == {bytes(64), bytes(range(64))}
    del host
    gc.collect()
    assert next(shard.candidates(4095, 0))[0] == bytes(64)
    del replacement
    gc.collect()
    assert not list(tmp_path.iterdir())


@pytest.mark.cpu_only
def test_fork_preserves_publisher(tmp_path: Path) -> None:
    shard = _fabric.FabricShard(str(tmp_path), "checkpoint", 0, 0, 100, 1)
    host = Mock(size=4096, granularity=4096)
    host.export_fabric.return_value = bytes(64)
    shard.publish(host, 0)
    pid = os.fork()
    if pid == 0:
        try:
            del host
            gc.collect()
        except BaseException:
            os._exit(1)
        os._exit(0)
    assert os.waitpid(pid, 0)[1] == 0
    assert next(shard.candidates(4095, 0))[0] == bytes(64)
    del host
    gc.collect()
    assert not list(tmp_path.iterdir())


@pytest.mark.cpu_only
def test_damaged_replica(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shard = _fabric.FabricShard(str(tmp_path), "checkpoint", 0, 0, 100, 1)
    host = Mock(size=4096, granularity=4096)
    host.export_fabric.return_value = bytes(64)
    shard.publish(host, 1)
    assert next(shard.candidates(4095, 0))[0] == bytes(64)
    assert shard.node_share_name("model", 0) != shard.node_share_name("model", 1)
    shard.publish(host, 0)
    read = shard._read
    attempted = []

    def damaged_first(fd: int, name: str, key: bytes, nbytes: int) -> tuple[bytes, int, int]:
        attempted.append(name)
        if len(attempted) == 1:
            raise ValueError("truncated record")
        return read(fd, name, key, nbytes)

    monkeypatch.setattr(_fabric.FabricShard, "_read", staticmethod(damaged_first))
    assert next(shard.candidates(4095, 0)) == (bytes(64), 4096, 4096)
    assert len(set(attempted)) == 2
    del host
    gc.collect()
    assert not list(tmp_path.iterdir())


@pytest.mark.cpu_only
def test_refuse_unsafe_handles(tmp_path: Path) -> None:
    host = Mock(size=4096, granularity=4096)
    host.export_fabric.return_value = bytes(64)
    folder = tmp_path / "private"
    folder.mkdir(mode=0o700)
    link = tmp_path / "link"
    link.symlink_to(tmp_path)
    shard = _fabric.FabricShard(str(folder), "checkpoint", 0, 0, 100, 1)
    shard.publish(host, 0)
    (path,) = folder.iterdir()
    path.chmod(0o644)
    assert not list(shard.candidates(1, 0))
    path.chmod(0o600)
    outside = tmp_path / "outside"
    path.rename(outside)
    path.symlink_to(outside)
    assert not list(shard.candidates(1, 0))
    unsafe = _fabric.FabricShard(str(link / "private"), "checkpoint", 0, 0, 100, 1)
    with pytest.raises(OSError):
        unsafe.publish(host, 0)
    with pytest.raises(NotADirectoryError):
        next(unsafe.candidates(1, 0))
    assert path.is_symlink()
    path.unlink()
    os.mkfifo(path, 0o600)
    assert not list(shard.candidates(1, 0))
    folder.chmod(0o755)
    with pytest.raises(PermissionError):
        shard.publish(host, 0)


@pytest.mark.cpu_only
@pytest.mark.skipif(not hasattr(os, "O_PATH"), reason="Search-only ancestors require O_PATH")
def test_search_only_parent(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    folder = parent / "private"
    folder.mkdir(parents=True, mode=0o700)
    parent.chmod(0o311)
    try:
        with _fabric._open_directory(str(folder)) as fd:
            assert os.listdir(fd) == []
    finally:
        parent.chmod(0o700)


@pytest.mark.cpu_only
def test_staged_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.models import modeling_deepseekv41 as model

    monkeypatch.setattr(module, "prefer_pinned", lambda: True)
    monkeypatch.delenv("TRTLLM_ENGRAM_DISABLE_NODE_SHARE", raising=False)
    blob = tmp_path / "blob"
    blob.write_bytes(b"table")
    keys = []
    for staging in ("hub", "local:copy"):
        root = tmp_path / staging
        root.mkdir()
        name = "model-01.safetensors"
        index = {"weight_map": {"layers.1.engram.embed.weight": name}}
        (root / "model.safetensors.index.json").write_text(json.dumps(index))
        if staging == "hub":
            (root / name).symlink_to(blob)
        else:
            (root / name).write_bytes(blob.read_bytes())
        keys.append(model._engram_table_share_key(str(root), 1))
    assert all(keys) and keys[0] != keys[1]

    def shard(
        role: str, tp: int, rank: int, key: str | None, heads: int = 4
    ) -> _fabric.FabricShard | None:
        config = EngramFabricConfig.model_validate(
            dict(
                directory=str(tmp_path),
                role=role,
                num_export_shards=2 if role == "gen_export" else None,
            )
        )
        return module.ShardedFp8MultiHeadEmbedding(
            [131] * heads, 128, tp_size=tp, tp_rank=rank, share_key=key, fabric_config=config
        )._fabric

    owner = shard("gen_export", 4, 2, keys[0])
    assert owner is not None and owner == shard("ctx_import", 2, 1, keys[1])
    assert owner != shard("ctx_import", 2, 0, keys[1])
    with pytest.raises(ValueError, match="complete heads"):
        shard("gen_export", 4, 0, keys[0], 5)
    with pytest.raises(ValueError, match="num_export_shards"):
        shard("gen_export", 3, 0, keys[0], 6)
    ctx = shard("ctx_import", 4, 3, keys[1])
    assert ctx is not None and (ctx.start, ctx.end) == (393, 524)
    assert shard("ctx_import", 2, 0, "invalid") is None


@pytest.mark.cpu_only
def test_fabric_model_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.models import modeling_deepseekv41 as model
    from tensorrt_llm._torch.pyexecutor.model_loader import _reject_unsupported_model_llm_args
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

    runtime = EngramRuntimeConfig.model_validate(
        {
            "fabric_sharing": {
                "directory": str(tmp_path),
                "role": "gen_export",
                "num_export_shards": 2,
            }
        }
    )
    args = TorchLlmArgs.model_construct(engram_config=EngramRuntimeConfig())
    _reject_unsupported_model_llm_args(args, object)
    args.engram_config = runtime
    with pytest.raises(ValueError, match="engram_config"):
        _reject_unsupported_model_llm_args(args, object)
    _reject_unsupported_model_llm_args(args, model.DeepseekV41ForCausalLM)
    cfg = SimpleNamespace(
        pretrained_config=SimpleNamespace(name_or_path=""),
        extra_attrs={"engram_config": runtime},
        allreduce_strategy=None,
    )
    decoder = SimpleNamespace(model_config=cfg, mapping=None)
    make = model.DeepseekV41DecoderLayer._make_engram
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    with pytest.raises(ValueError, match="server_role"):
        make(decoder, 1, None, None, None)
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
    with patch.object(model, "DeepseekV41Engram") as constructor:
        make(decoder, 1, None, None, None)
    fabric = constructor.call_args.kwargs["fabric_config"]
    assert fabric is runtime.fabric_sharing
    monkeypatch.setattr(module, "prefer_pinned", lambda: True)
    monkeypatch.delenv("TRTLLM_ENGRAM_DISABLE_NODE_SHARE", raising=False)
    monkeypatch.setattr(model, "mpi_disabled", lambda: False)
    group = SimpleNamespace(
        enable_attention_dp=True,
        tp_size=16,
        tp_rank=10,
        mapping=SimpleNamespace(gpus_per_node=4),
        config=SimpleNamespace(dtype=torch.bfloat16),
        fp8_block_size=32,
        table_share_key="model:1:2:3:4:layer1",
        table_mxfp4=True,
        fabric_config=fabric,
    )
    table = model.DeepseekV41Engram._make_multi_head_embedding(group, [131] * 24, 128)
    assert table._fabric_config is fabric and table._replica == 1
    assert table._fabric is not None and table.tp_size == 8 and table.tp_rank == 2
    group.mapping.gpus_per_node = 2
    with pytest.raises(ValueError, match="gpus_per_node"):
        model.DeepseekV41Engram._make_multi_head_embedding(group, [131] * 24, 128)
    group.mapping.gpus_per_node = 4
    group.fabric_config = EngramFabricConfig(directory=str(tmp_path), role="ctx_import")
    ctx = model.DeepseekV41Engram._make_multi_head_embedding(group, [131] * 24, 128)
    assert ctx._fabric is not None and ctx._fabric.rank == 2 and ctx._fabric.end == 9 * 131


@pytest.mark.cpu_only
def test_disagg_fabric_roles(tmp_path: Path) -> None:
    from tensorrt_llm.llmapi.disagg_utils import extract_disagg_cfg

    shared = {"fabric_sharing": {"directory": str(tmp_path)}}
    cfg = extract_disagg_cfg(
        engram_config=shared,
        context_servers={"tensor_parallel_size": 4},
        generation_servers={"tensor_parallel_size": 8},
    )
    ctx, gen = [
        worker.other_args["engram_config"]["fabric_sharing"] for worker in cfg.server_configs
    ]
    assert ctx["role"] == "ctx_import" and "num_export_shards" not in ctx
    assert gen["role"] == "gen_export" and gen["num_export_shards"] == 4
    assert "role" not in shared["fabric_sharing"]
    with pytest.raises(ValueError, match="role"):
        EngramFabricConfig(directory=str(tmp_path)).for_server(None)
    with pytest.raises(ValueError, match="num_export_shards"):
        extract_disagg_cfg(
            context_servers={"tensor_parallel_size": 4, "engram_config": shared},
            generation_servers={
                "tensor_parallel_size": 8,
                "engram_config": {
                    "fabric_sharing": {"directory": str(tmp_path), "num_export_shards": 2}
                },
            },
        )


@pytest.mark.cpu_only
def test_one_sided_disagg_fabric(tmp_path: Path) -> None:
    from tensorrt_llm.llmapi.disagg_utils import extract_disagg_cfg

    shared = {"fabric_sharing": {"directory": str(tmp_path)}}
    ctx_only = extract_disagg_cfg(
        engram_config=shared,
        context_servers={"tensor_parallel_size": 2},
        generation_servers={"num_instances": 0},
    )
    (ctx,) = ctx_only.server_configs
    fabric = ctx.other_args["engram_config"]["fabric_sharing"]
    assert fabric["role"] == "ctx_import" and "num_export_shards" not in fabric

    with pytest.raises(ValueError, match="num_export_shards"):
        extract_disagg_cfg(
            engram_config=shared,
            context_servers={"num_instances": 0},
            generation_servers={"tensor_parallel_size": 4},
        )

    gen_only = extract_disagg_cfg(
        engram_config={"fabric_sharing": {"directory": str(tmp_path), "num_export_shards": 2}},
        context_servers={"num_instances": 0},
        generation_servers={"tensor_parallel_size": 4},
    )
    (gen,) = gen_only.server_configs
    fabric = gen.other_args["engram_config"]["fabric_sharing"]
    assert fabric["role"] == "gen_export" and fabric["num_export_shards"] == 2


@pytest.mark.cpu_only
def test_replica_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shard = _fabric.FabricShard(str(tmp_path), "checkpoint", 0, 0, 100, 1)
    clock = Mock()
    clock.monotonic.return_value = 0.0

    def advance(seconds: float) -> None:
        clock.monotonic.return_value += seconds

    clock.sleep.side_effect = advance
    monkeypatch.setattr(_fabric, "time", clock)
    with patch.object(_fabric, "_open_directory", wraps=_fabric._open_directory) as opener:
        with pytest.raises(TimeoutError):
            next(shard.candidates(4096, 0.1))
        assert opener.call_args_list.count(call(str(tmp_path))) == 2
    clock.sleep.assert_called_once_with(0.1)


@pytest.mark.cpu_only
def test_restarted_publisher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shard = _fabric.FabricShard(str(tmp_path), "checkpoint", 0, 0, 100, 1)
    host = Mock(size=4096, granularity=4096)
    host.export_fabric.side_effect = [bytes(64), bytes(range(64))]
    shard.publish(host, 0)
    clock = Mock()
    clock.monotonic.return_value = 0.0

    def restart(seconds: float) -> None:
        clock.monotonic.return_value += seconds
        shard.publish(host, 0)

    clock.sleep.side_effect = restart
    monkeypatch.setattr(_fabric, "time", clock)
    records = shard.candidates(4096, 0.1)
    # Resume after rejecting a stale handle. The original file still exists.
    assert next(records)[0] == bytes(64)
    assert list(records) == [(bytes(range(64)), 4096, 4096)]
    clock.sleep.assert_called_once_with(0.1)


@pytest.mark.cpu_only
def test_export_group_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "prefer_pinned", lambda: True)
    monkeypatch.delenv("TRTLLM_ENGRAM_DISABLE_NODE_SHARE", raising=False)
    monkeypatch.setattr(module, "node_gpu_numa_nodes", lambda: [0, 0, 1, 1])
    monkeypatch.setattr(module, "_OFF_HOME_CLAIM_WAIT_S", 0)
    monkeypatch.setattr(module, "_off_home_waited_s", 0.0)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(module.cudart, "cudaSetDevice", lambda device: None)
    monkeypatch.setattr(module, "CUASSERT", lambda result: None)
    config = EngramFabricConfig.model_validate(
        dict(directory=str(tmp_path), role="gen_export", num_export_shards=2)
    )
    attempts = []

    def allocate(size: int, device: int, node: int, *, fabric: bool) -> None:
        attempts.append(node)
        assert node == 0 and fabric
        raise _host_memory.HostNumaOutOfMemoryError("group too large")

    monkeypatch.setattr(module, "host_numa_mem", allocate)
    with ExitStack() as cleanup:
        for rank in range(4):
            monkeypatch.setattr(module, "host_numa_node", lambda device: rank // 2)
            table = module.ShardedFp8MultiHeadEmbedding(
                [131] * 8,
                128,
                tp_size=8,
                tp_rank=rank,
                share_key=f"{tmp_path}/model:1:2:3:4:layer1",
                fabric_config=config,
            )
            cleanup.callback(table._release_shared)
            with patch.object(table, "_load_local") as local:
                table.load_weights([{}])
                local.assert_called_once_with({})
        assert attempts == [0]


@pytest.mark.cpu_only
def test_node_share_close_joins_server_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    bound = 60.0
    monkeypatch.setattr(_node_share, "_CLOSE_JOIN_TIMEOUT_S", bound)
    entered_exit = threading.Event()
    allow_exit = threading.Event()
    join_entered = threading.Event()
    join_timeouts: list[float | None] = []
    original_serve = _node_share._serve

    def delayed_serve(listener: socket.socket, served: _node_share._Served) -> None:
        try:
            original_serve(listener, served)
        finally:
            entered_exit.set()
            allow_exit.wait(timeout=bound)

    monkeypatch.setattr(_node_share, "_serve", delayed_serve)
    name = f"trtllm-test-node-share-close-{os.getpid()}-{uuid.uuid4().hex}"
    share = _node_share.NodeShare(name)
    closer: threading.Thread | None = None
    server: threading.Thread | None = None
    try:
        assert share.join(0.0) is None
        share.publish([], {"fallback": True})
        share.mark_ready()
        server = share._served.thread
        assert server is not None
        original_join = server.join

        def spy_join(timeout: float | None = None) -> None:
            join_timeouts.append(timeout)
            join_entered.set()
            original_join(timeout=timeout)

        monkeypatch.setattr(server, "join", spy_join)
        closer = threading.Thread(target=share.close)
        closer.start()
        assert entered_exit.wait(timeout=bound)
        assert join_entered.wait(timeout=bound)
        assert join_timeouts == [_node_share._CLOSE_JOIN_TIMEOUT_S]
        assert closer.is_alive()
        assert server.is_alive()
    finally:
        allow_exit.set()
        if closer is not None:
            closer.join(timeout=bound)
        share.close()
    assert closer is not None and not closer.is_alive()
    assert server is not None and not server.is_alive()


@pytest.mark.cpu_only
def test_node_share_publish_after_close_closes_fds() -> None:
    name = f"trtllm-test-node-share-closed-{os.getpid()}-{uuid.uuid4().hex}"
    share = _node_share.NodeShare(name)
    assert share.join(0.0) is None
    share.close()
    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)
    try:
        share.publish([write_fd], {"fallback": True})
        try:
            assert os.read(read_fd, 1) == b""
        except BlockingIOError:
            os.close(write_fd)
            raise
        assert share._served.thread is None
    finally:
        os.close(read_fd)


@pytest.mark.cpu_only
def test_replica_placement(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "node_gpu_numa_nodes", lambda: [0, 0, 1, 1])
    home = module._shared_table_home_node
    assert [home(0, rank, 2, group_size=2, layer=1) for rank in (0, 1)] == [0, 1]
    assert [home(0, 0, 2, group_size=4, layer=layer) for layer in (1, 14)] == [0, 1]


@pytest.mark.cpu_only
@pytest.mark.parametrize("failure", ["import", "map", "access", "sync", "unmap", None])
def test_fabric_cleanup(monkeypatch: pytest.MonkeyPatch, failure: str | None) -> None:
    events = []
    ok = cuda.CUresult.CUDA_SUCCESS
    denied = cuda.CUresult.CUDA_ERROR_NOT_PERMITTED

    def record(name: str, *result: int) -> Callable[..., tuple]:
        def call(*args: object) -> tuple:
            events.append(name)
            if name == failure == "sync":
                raise RuntimeError("outstanding device work")
            return (denied if name == failure else ok, *result)

        return call

    monkeypatch.setattr(cuda, "cuMemAddressReserve", record("reserve", 4096))
    monkeypatch.setattr(cuda, "cuMemImportFromShareableHandle", record("import", 7))
    monkeypatch.setattr(cuda, "cuMemMap", record("map"))
    monkeypatch.setattr(cuda, "cuMemSetAccess", record("access"))
    monkeypatch.setattr(cuda, "cuMemUnmap", record("unmap"))
    monkeypatch.setattr(cuda, "cuMemRelease", record("release"))
    monkeypatch.setattr(cuda, "cuMemAddressFree", record("free"))
    monkeypatch.setattr(torch.cuda, "synchronize", record("sync"))
    if failure in ("sync", "unmap"):
        if failure == "sync":
            _host_memory._release(0, 4096, 4096, 7)
            assert events == ["sync"]
        else:
            with pytest.raises(RuntimeError, match="cuMemUnmap"):
                _host_memory._release(0, 4096, 4096, 7)
            assert events == ["sync", "unmap", "release", "free"]
        return
    if failure in ("import", "map", "access"):
        with pytest.raises(RuntimeError):
            _host_memory.ImportedFabricMem(bytes(64), 4096, 4096, 0)
    else:
        mapping = _host_memory.ImportedFabricMem(bytes(64), 4096, 4096, 0)
        del mapping
        gc.collect()
    assert (
        events
        == {
            "import": ["reserve", "import", "free"],
            "map": ["reserve", "import", "map", "release", "free"],
            "access": ["reserve", "import", "map", "access", "unmap", "release", "free"],
            None: ["reserve", "import", "map", "access", "sync", "unmap", "release", "free"],
        }[failure]
    )


@pytest.mark.cpu_only
def test_fabric_oom_skips_eviction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRTLLM_ENGRAM_EVICT_PAGE_CACHE", "1")
    allocate = Mock(side_effect=_host_memory.HostNumaOutOfMemoryError("group too large"))
    evict = Mock(return_value=False)
    monkeypatch.setattr(_host_memory, "HostNumaMem", allocate)
    monkeypatch.setattr(_host_memory, "_eviction_lock", lambda mode: nullcontext((7, False)))
    monkeypatch.setattr(_host_memory, "evict_numa_node_page_cache", evict)
    with pytest.raises(_host_memory.HostNumaOutOfMemoryError):
        _host_memory.host_numa_mem(4096, 0, 1, shareable=True, fabric=True)
    evict.assert_not_called()
    with pytest.raises(_host_memory.HostNumaOutOfMemoryError):
        _host_memory.host_numa_mem(2048, 0, 1, shareable=True)
    evict.assert_called_once_with(1, 7)


def _table(directory: Path, role: str | None, rank: int = 0) -> module.ShardedFp8MultiHeadEmbedding:
    config = None
    if role is not None:
        config = EngramFabricConfig.model_validate(
            {
                "directory": str(directory),
                "role": role,
                "discovery_timeout_s": 0,
                "num_export_shards": 2 if role == "gen_export" else None,
            }
        )
    return module.ShardedFp8MultiHeadEmbedding(
        [131, 137, 139, 149],
        128,
        tp_size=4 if role == "gen_export" else 2,
        tp_rank=rank,
        share_key=f"{directory}/model:1:2:3:4:layer1",
        mxfp4=True,
        fabric_config=config,
    ).cuda()


@skip_single_gpu
def test_engram_fabric(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each generation group shares a POSIX allocation that a context GPU reads over fabric."""
    torch.cuda.set_device(0)
    numa = _host_memory.host_numa_node(0)
    if numa is None:
        pytest.skip("host NUMA VMM is unavailable")
    try:
        probe = _host_memory.HostNumaMem(4096, 0, numa, fabric=True)
        probe.export_fabric()
        del probe
    except RuntimeError as error:
        if "NOT_PERMITTED" in str(error) or "NOT_SUPPORTED" in str(error):
            pytest.skip(f"CUDA fabric export unavailable: {error}")
        raise
    monkeypatch.setattr(module, "_OFF_HOME_CLAIM_WAIT_S", 0)
    # Four weight rows or 64 scale rows per chunk. The last scale chunk is short.
    monkeypatch.setattr(module, "_FABRIC_VERIFY_CHUNK_BYTES", 256)
    gen = torch.Generator().manual_seed(17)
    weights = {
        "weight": torch.randint(256, (556, 64), dtype=torch.uint8, generator=gen),
        "scale": torch.randint(120, 130, (556, 4), dtype=torch.uint8, generator=gen).view(
            torch.float8_e8m0fnu
        ),
    }
    with ExitStack() as cleanup:

        def table(
            role: str | None, rank: int = 0, directory: Path = tmp_path
        ) -> module.ShardedFp8MultiHeadEmbedding:
            result = _table(directory, role, rank)
            cleanup.callback(result._release_shared)
            return result

        with torch.cuda.device(0):
            owner = table("gen_export")
            allocate = module.host_numa_mem

            def reject_group(
                size: int, device: int, node: int, *, shareable: bool = False, fabric: bool = False
            ) -> _host_memory.HostNumaMem:
                if fabric:
                    raise _host_memory.HostNumaOutOfMemoryError("group too large")
                return allocate(size, device, node, shareable=shareable)

            failed_group = tmp_path / "failed"
            failed_group.mkdir(mode=0o700)
            fallback = table("gen_export", directory=failed_group)
            with monkeypatch.context() as patch:
                patch.setattr(module, "host_numa_mem", reject_group)
                fallback.load_weights([weights])
                fallback.post_load_weights()
            assert not list(failed_group.glob("*.fabric"))
            for name in ("weight", "scale"):
                assert torch.equal(
                    getattr(fallback, name).view(torch.uint8), weights[name][:131].view(torch.uint8)
                )

            departing = table("gen_export", 1)

            def fail_after_join(*args: object) -> None:
                # The POSIX descriptor is live, but the group has no fabric handle yet.
                owner.load_weights([weights])
                assert owner._share_source is not None
                raise RuntimeError("owner stopped")

            with monkeypatch.context() as patch:
                patch.setattr(departing, "_fill_rows", fail_after_join)
                with pytest.raises(RuntimeError, match="owner stopped"):
                    departing.load_weights([weights])
            owner.post_load_weights()
            assert len(list(tmp_path.glob("*.fabric"))) == 1
            ids = torch.zeros((16, 4), dtype=torch.long, device="cuda")
            assert torch.equal(fallback(ids).view(torch.uint8), owner(ids).view(torch.uint8))
            peer = table("gen_export", 1)
            source = MagicMock()
            source.__getitem__.side_effect = weights["weight"].__getitem__
            peer.load_weights([{**weights, "weight": source}])
            assert peer._share_source is not None
            peer.post_load_weights()
            assert source.__getitem__.call_count == 64
            assert torch.equal(peer.weight, weights["weight"][131:268])
            assert owner._share is not None and peer._share is not None
        with torch.cuda.device(1):
            local = table(None)
            local.load_weights([weights])
            local.post_load_weights()
            ctx = table("ctx_import")
            ctx.load_weights([weights])
            ctx.post_load_weights()
            assert ctx.weight.is_meta and ctx.scale.is_meta and ctx._share is None
            weight, scale = ctx.storage()
            location = cuda.CUmemLocation()
            location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            location.id = 1
            status, access = cuda.cuMemGetAccess(location, weight.data_ptr())
            assert status == cuda.CUresult.CUDA_SUCCESS
            assert access == cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READ
            for actual, reference in zip((weight, scale), local.storage()):
                assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))
            ids = torch.arange(149, device="cuda")[:, None] % torch.tensor(
                [131, 137, 139, 149], device="cuda"
            )
            assert torch.equal(ctx(ids).view(torch.uint8), local(ids).view(torch.uint8))
        # The second context shard must verify rows at its global checkpoint offset.
        with torch.cuda.device(0):
            for rank in (2, 3):
                exporter = table("gen_export", rank)
                exporter.load_weights([weights])
                exporter.post_load_weights()
        with torch.cuda.device(1):
            local_second = table(None, 1)
            ctx_second = table("ctx_import", 1)
            for shard in (local_second, ctx_second):
                shard.load_weights([weights])
                shard.post_load_weights()
            assert ctx_second._fabric_views is not None
            for name, view in zip(("weight", "scale"), ctx_second.storage()):
                expected = weights[name][268:556].view(torch.uint8)
                assert torch.equal(view.view(torch.uint8).cpu(), expected)
            assert torch.equal(
                ctx_second(ids).view(torch.uint8), local_second(ids).view(torch.uint8)
            )

            # A second load must drop the old views even when the import now fails.
            assert ctx._fabric is not None and ctx._fabric_config is not None
            # The preferred replica can have a valid record but an expired handle.
            descriptor = next(ctx._fabric.candidates(ctx._table_bytes(), 0))
            with monkeypatch.context() as patch:
                patch.setattr(
                    _fabric.FabricShard, "candidates", Mock(return_value=iter([descriptor] * 2))
                )
                original = cuda.cuMemImportFromShareableHandle
                attempts = []

                def deny_first(*args: object) -> tuple:
                    attempts.append(1)
                    if len(attempts) == 1:
                        return (cuda.CUresult.CUDA_ERROR_NOT_PERMITTED,)
                    return original(*args)

                patch.setattr(cuda, "cuMemImportFromShareableHandle", deny_first)
                ctx.load_weights([weights])
                ctx.post_load_weights()
                assert len(attempts) == 2 and ctx._fabric_views is not None and ctx.weight.is_meta
            for failure in ("denied", "weight", "scale", "timeout"):
                with monkeypatch.context() as patch:
                    if failure == "denied":
                        # Refuse the CUDA import. The fallback must still read the local table.
                        patch.setattr(
                            cuda,
                            "cuMemImportFromShareableHandle",
                            Mock(return_value=(cuda.CUresult.CUDA_ERROR_NOT_PERMITTED,)),
                        )
                    if failure in ("weight", "scale"):
                        # Row 129 is beyond the first chunk and outside the 64 sampled rows.
                        getattr(owner, failure).view(torch.uint8)[129, 0] ^= 1
                    if failure == "timeout":
                        for path in tmp_path.glob("*.fabric"):
                            path.unlink()
                    ctx.load_weights([weights])
                    ctx.post_load_weights()
                    assert ctx.weight.is_pinned() and ctx._fabric_views is None
                    assert torch.equal(ctx(ids).view(torch.uint8), local(ids).view(torch.uint8))
                    if failure in ("weight", "scale"):
                        getattr(owner, failure).view(torch.uint8)[129, 0] ^= 1
            # The context worker must also reject an unsampled mismatch on POSIX fallback.
            local.weight[129, 0] ^= 1
            ctx.load_weights([weights])
            ctx.post_load_weights()
            assert ctx._share is None and ctx._fabric_views is None
            assert torch.equal(ctx.weight, weights["weight"][:268])

        # A failed publication must leave the generation group's POSIX mapping usable.
        unpublished = tmp_path / "unpublished"
        unpublished.mkdir(mode=0o700)
        with torch.cuda.device(0):
            ids_gen = ids.to("cuda:0")
            failed_owner = table("gen_export", directory=unpublished)
            with monkeypatch.context() as patch:
                publish = Mock(side_effect=OSError("cannot publish"))
                patch.setattr(_fabric.FabricShard, "publish", publish)
                failed_owner.load_weights([weights])
                failed_owner.post_load_weights()
                publish.assert_called_once()
            joined = table("gen_export", 1, unpublished)
            joined.load_weights([weights])
            assert joined._share_source is not None
            joined.post_load_weights()
            assert failed_owner._share is not None and joined._share is not None
            assert not list(unpublished.iterdir())
            for actual, expected in ((failed_owner, owner), (joined, peer)):
                assert torch.equal(
                    actual(ids_gen).view(torch.uint8), expected(ids_gen).view(torch.uint8)
                )
        with torch.cuda.device(1):
            recovered = table("ctx_import", directory=unpublished)
            recovered.load_weights([weights])
            recovered.post_load_weights()
            assert recovered._fabric_views is None and recovered.weight.is_pinned()
            assert torch.equal(recovered(ids).view(torch.uint8), ctx(ids).view(torch.uint8))
