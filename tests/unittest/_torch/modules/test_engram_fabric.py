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

import fcntl
import gc
import os
import stat
import threading
from collections.abc import Callable
from contextlib import ExitStack, nullcontext
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest
import torch
from cuda.bindings import driver as cuda
from utils.util import skip_single_gpu

from tensorrt_llm._torch.modules.engram import _fabric, _host_memory
from tensorrt_llm._torch.modules.engram import engram as module
from tensorrt_llm.llmapi.llm_args import EngramFabricConfig


@pytest.mark.cpu_only
def test_handle_exchange(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shard = _fabric.FabricShard(str(tmp_path), "checkpoint", 0, 0, 100, 1)
    host = Mock(size=4096, granularity=4096)
    host.export_fabric.return_value = bytes(range(64))
    with pytest.raises(TimeoutError):
        next(shard.candidates(4095, 1, 0))
    shard.publish(host, 0)
    (path,) = tmp_path.iterdir()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert next(shard.candidates(4095, 1, 0)) == (bytes(range(64)), 4096, 4096)
    with pytest.raises(ValueError):
        next(shard.candidates(4097, 1, 0))
    original = path.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", Mock(side_effect=OSError("disk error")))
        with pytest.raises(OSError):
            shard.publish(host, 0)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == original
    path.write_bytes(original[:-1])
    with pytest.raises(ValueError):
        next(shard.candidates(4095, 1, 0))
    path.write_bytes(bytes(32) + original[32:])
    with pytest.raises(ValueError):
        next(shard.candidates(4095, 1, 0))
    replacement = Mock(size=4096, granularity=4096)
    replacement.export_fabric.return_value = bytes(64)
    shard.publish(replacement, 0)
    del host
    gc.collect()
    assert next(shard.candidates(4095, 1, 0))[0] == bytes(64)
    del replacement
    gc.collect()
    assert not path.exists()


@pytest.mark.cpu_only
def test_publisher_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A concurrent publisher cannot replace a file between the inode check and unlink."""
    shard = _fabric.FabricShard(str(tmp_path), "checkpoint", 0, 0, 100, 1)
    host = Mock(size=4096, granularity=4096)
    host.export_fabric.return_value = bytes(64)
    operations = []
    replace, unlink = os.replace, os.unlink

    def check_lock(operation: str) -> None:
        with _fabric._open_directory(str(tmp_path)) as other:
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        operations.append(operation)

    def publish(*args, **kwargs):
        check_lock("replace")
        return replace(*args, **kwargs)

    def remove(name, **kwargs):
        if name.endswith(".fabric"):
            check_lock("unlink")
        return unlink(name, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", publish)
        patch.setattr(os, "unlink", remove)
        shard.publish(host, 0)
        del host
        gc.collect()
    assert operations == ["replace", "unlink"]


@pytest.mark.cpu_only
def test_damaged_replica(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shard = _fabric.FabricShard(str(tmp_path), "checkpoint", 0, 0, 100, 1)
    host = Mock(size=4096, granularity=4096)
    host.export_fabric.return_value = bytes(64)
    shard.publish(host, 0)
    shard.publish(host, 1)
    read = shard._read
    attempted = []

    def damaged_first(fd: int, key: bytes, nbytes: int):
        attempted.append(key)
        if len(attempted) == 1:
            raise ValueError("truncated record")
        return read(fd, key, nbytes)

    monkeypatch.setattr(_fabric.FabricShard, "_read", staticmethod(damaged_first))
    assert next(shard.candidates(4095, 2, 0)) == (bytes(64), 4096, 4096)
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
    with pytest.raises(PermissionError):
        next(shard.candidates(1, 1, 0))
    path.unlink()
    path.symlink_to(tmp_path / "outside")
    for target in (shard, _fabric.FabricShard(str(link / "private"), "checkpoint", 0, 0, 100, 1)):
        with pytest.raises(OSError):
            target.publish(host, 0)
        with pytest.raises(OSError):
            next(target.candidates(1, 1, 0))
    assert path.is_symlink()
    path.unlink()
    os.mkfifo(path, 0o600)
    with pytest.raises(PermissionError):
        next(shard.candidates(1, 1, 0))
    folder.chmod(0o755)
    with pytest.raises(PermissionError):
        shard.publish(host, 0)


@pytest.mark.cpu_only
def test_replica_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shard = _fabric.FabricShard(str(tmp_path), "checkpoint", 0, 0, 100, 1)
    clock = Mock()
    clock.monotonic.return_value = 0.0

    def advance(seconds: float) -> None:
        clock.monotonic.return_value += seconds

    clock.sleep.side_effect = advance
    monkeypatch.setattr(_fabric, "time", clock)
    with pytest.raises(TimeoutError):
        next(shard.candidates(4096, 2, 0.1))
    clock.sleep.assert_called_once_with(0.1)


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
    expected = ["reserve", "import", "map", "access", "sync", "unmap", "release", "free"]
    if failure in ("import", "map", "access"):
        expected = expected[: expected.index(failure) + 1] + expected[-expected.index(failure) :]
    assert events == expected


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
            {"directory": str(directory), "role": role, "timeout_s": 0}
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
    """A two-rank generation group shares one POSIX allocation and one context GPU reads it."""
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
        existing = set(threading.enumerate())

        @cleanup.callback
        def join_servers() -> None:
            for thread in set(threading.enumerate()) - existing:
                if thread.name == "engram-node-share":
                    thread.join(timeout=5)

        def table(role: str | None, rank: int = 0) -> module.ShardedFp8MultiHeadEmbedding:
            result = _table(tmp_path, role, rank)
            cleanup.callback(result._release_shared)
            return result

        with torch.cuda.device(0):
            owner = table("gen_export")
            departing = table("gen_export", 1)

            def fail_after_join(*args):
                # The POSIX descriptor is live, but the group has no fabric handle yet.
                owner.load_weights([weights])
                assert owner._share_source is not None
                raise RuntimeError("owner stopped")

            with monkeypatch.context() as patch:
                patch.setattr(departing, "_load_rows", fail_after_join)
                with pytest.raises(RuntimeError, match="owner stopped"):
                    departing.load_weights([weights])
            owner.post_load_weights()
            assert len(list(tmp_path.glob("*.fabric"))) == 1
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
            # A second load must drop the old views even when the import now fails.
            assert ctx._fabric is not None and ctx._fabric_config is not None
            # The preferred replica can have a valid record but an expired handle.
            descriptor = next(ctx._fabric.candidates(ctx._table_bytes(), 1, 0))
            with monkeypatch.context() as patch:
                patch.setattr(
                    _fabric.FabricShard, "candidates", Mock(return_value=iter([descriptor] * 2))
                )
                original = cuda.cuMemImportFromShareableHandle
                attempts = []

                def deny_first(*args):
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
