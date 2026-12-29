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
"""The checkpoint page-cache release after loading, across the ranks of a node."""

import os
from collections.abc import Iterable
from pathlib import Path

import pytest

from tensorrt_llm._torch import mmap_utils
from tensorrt_llm._torch.pyexecutor import model_loader

pytestmark = pytest.mark.cpu_only

_ENV = "TRTLLM_RELEASE_CHECKPOINT_PAGE_CACHE"


class _FakeNodeComm:
    """A node communicator whose collectives record the order they are called in."""

    def __init__(
        self,
        rank: int,
        others: list[list[str]],
        calls: list[str],
        *,
        bcast_result: bool | None = None,
    ) -> None:
        self.rank = rank
        self.others = others
        self.calls = calls
        self._bcast_result = bcast_result

    def allgather(self, dirs: list[str]) -> list[list[str]]:
        self.calls.append("allgather")
        return [dirs, *self.others]

    def Get_rank(self) -> int:
        return self.rank

    def Barrier(self) -> None:
        self.calls.append("barrier")

    def bcast(self, value: bool, root: int = 0) -> bool:
        self.calls.append("bcast")
        return value if self._bcast_result is None else self._bcast_result


def _unexpected() -> None:
    raise AssertionError("the node communicator must not be used")


def _configure_lustre_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    lru_max_age_ms: int | None,
    lustre_files: Iterable[Path] = (),
) -> None:
    """Point mmap_utils at a synthetic sysfs dir and stub ``_fd_fs_type`` by inode."""
    ns_dir = tmp_path / "sys_lustre_namespaces"
    if lru_max_age_ms is not None:
        (ns_dir / "ns-0").mkdir(parents=True, exist_ok=True)
        (ns_dir / "ns-0" / "lru_max_age").write_text(f"{lru_max_age_ms}\n")
    monkeypatch.setattr(mmap_utils, "_LUSTRE_LDLM_NAMESPACES_DIR", str(ns_dir))

    lustre_inodes = {(path.stat().st_dev, path.stat().st_ino) for path in lustre_files}

    def fake_fd_fs_type(fd: int) -> int:
        file_stat = os.fstat(fd)
        if (file_stat.st_dev, file_stat.st_ino) in lustre_inodes:
            return mmap_utils._LUSTRE_SUPER_MAGIC
        return 0xEF53

    monkeypatch.setattr(mmap_utils, "_fd_fs_type", fake_fd_fs_type)


def _spy_fadvise(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record inodes advised with ``POSIX_FADV_DONTNEED`` without mocking release_file_page_cache."""
    advised_inodes: list[int] = []
    monkeypatch.setattr(
        os,
        "posix_fadvise",
        lambda fd, _offset, _length, _advice: advised_inodes.append(os.fstat(fd).st_ino),
    )
    monkeypatch.setattr(model_loader, "wait_for_page_migration_to_settle", lambda: 0.0)
    return advised_inodes


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Turn the release on under MPI and record the drops instead of doing them."""
    recorded: list[str] = []
    monkeypatch.setenv(_ENV, "1")
    monkeypatch.setattr(model_loader, "ENABLE_MULTI_DEVICE", True)
    monkeypatch.setattr(model_loader, "mpi_disabled", lambda: False)

    def _record_drop(dirs: list[str], *, lustre_only: bool = False) -> bool:
        recorded.append(f"drop {dirs} lustre_only={lustre_only}" if lustre_only else f"drop {dirs}")
        return True

    monkeypatch.setattr(model_loader, "_drop_page_cache_of_dirs", _record_drop)
    return recorded


def test_node_rank_0_drops_every_dir_read_on_the_node_between_the_collectives(
    monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> None:
    comm = _FakeNodeComm(0, [["/draft", "/ckpt"], []], calls)
    monkeypatch.setattr(model_loader, "local_mpi_comm", lambda: comm)

    seconds = model_loader._release_checkpoint_page_cache(["/ckpt"])

    assert calls == ["allgather", "drop ['/ckpt', '/draft']", "barrier"]
    assert seconds is not None and seconds >= 0


def test_other_ranks_only_join_the_collectives(
    monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> None:
    comm = _FakeNodeComm(1, [["/ckpt"]], calls)
    monkeypatch.setattr(model_loader, "local_mpi_comm", lambda: comm)

    assert model_loader._release_checkpoint_page_cache(["/ckpt"]) is not None

    assert calls == ["allgather", "barrier"]


def test_ranks_join_the_collectives_when_no_rank_read_files(
    monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> None:
    comm = _FakeNodeComm(0, [[]], calls)
    monkeypatch.setattr(model_loader, "local_mpi_comm", lambda: comm)

    model_loader._release_checkpoint_page_cache([])

    assert calls == ["allgather", "barrier"]


def test_the_barrier_runs_when_the_drop_fails(
    monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> None:
    comm = _FakeNodeComm(0, [], calls)
    monkeypatch.setattr(model_loader, "local_mpi_comm", lambda: comm)

    def fail(dirs: list[str]) -> None:
        raise RuntimeError("drop failed")

    monkeypatch.setattr(model_loader, "_drop_page_cache_of_dirs", fail)

    with pytest.raises(RuntimeError, match="drop failed"):
        model_loader._release_checkpoint_page_cache(["/ckpt"])

    assert calls == ["allgather", "barrier"]


@pytest.mark.parametrize("value", [None, "0", "true"])
def test_off_unless_the_variable_is_1_or_auto(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[str], value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv(_ENV)
    else:
        monkeypatch.setenv(_ENV, value)
    lustre_root = tmp_path / "shared_fs"
    ckpt_dir = lustre_root / "ckpt"
    ckpt_dir.mkdir(parents=True)
    _configure_lustre_env(tmp_path, monkeypatch, lru_max_age_ms=600_000)
    monkeypatch.setattr(model_loader, "local_mpi_comm", _unexpected)

    assert model_loader._release_checkpoint_page_cache([str(ckpt_dir)]) is None
    assert calls == []


def test_auto_mode_fast_paths_off_without_lustre_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> None:
    monkeypatch.setenv(_ENV, "auto")
    _configure_lustre_env(tmp_path, monkeypatch, lru_max_age_ms=None)
    monkeypatch.setattr(model_loader, "local_mpi_comm", _unexpected)

    assert model_loader._release_checkpoint_page_cache([str(tmp_path)]) is None
    assert calls == []


def test_auto_mode_drops_only_lustre_files_when_lock_age_is_within_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_ENV, "auto")
    monkeypatch.setattr(model_loader, "ENABLE_MULTI_DEVICE", True)
    monkeypatch.setattr(model_loader, "mpi_disabled", lambda: False)
    _page_cache(monkeypatch, 5 << 30, 1 << 30)
    advised_inodes = _spy_fadvise(monkeypatch)

    lustre_root = tmp_path / "shared_fs"
    ckpt_dir = lustre_root / "ckpt"
    draft_dir = lustre_root / "draft"
    local_dir = tmp_path / "local_ckpt"
    ckpt_dir.mkdir(parents=True)
    draft_dir.mkdir(parents=True)
    local_dir.mkdir(parents=True)
    ckpt_file = ckpt_dir / "model.safetensors"
    draft_file = draft_dir / "draft.safetensors"
    local_file = local_dir / "local.safetensors"
    ckpt_file.write_bytes(b"w")
    draft_file.write_bytes(b"w")
    local_file.write_bytes(b"w")
    symlink_ckpt = tmp_path / "ckpt_link"
    symlink_ckpt.symlink_to(ckpt_dir)
    _configure_lustre_env(
        tmp_path, monkeypatch, lru_max_age_ms=600_000, lustre_files=[ckpt_file, draft_file]
    )

    calls: list[str] = []
    comm = _FakeNodeComm(0, [[str(local_dir), str(draft_dir)]], calls)
    monkeypatch.setattr(model_loader, "local_mpi_comm", lambda: comm)

    seconds = model_loader._release_checkpoint_page_cache([str(symlink_ckpt)])

    assert calls == ["allgather", "barrier", "bcast"]
    assert set(advised_inodes) == {ckpt_file.stat().st_ino, draft_file.stat().st_ino}
    assert seconds is not None and seconds >= 0


def test_auto_mode_drops_lustre_shards_symlinked_from_local_view_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_ENV, "auto")
    monkeypatch.setattr(model_loader, "ENABLE_MULTI_DEVICE", True)
    monkeypatch.setattr(model_loader, "mpi_disabled", lambda: False)
    _page_cache(monkeypatch, 5 << 30, 1 << 30)
    advised_inodes = _spy_fadvise(monkeypatch)

    lustre_root = tmp_path / "shared_fs"
    orig_ckpt = lustre_root / "orig_model"
    orig_ckpt.mkdir(parents=True)
    shard = orig_ckpt / "model-00001-of-00001.safetensors"
    shard.write_bytes(b"weights")

    local_view = tmp_path / "bf16-kv-model"
    local_view.mkdir(parents=True)
    (local_view / "config.json").write_text("{}")
    (local_view / shard.name).symlink_to(shard)
    _configure_lustre_env(tmp_path, monkeypatch, lru_max_age_ms=600_000, lustre_files=[shard])

    calls: list[str] = []
    comm = _FakeNodeComm(0, [], calls)
    monkeypatch.setattr(model_loader, "local_mpi_comm", lambda: comm)

    seconds = model_loader._release_checkpoint_page_cache([str(local_view)])

    assert calls == ["allgather", "barrier", "bcast"]
    assert advised_inodes == [shard.stat().st_ino]
    assert seconds is not None and seconds >= 0


def test_auto_mode_skips_when_lustre_lock_age_exceeds_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> None:
    monkeypatch.setenv(_ENV, "auto")
    lustre_root = tmp_path / "shared_fs"
    ckpt_dir = lustre_root / "ckpt"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "model.safetensors").write_bytes(b"w")
    _configure_lustre_env(tmp_path, monkeypatch, lru_max_age_ms=600_001)

    comm = _FakeNodeComm(0, [], calls)
    monkeypatch.setattr(model_loader, "local_mpi_comm", lambda: comm)

    assert model_loader._release_checkpoint_page_cache([str(ckpt_dir)]) is None
    assert calls == ["allgather", "barrier", "bcast"]


def test_auto_mode_skips_non_lustre_paths_on_short_lock_lustre_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_ENV, "auto")
    monkeypatch.setattr(model_loader, "ENABLE_MULTI_DEVICE", True)
    monkeypatch.setattr(model_loader, "mpi_disabled", lambda: False)
    advised_inodes = _spy_fadvise(monkeypatch)
    local_dir = tmp_path / "local_ckpt"
    local_dir.mkdir(parents=True)
    (local_dir / "model.safetensors").write_bytes(b"w")
    _configure_lustre_env(tmp_path, monkeypatch, lru_max_age_ms=600_000)

    calls: list[str] = []
    comm = _FakeNodeComm(0, [], calls)
    monkeypatch.setattr(model_loader, "local_mpi_comm", lambda: comm)

    assert model_loader._release_checkpoint_page_cache([str(local_dir)]) is None
    assert advised_inodes == []
    assert calls == ["allgather", "barrier", "bcast"]


def test_auto_mode_bcast_runs_when_the_drop_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> None:
    monkeypatch.setenv(_ENV, "auto")
    lustre_root = tmp_path / "shared_fs"
    ckpt_dir = lustre_root / "ckpt"
    ckpt_dir.mkdir(parents=True)
    _configure_lustre_env(tmp_path, monkeypatch, lru_max_age_ms=600_000)

    comm = _FakeNodeComm(0, [], calls)
    monkeypatch.setattr(model_loader, "local_mpi_comm", lambda: comm)

    def fail(dirs: list[str], *, lustre_only: bool = False) -> bool:
        raise RuntimeError("drop failed")

    monkeypatch.setattr(model_loader, "_drop_page_cache_of_dirs", fail)

    with pytest.raises(RuntimeError, match="drop failed"):
        model_loader._release_checkpoint_page_cache([str(ckpt_dir)])

    assert calls == ["allgather", "barrier", "bcast"]


def test_auto_mode_multi_rank_joins_local_comm_on_mixed_lustre_hosts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> None:
    monkeypatch.setenv(_ENV, "auto")
    _configure_lustre_env(tmp_path, monkeypatch, lru_max_age_ms=None)
    monkeypatch.setattr(model_loader, "mpi_world_size", lambda: 2)
    monkeypatch.setattr(model_loader, "mpi_allgather", lambda local: [local, True])

    comm = _FakeNodeComm(0, [], calls)
    monkeypatch.setattr(model_loader, "local_mpi_comm", lambda: comm)

    assert model_loader._release_checkpoint_page_cache([str(tmp_path)]) is None
    assert calls == ["allgather", "barrier", "bcast"]


def test_auto_mode_multi_rank_skips_local_comm_when_no_host_has_lustre(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> None:
    monkeypatch.setenv(_ENV, "auto")
    _configure_lustre_env(tmp_path, monkeypatch, lru_max_age_ms=None)
    monkeypatch.setattr(model_loader, "mpi_world_size", lambda: 2)
    monkeypatch.setattr(model_loader, "mpi_allgather", lambda local: [local, False])
    monkeypatch.setattr(model_loader, "local_mpi_comm", _unexpected)

    assert model_loader._release_checkpoint_page_cache([str(tmp_path)]) is None
    assert calls == []


@pytest.mark.parametrize("root_dropped", [True, False])
def test_auto_mode_non_dropper_rank_uses_broadcast_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[str], root_dropped: bool
) -> None:
    monkeypatch.setenv(_ENV, "auto")
    lustre_root = tmp_path / "shared_fs"
    ckpt_dir = lustre_root / "ckpt"
    ckpt_dir.mkdir(parents=True)
    _configure_lustre_env(tmp_path, monkeypatch, lru_max_age_ms=600_000)

    comm = _FakeNodeComm(1, [[str(ckpt_dir)]], calls, bcast_result=root_dropped)
    monkeypatch.setattr(model_loader, "local_mpi_comm", lambda: comm)

    seconds = model_loader._release_checkpoint_page_cache([str(ckpt_dir)])

    assert calls == ["allgather", "barrier", "bcast"]
    if root_dropped:
        assert seconds is not None and seconds >= 0
    else:
        assert seconds is None


def test_off_when_mpi_is_disabled(monkeypatch: pytest.MonkeyPatch, calls: list[str]) -> None:
    monkeypatch.setattr(model_loader, "mpi_disabled", lambda: True)
    monkeypatch.setattr(model_loader, "local_mpi_comm", _unexpected)

    assert model_loader._release_checkpoint_page_cache(["/ckpt"]) is None
    assert calls == []


def test_a_single_device_build_drops_without_collectives(
    monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> None:
    monkeypatch.setattr(model_loader, "ENABLE_MULTI_DEVICE", False)
    monkeypatch.setattr(model_loader, "local_mpi_comm", _unexpected)

    model_loader._release_checkpoint_page_cache(["/ckpt", "/ckpt", ""])

    assert calls == ["drop ['/ckpt']"]


@pytest.fixture
def released(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Record what the drop advises and whether it waits, instead of doing either.

    The advise reports ``record["advised"]`` bytes.
    """
    record: dict = {"files": None, "waited": False, "advised": 2 << 30}

    def release(paths: list[str]) -> int:
        record["files"] = sorted(paths)
        return record["advised"]

    def wait() -> float:
        record["waited"] = True
        return 1.0

    monkeypatch.setattr(model_loader, "release_file_page_cache", release)
    monkeypatch.setattr(model_loader, "wait_for_page_migration_to_settle", wait)
    return record


def _page_cache(monkeypatch: pytest.MonkeyPatch, before: int | None, after: int | None) -> None:
    values = iter([before, after])
    monkeypatch.setattr(model_loader, "page_cache_bytes", lambda: next(values))


def test_the_drop_covers_the_top_level_files_of_existing_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, released: dict
) -> None:
    checkpoint = tmp_path / "checkpoint"
    (checkpoint / "nested").mkdir(parents=True)
    (checkpoint / "model.safetensors").write_bytes(b"w")
    (checkpoint / "nested" / "other.safetensors").write_bytes(b"w")
    draft = tmp_path / "draft"
    draft.mkdir()
    (draft / "draft.safetensors").write_bytes(b"w")
    _page_cache(monkeypatch, 5 << 30, 1 << 30)

    model_loader._drop_page_cache_of_dirs([str(checkpoint), str(draft), str(tmp_path / "missing")])

    assert released["files"] == [
        str(checkpoint / "model.safetensors"),
        str(draft / "draft.safetensors"),
    ]
    assert released["waited"]


@pytest.mark.parametrize(
    "advised, before, after, waits",
    [
        ((1 << 30) - 1, 5 << 30, 1 << 30, False),  # files short of 1 GiB
        (1 << 30, 5 << 30, 4 << 30, True),
        # Others filled the page cache meanwhile: an unchanged page cache
        # must not skip the wait.
        (5 << 30, 5 << 30, 5 << 30, True),
        (1 << 30, None, None, True),
    ],
)
def test_the_drop_waits_for_page_migration_when_the_files_total_1_gib(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    released: dict,
    advised: int,
    before: int | None,
    after: int | None,
    waits: bool,
) -> None:
    (tmp_path / "model.safetensors").write_bytes(b"w")
    released["advised"] = advised
    _page_cache(monkeypatch, before, after)

    model_loader._drop_page_cache_of_dirs([str(tmp_path)])

    assert released["waited"] is waits


def test_the_drop_is_skipped_on_filesystem_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, released: dict
) -> None:
    def scandir(path: str) -> None:
        raise OSError("stale file handle")

    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", scandir)
        model_loader._drop_page_cache_of_dirs([str(tmp_path)])

    assert released["files"] is None
    assert not released["waited"]


def test_auto_mode_normalizes_whitespace_and_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> None:
    monkeypatch.setenv(_ENV, " AUTO ")
    lustre_root = tmp_path / "shared_fs"
    ckpt_dir = lustre_root / "ckpt"
    ckpt_dir.mkdir(parents=True)
    _configure_lustre_env(tmp_path, monkeypatch, lru_max_age_ms=600_000)

    comm = _FakeNodeComm(0, [], calls)
    monkeypatch.setattr(model_loader, "local_mpi_comm", lambda: comm)

    seconds = model_loader._release_checkpoint_page_cache([str(ckpt_dir)])

    assert calls == ["allgather", f"drop {[str(ckpt_dir)]} lustre_only=True", "barrier", "bcast"]
    assert seconds is not None and seconds >= 0


def test_auto_mode_returns_none_when_drop_skips_on_os_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> None:
    monkeypatch.setenv(_ENV, "auto")
    lustre_root = tmp_path / "shared_fs"
    ckpt_dir = lustre_root / "ckpt"
    ckpt_dir.mkdir(parents=True)
    _configure_lustre_env(tmp_path, monkeypatch, lru_max_age_ms=600_000)

    comm = _FakeNodeComm(0, [], calls)
    monkeypatch.setattr(model_loader, "local_mpi_comm", lambda: comm)
    monkeypatch.setattr(model_loader, "_drop_page_cache_of_dirs", lambda _dirs, **_kw: False)

    assert model_loader._release_checkpoint_page_cache([str(ckpt_dir)]) is None
    assert calls == ["allgather", "barrier", "bcast"]


def test_auto_mode_returns_none_when_no_file_bytes_are_advised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_ENV, "auto")
    monkeypatch.setattr(model_loader, "ENABLE_MULTI_DEVICE", True)
    monkeypatch.setattr(model_loader, "mpi_disabled", lambda: False)
    monkeypatch.setattr(model_loader, "mpi_world_size", lambda: 1)
    waited = False

    def fake_wait() -> float:
        nonlocal waited
        waited = True
        return 0.0

    advised_inodes = _spy_fadvise(monkeypatch)
    monkeypatch.setattr(model_loader, "wait_for_page_migration_to_settle", fake_wait)
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir(parents=True)
    empty_file = ckpt_dir / "empty.safetensors"
    empty_file.write_bytes(b"")
    _configure_lustre_env(tmp_path, monkeypatch, lru_max_age_ms=600_000, lustre_files=[empty_file])

    _page_cache(monkeypatch, 5 << 30, 5 << 30)
    recorded: list[str] = []
    comm = _FakeNodeComm(0, [], recorded)
    monkeypatch.setattr(model_loader, "local_mpi_comm", lambda: comm)

    assert model_loader._release_checkpoint_page_cache([str(ckpt_dir)]) is None
    assert recorded == ["allgather", "barrier", "bcast"]
    assert advised_inodes == [empty_file.stat().st_ino]
    assert not waited


def test_release_normalizes_mixed_str_and_path_checkpoint_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> None:
    ckpt_dir = tmp_path / "ckpt"
    draft_dir = tmp_path / "draft"
    comm = _FakeNodeComm(0, [], calls)
    monkeypatch.setattr(model_loader, "local_mpi_comm", lambda: comm)

    seconds = model_loader._release_checkpoint_page_cache([str(ckpt_dir), draft_dir])

    expected = sorted([str(ckpt_dir), str(draft_dir)])
    assert calls == ["allgather", f"drop {expected}", "barrier"]
    assert seconds is not None and seconds >= 0
