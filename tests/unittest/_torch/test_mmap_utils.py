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

import errno
import itertools
import json
import mmap
import os
import struct
from pathlib import Path
from unittest.mock import ANY, Mock, call

import pytest
import torch

from tensorrt_llm._torch import mmap_utils
from tensorrt_llm._torch.mmap_utils import (
    SAFETENSORS_MAX_HEADER_BYTES,
    SafetensorsPreader,
    has_lustre_client,
    lustre_lock_max_age_ms,
    page_cache_bytes,
    pageout_copied_weights,
    populate_file_pages,
    populate_tensor_pages,
    register_read_ahead_dir,
    release_file_page_cache,
    unregister_read_ahead_dir,
    wait_for_page_migration_to_settle,
)

pytestmark = pytest.mark.cpu_only


def test_weight_pageout_waits_for_copies_only_when_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", calls.current_stream)
    monkeypatch.setattr(mmap_utils, "advise_tensor_pageout", calls.advise)
    monkeypatch.setattr("tensorrt_llm._utils.is_device_integrated", lambda: False)
    monkeypatch.delenv("TLLM_PAGEOUT_HOST_WEIGHTS", raising=False)
    device = torch.device("cuda:1")
    host = torch.zeros(2 * mmap.PAGESIZE, dtype=torch.uint8)
    pageout_copied_weights(device, [host])
    monkeypatch.setenv("TLLM_PAGEOUT_HOST_WEIGHTS", "1")
    pageout_copied_weights(torch.device("cpu"), [host])
    pageout_copied_weights(device, [host[::2], torch.empty_like(host, device="meta")])
    assert not calls.mock_calls

    # The same anonymous bytes can back more than one projection.
    first, second = host.chunk(2)
    calls.advise.side_effect = [OSError("locked pages"), None]
    pageout_copied_weights(device, [first, first.view(2, -1), second])
    assert calls.mock_calls == [
        call.current_stream(device),
        call.current_stream().synchronize(),
        call.advise(ANY, mode="pageout"),
        call.advise(ANY, mode="pageout"),
    ]
    assert {c.args[0].data_ptr() for c in calls.advise.call_args_list} == {
        first.data_ptr(),
        second.data_ptr(),
    }


def test_weight_pageout_protects_private_mappings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "weights.bin"
    size = 3 * mmap.PAGESIZE
    path.write_bytes(b"x" * size)
    shared = torch.from_file(str(path), shared=True, size=size, dtype=torch.uint8)
    private = torch.from_file(str(path), shared=False, size=size, dtype=torch.uint8)
    private.fill_(1)
    calls = Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", calls.current_stream)
    monkeypatch.setattr(mmap_utils, "madvise_range", calls.advise)
    device = torch.device("cuda")
    monkeypatch.setattr("tensorrt_llm._utils.is_device_integrated", lambda: True)
    monkeypatch.delenv("TLLM_PAGEOUT_HOST_WEIGHTS", raising=False)
    pageout_copied_weights(device, [shared.clone()])
    calls.advise.assert_called_once_with(ANY, ANY, "pageout")

    calls.reset_mock()
    monkeypatch.setenv("TLLM_PAGEOUT_HOST_WEIGHTS", "1")
    pageout_copied_weights(device, [private, shared[1:-1]])
    assert calls.mock_calls == [
        call.current_stream(device),
        call.current_stream().synchronize(),
        call.advise(private.data_ptr(), size, "pageout"),
        call.advise(shared.data_ptr() + mmap.PAGESIZE, mmap.PAGESIZE, "dontneed"),
    ]

    calls.reset_mock()
    monkeypatch.setattr("tensorrt_llm._utils.is_device_integrated", lambda: False)
    pageout_copied_weights(device, [private, shared])
    assert calls.advise.call_args_list == [
        call(private.data_ptr(), size, "pageout"),
        call(shared.data_ptr(), size, "pageout"),
    ]


def test_populate_file_pages_reports_exact_bounded_progress(tmp_path):
    # MADV_POPULATE_READ requires Linux >= 5.14: population warms the whole
    # file on capable kernels (reporting every window, including the trailing
    # partial one), returns 0 where unsupported, and the documented contract
    # also admits a partial count on a transient mid-file failure. The
    # invariants are exact per-window accounting and boundedness.
    payload = os.urandom(2 * mmap.PAGESIZE + 123)
    file = tmp_path / "blob.bin"
    file.write_bytes(payload)

    windows: list[int] = []
    populated = populate_file_pages(str(file), mmap.PAGESIZE, windows.append)

    assert 0 <= populated <= len(payload)
    assert sum(windows) == populated
    if windows:
        assert max(windows) <= mmap.PAGESIZE


def test_populate_tensor_pages_advises_the_whole_pages_it_spans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    page = mmap.PAGESIZE
    tensor = torch.empty(4 * page, dtype=torch.uint8)[1:-1]  # starts and ends mid-page
    advised = []
    monkeypatch.setattr(mmap_utils, "madvise_range", lambda *args: advised.append(args))

    populate_tensor_pages(tensor)
    populate_tensor_pages(tensor[:0])  # empty: no call

    ((start, size, mode),) = advised
    assert mode == "populate_read" and start % page == 0 and size % page == 0
    assert start <= tensor.data_ptr() and tensor.data_ptr() + tensor.numel() <= start + size


def test_to_device_asks_the_driver_about_the_target_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm import _utils
    from tensorrt_llm._torch.modules import linear

    asked, populated = [], []
    current = [0]

    def attribute(attr, device: int):
        # Only a copy to device 1 faults the source in inside the driver.
        asked.append(device)
        return _utils.cudart.cudaError_t.cudaSuccess, int(device == 1)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[0])
    monkeypatch.setattr(_utils.cudart, "cudaDeviceGetAttribute", attribute)
    monkeypatch.setattr(linear, "populate_tensor_pages", populated.append)
    # The test has no GPU, so a mock replaces the tensor and its copy.
    tensor = Mock(spec=torch.Tensor, device=torch.device("cpu"))
    tensor.is_contiguous.return_value = True
    # Each copy: the target, and the device that is current at the time of the copy.
    copies = [
        ("cuda", 0),
        ("cuda:0", 0),
        ("cuda:1", 0),
        ("cuda", 1),
        ("cuda:0", 1),
        ("cuda:1", 1),
        ("cpu", 1),
    ]
    devices = [torch.device(name) for name, _ in copies]
    answers = _utils._device_uses_host_page_tables

    answers.cache_clear()
    try:
        for device, (_, current_index) in zip(devices, copies):
            current[0] = current_index
            assert linear._to_device(tensor, device) is tensor.to.return_value
    finally:
        answers.cache_clear()

    assert tensor.to.call_args_list == [call(device) for device in devices]
    # One question for each device index. `cuda` without an index is the current device.
    assert asked == [0, 1]
    # Only the copies to device 1 populate the pages first. The second `cuda` copy is one of
    # them, because device 1 is current at that time.
    assert populated == [tensor] * 3


def test_populate_file_pages_rejects_bad_window_sizes(tmp_path):
    # A zero window would never advance the populate loop and an unaligned one
    # would fail from the second window on; both are programming errors.
    file = tmp_path / "blob.bin"
    file.write_bytes(b"x" * mmap.PAGESIZE)

    for bad_window in (0, -mmap.PAGESIZE, mmap.PAGESIZE + 1):
        with pytest.raises(ValueError):
            populate_file_pages(str(file), bad_window)


def test_populate_file_pages_empty_and_missing_files(tmp_path):
    empty = tmp_path / "empty.bin"
    empty.touch()
    assert populate_file_pages(str(empty), mmap.PAGESIZE) == 0
    assert populate_file_pages(str(tmp_path / "missing.bin"), mmap.PAGESIZE) == 0


def test_release_file_page_cache_advises_every_readable_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "a.safetensors"
    second = tmp_path / "b.safetensors"
    first.write_bytes(b"x" * 3000)
    second.write_bytes(b"y" * 5000)
    advised = []
    real_fadvise = os.posix_fadvise

    def spy(fd: int, offset: int, length: int, advice: int) -> None:
        advised.append((os.fstat(fd).st_ino, offset, length, advice))
        real_fadvise(fd, offset, length, advice)

    monkeypatch.setattr(os, "posix_fadvise", spy)

    paths = [str(first), str(tmp_path / "missing.safetensors"), str(second)]
    assert release_file_page_cache(paths) == 8000
    assert advised == [
        (first.stat().st_ino, 0, 0, os.POSIX_FADV_DONTNEED),
        (second.stat().st_ino, 0, 0, os.POSIX_FADV_DONTNEED),
    ]


class _FakeTime:
    """Stands in for mmap_utils' ``time``: ``sleep`` advances ``monotonic`` at once,
    by ``oversleep`` times the requested time."""

    def __init__(self, oversleep: float = 1.0) -> None:
        self.now = 100.0
        self.oversleep = oversleep

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds * self.oversleep


def _migration_counter(
    monkeypatch: pytest.MonkeyPatch,
    readings: list[int | None],
    then: int | None,
    oversleep: float = 1.0,
) -> None:
    """Make ``pgmigrate_success`` read ``readings`` in order, then ``then`` forever."""
    values = iter(readings)
    monkeypatch.setattr(mmap_utils, "_migrated_pages", lambda: next(values, then))
    monkeypatch.setattr(mmap_utils, "time", _FakeTime(oversleep))


# One poll's growth just above 1 MiB/s over a 0.5 s poll, in pages.
_BUSY_STEP = (1 << 20) // 2 // mmap.PAGESIZE + 1


def test_wait_for_page_migration_to_settle_returns_once_quiet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _migration_counter(monkeypatch, [], then=100)

    waited = wait_for_page_migration_to_settle(
        max_wait_s=60.0, quiet_s=5.0, poll_s=0.5, max_bytes_per_s=1 << 20
    )

    assert waited == 5.0


def test_wait_for_page_migration_to_settle_waits_out_a_busy_spell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Busy for 4 polls (2 s), then flat: quiet from the last busy poll on.
    _migration_counter(monkeypatch, [_BUSY_STEP * i for i in range(5)], then=_BUSY_STEP * 4)

    waited = wait_for_page_migration_to_settle(
        max_wait_s=60.0, quiet_s=5.0, poll_s=0.5, max_bytes_per_s=1 << 20
    )

    assert waited == 2.0 + 5.0


def test_wait_for_page_migration_to_settle_threshold_is_in_bytes_per_second(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Growing by exactly the threshold is quiet; one page more per poll is busy.
    at_threshold = (1 << 20) // 2 // mmap.PAGESIZE
    _migration_counter(monkeypatch, [at_threshold * i for i in range(100)], then=None)
    assert (
        wait_for_page_migration_to_settle(
            max_wait_s=60.0,
            quiet_s=5.0,
            poll_s=0.5,
            max_bytes_per_s=at_threshold * mmap.PAGESIZE / 0.5,
        )
        == 5.0
    )

    _migration_counter(monkeypatch, [(at_threshold + 1) * i for i in range(1000)], then=None)
    assert (
        wait_for_page_migration_to_settle(
            max_wait_s=60.0,
            quiet_s=5.0,
            poll_s=0.5,
            max_bytes_per_s=at_threshold * mmap.PAGESIZE / 0.5,
        )
        == 60.0
    )


def test_wait_for_page_migration_to_settle_measures_the_real_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Each 0.5 s poll sleeps 1 s: growth at the threshold over 1 s is quiet,
    # though it would exceed the threshold over the nominal 0.5 s.
    per_second = (1 << 20) // mmap.PAGESIZE
    _migration_counter(monkeypatch, [per_second * i for i in range(100)], then=None, oversleep=2.0)

    waited = wait_for_page_migration_to_settle(
        max_wait_s=60.0, quiet_s=5.0, poll_s=0.5, max_bytes_per_s=per_second * mmap.PAGESIZE
    )

    assert waited == 5.0


def test_wait_for_page_migration_to_settle_stops_at_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _migration_counter(monkeypatch, [_BUSY_STEP * i for i in range(1000)], then=None)

    waited = wait_for_page_migration_to_settle(
        max_wait_s=3.0, quiet_s=5.0, poll_s=0.5, max_bytes_per_s=1 << 20
    )

    assert waited == 3.0


def test_wait_for_page_migration_to_settle_without_vmstat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _migration_counter(monkeypatch, [], then=None)
    assert wait_for_page_migration_to_settle() == 0.0

    # A read that fails later ends the wait with the time waited so far.
    _migration_counter(monkeypatch, [100, 100], then=None)
    assert wait_for_page_migration_to_settle(poll_s=0.5) == 1.0


@pytest.mark.parametrize(
    "content, expected",
    [
        ("pgmigrate_fail 7\npgmigrate_success 1234\n", 1234),
        ("pgmigrate_fail 7\n", None),
        ("pgmigrate_success not-a-number\n", None),
        (None, None),
    ],
)
def test_migrated_pages_parses_vmstat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: str | None, expected: int | None
) -> None:
    vmstat = tmp_path / "vmstat"
    if content is not None:
        vmstat.write_text(content)
    monkeypatch.setattr(mmap_utils, "_VMSTAT_PATH", str(vmstat))

    assert mmap_utils._migrated_pages() == expected


@pytest.mark.parametrize(
    "content, expected",
    [
        ("MemFree:  10 kB\nCached:   2048 kB\n", 2048 * 1024),
        ("MemFree:  10 kB\n", None),
        ("Cached:\n", None),
        (None, None),
    ],
)
def test_page_cache_bytes_parses_meminfo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: str | None, expected: int | None
) -> None:
    meminfo = tmp_path / "meminfo"
    if content is not None:
        meminfo.write_text(content)
    monkeypatch.setattr(mmap_utils, "_MEMINFO_PATH", str(meminfo))

    assert page_cache_bytes() == expected


def test_has_lustre_client_checks_sysfs_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "namespaces"
    monkeypatch.setattr(mmap_utils, "_LUSTRE_LDLM_NAMESPACES_DIR", str(missing))
    assert has_lustre_client() is False

    missing.mkdir()
    assert has_lustre_client() is True


def test_lustre_lock_max_age_ms_returns_minimum_valid_age(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ns_dir = tmp_path / "namespaces"
    (ns_dir / "ns-a").mkdir(parents=True)
    (ns_dir / "ns-b").mkdir(parents=True)
    (ns_dir / "ns-bad").mkdir(parents=True)
    (ns_dir / "ns-a" / "lru_max_age").write_text("900000\n")
    (ns_dir / "ns-b" / "lru_max_age").write_text("600000\n")
    (ns_dir / "ns-bad" / "lru_max_age").write_text("invalid\n")
    monkeypatch.setattr(mmap_utils, "_LUSTRE_LDLM_NAMESPACES_DIR", str(ns_dir))

    assert lustre_lock_max_age_ms() == 600000


def test_lustre_lock_max_age_ms_returns_none_without_valid_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mmap_utils, "_LUSTRE_LDLM_NAMESPACES_DIR", str(tmp_path / "absent"))
    assert lustre_lock_max_age_ms() is None

    invalid_dir = tmp_path / "invalid_namespaces"
    (invalid_dir / "ns-bad").mkdir(parents=True)
    (invalid_dir / "ns-bad" / "lru_max_age").write_text("not-an-int\n")
    monkeypatch.setattr(mmap_utils, "_LUSTRE_LDLM_NAMESPACES_DIR", str(invalid_dir))
    assert lustre_lock_max_age_ms() is None


def test_release_file_page_cache_skips_a_directory_until_each_session_unregisters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mmap_utils, "READ_AHEAD_DIRS", {})
    shard = tmp_path / "a.safetensors"
    shard.write_bytes(b"x" * 3000)
    directory, paths = str(tmp_path), [str(shard)]

    register_read_ahead_dir(directory)
    register_read_ahead_dir(directory)
    assert release_file_page_cache(paths) == 0
    unregister_read_ahead_dir(directory)
    # One of the two sessions is open.
    assert release_file_page_cache(paths) == 0
    unregister_read_ahead_dir(directory)
    assert release_file_page_cache(paths) == 3000

    # A call with no registration left changes nothing.
    unregister_read_ahead_dir(directory)
    assert mmap_utils.READ_AHEAD_DIRS == {}
    register_read_ahead_dir(directory)
    assert release_file_page_cache(paths) == 0


def test_release_file_page_cache_lustre_only_uses_real_fstatfs_to_skip_local_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_file = tmp_path / "local.safetensors"
    local_file.write_bytes(b"x" * 4096)
    fd = os.open(local_file, os.O_RDONLY | os.O_CLOEXEC)
    try:
        fs_type = mmap_utils._fd_fs_type(fd)
    finally:
        os.close(fd)
    assert fs_type is not None and fs_type > 0

    advised: list[int] = []
    monkeypatch.setattr(
        os,
        "posix_fadvise",
        lambda advised_fd, _offset, _length, _advice: advised.append(os.fstat(advised_fd).st_ino),
    )

    result = release_file_page_cache([str(local_file)], lustre_only=True)
    if fs_type == mmap_utils._LUSTRE_SUPER_MAGIC:
        assert result == 4096
        assert advised == [local_file.stat().st_ino]
    else:
        assert result == 0
        assert advised == []


def test_release_file_page_cache_lustre_only_advises_only_lustre_inodes_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lustre_root = tmp_path / "lustre_fs"
    lustre_root.mkdir(parents=True)
    shard = lustre_root / "model.safetensors"
    shard.write_bytes(b"w" * 3000)

    local_view = tmp_path / "local_view"
    local_view.mkdir(parents=True)
    local_cfg = local_view / "config.json"
    local_cfg.write_bytes(b"c" * 500)
    unknown_fs = local_view / "unknown.bin"
    unknown_fs.write_bytes(b"u" * 700)
    shard_link = local_view / "model.safetensors"
    shard_link.symlink_to(shard)

    fs_by_inode: dict[int, int | None] = {
        shard.stat().st_ino: mmap_utils._LUSTRE_SUPER_MAGIC,
        local_cfg.stat().st_ino: 0xEF53,
        unknown_fs.stat().st_ino: None,
    }
    monkeypatch.setattr(mmap_utils, "_fd_fs_type", lambda fd: fs_by_inode.get(os.fstat(fd).st_ino))

    advised: list[tuple[int, int, int, int]] = []
    monkeypatch.setattr(
        os,
        "posix_fadvise",
        lambda fd, offset, length, advice: advised.append(
            (os.fstat(fd).st_ino, offset, length, advice)
        ),
    )

    result = release_file_page_cache(
        [str(local_cfg), str(unknown_fs), str(shard_link), str(shard)],
        lustre_only=True,
    )
    assert result == 3000
    assert advised == [(shard.stat().st_ino, 0, 0, os.POSIX_FADV_DONTNEED)]


def test_is_nfs_file_follows_symlinks_and_treats_unknown_as_not_nfs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nfs_file = tmp_path / "nfs.safetensors"
    nfs_file.write_bytes(b"n")
    local_file = tmp_path / "local.safetensors"
    local_file.write_bytes(b"l")
    unknown_file = tmp_path / "unknown.safetensors"
    unknown_file.write_bytes(b"u")
    nfs_link = tmp_path / "link.safetensors"
    nfs_link.symlink_to(nfs_file)
    fs_by_inode: dict[int, int | None] = {
        nfs_file.stat().st_ino: mmap_utils._NFS_SUPER_MAGIC,
        local_file.stat().st_ino: 0xEF53,
        unknown_file.stat().st_ino: None,
    }
    monkeypatch.setattr(mmap_utils, "_fd_fs_type", lambda fd: fs_by_inode.get(os.fstat(fd).st_ino))

    assert mmap_utils.is_nfs_file(str(nfs_file))
    assert mmap_utils.is_nfs_file(str(nfs_link))
    assert not mmap_utils.is_nfs_file(str(local_file))
    assert not mmap_utils.is_nfs_file(str(unknown_file))
    assert not mmap_utils.is_nfs_file(str(tmp_path / "missing.safetensors"))


def _write_safetensors(path: Path, header: dict, payload: bytes) -> None:
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


def test_safetensors_header_checks(tmp_path: Path) -> None:
    from safetensors import SafetensorError

    from tensorrt_llm._torch.models.checkpoints.hf.weight_loader import HfWeightLoader, _first_layer

    # A header length over the limit fails before a buffer is allocated for it, in both readers.
    huge = tmp_path / "huge.safetensors"
    huge.write_bytes(struct.pack("<Q", SAFETENSORS_MAX_HEADER_BYTES + 1))
    for read_header in (SafetensorsPreader, _first_layer):
        with pytest.raises(ValueError, match="exceeds"):
            read_header(str(huge))

    # These offsets tile the payload, so the layout check passes, but F32 [2] needs 8 bytes.
    short_span = tmp_path / "short_span.safetensors"
    _write_safetensors(
        short_span, {"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}, bytes(4)
    )
    with pytest.raises(ValueError, match="span 4 bytes"):
        SafetensorsPreader(str(short_span))

    def u8(shape: list, begin: int, end: int) -> dict:
        return {"dtype": "U8", "shape": shape, "data_offsets": [begin, end]}

    # Each header has a fault that the lazy reader and the eager reader must reject at open.
    for name, (header, payload_bytes) in {
        "overlap": ({"a": u8([4], 0, 4), "b": u8([4], 2, 6)}, 6),
        "gap": ({"a": u8([4], 2, 6)}, 6),
        "unknown_dtype": ({"a": {"dtype": "F99", "shape": [4], "data_offsets": [0, 4]}}, 4),
        # The file holds fewer bytes, or more bytes, than the header declares.
        "short_payload": ({"a": u8([8], 0, 8)}, 4),
        "extra_payload": ({"a": u8([4], 0, 4)}, 6),
        "inflated": ({"a": u8([64 << 30], 0, 64 << 30)}, 4),
        # torch infers a dimension of -1, and a dimension of 0 hides it in a product.
        "inferred_dim": ({"a": u8([-1], 0, 4)}, 4),
        "two_inferred_dims": ({"a": u8([-1, -1], 0, 1)}, 1),
        "zero_and_inferred_dim": ({"a": u8([0, -1], 0, 0)}, 0),
        "float_dim": ({"a": u8([4.0], 0, 4)}, 4),
    }.items():
        path = tmp_path / f"{name}.safetensors"
        _write_safetensors(path, header, bytes(payload_bytes))
        with pytest.raises(ValueError, match="invalid SafeTensors|unsupported dtype"):
            SafetensorsPreader(str(path))
        with pytest.raises(SafetensorError):
            HfWeightLoader._load_safetensors_file(str(path))


def test_safetensors_preader_reads_unmapped_dtypes_with_safe_open(tmp_path: Path) -> None:
    from safetensors import safe_open

    # torch has no element type for packed `F4`: `safe_open` reads its 8 values from 4 bytes.
    path = tmp_path / "mixed.safetensors"
    header = {
        "bytes": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
        "packed": {"dtype": "F4", "shape": [2, 4], "data_offsets": [4, 8]},
    }
    _write_safetensors(path, header, bytes(range(8)))

    with (
        SafetensorsPreader(str(path)) as reader,
        safe_open(str(path), framework="pt", device="cpu") as reference,
    ):
        assert reader.keys() == ["bytes", "packed"]
        assert reader.get_slice("bytes")[1:3].tolist() == [1, 2]
        assert reader.get_tensor("bytes").tolist() == [0, 1, 2, 3]
        packed, expected = reader.get_tensor("packed"), reference.get_tensor("packed")
        assert packed.dtype == expected.dtype and packed.shape == expected.shape
        assert packed.view(torch.uint8).tolist() == expected.view(torch.uint8).tolist()
        assert reader.get_slice("packed").get_shape() == [2, 4]


def test_safetensors_preader_reads_a_column_shard_slice_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    path = tmp_path / "w.safetensors"
    weight = torch.arange(64 * 32, dtype=torch.float32).reshape(64, 32)
    save_file({"w": weight}, str(path))
    preads = []
    pread = SafetensorsPreader._read
    monkeypatch.setattr(
        SafetensorsPreader,
        "_read",
        lambda reader, offset, nbytes: preads.append(nbytes) or pread(reader, offset, nbytes),
    )

    with SafetensorsPreader(str(path)) as reader:
        shard = reader.get_slice("w")[:, 8:16]
    assert torch.equal(shard, weight[:, 8:16])
    # No private host copy of the whole tensor: the shard is read through the file mapping.
    assert preads == []


def test_safetensors_preader_ignores_a_failed_page_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    path = tmp_path / "w.safetensors"
    weight = torch.arange(8 * 4, dtype=torch.float32).reshape(8, 4)
    save_file({"w": weight}, str(path))

    def fail(fd: int, offset: int, length: int, advice: int) -> None:
        raise OSError(errno.EINVAL, "posix_fadvise failed")

    monkeypatch.setattr(os, "posix_fadvise", fail, raising=False)
    monkeypatch.setattr(mmap_utils, "_PREAD_CHUNK_BYTES", 16)  # three reads, one row each
    with SafetensorsPreader(str(path)) as reader:
        assert torch.equal(reader.get_slice("w")[2:5], weight[2:5])


def test_safetensors_preader_raises_on_a_failed_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    path = tmp_path / "w.safetensors"
    save_file({"w": torch.zeros(8, 4)}, str(path))
    monkeypatch.setattr(mmap_utils, "_PREAD_CHUNK_BYTES", 16)  # two reads, one row each

    with SafetensorsPreader(str(path)) as reader:
        # The file passed the checks at open. One of the two reads then gets no bytes.
        preadv, reads = os.preadv, itertools.count()
        monkeypatch.setattr(
            os,
            "preadv",
            lambda fd, buffers, offset: 0 if next(reads) == 1 else preadv(fd, buffers, offset),
        )
        with pytest.raises(EOFError):
            reader.get_slice("w")[6:]
