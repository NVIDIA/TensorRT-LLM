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
import json
import mmap
import os
import struct
from pathlib import Path

import pytest

from tensorrt_llm._torch import mmap_utils
from tensorrt_llm._torch.mmap_utils import (
    SAFETENSORS_MAX_HEADER_BYTES,
    SafetensorsPreader,
    page_cache_bytes,
    populate_file_pages,
    populate_tensor_pages,
    release_file_page_cache,
    wait_for_page_migration_to_settle,
)

pytestmark = pytest.mark.cpu_only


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


def _write_safetensors(path: Path, header: dict, payload: bytes) -> None:
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


def test_safetensors_header_checks(tmp_path: Path) -> None:
    from tensorrt_llm._torch.models.checkpoints.hf.weight_loader import _first_layer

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

    # Offsets that overlap or leave a gap, and a dtype torch has no type for.
    for name, header in {
        "overlap": {
            "a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
            "b": {"dtype": "U8", "shape": [4], "data_offsets": [2, 6]},
        },
        "gap": {"a": {"dtype": "U8", "shape": [4], "data_offsets": [2, 6]}},
        "dtype": {"a": {"dtype": "F4", "shape": [4], "data_offsets": [0, 4]}},
    }.items():
        path = tmp_path / f"{name}.safetensors"
        _write_safetensors(path, header, bytes(6))
        with pytest.raises(ValueError, match="invalid SafeTensors|unsupported dtype"):
            SafetensorsPreader(str(path))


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
    path.write_bytes(path.read_bytes()[:-4])  # cut the payload short
    monkeypatch.setattr(mmap_utils, "_PREAD_CHUNK_BYTES", 16)  # the second of two reads fails

    with SafetensorsPreader(str(path)) as reader, pytest.raises(EOFError):
        reader.get_slice("w")[6:]
